"""Two-band predictive models. Construction and all numerical operations run on the Ada."""
import math
import importlib.util
from functools import lru_cache
from .storage import EXTRA_ARM, OUTPUT, source_arm
import torch
from torch import nn
from torch.nn import functional as F
from plan.fusion_kernels import require_ada

Q = (.05, .10, .25, .50, .75, .90, .95)


def mlp(inputs, width, outputs):
    device = require_ada()
    return nn.Sequential(nn.Linear(inputs, width, device=device), nn.SiLU(),
                         nn.Linear(width, width, device=device), nn.SiLU(), nn.Linear(width, outputs, device=device))


def spline(x, raw, inverse, bins=8, bound=5., *, jacobian=True):
    """Monotone rational quadratic with unit boundary derivatives and identity tails."""
    width_raw, height_raw, deriv_raw = raw.split((bins, bins, bins-1), dim=-1)
    def edges(logits):
        size = .001 + (2*bound - bins*.001)*logits.softmax(-1)
        return size, F.pad(size.cumsum(-1), (1, 0)) - bound
    widths, x_edges = edges(width_raw)
    heights, y_edges = edges(height_raw)
    derivatives = F.pad(.001 + F.softplus(deriv_raw + math.log(math.expm1(.999))), (1, 1), value=1.)
    inside = (x >= -bound) & (x <= bound)
    value = x.clamp(-bound, bound)
    nodes = y_edges if inverse else x_edges
    index = (value.unsqueeze(-1) >= nodes[..., 1:]).sum(-1, keepdim=True).clamp_max(bins-1)
    def cell(table, advance=0):
        return table.gather(-1, index + advance).squeeze(-1)
    w, h, d0, d1 = cell(widths), cell(heights), cell(derivatives), cell(derivatives, 1)
    x0, y0 = cell(x_edges), cell(y_edges)
    slope = h/w
    curved = d0 + d1 - 2*slope
    if inverse:
        offset = value - y0
        aa = offset*curved + h*(slope-d0)
        bb = h*d0 - offset*curved
        cc = -slope*offset
        root = (2*cc)/(-bb - (bb.square()-4*aa*cc).clamp_min(0).sqrt()).clamp_max(-1e-12)
        fraction = root.clamp(0, 1)
        changed = x0 + fraction*w
    else:
        fraction = ((value - x0)/w).clamp(0, 1)
        blend = fraction*(1-fraction)
        changed = y0 + h*(slope*fraction.square() + d0*blend)/(slope + curved*blend)
    blend = fraction*(1-fraction)
    if not jacobian:
        return torch.where(inside, changed, x), None
    deriv = slope.square()*(d1*fraction.square()+2*slope*blend+d0*(1-fraction).square())/(slope+curved*blend).square()
    logdet = deriv.clamp_min(1e-30).log()
    return torch.where(inside, changed, x), torch.where(inside, -logdet if inverse else logdet, 0.)


class Flow(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.layers = nn.ModuleList([mlp(inputs+1, width, 23) for _ in range(4)])
        for layer in self.layers:
            nn.init.zeros_(layer[-1].weight)
            nn.init.zeros_(layer[-1].bias)

    def transform(self, value, context, inverse=False):
        total = torch.zeros_like(value[..., 0])
        order = reversed(range(4)) if inverse else range(4)
        for j in order:
            keep = j % 2
            steady, changing = value[..., keep], value[..., 1-keep]
            params = self.layers[j](torch.cat((context, steady[..., None]), -1))
            result, logdet = spline(changing, params, inverse)
            value = torch.stack((steady, result) if keep == 0 else (result, steady), -1)
            total = total + logdet
        return value, total

    def log_prob(self, residual, context):
        base, logdet = self.transform(residual, context, True)
        return -math.log(2*math.pi) - .5*base.square().sum(-1) + logdet

    def sample(self, context, base):
        return self.transform(base, context)[0]

    def sample_rows(self, context, base):
        """Share each row's linear conditioning term across its independent draws."""
        value = base
        for j, layer in enumerate(self.layers):
            keep = j % 2
            steady = value[..., keep]
            fixed = F.linear(context, layer[0].weight[:, :-1], layer[0].bias)
            hidden = fixed[:, None, :] + steady[..., None] * layer[0].weight[:, -1]
            params = layer[4](layer[3](layer[2](layer[1](hidden))))
            result, _ = spline(value[..., 1-keep], params, False, jacobian=False)
            value = torch.stack((steady, result) if keep == 0 else (result, steady), -1)
        return value


class Direct(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.net = mlp(inputs, width, 15)

    def forward(self, context):
        output = self.net(context)
        values = output[..., :14].reshape(*output.shape[:-1], 2, 7)
        low = F.softplus(values[..., :3]).flip((-1,)).cumsum(-1).flip((-1,))
        high = F.softplus(values[..., 4:]).cumsum(-1)
        center = values[..., 3:4]
        return torch.cat((center-low, center, center+high), -1), output[..., 14]


class Student(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        device = require_ada()
        self.net = nn.Linear(inputs, 5, device=device)
        nn.init.zeros_(self.net.weight)
        nn.init.zeros_(self.net.bias)
        self.raw_df = nn.Parameter(torch.tensor(2., device=device))

    def parameters_for(self, context):
        output = self.net(context)
        return output[..., :2], output[..., 2:4].clamp(-6, 6).exp(), .98*output[..., 4].tanh(), 2.01 + F.softplus(self.raw_df)

    def log_prob(self, value, context):
        mu, scale, rho, nu = self.parameters_for(context)
        z = (value-mu)/scale
        variance = 1-rho.square()
        mahal = (z.square().sum(-1)-2*rho*z[..., 0]*z[..., 1])/variance
        return (torch.lgamma((nu+2)/2)-torch.lgamma(nu/2)-torch.log(nu*math.pi)
                -scale.log().sum(-1)-.5*variance.log()-(nu+2)/2*torch.log1p(mahal.clamp_min(0)/nu))

    def sample_with_gamma(self, context, base, chi_squared):
        mu, scale, rho, nu = self.parameters_for(context)
        second = rho*base[..., 0] + (1-rho.square()).sqrt()*base[..., 1]
        corr = torch.stack((base[..., 0], second), -1)
        return mu + scale*corr*(nu/chi_squared).sqrt()[..., None]


class Diffusion(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        device = require_ada()
        self.net = mlp(inputs+18, width, 2)
        grid = torch.arange(101, device=device, dtype=torch.float64)/100
        initial = ((grid+.008)/1.008*math.pi/2).cos().square()
        beta = (1-initial[1:]/initial[:-1]).clamp(0,.999)
        self.register_buffer("alpha", (1-beta).cumprod(0).float())
        self.register_buffer("freq", torch.exp(-math.log(10000)*torch.arange(8,device=device)/7))
        self.steps = [round(99-i*99/19) for i in range(20)]

    def noise(self, x, j, context):
        angle = j[..., None]*self.freq
        return self.net(torch.cat((x, angle.sin(), angle.cos(), context), -1))

    def objective(self, residual, context, generator):
        j = torch.randint(100, (len(residual),), device=residual.device, generator=generator)
        epsilon = torch.randn(residual.shape, device=residual.device, generator=generator)
        a = self.alpha[j, None]
        return (self.noise(a.sqrt()*residual+(1-a).sqrt()*epsilon, j, context)-epsilon).square().mean()

    def sample(self, context, base):
        x = base
        for i, j in enumerate(self.steps):
            current = self.alpha[j]
            index = torch.full(x.shape[:-1], j, device=x.device, dtype=torch.long)
            noise = self.noise(x, index, context)
            denoised = (x-(1-current).sqrt()*noise)/current.sqrt()
            if i+1 < len(self.steps):
                next_alpha = self.alpha[self.steps[i+1]]
                x = next_alpha.sqrt()*denoised+(1-next_alpha).sqrt()*noise
        return denoised

    def sample_rows(self, context, base):
        """Evaluate the same DDIM recursion with shared row and timestep projections."""
        first = self.net[0]
        fixed = F.linear(context, first.weight[:, 18:], first.bias)
        steps = torch.as_tensor(self.steps, device=base.device)
        angles = steps[:, None] * self.freq
        time_terms = F.linear(torch.cat((angles.sin(), angles.cos()), -1), first.weight[:, 2:18])
        alpha = self.alpha[steps]
        sqrt_alpha, sqrt_noise = alpha.sqrt(), (1-alpha).sqrt()
        x = base
        for i in range(len(self.steps)):
            hidden = F.linear(x, first.weight[:, :2]) + (fixed + time_terms[i])[:, None, :]
            noise = self.net[4](self.net[3](self.net[2](self.net[1](hidden))))
            denoised = (x - sqrt_noise[i]*noise)/sqrt_alpha[i]
            if i+1 < len(self.steps):
                x = sqrt_alpha[i+1]*denoised + sqrt_noise[i+1]*noise
        return denoised


@lru_cache(maxsize=1)
def extension_factory():
    spec = importlib.util.spec_from_file_location("valencia_experiment_model", OUTPUT/"architecture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build


def model(arm, inputs, width):
    if EXTRA_ARM and arm == EXTRA_ARM["name"] and EXTRA_ARM.get("module_sha256"):
        return extension_factory()(inputs, width)
    arm = source_arm(arm)
    if arm == "direct":
        return Direct(inputs, width)
    if arm == "student":
        return Student(inputs)
    if arm == "diffusion":
        return Diffusion(inputs, width)
    return Flow(inputs, width)
