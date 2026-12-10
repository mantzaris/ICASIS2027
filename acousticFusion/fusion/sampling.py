"""Common random numbers for conditional draws, proper scores, and CUDA checks."""
import torch
from plan.fusion_kernels import require_ada
from .storage import key
from .models import Q, Direct, Student


def generator_for(*items):
    return torch.Generator(device=require_ada()).manual_seed(int(key(*items)[:15], 16))


def wis(quantiles, outcome):
    q, y = quantiles.double(), outcome.double()
    alphas = torch.tensor([.10,.20,.50], device=q.device, dtype=q.dtype)
    l, u = q[..., :3], q[..., [6,5,4]]
    score = (u-l) + 2/alphas*((l-y[...,None]).clamp_min(0)+(y[...,None]-u).clamp_min(0))
    return (.5*(q[...,3]-y).abs() + (score*alphas/2).sum(-1))/3.5


def summarize(draws, threshold):
    q = torch.tensor(Q, device=draws.device, dtype=torch.float64)
    quant = torch.quantile(draws.double(), q, dim=1, interpolation="linear").permute(1,2,0)
    joint = (draws > threshold).all(-1).double().mean(-1)
    return quant, joint


@torch.no_grad()
def predict_rows(network, X, anchor, scale, threshold, ids, seed, draws, chunk=512,
                 persistence=None, budget=1, last=None):
    if isinstance(network, Direct):
        quant, logit = network(X)
        return (anchor[..., None] + scale[..., None]*quant).double(), logit.sigmoid().double()
    result_q, result_p = [], []
    # Bounded row groups allow complete per-target initial noise to be generated once.
    for start in range(0, len(ids), 8):
        count = min(8, len(ids)-start)
        section = slice(start, start+count)
        generators = [generator_for("draw", name, seed) for name in ids[section]]
        if persistence is not None:
            residuals, mass = persistence[str(budget)]
            uniforms = torch.stack([torch.rand(draws, device=X.device, generator=g, dtype=torch.float64)
                                    for g in generators])
            samples = last[section,None,:] + residuals[mass.searchsorted(uniforms).clamp_max(len(mass)-1)]
        else:
            base = torch.stack([torch.randn((draws,2), device=X.device, generator=g) for g in generators])
            if isinstance(network, Student):
                shape = (2.01 + torch.nn.functional.softplus(network.raw_df)).detach().expand(draws)/2
                chi = torch.stack([2*torch._standard_gamma(shape, generator=g) for g in generators]).clamp_min(1e-12)
            parts = []
            offset, width = 0, chunk
            while offset < draws:
                cut = slice(offset,min(offset+width,draws))
                try:
                    z = base[:,cut]
                    cond = X[section,None,:].expand(count,z.shape[1],-1)
                    if isinstance(network,Student):
                        residual = network.sample_with_gamma(cond, z, chi[:,cut])
                    else:
                        residual = network.sample(cond,z)
                    parts.append(anchor[section,None,:] + scale[section,None,:]*residual)
                    offset = cut.stop
                except torch.OutOfMemoryError:
                    if width == 1:
                        raise
                    width = max(1, width//2)
                    torch.cuda.empty_cache()
            samples = torch.cat(parts,1)
        q, p = summarize(samples,threshold)
        result_q.append(q)
        result_p.append(p)
    return torch.cat(result_q), torch.cat(result_p)


def numerical_checks():
    from .models import Flow
    from plan.fusion_kernels import self_test
    self_test()
    device = require_ada()
    gen = generator_for("numerical-checks")
    flow = Flow(7,32)
    with torch.no_grad():
        for layer in flow.layers:
            layer[-1].weight.normal_(std=.025,generator=gen)
    context = torch.randn((128,7),device=device,generator=gen)
    base = torch.randn((128,2),device=device,generator=gen)*2
    base[:2] = torch.tensor([[-6,6],[5,-5]],device=device)
    transformed, logdet = flow.transform(base,context)
    recovered, reverse = flow.transform(transformed,context,True)
    torch.testing.assert_close(recovered,base,atol=2e-4,rtol=2e-4)
    torch.testing.assert_close(logdet,-reverse,atol=3e-4,rtol=3e-4)
    (-flow.log_prob(base,context).mean()).backward()
    if any(p.grad is None or not p.grad.is_cuda or not p.grad.isfinite().all() for p in flow.parameters()):
        raise ValueError("Invalid flow gradients")
    point = torch.ones((2,2,7),device=device)
    torch.testing.assert_close(wis(point,point[...,0]), torch.zeros((2,2),device=device,dtype=torch.float64))
    assert (wis(point,point[...,0]+2)>0).all() and (wis(point,point[...,0]-2)>0).all()
    # Parseval including the one-sided DC/Nyquist correction, for a tapered frame.
    from plan.fusion_kernels import PortiaBands
    bands = PortiaBands()
    t = torch.arange(96000,device=device,dtype=torch.float64)/32000
    outside = .1*torch.sin(2*torch.pi*500*t)
    assert (bands(outside[None]) < -110).all()
    x = torch.randn((32000,),device=device,dtype=torch.float64,generator=gen)
    frame = (x-x.mean())*bands.window
    power = torch.fft.rfft(frame).abs().square()
    torch.testing.assert_close((2*power.sum()-power[0]-power[-1])/len(frame),frame.square().sum())
