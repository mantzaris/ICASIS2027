"""Common random numbers for conditional draws, proper scores, and CUDA checks."""
from functools import lru_cache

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


@lru_cache(maxsize=6)
def initial_draws(ids, seed, draws, uniform):
    """Reuse exactly the same target-specific CUDA draws across conditions and epochs."""
    device = require_ada()
    rows = []
    for name in ids:
        generator = generator_for("draw", name, seed)
        if uniform:
            rows.append(torch.rand(draws, device=device, dtype=torch.float64, generator=generator))
        else:
            rows.append(torch.randn((draws, 2), device=device, generator=generator))
    return torch.stack(rows)


@torch.no_grad()
def predict_rows(network, X, anchor, scale, threshold, ids, seed, draws, chunk=1024,
                 persistence=None, budget=1, last=None):
    if isinstance(network, Direct):
        quant, logit = network(X)
        return (anchor[..., None] + scale[..., None]*quant).double(), logit.sigmoid().double()
    common = initial_draws(tuple(ids), seed, draws, persistence is not None)
    result_q, result_p = [], []
    # Bound intermediate activations while grouping many target-condition pairs on the Ada.
    rows_per_batch = max(1, 65536 // min(chunk, draws))
    for start in range(0, len(ids), rows_per_batch):
        section = slice(start, start+rows_per_batch)
        base = common[section]
        if persistence is not None:
            residuals, mass = persistence[str(budget)]
            samples = last[section, None, :] + residuals[torch.searchsorted(mass, base).clamp_max(len(mass)-1)]
        else:
            if isinstance(network, Student):
                shape = (2.01 + torch.nn.functional.softplus(network.raw_df)).detach().expand(draws)/2
                chi = torch.stack([2*torch._standard_gamma(shape, generator=generator_for("student-chi", name, seed))
                                   for name in ids[section]]).clamp_min(1e-12)
            parts = []
            offset, width = 0, chunk
            while offset < draws:
                cut = slice(offset, min(offset+width, draws))
                try:
                    z = base[:, cut]
                    if isinstance(network, Student):
                        residual = network.sample_with_gamma(X[section, None, :], z, chi[:, cut])
                    else:
                        residual = network.sample_rows(X[section], z)
                    parts.append(anchor[section, None, :] + scale[section, None, :]*residual)
                    offset = cut.stop
                except torch.OutOfMemoryError:
                    if width == 1:
                        raise
                    width = max(1, width//2)
                    torch.cuda.empty_cache()
            samples = torch.cat(parts, 1)
        q, p = summarize(samples, threshold)
        result_q.append(q)
        result_p.append(p)
    return torch.cat(result_q), torch.cat(result_p)
