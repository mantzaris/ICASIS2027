"""GPU training-only preprocessing and prediction-time source masking."""
from .storage import source_arm

import math
import torch
from plan.fusion_kernels import traffic_adjusted_anchor, require_ada


def grouped_weights(days, blocks):
    device = require_ada()
    day_names, block_names = sorted(set(days)), sorted(set(blocks))
    day_map = {name: idx for idx, name in enumerate(day_names)}
    block_map = {name: idx for idx, name in enumerate(block_names)}
    di = torch.tensor([day_map[d] for d in days], device=device)
    bi = torch.tensor([block_map[b] for b in blocks], device=device)
    parents = torch.empty(len(block_names), dtype=torch.long, device=device)
    parents[bi] = di
    denominators = len(day_names) * parents.bincount()[di] * bi.bincount()[bi]
    return denominators.double().reciprocal()


def weight_quantiles(values, weights, probabilities):
    if values.ndim != 1 or not values.is_cuda or not weights.is_cuda:
        raise ValueError("Weighted quantiles require GPU vectors")
    finite = torch.isfinite(values) & (weights > 0)
    if not finite.any().item():
        return torch.zeros(len(probabilities), device=values.device, dtype=values.dtype)
    ordered, indices = torch.sort(values[finite])
    mass = weights[finite][indices].double().cumsum(0)
    query = torch.as_tensor(probabilities, device=values.device, dtype=torch.float64) * mass[-1]
    return ordered[torch.searchsorted(mass, query).clamp_max(len(ordered) - 1)]


def encode(panel, state):
    continuous = torch.log1p(panel[..., :8])
    known = torch.isfinite(continuous)
    standardized = torch.where(known, (continuous - state["center"]) / state["scale"], 0.)
    present = panel[..., 8:]
    missing = present.bool() & ~known[..., 1:]
    return torch.cat((standardized, present, missing.float()), dim=-1)


def basis(traffic, state):
    x = traffic[..., :8]
    # Center is the training median. Knots are the scaled training quartiles.
    cubics = (x.unsqueeze(-1) - state["knots"]).clamp_min(0).pow(3).flatten(-2)
    return torch.cat((torch.ones_like(x[..., :1]), traffic, x.square(), x.pow(3), cubics), dim=-1)


def fit_state(data, labels, indices):
    device = require_ada()
    host = indices.tolist()
    weights = grouped_weights([data["days"][i] for i in host], [data["blocks"][i] for i in host])
    panel = data["panels"][indices, 4]
    y = labels[indices]
    raw = panel[:, :8].log1p()
    quartiles = torch.stack([weight_quantiles(x, weights, (.25, .5, .75)) for x in raw.T])
    center = quartiles[:, 1]
    scale = (quartiles[:, 2] - quartiles[:, 0]).clamp_min(.1)
    yquart = torch.stack([weight_quantiles(band, weights, (.25, .5, .75)) for band in y.T])
    state = {"center": center, "scale": scale, "knots": (quartiles-center[:, None])/scale[:, None],
             "mean": (y.double() * weights[:, None]).sum(0).float(), "yc": yquart[:, 1],
             "ys": (yquart[:, 2] - yquart[:, 0]).clamp_min(.1), "threshold": yquart[:, 2]}
    matrix = basis(encode(panel, state), state).double()
    keep = matrix.amax(0) > matrix.amin(0)
    keep[0] = True
    matrix = matrix[:, keep]
    penalty = torch.eye(matrix.shape[1], device=device, dtype=torch.float64) * .01
    penalty[0, 0] = 0.
    weighted = matrix.T * weights
    coefficients = torch.linalg.solve(weighted @ matrix + penalty, weighted @ y.double())
    state.update(keep=keep, coef=coefficients.float())
    return state


def prepare_states(data, labels):
    device = require_ada()
    day_order = {v: i % 3 for i, v in enumerate(sorted(set(data["days"])))}
    if len(day_order) < 3:
        raise ValueError("Three training date folds are needed for out-of-fold anchors")
    folds = torch.tensor([day_order[d] for d in data["days"]], device=device)
    indices = torch.arange(len(folds), device=device)
    full = fit_state(data, labels, indices)
    return full, [fit_state(data, labels, indices[folds != fold]) for fold in range(3)], folds


def design(data, ix, budget, mask_index, outage, arm, state, panel_index=None):
    device = require_ada()
    arm = source_arm(arm)
    donor = ix if panel_index is None else panel_index
    times = data["times"][ix]
    age = (times[:, -1:] - times[:, :4]).float() / 1e9
    seconds = (times[:, -1] % (86400 * 10**9)).double() / 1e9
    angle = 2 * math.pi * seconds / 86400
    clock = torch.stack((angle.sin(), angle.cos()), -1).float()
    order = data["orders"][ix, mask_index]
    rank = torch.argsort(order, dim=-1)
    audio = (rank < budget[:, None]) if arm != "ais_flow" else torch.zeros_like(rank, dtype=torch.bool)
    allowed = ~outage if arm not in ("audio_flow", "persistence") else torch.zeros_like(outage)
    observed = allowed[:, None].expand(-1, 5)
    raw = encode(data["panels"][donor], state)
    traffic = torch.where(observed[..., None], raw, 0.)
    mu = basis(traffic, state)[..., state["keep"]] @ state["coef"]
    mu = torch.where(observed[..., None], mu, state["mean"])
    history = torch.where(audio[..., None], data["levels"][ix], 0.)
    anchor = traffic_adjusted_anchor(history, age, audio, traffic[:, :4], traffic[:, 4],
                    observed[:, :4], observed[:, 4], mu[:, :4], mu[:, 4],
                    traffic_adjustment=arm != "unadjusted_flow")
    standardized = torch.where(audio[..., None], (history-state["yc"])/state["ys"], 0.)
    weights = torch.where(audio, (-age / 240).exp(), 0.)
    weighted_history = (weights[..., None]*standardized).sum(1)/weights.sum(1,keepdim=True).clamp_min(1e-6)
    target = traffic[:, 4]
    common = [standardized.flatten(1), audio.float(), age / 600, traffic.flatten(1), observed.float(), clock,
              (anchor - state["yc"])/state["ys"], weighted_history, (target[:, None] - traffic[:, :4]).flatten(1)]
    if arm == "student":
        common.append(basis(target, state)[:, 1:])
    condition = torch.cat(common, dim=1)
    last_slot = torch.where(audio, torch.arange(4, device=device), -1).amax(-1).clamp_min(0)
    last = history[torch.arange(len(ix), device=device), last_slot]
    return condition, anchor, state["ys"].expand_as(anchor), last


def precompute(data, arm, full, folds=None, states=None):
    """Cache model inputs for the 3 budgets and feed-on/off training conditions."""
    device = require_ada()
    n = len(data["ids"])
    indices = torch.arange(n, device=device)
    groups = [(indices, full)] if folds is None else [(indices[folds == j], states[j]) for j in range(3)]
    by_budget = []
    for k in (1, 2, 4):
        flags = []
        for lost in (False, True):
            arrays = None
            for ix, state in groups:
                X = design(data, ix, torch.full_like(ix, k), 0,
                           torch.full_like(ix, lost, dtype=torch.bool), arm, state)
                if arrays is None:
                    arrays = [a.new_empty((n, a.shape[-1])) for a in X]
                for dest, source in zip(arrays, X):
                    dest[ix] = source
            flags.append(arrays)
        by_budget.append([torch.stack(pair) for pair in zip(*flags)])
    return [torch.stack(column) for column in zip(*by_budget)]
