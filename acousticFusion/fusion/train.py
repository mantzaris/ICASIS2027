"""Training-date cross-fitting, validation selection, resume, and measurement on CUDA."""
import math
from pathlib import Path
import torch
from torch.nn import functional as F
from plan.fusion_kernels import require_ada
from .cohort import cohort_files
from .design import grouped_weights, precompute, prepare_states
from .measure import measured
from .models import Q, Direct, Diffusion, Student, model
from .sampling import generator_for, predict_rows, wis
from .storage import ARMS, BUDGETS, SEEDS, file_hash, save, seal, tensor_load, tensor_save, verified

FLOW_ARMS = ("audio_flow","ais_flow","fused_flow","unadjusted_flow")
TUNING_DRAWS = 256


def inputs(work, part, outcomes=False):
    device = require_ada()
    folder = work / "features" / part
    data = tensor_load(folder/"inputs.pt",device)
    if not outcomes:
        return data
    target = tensor_load(folder/"labels.pt",device)
    if data["ids"] != target["ids"]:
        raise ValueError("Input/outcome IDs differ")
    return data, target["levels"]


def fit_path(work, arm, seed, parameter):
    return work / "fits" / f"{arm}-{seed}-{parameter}"


def loss_at(network, X, y, anchor, scale, threshold, generator, ridge):
    residual = (y-anchor)/scale
    if isinstance(network,Direct):
        q, logit = network(X)
        error = residual[..., None]-q
        tau = torch.tensor(Q, device=X.device)
        return torch.maximum(tau*error,(tau-1)*error).mean()+F.binary_cross_entropy_with_logits(
                                logit,(y>threshold).all(-1).float())
    if isinstance(network,Diffusion):
        return network.objective(residual,X,generator)
    value = -network.log_prob(residual,X).mean() + scale.log().sum(-1).mean()
    if isinstance(network,Student):
        value = value + ridge*network.net.weight.square().sum()/network.net.out_features
    return value


@torch.no_grad()
def validate(network, val, y, cached, weights, state, draws, seed):
    network.eval()
    scores = []
    for j, budget in enumerate(BUDGETS):
        X, anchor, scale, last = [field[j,0] for field in cached]
        q, _ = predict_rows(network,X,anchor,scale,state["threshold"],val["ids"],seed,draws)
        scores.append((wis(q,y).mean(-1)*weights).sum())
    return torch.stack(scores)


def train_one(work, arm, seed, parameter, train, y, val, yv, full, caches, weights, vweights):
    device = require_ada()
    fold_inputs, val_inputs = caches
    folder = fit_path(work,arm,seed,parameter)
    complete = folder/"fit.pt"
    if verified(complete):
        return tensor_load(complete,device)["validation"]
    folder.mkdir(parents=True,exist_ok=True)
    torch.cuda.manual_seed(seed)
    network = model(arm,fold_inputs[0].shape[-1],32 if arm=="student" else parameter)
    optimizer = torch.optim.AdamW(network.parameters(),lr=.001,weight_decay=.0001)
    generator = generator_for("optimizer",seed)
    n, stale, first, best = len(y), 0, 0, math.inf
    resume, best_path = folder/"last.pt", folder/"best.pt"
    best_state = None
    if verified(resume):
        prior = tensor_load(resume,device)
        network.load_state_dict(prior["model"])
        optimizer.load_state_dict(prior["optimizer"])
        generator.set_state(prior["rng"].cpu())
        first, stale, best = prior["epoch"]+1,prior["stale"],prior["best"]
        best_state = prior["best_state"]
    steps = math.ceil(3*n/256)
    with measured(folder/"hardware-fit.json",arm+"-fit"):
        for epoch in range(first,80):
            if stale >= 10:
                break
            network.train()
            for step in range(steps):
                ix = torch.multinomial(weights,256,replacement=True,generator=generator)
                budget = torch.randint(3,(256,),device=device,generator=generator)
                missing = (torch.rand(256,device=device,generator=generator)<.25).long()
                mini = 256
                while True:
                    before = generator.get_state()
                    optimizer.zero_grad(set_to_none=True)
                    try:
                        for batch_start in range(0,256,mini):
                            part = slice(batch_start,batch_start+mini)
                            values = [field[budget[part],missing[part],ix[part]] for field in fold_inputs[:3]]
                            X,anchor,scale = values
                            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                    torch.profiler.ProfilerActivity.CUDA]) if epoch==0 and step==0 and batch_start==0 else __import__("contextlib").nullcontext() as profile:
                                loss = loss_at(network,X,y[ix[part]],anchor,scale,full["threshold"],generator,parameter)
                                if not loss.is_cuda or not loss.isfinite().item():
                                    raise ValueError(f"Nonfinite training loss for {arm}")
                                (loss*(len(X)/256)).backward()
                            if profile is not None:
                                profile.export_chrome_trace(str(folder/"fit-trace.json"))
                        torch.nn.utils.clip_grad_norm_(network.parameters(),10.,error_if_nonfinite=True)
                        optimizer.step()
                        break
                    except torch.OutOfMemoryError:
                        optimizer.zero_grad(set_to_none=True)
                        if mini==1:
                            raise
                        generator.set_state(before)
                        mini //= 2
                        torch.cuda.empty_cache()
            scores = validate(network,val,yv,val_inputs,vweights,full,TUNING_DRAWS,17)
            metric = scores.mean().item()
            if not math.isfinite(metric):
                raise ValueError("Nonfinite validation WIS")
            if metric < best:
                best, stale = metric,0
                best_state = {name: value.detach().clone() for name,value in network.state_dict().items()}
            else:
                stale += 1
            tensor_save(resume,{"epoch":epoch,"best":best,"stale":stale,"best_state":best_state,
                                "model":network.state_dict(),"optimizer":optimizer.state_dict(),"rng":generator.get_state()})
        network.load_state_dict(best_state)
        scores = validate(network,val,yv,val_inputs,vweights,full,4096,seed)
        tensor_save(complete,{"model":network.state_dict(),"validation":scores,
                              "inputs":fold_inputs[0].shape[-1],"parameter":parameter,"seed":seed})
    return scores


def run_fits():
    device = require_ada()
    cohort, work = cohort_files()
    training,y = inputs(work,"train",True)
    validation,yv = inputs(work,"validation",True)
    full,fold_states,folds = prepare_states(training,y)
    tensor_save(work/"training-state.pt",full)
    weights = grouped_weights(training["days"],training["blocks"])
    val_weights = grouped_weights(validation["days"],validation["blocks"])
    scores, choices = {}, {}
    def cache(arm):
        return (precompute(training,arm,full,folds,fold_states),precompute(validation,arm,full))
    for arm in ARMS[1:]:
        caches = cache(arm)
        for setting in ((.001,.01) if arm=="student" else (32,64)):
            scores[arm,setting] = train_one(work,arm,17,setting,training,y,validation,yv,full,caches,weights,val_weights)
    shared = min((32,64),key=lambda w: (torch.stack([scores[a,w] for a in FLOW_ARMS]).mean().item(),w))
    selection = {}
    for arm in ARMS[1:]:
        options = (.001,.01) if arm=="student" else (32,64)
        chosen = shared if arm in FLOW_ARMS else min(options,key=lambda o:(scores[arm,o].mean().item(),o))
        choices[arm] = chosen
        caches = cache(arm)
        fitted = []
        # The Student-t optimizer is stochastic, so it is repeated at the same three seeds.
        for seed in SEEDS:
            fitted.append(train_one(work,arm,seed,chosen,training,y,validation,yv,full,caches,weights,val_weights))
        selection[arm] = torch.stack(fitted).mean(0)
    persist = {}
    history = precompute(training,"persistence",full)
    for j,k in enumerate(BUDGETS):
        mass = weights.cumsum(0)
        persist[str(k)] = (y-history[3][j,0],mass/mass[-1])
    tensor_save(work/"persistence.pt",persist)
    mc = {}
    for arm in ARMS[1:]:
        path = fit_path(work,arm,17,choices[arm])/"fit.pt"
        checkpoint = tensor_load(path,device)
        network = model(arm,checkpoint["inputs"],32 if arm=="student" else choices[arm])
        network.load_state_dict(checkpoint["model"])
        hi = validate(network,validation,yv,precompute(validation,arm,full),val_weights,full,8192,17)
        mc[arm] = {"wis_4096":checkpoint["validation"].tolist(),"wis_8192":hi.tolist()}
    comparator = min(("direct","student"),key=lambda a:selection[a][0].item())
    lock = {"settings":choices,"simpler_comparator":comparator,"validation_wis":{a:v.tolist() for a,v in selection.items()},
            "validation_mc":mc,"early_stopping_draws":TUNING_DRAWS,"held_out_draws":4096,
            "seeds":list(SEEDS),"masks":[17,29,43,71],"thresholds_dbfs":full["threshold"].tolist(),
            "scope":cohort["scope"],"figure_target":cohort["figure_target"],
            "fit_sha256":{f"{arm}-{s}":file_hash(fit_path(work,arm,s,choices[arm])/"fit.pt")
                            for arm in choices for s in SEEDS}}
    save(work/"lock.json",lock)
    seal(work/"lock.json")
