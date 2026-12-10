"""Generate locked held-out forecasts from earlier audio and permitted AIS inputs."""
import itertools

import torch
from plan.fusion_kernels import require_ada
from .cohort import cohort_files
from .design import design
from .measure import measured
from .models import model
from .sampling import predict_rows
from .storage import (ARMS, BUDGETS, MASKS, SEEDS, file_hash, load, prediction_dir, save, seal,
                      tensor_load, tensor_save, verified)
from .train import fit_path, inputs


def jobs():
    for arm in ARMS:
        for seed in ((17,) if arm=="persistence" else SEEDS):
            for budget in BUDGETS:
                for mask in MASKS:
                    yield arm,seed,budget,mask,"aligned"
                for condition in ("outage","wrong_time"):
                    yield arm,seed,budget,17,condition


def pred_file(work, job):
    return prediction_dir(work)/("-".join(map(str,job))+".pt")


def get_network(work, lock, arm, seed):
    if arm=="persistence":
        return None
    setting = lock["settings"][arm]
    path = fit_path(work,arm,seed,setting)/"fit.pt"
    if file_hash(path) != lock["fit_sha256"][f"{arm}-{seed}"]:
        raise ValueError("Model differs from its validation lock")
    state = tensor_load(path,require_ada())
    net = model(arm,state["inputs"],32 if arm=="student" else setting)
    net.load_state_dict(state["model"])
    return net.eval()


def feed(data, cohort, arm, budget, mask, condition, state):
    device = require_ada()
    names = data["ids"]
    donor_map = cohort["wrong_time_donors"]
    rows = [i for i,name in enumerate(names) if condition!="wrong_time" or name in donor_map]
    ix = torch.tensor(rows,device=device,dtype=torch.long)
    lookup = {name:i for i,name in enumerate(names)}
    donors = (torch.tensor([lookup[donor_map[names[i]]] for i in rows],device=device,dtype=torch.long)
              if condition=="wrong_time" else ix)
    outages = set(cohort["outage_blocks"])
    hidden = torch.tensor([condition=="outage" and data["blocks"][i] in outages for i in rows],
                          device=device,dtype=torch.bool)
    if not rows:
        return [], None
    return [names[i] for i in rows], design(data,ix,torch.full_like(ix,budget),MASKS.index(mask),hidden,arm,state,donors)


@torch.no_grad()
def predict():
    device = require_ada()
    cohort,work = cohort_files()
    if not verified(work/"lock.json"):
        raise ValueError("Validation settings have not been locked")
    lock = load(work/"lock.json")
    if any(file_hash(work/name) != expected for name,expected in lock["state_sha256"].items()):
        raise ValueError("Training preprocessing or persistence state differs from its validation lock")
    data = inputs(work,"test")  # This entry point never opens the held-out label file.
    state = tensor_load(work/"training-state.pt",device)
    persistence = tensor_load(work/"persistence.pt",device)
    for (arm,seed), group in itertools.groupby(jobs(),lambda j:j[:2]):
        net = get_network(work,lock,arm,seed)
        for job in group:
            _,_,k,mask,condition = job
            path = pred_file(work,job)
            if verified(path):
                continue
            ids,fields = feed(data,cohort,arm,k,mask,condition,state)
            # AIS-only has no acoustic budget or slot-mask dependence.
            equivalent = (arm,seed,1,17,condition)
            if arm=="ais_flow" and job!=equivalent and verified(pred_file(work,equivalent)):
                prior = tensor_load(pred_file(work,equivalent),device)
                if prior["ids"]!=ids:
                    raise ValueError("AIS-only target set changed")
                tensor_save(path,dict(prior,job=list(job),reused_from=list(equivalent)))
                continue
            if not ids:
                tensor_save(path,{"job":list(job),"ids":[],"quantiles":torch.empty((0,2,7),device=device),
                                  "p":torch.empty(0,device=device)})
                continue
            X,anchor,scale,last = fields
            with measured(path.with_suffix(".timing.json"),"-".join(map(str,job))):
                q,p = predict_rows(net,X,anchor,scale,state["threshold"],ids,seed,4096,
                           persistence=persistence if arm=="persistence" else None,budget=k,last=last)
                if not q.isfinite().all() or not p.isfinite().all() or (q[...,1:]<q[...,:-1]).any():
                    raise ValueError("Invalid quantiles or probabilities")
                tensor_save(path,{"job":list(job),"ids":ids,"quantiles":q,"p":p})
    # Affected inputs can be perturbed; suppressed inputs must have no effect.
    for arm,source in (("audio_flow","panels"),("ais_flow","levels")):
        _,original = feed(data,cohort,arm,1,17,"aligned",state)
        changed = dict(data)
        changed[source] = data[source].flip(0)
        _,altered = feed(changed,cohort,arm,1,17,"aligned",state)
        for lhs,rhs in zip(original[:3],altered[:3]):
            torch.testing.assert_close(lhs,rhs,rtol=0,atol=0)
    ncheck = min(4,len(data["ids"]))
    net = get_network(work,lock,"fused_flow",17)
    ids,fields = feed(data,cohort,"fused_flow",1,17,"aligned",state)
    test_args = (net,*(f[:ncheck] for f in fields[:3]),state["threshold"],ids[:ncheck],17,4096)
    qa,pa = predict_rows(*test_args,chunk=256)
    qb,pb = predict_rows(*test_args,chunk=1024)
    torch.testing.assert_close(qa,qb,atol=2e-4,rtol=1e-5)
    torch.testing.assert_close(pa,pb,atol=1/4096,rtol=0)
    save(prediction_dir(work)/"checks.json",{"source_removal_invariance":"passed","chunk_size_check":"passed",
         "prediction_inputs":"No held-out label field or file is read by predict().",
         "lock_sha256":file_hash(work/"lock.json")})
    seal(prediction_dir(work)/"checks.json")
