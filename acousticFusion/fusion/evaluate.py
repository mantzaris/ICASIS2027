"""Locked prediction, a separate outcome join, and paired day-level diagnostics."""
import csv
import gzip
import itertools
import json
from pathlib import Path
import torch
from plan.fusion_kernels import require_ada
from .cohort import cohort_files
from .design import design, grouped_weights, weight_quantiles
from .measure import measured
from .metadata import write_rows
from .models import model
from .sampling import predict_rows, wis
from .storage import ARMS,BUDGETS,MASKS,SEEDS,RESULTS,RUN,file_hash,load,save,seal,tensor_load,tensor_save,verified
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
    return work/"predictions"/("-".join(map(str,job))+".pt")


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
    save(work/"prediction-checks.json",{"source_removal_invariance":"passed","chunk_size_check":"passed",
         "prediction_inputs":"No held-out label field or file is read by predict().",
         "lock_sha256":file_hash(work/"lock.json")})


def target_scores(q,p,y,threshold):
    brier = (p.double()-(y>threshold).all(-1).double()).square()
    wise = wis(q,y).mean(-1)
    coverage = ((y>=q[...,1])&(y<=q[...,5])).double()
    width = q[...,5]-q[...,1]
    return torch.cat([wise[:,None],coverage,width,brier[:,None]],-1)


METRICS = ("wis","coverage63","coverage125","width63","width125","brier")
def daily_mean(matrix,ids,info):
    device = require_ada()
    groups = {}
    for day in sorted({info[name][0] for name in ids}):
        indexes = [i for i,name in enumerate(ids) if info[name][0]==day]
        blocks = [info[ids[i]][1] for i in indexes]
        weights = grouped_weights([day]*len(indexes),blocks)
        ix = torch.tensor(indexes,device=device)
        groups[day] = (matrix[ix].double()*weights[:,None]).sum(0)
    return groups


def contour(work,lock,cohort,data,observed,state,output):
    device = require_ada()
    target = cohort["figure_target"]
    if not target:
        return
    loc = data["ids"].index(target)
    train,ytrain = inputs(work,"train",True)
    w = grouped_weights(train["days"],train["blocks"])
    bounds = torch.stack([weight_quantiles(v,w,(.005,.995)) for v in ytrain.T])
    point = observed[loc].double()
    lo = torch.minimum(bounds[:,0].double(),point)-4
    hi = torch.maximum(bounds[:,1].double(),point)+4
    nets = []
    for arm in ("audio_flow","fused_flow"):
        _,fields = feed(data,cohort,arm,1,17,"aligned",state)
        nets.append((get_network(work,lock,arm,17),*[v[loc:loc+1] for v in fields[:3]]))
    with torch.no_grad():
        for iteration in range(12):
            res = 257 if iteration<6 else 513
            steps = (hi-lo)/res
            axes = [lo[i]+(torch.arange(res,device=device,dtype=torch.float64)+.5)*steps[i] for i in (0,1)]
            xx,yy = torch.meshgrid(*axes,indexing="xy")
            grid = torch.stack((xx,yy),-1).view(-1,2)
            densities,levels,masses=[],[],[]
            for net,X,b,s in nets:
                pieces=[]
                for xy in grid.split(2048):
                    lp = net.log_prob((xy.float()-b)/s,X.expand(len(xy),-1))-s.log().sum(-1)
                    pieces.append(lp.double().exp())
                density=torch.cat(pieces)
                cell_area=steps.prod()
                integral=density.sum()*cell_area
                order=torch.sort(density,descending=True).values
                cumulative=order.cumsum(0)*cell_area
                indices=cumulative.searchsorted(torch.tensor([.95,.8,.5],device=device,dtype=torch.float64))
                levels.append(order[indices.clamp_max(len(order)-1)])
                densities.append(density.reshape(res,res))
                masses.append(integral)
            m=torch.stack(masses)
            if (m>=.995).all() and (m<=1.005).all():
                save(output/"contour.json",{"id":target,"x":axes[0].tolist(),"y":axes[1].tolist(),"point":point.tolist(),
                      "thresholds":state["threshold"].tolist(),"mass":m.tolist(),"levels":[l.tolist() for l in levels],
                      "densities":[v.tolist() for v in densities]})
                return
            if (m<.995).any():
                spread=(hi-lo)*.18
                lo,hi=lo-spread,hi+spread
        raise ValueError(f"Contour integration failed for {target}; mass {m.tolist()}")


@torch.no_grad()
def score():
    device=require_ada()
    cohort,work=cohort_files()
    if any(not verified(pred_file(work,j)) for j in jobs()) or not (work/"prediction-checks.json").is_file():
        raise ValueError("The locked test prediction matrix is incomplete")
    out=RESULTS/"studies"/work.name
    out.mkdir(parents=True,exist_ok=True)
    data,y=inputs(work,"test",True)
    state=tensor_load(work/"training-state.pt",device)
    thresholds=state["threshold"]
    lock=load(work/"lock.json")
    info={n:(day,b,i) for i,(n,day,b) in enumerate(zip(data["ids"],data["days"],data["blocks"]))}
    aligned, per_day, per_seed, stress, cal, reliability = {},[],[],[],[],[]
    target_export=work/"prediction-tables"
    target_export.mkdir(parents=True,exist_ok=True)
    hidden=set(cohort["outage_blocks"])
    with measured(out/"scoring-hardware.json","score"):
        for arm,k,mask,condition in itertools.product(ARMS,BUDGETS,MASKS,("aligned","outage","wrong_time")):
            if mask!=17 and condition!="aligned":
                continue
            ids, matrices, samples = None,[],[]
            for seed in ((17,) if arm=="persistence" else SEEDS):
                job=(arm,seed,k,mask,condition)
                payload=tensor_load(pred_file(work,job),device)
                if ids is not None and ids!=payload["ids"]:
                    raise ValueError("Unequal seed denominators")
                ids=payload["ids"]
                expected=[n for n in data["ids"] if condition!="wrong_time" or n in cohort["wrong_time_donors"]]
                if ids!=expected or payload["job"]!=list(job):
                    raise ValueError("Prediction keys/denominators differ from locked design")
                if not ids:
                    break
                ix=torch.tensor([info[n][2] for n in ids],device=device)
                q,p=payload["quantiles"],payload["p"]
                scores=target_scores(q,p,y[ix],thresholds)
                matrices.append(scores)
                per_seed.extend({"arm":arm,"seed":seed,"k":k,"mask":mask,"condition":condition,"day":day,
                                 **dict(zip(METRICS,v.tolist()))} for day,v in daily_mean(scores,ids,info).items())
                if mask==17 and condition=="aligned" and k==1:
                    samples.append((q,p))
                # Small auditable local shards; raw draw arrays stay outside git.
                with gzip.open(target_export/("-".join(map(str,job))+".csv.gz"),"wt",newline="") as stream:
                    writer=csv.writer(stream)
                    writer.writerow(["target","day","block","arm","seed","budget","mask","ais_condition","p_joint"]+
                                    [f"q{level}_{band}" for band in ("63","125") for level in (5,10,25,50,75,90,95)])
                    for name,prob,quant in zip(ids,p.tolist(),q.flatten(1).tolist()):
                        writer.writerow([name,*info[name][:2],*job,prob,*quant])
            if not ids:
                continue
            averaged=torch.stack(matrices).mean(0)
            days=daily_mean(averaged,ids,info)
            for day,metric in days.items():
                per_day.append({"arm":arm,"k":k,"mask":mask,"condition":condition,"day":day,
                                "targets":sum(info[n][0]==day for n in ids),**dict(zip(METRICS,metric.tolist()))})
            if condition=="aligned":
                aligned[arm,k,mask]=(ids,averaged,days)
            else:
                reference_ids,reference,_=aligned[arm,k,mask]
                rows={name:i for i,name in enumerate(reference_ids)}
                sub=[i for i,name in enumerate(ids) if condition!="outage" or info[name][1] in hidden]
                if sub:
                    sel=torch.tensor(sub,device=device)
                    same=[ids[i] for i in sub]
                    ref=torch.tensor([rows[n] for n in same],device=device)
                    paired=daily_mean(averaged[sel]-reference[ref],same,info)
                    for day,delta in paired.items():
                        stress.append({"arm":arm,"k":k,"condition":condition,"day":day,
                                       "paired_targets":sum(info[n][0]==day for n in same),
                                       **dict(zip(METRICS,delta.tolist()))})
            if samples:
                selected=y[ix]
                weights=grouped_weights([info[n][0] for n in ids],[info[n][1] for n in ids])
                for lo,hi,level in ((2,4,.5),(1,5,.8),(0,6,.9)):
                    cover=torch.stack([((selected>=q[...,lo])&(selected<=q[...,hi])).double() for q,p in samples]).mean(0)
                    width=torch.stack([q[...,hi]-q[...,lo] for q,p in samples]).mean(0)
                    for i,band in enumerate((63,125)):
                        cal.append({"arm":arm,"band":band,"nominal":level,"coverage":(cover[:,i]*weights).sum().item(),
                                    "width":(width[:,i]*weights).sum().item()})
                # Pool fitted forecasts with equal seed weights; label count as forecast/fit pairs.
                pp=torch.stack([p for q,p in samples]).flatten()
                events=(selected>thresholds).all(-1).double().repeat(len(samples))
                ww=weights.repeat(len(samples))/len(samples)
                bins=(pp*10).long().clamp(0,9)
                for j in range(10):
                    inside=bins==j
                    count=int(inside.sum().item())
                    reliability.append({"arm":arm,"bin":j,"count":count,
                        "p":(pp[inside]*ww[inside]).sum().div(ww[inside].sum()).item() if count else "",
                        "observed":(events[inside]*ww[inside]).sum().div(ww[inside].sum()).item() if count else ""})
        table,contrasts=[],[]
        def means(arm,k):
            return torch.stack(list(aligned[arm,k,17][2].values())).mean(0)
        for arm in ARMS:
            summary=means(arm,1)
            table.append({"arm":arm,**{f"wis{k}":means(arm,k)[0].item() for k in BUDGETS},
                          "gain1":(means("audio_flow",1)[0]-summary[0]).item(),
                          **dict(zip(METRICS[1:],summary[1:].tolist()))})
        gains={}
        for k in BUDGETS:
            ref=aligned["audio_flow",k,17][2]
            fused=aligned["fused_flow",k,17][2]
            gains[k]=torch.stack([ref[d][0]-fused[d][0] for d in ref])
        dates=sorted(set(data["days"]))
        run_id={}; run_number=0
        from datetime import date
        for i,d in enumerate(dates):
            if i and (date.fromisoformat(d)-date.fromisoformat(dates[i-1])).days!=1:
                run_number+=1
            run_id[d]=run_number
        summary_gain={}
        for label,vec in [("G1",gains[1]),("G2",gains[2]),("G4",gains[4]),("G1_minus_G4",gains[1]-gains[4])]:
            leave_day={d:vec[torch.arange(len(dates),device=device)!=i].mean().item() for i,d in enumerate(dates) if len(dates)>1}
            leave_run={str(r):vec[torch.tensor([run_id[d]!=r for d in dates],device=device)].mean().item()
                       for r in set(run_id.values()) if len(set(run_id.values()))>1}
            summary_gain[label]={"mean":vec.mean().item(),"range":[vec.min().item(),vec.max().item()],
                                 "daily":dict(zip(dates,vec.tolist())),"leave_day_out":leave_day,"leave_run_out":leave_run}
        for comparator in ("audio_flow","ais_flow","unadjusted_flow","direct","student","diffusion"):
            d0=aligned[comparator,1,17][2]; d1=aligned["fused_flow",1,17][2]
            for d in dates:
                contrasts.append({"comparator":comparator,"day":d,**dict(zip(METRICS,(d0[d]-d1[d]).tolist()))})
        comparator=lock["simpler_comparator"]
        conventional,flow=means(comparator,1),means("fused_flow",1)
        delta=torch.stack([aligned[comparator,1,17][2][d][0]-aligned["fused_flow",1,17][2][d][0] for d in dates])
        omissions=[delta[torch.arange(len(dates),device=device)!=i].mean() for i in range(len(dates)) if len(dates)>1]
        cov_change=(flow[1:3]-.8).abs()-(conventional[1:3]-.8).abs()
        controls={}
        for control in ("outage","wrong_time"):
            eligible=[r for r in stress if r["arm"]=="fused_flow" and r["k"]==1 and r["condition"]==control]
            if eligible:
                controls[control]={"targets":sum(r["paired_targets"] for r in eligible),
                    "days":len(eligible),"wis_change":torch.tensor([r["wis"] for r in eligible],device=device,
                                                                dtype=torch.float64).mean().item()}
        decision={"validation_comparator":comparator,"comparator_minus_flow_wis":delta.mean().item(),
                  "comparator_minus_flow_brier":(conventional[-1]-flow[-1]).item(),
                  "coverage_error_change":cov_change.tolist(),"omission_gains":[v.item() for v in omissions],
                  "consistent_flow_advantage":bool(omissions and delta.mean()>0 and torch.stack(omissions).min()>0
                        and conventional[-1]>flow[-1] and (cov_change<=.05).all()),
                  "unadjusted_minus_adjusted_wis":(means("unadjusted_flow",1)[0]-flow[0]).item(),
                  "best_observed_one_clip_arm":min(ARMS,key=lambda a:means(a,1)[0].item()),"paired_controls":controls}
        save(out/"decision.json",decision)
        # Deliberately attach two different label maps to an otherwise identical test input view.
        # The model API accepts only whitelisted predictors; verify the actual forecast as well.
        for arm in ARMS:
            source_a=dict(data,held_out_outcomes=y)
            source_b=dict(data,held_out_outcomes=y.flip(0))
            net=get_network(work,lock,arm,17)
            persist=tensor_load(work/"persistence.pt",device) if arm=="persistence" else None
            outputs=[]
            for view in (source_a,source_b):
                names,values=feed(view,cohort,arm,1,17,"aligned",state)
                size=min(4,len(names))
                X,b,s,last=(u[:size] for u in values)
                outputs.append(predict_rows(net,X,b,s,thresholds,names[:size],17,4096,
                                            persistence=persist,last=last))
            for original,permuted in zip(*outputs):
                torch.testing.assert_close(original,permuted,rtol=0,atol=0)
        save(out/"label-permutation-check.json",{"arms":list(ARMS),"status":"passed","rows_per_arm":min(4,len(data["ids"]))})
        contour(work,lock,cohort,data,y,state,out)
        write_rows(out/"table.csv",table); write_rows(out/"per-day.csv",per_day); write_rows(out/"per-seed.csv",per_seed)
        if stress: write_rows(out/"paired-controls.csv",stress)
        write_rows(out/"paired-arms.csv",contrasts); write_rows(out/"calibration.csv",cal)
        write_rows(out/"reliability.csv",reliability)
        save(out/"gains.json",summary_gain)
        save(out/"events.json",{day:{"targets":sum(v[0]==day for v in info.values()),
             "joint_events":int((y[torch.tensor([info[n][0]==day for n in data["ids"]],device=device)]>thresholds).all(-1).sum().item())}
             for day in dates})
        save(out/"validation-lock.json",lock)
        hardware={p.relative_to(work).as_posix():load(p) for p in sorted(work.rglob("*.json"))
                  if p.name.startswith("hardware") or p.name.endswith(".timing.json")}
        for p in sorted((RUN/"hardware").glob("*.json")):
            hardware["stage/"+p.name]=load(p)
        probe=RUN/"preflight/ada.json"
        if probe.exists(): hardware["preflight"]=load(probe)
        save(out/"hardware.json",hardware)
        save(out/"provenance.json",{"cohort_sha256":file_hash(RESULTS/"cohort/frozen.json"),"settings_sha256":file_hash(work/"lock.json"),
                                    "prediction_shards":len(list(jobs())),"output_hashes":{p.name:file_hash(p) for p in sorted(out.glob("*.csv"))}})
    save(RESULTS/"current.json",{"study":work.name})
