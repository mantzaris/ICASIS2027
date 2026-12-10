"""Independently regroup the exported per-target forecasts, joining measured labels only here."""
import csv
import gzip
from collections import Counter
import torch
from plan.fusion_kernels import require_ada
from .cohort import cohort_files
from .design import grouped_weights
from .evaluate import METRICS,target_scores
from .storage import ARMS,BUDGETS,RESULTS,SEEDS,file_hash,load,save,tensor_load
from .train import inputs


def reconcile():
    cohort,work=cohort_files()
    out=RESULTS/"studies"/work.name
    with (out/"table.csv").open() as f: table={row["arm"]:row for row in csv.DictReader(f)}
    device=require_ada()
    data,labels=inputs(work,"test",True)
    threshold=tensor_load(work/"training-state.pt",device)["threshold"]
    weights=grouped_weights(data["days"],data["blocks"])
    lookup={n:i for i,n in enumerate(data["ids"])}
    maxerr=0.
    for arm in ARMS:
        for k in BUDGETS:
            by_seed=[]
            for seed in ((17,) if arm=="persistence" else SEEDS):
                path=work/"prediction-tables"/f"{arm}-{seed}-{k}-17-aligned.csv.gz"
                with gzip.open(path,"rt") as stream:
                    rows=list(csv.DictReader(stream))
                if [r["target"] for r in rows]!=data["ids"]:
                    raise ValueError(f"Prediction rows fail ID alignment: {path}")
                probabilities=torch.tensor([float(r["p_joint"]) for r in rows],device=device,dtype=torch.float64)
                q=torch.tensor([[[float(r[f"q{a}_{b}"]) for a in (5,10,25,50,75,90,95)] for b in (63,125)]
                                for r in rows],device=device,dtype=torch.float64)
                by_seed.append(target_scores(q,probabilities,labels,threshold))
            combined=(torch.stack(by_seed).mean(0)*weights[:,None]).sum(0)
            columns=[f"wis{k}"]+(list(METRICS[1:]) if k==1 else [])
            expected=torch.tensor([float(table[arm][name]) for name in columns],device=device,dtype=torch.float64)
            got=combined[:len(columns)]
            maxerr=max(maxerr,(got-expected).abs().max().item())
            torch.testing.assert_close(got,expected,rtol=5e-8,atol=5e-8)
    save(out/"reconciliation.json",{"source":"target-level compressed CSV exports and separately stored observations",
                                      "table_sha256":file_hash(out/"table.csv"),"max_absolute_difference":maxerr})
