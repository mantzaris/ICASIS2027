"""Forecast the published held-out contexts using the released validation-selected fits."""
import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from fusion.forecast import feed, get_network
from fusion.sampling import predict_rows
from fusion.storage import (PUBLISHED_ARMS, BUDGETS, MASKS, OUTPUT, ROOT, SEEDS, file_hash, load,
                            temporary_target, tensor_load)
from fusion.train import inputs
from plan.fusion_kernels import require_ada


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=PUBLISHED_ARMS, default="audio_flow")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=17)
    parser.add_argument("--budget", type=int, choices=BUDGETS, default=1)
    parser.add_argument("--mask", type=int, choices=MASKS, default=17)
    parser.add_argument("--condition", choices=("aligned", "outage", "wrong_time"), default="aligned")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.arm == "persistence" and args.seed != 17:
        parser.error("the published persistence baseline uses seed 17")
    if args.condition != "aligned" and args.mask != 17:
        parser.error("published traffic controls use mask 17")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if OUTPUT != ROOT and not args.output.is_absolute():
        args.output = OUTPUT / args.output
    if any(args.output.resolve().is_relative_to(ROOT / name) for name in ("results", "manuscript")):
        parser.error("Choose an output CSV outside the published manuscript and results directories")
    device = require_ada()
    study = ROOT / "results/studies/865a9d51bcc0a7ad0f33"
    work = study / "pretrained"
    cohort_path = ROOT / "results/cohort/frozen.json"
    lock_path = study / "validation-lock.json"
    provenance = load(study / "provenance.json")
    if file_hash(cohort_path) != provenance["cohort_sha256"] or file_hash(lock_path) != provenance["settings_sha256"]:
        raise ValueError("The released weights require the published cohort and validation lock")
    cohort, lock = load(cohort_path), load(lock_path)
    for name, expected in lock["state_sha256"].items():
        if file_hash(work / name) != expected:
            raise ValueError(f"Preprocessing or persistence state differs from the published lock: {name}")
    data = inputs(work, "test")
    state = tensor_load(work / "training-state.pt", device)
    net = get_network(work, lock, args.arm, args.seed)
    baseline = tensor_load(work / "persistence.pt", device) if net is None else None
    ids, (x, anchor, scale, last) = feed(data, cohort, args.arm, args.budget, args.mask, args.condition, state)
    q, prob = predict_rows(net, x, anchor, scale, state["threshold"], ids, args.seed,
                           lock["held_out_draws"], persistence=baseline, budget=args.budget, last=last)
    info = dict(zip(data["ids"], zip(data["days"], data["blocks"])))
    columns = [f"q{level}_{band}" for band in (63, 125) for level in (5, 10, 25, 50, 75, 90, 95)]
    with temporary_target(args.output) as tmp, tmp.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["target", "day", "block", "arm", "seed", "budget", "mask", "ais_condition", "p_joint", *columns])
        for target, p, quantiles in zip(ids, prob.tolist(), q.flatten(1).tolist()):
            writer.writerow([target, *info[target], args.arm, args.seed, args.budget, args.mask, args.condition, p, *quantiles])
    print(f"Wrote {len(ids)} targets to {args.output} using {torch.cuda.get_device_name(device)}.")


if __name__ == "__main__":
    main()
