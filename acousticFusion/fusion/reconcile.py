"""Rebuild the publication table on CUDA from portable forecasts and separate observations."""
import csv
import lzma
from collections import defaultdict

import torch
from plan.fusion_kernels import require_ada
from .design import grouped_weights
from .evaluate import METRICS, target_scores
from .storage import ARMS, BUDGETS, RESULTS, SEEDS, file_hash, load, save


def reconcile():
    device = require_ada()
    out = RESULTS / "studies" / load(RESULTS / "current.json")["study"]
    for relative, digest in load(out / "export-checksums.json").items():
        if file_hash(out / relative) != digest:
            raise ValueError(f"Changed public result: {relative}")
    with (out / "observations.csv").open() as stream:
        observed = list(csv.DictReader(stream))
    with (out / "table.csv").open() as stream:
        table = {row["arm"]: row for row in csv.DictReader(stream)}
    ids = [row["target"] for row in observed]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate held-out observation")
    labels = torch.tensor([[float(row["level63_dbfs"]), float(row["level125_dbfs"])]
                           for row in observed], device=device, dtype=torch.float64)
    weights = grouped_weights([row["day"] for row in observed], [row["block"] for row in observed])
    threshold = torch.tensor(load(out/"validation-lock.json")["thresholds_dbfs"], device=device, dtype=torch.float64)
    quantile_columns = [f"q{level}_{band}" for band in (63, 125) for level in (5,10,25,50,75,90,95)]
    errors, primary_wis, row_counts = [], {}, {}
    for arm in ARMS:
        primary = defaultdict(list)
        total = 0
        with lzma.open(out / "forecasts" / (arm+".csv.xz"), "rt") as stream:
            for row in csv.DictReader(stream):
                if row["arm"] != arm:
                    raise ValueError("Prediction arm does not match its file")
                total += 1
                if row["mask"] == "17" and row["ais_condition"] == "aligned":
                    primary[int(row["budget"]), int(row["seed"])].append(row)
        row_counts[arm] = total
        for budget in BUDGETS:
            by_seed = []
            for seed in ((17,) if arm == "persistence" else SEEDS):
                rows = primary[budget, seed]
                if [row["target"] for row in rows] != ids:
                    raise ValueError(f"Unpaired IDs in {arm}, budget {budget}, seed {seed}")
                p = torch.tensor([float(row["p_joint"]) for row in rows], device=device, dtype=torch.float64)
                q = torch.tensor([[float(row[col]) for col in quantile_columns] for row in rows],
                                 device=device, dtype=torch.float64).reshape(-1, 2, 7)
                by_seed.append(target_scores(q, p, labels, threshold))
            got = (torch.stack(by_seed).mean(0) * weights[:, None]).sum(0)
            columns = [f"wis{budget}"] + (list(METRICS[1:]) if budget == 1 else [])
            expected = torch.tensor([float(table[arm][col]) for col in columns], device=device, dtype=torch.float64)
            errors.append((got[:len(columns)]-expected).abs().max())
            torch.testing.assert_close(got[:len(columns)], expected, rtol=5e-8, atol=5e-8)
            if budget == 1:
                primary_wis[arm] = got[0]
    for arm in ARMS:
        gain = primary_wis["audio_flow"] - primary_wis[arm]
        expected = torch.tensor(float(table[arm]["gain1"]), device=device, dtype=torch.float64)
        torch.testing.assert_close(gain, expected, rtol=5e-8, atol=5e-8)
        errors.append((gain-expected).abs())
    save(out / "reconciliation.json", {
        "source": "Public lossless per-target forecasts joined to the separate observation CSV",
        "targets": len(ids), "exported_forecast_rows_by_arm": row_counts,
        "table_sha256": file_hash(out / "table.csv"), "max_absolute_difference": torch.stack(errors).max().item(),
    })
