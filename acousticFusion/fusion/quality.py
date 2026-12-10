"""Descriptive sensitivity to recorded PCM endpoints and broadband date shifts."""
import csv
import lzma
import torch

from plan.fusion_kernels import require_ada
from .design import grouped_weights
from .metadata import write_rows
from .storage import BUDGETS, RESULTS, load, save


def quality_sensitivity(cohort, data, aligned, out):
    device = require_ada()
    with lzma.open(RESULTS/"cohort/waveforms.csv.xz", "rt") as stream:
        rows = [r for r in csv.DictReader(stream) if r["status"] == "ok"]
    indexes = {r["window_id"]: i for i, r in enumerate(rows)}
    rails = torch.tensor([int(r["clipped_samples"]) for r in rows], device=device)
    frames = torch.tensor([int(r["frames"]) for r in rows], device=device)
    flags = load(RESULTS/"cohort/day-flags.json")
    day_shift = [d for d, r in flags.items() if r["day_level_shift_at_least_6_db"]]
    summary = {
        "verified_clips": len(rows), "clips_with_rail_sample": int((rails > 0).sum().item()),
        "rail_samples": rails.sum().item(), "channel_zero_samples": frames.sum().item(),
        "percent_samples_at_rail": (100*rails.sum().double()/frames.sum()).item(),
        "silent_clips": sum(r["silent"] == "True" for r in rows),
        "low_broadband_clips": sum(r["low_relative_to_daily_floor"] == "True" for r in rows),
        "flagged_dates": day_shift,
        "flag_rule": "absolute difference of date median broadband RMS from median of date medians >= 6 dB",
        "weighting": "equal eligible dates, blocks within date, and targets within block",
    }
    target_rails = rails[[indexes[n] for n in data["ids"]]]
    context = {b["block_start_utc"]: b["context_ids"] for b in cohort["blocks"]}
    context_indexes = torch.tensor([[indexes[n] for n in context[b]] for b in data["blocks"]], device=device)
    context_rails = rails[context_indexes]
    rank = data["orders"][:, 0].argsort(-1)
    flagged = torch.tensor([d.replace("-", "") in day_shift for d in data["days"]], device=device)
    estimates = []
    for k in BUDGETS:
        ids, audio, _ = aligned["audio_flow", k, 17]
        fused_ids, fused, _ = aligned["fused_flow", k, 17]
        if ids != data["ids"] or ids != fused_ids:
            raise ValueError("Quality diagnostics require the identically ordered frozen test targets")
        gain = audio[:, 0] - fused[:, 0]
        subsets = {
            "target_rail_free": target_rails == 0,
            "target_and_retained_context_rail_free": (target_rails == 0) & ~((rank < k) & (context_rails > 0)).any(dim=1),
            "flagged_date": flagged, "unflagged_date": ~flagged,
        }
        for label, eligible in subsets.items():
            ix = eligible.nonzero().flatten()
            host = ix.tolist()
            days = [data["days"][i] for i in host]
            blocks = [data["blocks"][i] for i in host]
            estimate = (gain[ix].double()*grouped_weights(days, blocks)).sum().item() if host else None
            estimates.append({"budget": k, "subset": label, "targets": len(host), "blocks": len(set(blocks)),
                              "dates": len(set(days)), "audio_minus_fused_wis_db": estimate})
    write_rows(out/"quality-sensitivity.csv", estimates)
    save(out/"waveform-quality.json", summary)
