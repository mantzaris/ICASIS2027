"""Freeze eligibility and record linkages without reading target sound levels."""
import csv
import lzma
from collections import Counter, defaultdict
from pathlib import Path

from plan.audit_portia_blocks import CASE_STUDY_DATES, SECOND, MINUTE, PRIMARY, CLASSES, read_archives, recording_start
from .storage import CANDIDATES, EXPERIMENT, MASKS, RESULTS, RUN, DATA, candidates, source_hash, file_hash, key, load, save, seal, temporary_target, verified
from .archive import LEDGER

PARTITION = {day: part for part, dates in CASE_STUDY_DATES.items() for day in dates}


def schedule(blocks):
    """Deterministic nested masks, block outages, matched wrong-time panel derangements."""
    ranks, outages, donors = {}, set(), {}
    by_day, bins = defaultdict(list), defaultdict(list)
    for block in blocks:
        stamp = block["block_start_utc"]
        ranks[stamp] = {str(seed): sorted(range(4), key=lambda slot: key(seed, stamp, slot))
                        for seed in MASKS}
        if PARTITION[block["day"]] != "test":
            continue
        by_day[block["day"]].append(stamp)
        for target in block["target_ids"]:
            start = recording_start(target)
            bins[(block["day"], start // (120 * MINUTE), start // MINUTE % 10)].append((stamp, target))
    for stamps in by_day.values():
        ranked = sorted(stamps, key=lambda stamp: key("ais-outage-20261210", stamp))
        outages.update(ranked[:len(stamps) // 2])
    for entries in bins.values():
        if len(entries) > 1:
            ranked = sorted(entries, key=lambda entry: key("ais-shuffle-20261210", entry[0]))
            for (recipient_block, recipient), (donor_block, donor) in zip(ranked, ranked[1:] + ranked[:1]):
                assert donor_block != recipient_block
                donors[recipient] = donor
    return {"orders": ranks, "outage_blocks": sorted(outages), "wrong_time_donors": donors}


def qc_dir():
    path = LEDGER / "inventory.json"
    if not verified(path):
        raise ValueError("Acquisition inventory is incomplete. Run acquire.")
    spec = source_hash("fusion/measure.py", "plan/on_ada.py", "plan/fusion_kernels.py", "fusion/storage.py")
    return RUN / "signal-qc" / key(file_hash(path), spec)[:20]


def cohort_files():
    path = RESULTS / "cohort/frozen.json"
    if not verified(path):
        raise ValueError("Run freeze after the complete waveform QC.")
    if EXPERIMENT and EXPERIMENT["source"] == "release":
        if file_hash(path) != EXPERIMENT["cohort_sha256"]:
            raise ValueError("Frozen experiment cohort differs from the released cohort")
        return load(path), RUN / "study" / EXPERIMENT["study"]
    qc = qc_dir() / "qc.json"
    payload = load(path)
    if not verified(qc) or file_hash(qc) != payload["qc_sha256"]:
        raise ValueError("Waveform QC or analysis code changed. Rerun signal-qc and freeze.")
    if payload.get("cohort_protocol") != source_hash("fusion/cohort.py", "plan/audit_portia_blocks.py"):
        raise ValueError("Cohort rules changed. Repeat freeze before fitting.")
    fit_protocol = source_hash("fusion/models.py", "fusion/design.py", "fusion/measure.py", "fusion/train.py",
                               "fusion/sampling.py", "fusion/storage.py", "plan/fusion_kernels.py", "plan/on_ada.py")
    study_key = key(file_hash(path), fit_protocol)
    if EXPERIMENT:
        study_key = key(study_key, EXPERIMENT["study"])
    return payload, RUN / "study" / study_key[:20]


def freeze():
    qc_path = qc_dir() / "qc.json"
    if not verified(qc_path):
        raise ValueError("Cannot freeze without a complete checksum-verified GPU QC.")
    qc = load(qc_path)
    excluded = {}
    duplicates = defaultdict(list)
    for name, row in qc.items():
        if row["status"] == "ok":
            duplicates[row["channel0_sha256"]].append(name)
        else:
            excluded[name] = row["status"]
    for siblings in duplicates.values():
        if len(siblings) > 1:
            excluded.update(dict.fromkeys(siblings, "duplicate_channel0"))
    selected, tallies = [], {day: Counter() for day in PARTITION}
    keys = set()
    for block in candidates():
        day, context, targets = block["day"], block["context_ids"], block["target_ids"]
        tally = tallies[day]
        tally.update(candidate_blocks=1, candidate_targets=len(targets))
        if any(name not in qc for name in context + targets):
            raise ValueError("QC does not cover all candidate IDs")
        if any(name in excluded for name in context):
            tally.update(failed_context_blocks=1, targets_lost_with_context=len(targets))
            continue
        usable = [name for name in targets if name not in excluded]
        tally["failed_target_wavs"] += len(targets) - len(usable)
        if len(usable) < 2:
            tally.update(too_few_targets_blocks=1, surviving_targets_lost_to_block_floor=len(usable))
            continue
        if keys.intersection(context + usable):
            raise ValueError("Window ID reused")
        keys.update(context + usable)
        selected.append(dict(block, target_ids=usable))
        tally.update(kept_blocks=1, kept_targets=len(usable))
    # A block cannot straddle partitions; test exact gaps across consecutive recording partitions.
    for left, right in zip(selected, selected[1:]):
        if PARTITION[left["day"]] != PARTITION[right["day"]]:
            gap = recording_start(right["context_ids"][0]) - recording_start(left["target_ids"][-1]) - 3 * SECOND
            if gap < 20 * MINUTE:
                raise ValueError("Different partitions violate the ten-minute embargo on each side")
    totals = {part: sum(tallies[d]["kept_targets"] for d in dates) for part, dates in CASE_STUDY_DATES.items()}
    test = [target for b in selected if PARTITION[b["day"]] == "test" for target in b["target_ids"]]
    level = "planned_case_study" if all(t["kept_blocks"] >= 5 for t in tallies.values()) and all(
        totals[p] >= n for p, n in zip(("train", "validation", "test"), (1000, 100, 200))) else "descriptive_only"
    for name, reason in excluded.items():
        day = name[:4] + "-" + name[4:6] + "-" + name[6:8]
        tallies[day]["excluded_wavs_" + reason] += 1
    payload = {"cohort_protocol": source_hash("fusion/cohort.py", "plan/audit_portia_blocks.py"), "counts": tallies, "targets": totals, "scope": level,
               "figure_target": min(test, key=lambda t: key("figure-main", t)) if test else None,
               "qc_sha256": file_hash(qc_path), "candidate_sha256": file_hash(CANDIDATES),
               "partition": PARTITION, "blocks": selected, "excluded": excluded, **schedule(selected)}
    memberships, _ = read_archives(DATA, False, [PRIMARY])
    def traffic(name):
        row = memberships[name][0][1]
        return tuple(int(float(row[column])) for column in ("n_vessels", *CLASSES))
    by_target = {t:b for b in selected for t in b["target_ids"]}
    for block in selected:
        tally = tallies[block["day"]]
        slot = payload["orders"][block["block_start_utc"]]["17"][0]
        earlier = traffic(block["context_ids"][slot])
        for target in block["target_ids"]:
            current = traffic(target)
            tally["multiple_vessel_targets"] += int(current[0] >= 2)
            tally["count_or_class_changed"] += int(current != earlier)
            tally["eligible_wrong_time_targets"] += int(target in payload["wrong_time_donors"])
            if target in payload["wrong_time_donors"]:
                donor = payload["wrong_time_donors"][target]
                differences = [traffic(a)!=traffic(b) for a,b in
                               zip(block["context_ids"]+[target],by_target[donor]["context_ids"]+[donor])]
                tally["wrong_time_changed_target_traffic"] += differences[-1]
                tally["wrong_time_changed_any_traffic_row"] += any(differences)
    path = RESULTS / "cohort/frozen.json"
    save(path, payload)
    seal(path)
    # Publish the small identity/QC ledger; raw sample payloads stay in the local cache.
    inventory = load(LEDGER/"inventory.json")
    columns = ("window_id", "bytes", "crc32", "sha256", "channel0_sha256", "status", "exclusion",
               "bits", "valid_bits", "sample_rate", "channels", "frames", "silent", "clipped_samples",
               "rms_dbfs", "low_relative_to_daily_floor")
    with temporary_target(path.parent/"waveforms.csv.xz") as tmp:
        with lzma.open(tmp, "wt", newline="", preset=2) as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            for name in sorted(inventory):
                writer.writerow({**inventory[name], **qc[name], "window_id": name, "exclusion": excluded.get(name,"")})
    for source in ("hardware.json", "day-flags.json"):
        save(path.parent/source, load(qc_path.parent/source))
    return payload
