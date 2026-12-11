"""Refresh the measured values and table rows inside the editable conference manuscript."""
import csv
from datetime import date
import re

from .storage import BUDGETS, RESULTS, digest, load, temporary_target


# The delimiters are ordinary LaTeX comments. The author owns everything outside them.
DATA_BLOCK = re.compile(
    r"^(?P<begin>% BEGIN STUDY DATA: (?P<name>[a-z-]+)\n)"
    r"(?P<body>.*?)^(?P<end>% END STUDY DATA: (?P=name))$",
    re.MULTILINE | re.DOTALL,
)


def data_blocks(source):
    blocks = {}
    for match in DATA_BLOCK.finditer(source):
        name = match["name"]
        if name in blocks:
            raise ValueError(f"Duplicate manuscript data block: {name}")
        blocks[name] = match["body"].removesuffix("\n")
    return blocks


def replace_data(source, blocks):
    if data_blocks(source).keys() != blocks.keys():
        raise ValueError("The manuscript data markers do not match the saved study tables")
    return DATA_BLOCK.sub(lambda m: m["begin"] + blocks[m["name"]] + "\n" + m["end"], source)


def block_hashes(blocks):
    return {name: digest(content.encode()) for name, content in blocks.items()}


def update_manuscript(path, blocks):
    source = path.read_text()
    updated = replace_data(source, blocks)
    if source != updated:
        with temporary_target(path) as tmp:
            tmp.write_text(updated)
            tmp.chmod(path.stat().st_mode & 0o777)


def count_word(number):
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    return words[number] if 0 <= number < len(words) else str(number)


def row(cells):
    return " & ".join(map(str, cells)) + r" \\"


def signed_db(value):
    return "$%+.3f$" % float(value)


def study_blocks(out, cohort, gains, decision, table, lock, validation_gain, model_names):
    """Typeset the frozen counts, paired forecasts and date/block-weighted scores."""
    counts = cohort["counts"]
    partitions = cohort["partition"]
    cohort_rows = []
    for part, label, dates in (
        ("train", "Training", "May 16--23"),
        ("validation", "Validation", "May 27--28"),
        ("test", "Held out", "May 29--30, June 9--10 and 12"),
    ):
        days = [d for d in counts if partitions[d] == part]
        totals = [sum(counts[d].get(key, 0) for d in days) for key in
                  ("candidate_blocks", "candidate_targets", "kept_blocks", "kept_targets")]
        cohort_rows.append(row([label, dates, *(f"{n:,}" for n in totals)]))

    score_rows = []
    for record in table:
        scores = [f"{float(record[k]):.3f}" for k in ("wis1", "wis2", "wis4", "gain1")]
        coverage = [f"{100 * float(record[k]):.1f}" for k in ("coverage63", "coverage125")]
        score_rows.append(row([model_names[record["arm"]], *scores, *coverage, f"{float(record['brier']):.3f}"]))

    primary = gains["G1"]
    test_dates = sorted(primary["daily"])
    n_dates = len(test_dates)
    n_targets = cohort["targets"]["test"]
    with (out / "quality-sensitivity.csv").open() as stream:
        subsets = {r["subset"]: r for r in csv.DictReader(stream) if r["budget"] == "1"}
    target_clear = subsets["target_rail_free"]
    pair_clear = subsets["target_and_retained_context_rail_free"]
    subgroup_rows = [["All targets (primary)", n_targets, sum(counts[d]["kept_blocks"] for d in test_dates),
                      n_dates, signed_db(primary["mean"])]]
    for label, sub in (("Target avoids limits", target_clear), ("Both clips avoid limits", pair_clear)):
        subgroup_rows.append([label, sub["targets"], sub["blocks"], sub["dates"], signed_db(sub["audio_minus_fused_wis_db"])])
    gain_rows = [row([budget, signed_db(validation_gain[budget]), signed_db(gains[f"G{budget}"]["mean"]), *subgroup])
                 for budget, subgroup in zip(BUDGETS, subgroup_rows, strict=True)]

    events = load(out / "events.json")
    date_rows = []
    run_number = 0
    previous = None
    for day in test_dates:
        current = date.fromisoformat(day)
        new_run = previous is None or (current - previous).days != 1
        if new_run and previous is not None:
            run_number += 1
        omit_run = primary["leave_run_out"].get(str(run_number)) if new_run else None
        omit_date = primary["leave_day_out"].get(day)
        date_rows.append(row([current.strftime("%b %d"), events[day]["targets"], events[day]["joint_events"],
                              signed_db(primary["daily"][day]), signed_db(omit_date) if omit_date is not None else r"\textemdash",
                              signed_db(omit_run) if omit_run is not None else ""]))
        previous = current

    with (out / "outcome-levels.csv").open() as stream:
        medians = {(r["partition"], r["band_hz"]): float(r["median_dbfs"]) for r in csv.DictReader(stream)}
    quality = load(out / "waveform-quality.json")
    by_arm = {r["arm"]: r for r in table}
    audio, fused = by_arm["audio_flow"], by_arm["fused_flow"]
    controls = decision["paired_controls"]
    peak_day = max(events, key=lambda d: events[d]["joint_events"])
    manifests = load(RESULTS / "audit/audit.json")["manifests"]
    monitoring = sum(m["rows"] for path, m in manifests.items() if path.startswith("Multi_Label_Monitoring/"))
    measures = {
        "MonitoringRecords": f"{monitoring:,}",
        "ForecastDraws": f"{lock['held_out_draws']:,}",
        "HeldCount": n_targets,
        "HeldTrafficChanges": sum(counts[d].get("count_or_class_changed", 0) for d in test_dates),
        "TestDays": n_dates,
        "GainInt": f"{gains['G1_minus_G4']['mean']:.3f}",
        "JointEvents": decision["joint_test_event_count"],
        "PeakEventCount": events[peak_day]["joint_events"],
        "PeakEventDate": date.fromisoformat(peak_day).strftime("%B %d"),
        "MethodCount": count_word(len(table)),
        "TestDaysWord": count_word(n_dates),
        "TuningDaysWord": count_word(sum(partitions[d] == "validation" and counts[d].get("kept_targets", 0) > 0
                                          for d in counts)),
        "PrimaryPenaltyPct": f"{abs(decision['percentage_wis_gain_at_one']):.1f}",
        "VerifiedClips": f"{quality['verified_clips']:,}",
        "EndpointClips": f"{quality['clips_with_rail_sample']:,}",
        "EndpointSamplesPct": f"{quality['percent_samples_at_rail']:.2f}",
        "TuningGainMagnitude": f"{abs(validation_gain[1]):.3f}",
        "TestGainMagnitude": f"{abs(primary['mean']):.3f}",
        "AcousticIntervalWidth": f"{float(audio['width125']):.2f}",
        "FusedIntervalWidth": f"{float(fused['width125']):.2f}",
        "AcousticCoveragePct": f"{100 * float(audio['coverage125']):.1f}",
        "FusedCoveragePct": f"{100 * float(fused['coverage125']):.1f}",
        "PrimaryGain": f"{primary['mean']:+.3f}",
        "TargetClearGain": f"{float(target_clear['audio_minus_fused_wis_db']):+.3f}",
        "PairClearGain": f"{float(pair_clear['audio_minus_fused_wis_db']):+.3f}",
        "TargetClearCount": target_clear["targets"],
        "PairClearCount": pair_clear["targets"],
        "PairClearDaysWord": count_word(int(pair_clear["dates"])),
        "DatesFavoringAcoustics": count_word(sum(g < 0 for g in primary["daily"].values())),
        "MaskCountWord": count_word(len(decision["one_clip_gain_by_mask"])),
        "WrongTimeCount": controls.get("wrong_time", {}).get("targets", 0),
        "OutageCount": controls.get("outage", {}).get("targets", 0),
        "TestMedianLow": f"{medians['test','63']:.1f}",
        "TestMedianHigh": f"{medians['test','125']:.1f}",
        "TuningMedianLow": f"{medians['validation','63']:.1f}",
        "TuningMedianHigh": f"{medians['validation','125']:.1f}",
    }
    return {
        "measurements": "\n".join(r"\newcommand{\%s}{%s}" % item for item in measures.items()),
        "cohort-rows": "\n".join(cohort_rows),
        "score-rows": "\n".join(score_rows),
        "gain-rows": "\n".join(gain_rows),
        "date-rows": "\n".join(date_rows),
    }
