"""Format already measured outcomes and comparisons for the ICASIS manuscript."""
from collections import Counter
import csv

from .storage import BUDGETS, RESULTS, load


def paper_text(gen, out, cohort, gains, decision, table, names, lock, validation_gain):
    """Typeset the locked validation scores and the saved, paired CUDA test comparisons."""
    def write(name, content):
        (gen / (name+".tex")).write_text(content.rstrip()+"\n")

    def db(value, digits=3, signed=False):
        spec = f"+.{digits}f" if signed else f".{digits}f"
        return "$"+format(float(value),spec)+"$"

    rows = {row["arm"]: row for row in table}
    def value(arm, column):
        return float(rows[arm][column])

    counts = cohort["counts"]
    parts = cohort["partition"]
    dates = {"train": "May 16--23", "validation": "May 27--28", "test": "May 29--30, June 9--10 and 12"}
    partition_counts = {}
    lines = [r"\begin{tabular}{@{}llrrrr@{}}\toprule",
             r" & & \multicolumn{2}{c}{Candidates} & \multicolumn{2}{c}{After waveform QC}\\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Partition & UTC dates in 2025 & Blocks & Targets & Blocks & Targets\\ \midrule"]
    for part, label in (("train","Training"),("validation","Validation"),("test","Held out")):
        days = [d for d in sorted(counts) if parts[d]==part]
        totals = {key:sum(counts[d].get(key,0) for d in days) for key in
                  ("candidate_blocks","candidate_targets","kept_blocks","kept_targets","multiple_vessel_targets",
                   "count_or_class_changed","wrong_time_changed_any_traffic_row")}
        partition_counts[part] = totals
        cells = [label, dates[part]]+[f"{totals[k]:,}" for k in
                 ("candidate_blocks","candidate_targets","kept_blocks","kept_targets")]
        lines.append(" & ".join(cells)+r" \\")
    write("cohort-table","\n".join(lines+[r"\bottomrule\end{tabular}"]))
    held = partition_counts["test"]
    n = held["kept_targets"]
    D = len(gains["G1"]["daily"])
    scope = ("The frozen cohort met the prespecified minimum support on each date."
             if cohort["scope"]=="planned_case_study" else
             "Post-verification support fell below at least one prespecified floor. We therefore describe the surviving dates.")
    source = load(RESULTS/"source-inventory.json")
    excluded = Counter(cohort["excluded"].values())
    if excluded:
        attrition = (f"Waveform QC excluded {sum(excluded.values()):,} distinct IDs, including "
                     f"{excluded['duplicate_channel0']:,} with duplicated channel-zero PCM. "
                     "A failed earlier recording removed its block. A failed later recording removed that target, "
                     "and its block had to retain two targets.")
    else:
        attrition = ("Every candidate passed the waveform format and length checks, and every channel-zero PCM hash "
                     "was distinct. All candidate blocks survived.")
    quality = load(out/"waveform-quality.json")
    write("qc-text",
          f"We verified {source['verified']:,} native WAVs against the public archive directory by size and CRC, "
          f"then hashed the files and their full-scale-aligned channel-zero samples. {attrition} {scope} "
          f"Among the {n:,} held-out targets, {held['multiple_vessel_targets']:,} had two or more reported vessels. "
          f"The vessel count or class indicators changed from the single retained earlier clip for "
          f"{held['count_or_class_changed']:,} targets. A clip reached a digital endpoint if any channel-zero "
          f"sample equaled the minimum or maximum representable amplitude. This occurred in "
          f"{quality['clips_with_rail_sample']:,} clips ({quality['percent_samples_at_rail']:.2f}\\% of samples). "
          f"We retained these clips. The silence check flagged {quality['silent_clips']} clips.")

    primary = gains["G1"]
    pct = abs(decision["percentage_wis_gain_at_one"])
    validation_days = sum(parts[d] == "validation" and counts[d].get("kept_targets",0) > 0 for d in counts)
    with (out/"quality-sensitivity.csv").open() as stream:
        diagnostic = {r["subset"]: r for r in csv.DictReader(stream) if r["budget"] == "1"}
    target_clear = diagnostic["target_rail_free"]
    pair_clear = diagnostic["target_and_retained_context_rail_free"]
    validation_effect = "improved" if validation_gain[1] > 0 else "worsened"
    test_effect = "worsened" if primary["mean"] < 0 else "improved"
    calibration_125 = (
        f"At 125~Hz, adding AIS narrowed the nominal 80\\% interval from "
        f"{value('audio_flow','width125'):.2f} to {value('fused_flow','width125'):.2f} dB on average, while coverage fell "
        f"from {100*value('audio_flow','coverage125'):.1f}\\% to {100*value('fused_flow','coverage125'):.1f}\\%.")
    write("abstract-result",
          f"With one earlier hydrophone clip at the Port of Valencia, adding vessel traffic reports slightly "
          f"{validation_effect} the mean prediction score on {validation_days} validation dates. On {D} held-out "
          f"dates, adding those reports {test_effect} the score by {pct:.1f}\\%. We compared eight methods for predicting "
          f"the 63 and 125~Hz levels of three-second recordings. Gain is the acoustic-only flow's weighted "
          f"interval score (WIS) minus the fused flow's WIS, so positive values favor fusion with Automatic "
          f"Identification System (AIS) reports. The one-clip gain reversed from {db(validation_gain[1],signed=True)} dB "
          f"on validation to {db(primary['mean'],signed=True)} dB on all {n} held-out targets, the primary comparison. "
          f"The sign also reversed with two and four clips. {calibration_125} "
          f"The held-out one-clip gain was {db(target_clear['audio_minus_fused_wis_db'],signed=True)} dB for the "
          f"{target_clear['targets']} targets whose waveform avoided both digital amplitude limits. It was close to zero "
          f"({db(pair_clear['audio_minus_fused_wis_db'],signed=True)} dB) for the {pair_clear['targets']} targets "
          f"where both the earlier and target recordings avoided the limits, spanning {pair_clear['blocks']} blocks "
          f"across all {pair_clear['dates']} test dates.")

    layout = [r"\setlength{\tabcolsep}{3.8pt}", r"\begin{tabular}{@{}rrr@{\hspace{1.8em}}lrrrr@{}}\toprule",
              r"\multicolumn{3}{@{}l}{\textbf{A. Full cohorts}} & "
              r"\multicolumn{5}{l@{}}{\textbf{B. One-clip held-out comparisons}}\\",
              r"\cmidrule(r){1-3}\cmidrule(l){4-8}",
              r"Clips & Validation & Held out & Included recordings & Targets & Blocks & Dates & Gain\\ \midrule"]
    subsets = [("All targets (primary)", n, held["kept_blocks"], D, primary["mean"])]
    for label, record in (("Target avoids limits", target_clear), ("Both clips avoid limits", pair_clear)):
        subsets.append((label, record["targets"], record["blocks"], record["dates"], record["audio_minus_fused_wis_db"]))
    for k, (label, targets, blocks, days, estimate) in zip(BUDGETS, subsets, strict=True):
        cells = [str(k), db(validation_gain[k],signed=True), db(gains[f"G{k}"]["mean"],signed=True),
                 label, str(targets), str(blocks), str(days), db(estimate,signed=True)]
        layout.append(" & ".join(cells)+r" \\")
    write("gain-comparisons","\n".join(layout+[r"\bottomrule\end{tabular}"]))
    lo, hi = primary["range"]
    omissions = []
    for name, key in (("date","leave_day_range"), ("consecutive run","leave_run_range")):
        if primary[key]:
            low, high = primary[key]
            omissions.append(f"Omitting each {name} in turn gave {db(low)} to {db(high)} dB.")
    omission_text = "Every date and run omission favored acoustics alone (Table~\\ref{tab:influence})." if primary["leave_day_range"] and primary["leave_run_range"] and max(primary["leave_day_range"][-1], primary["leave_run_range"][-1]) < 0 else " ".join(omissions)
    masks = decision["one_clip_gain_mask_range"]
    validation = lock["validation_wis"]
    write("primary-results",
          f"With one earlier clip, AIS slightly {validation_effect} validation predictions (WIS "
          f"{db(validation['audio_flow'][0])} to {db(validation['fused_flow'][0])} dB). On all {n} "
          f"held-out targets, the primary comparison, AIS {test_effect} WIS by {pct:.1f}\\% "
          f"({db(value('audio_flow','wis1'))} to {db(value('fused_flow','wis1'))} dB). "
          "The sign reversed at every budget (Table~\\ref{tab:gain-comparisons}A).")
    write("date-results",
          f"Daily one-clip gains ranged from {db(lo,signed=True)} to {db(hi,signed=True)} dB, positive on "
          f"{primary['positive_dates']} of {D} dates (Fig.~\\ref{{fig:main}}A). {omission_text} "
          f"Across four acoustic masks, one-clip gains ranged from {db(masks[0])} to {db(masks[1])} dB.")
    from datetime import date
    dates = sorted(primary["daily"])
    event_days = load(out/"events.json")
    report = [r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
              r"UTC date & Targets & Both high & Gain on date & Omit date & Omit run\\ \midrule"]
    run_number = 0
    for i, day in enumerate(dates):
        new_run = i == 0 or (date.fromisoformat(day)-date.fromisoformat(dates[i-1])).days != 1
        if i and new_run:
            run_number += 1
        record = event_days[day]
        omit_run = primary["leave_run_out"].get(str(run_number)) if new_run else None
        values = [date.fromisoformat(day).strftime("%b %d"), str(record["targets"]), str(record["joint_events"]),
                  db(primary["daily"][day],signed=True),
                  db(primary["leave_day_out"][day],signed=True) if day in primary["leave_day_out"] else r"\textemdash",
                  db(omit_run,signed=True) if omit_run is not None else ""]
        report.append(" & ".join(values)+r" \\")
    write("daily-results","\n".join(report+[r"\bottomrule\end{tabular}"]))
    paired = decision["paired_controls"]
    text = [f"The AIS-only flow scored {db(value('ais_flow','wis1'))} dB at each budget. "
            f"Removing the traffic adjustment changed one-clip fused WIS by "
            f"{db(decision['unadjusted_minus_adjusted_wis'],signed=True)} dB."]
    if "outage" in paired:
        outage = paired["outage"]
        text.append(f"Hiding AIS changed one-clip WIS by {db(outage['wis_change'],signed=True)} dB "
                    f"on {outage['targets']:,} outage targets.")
    if "wrong_time" in paired:
        wrong = paired["wrong_time"]
        text.append(f"Swapping AIS panels between blocks matched on date, two-hour period and minute position "
                    f"changed WIS by {db(wrong['wis_change'],signed=True)} dB on {wrong['targets']:,} targets. "
                    f"Count or class changed in {held['wrong_time_changed_any_traffic_row']:,} panels.")
    write("control-results"," ".join(text))

    thresholds = lock["thresholds_dbfs"]
    event_count = decision["joint_test_event_count"]
    write("calibration-results",
          f"{calibration_125} The target-only restriction reduced the one-clip penalty. When both recordings "
          f"avoided the endpoints, the observed gain was close to zero "
          f"({db(pair_clear['audio_minus_fused_wis_db'],signed=True)} dB, Table~\\ref{{tab:gain-comparisons}}B).")
    day_events = max(event_days, key=lambda day: event_days[day]["joint_events"])
    comp = decision["validation_comparator"]
    write("model-results",
          f"Persistence scored {db(value('persistence','wis1'))} dB at one clip with 80\\% interval coverage of "
          f"{100*value('persistence','coverage63'):.1f}\\% and {100*value('persistence','coverage125'):.1f}\\% of outcomes. "
          f"For {names[comp].lower()}, the validation-selected simpler comparator, one-clip WIS minus fused-flow "
          f"WIS was {db(decision['comparator_minus_flow_wis'],signed=True)} dB and the Brier difference was "
          f"{db(decision['comparator_minus_flow_brier'],signed=True)}. The Student $t$ scored "
          f"{db(value('student','wis1'))} dB. Diffusion scored {db(value('diffusion','wis1'),1)} dB "
          f"({db(validation['diffusion'][0],1)} dB on validation). Its 80\\% interval widths averaged "
          f"{value('diffusion','width63'):,.0f} and {value('diffusion','width125'):,.0f} dB.")
    with (out/"outcome-levels.csv").open() as stream:
        medians = {(r["partition"],r["band_hz"]):float(r["median_dbfs"]) for r in csv.DictReader(stream)}
    shifted, other = diagnostic["flagged_date"], diagnostic["unflagged_date"]
    shift_check = ""
    if shifted["audio_minus_fused_wis_db"] and other["audio_minus_fused_wis_db"]:
        shift_check = (f"One-clip gains were {db(shifted['audio_minus_fused_wis_db'],signed=True)} dB on the "
                       f"{shifted['dates']} dates flagged for a broadband median shift of at least 6 dB and "
                       f"{db(other['audio_minus_fused_wis_db'],signed=True)} dB on the other {other['dates']}. ")
    write("level-shift",
          f"Lower recorded levels on the test dates offer one possible explanation for poor transfer. "
          f"The 63 and 125~Hz medians were {db(medians['test','63'],1)} and {db(medians['test','125'],1)} dB re FS "
          f"on test dates, compared with {db(medians['validation','63'],1)} and {db(medians['validation','125'],1)} dB "
          f"on validation dates and {db(medians['train','63'],1)} and {db(medians['train','125'],1)} dB during training. "
          f"Both bands exceeded their training thresholds ({db(thresholds[0],1)} and {db(thresholds[1],1)} dB re FS) "
          f"in {event_count} test recordings, {event_days[day_events]['joint_events']} on "
          f"{date.fromisoformat(day_events).strftime('%B %d')}. {shift_check}The experiment cannot distinguish changes "
          "in the sound field from changes in the recording chain or establish what caused the reversal.")

    write("discussion-result",
          f"For a port operator estimating these bands from sparse readings at this receiver, the full-cohort "
          f"results favor using recent acoustics alone. The small one-clip validation gain "
          f"({db(validation_gain[1],signed=True)} dB) reversed on held-out dates, and the tighter 125~Hz "
          "intervals missed more recordings. Before relying on AIS to narrow a forecast, check WIS and "
          "coverage on additional dates spanning the station's recorded level range.\n\n"
          f"The near-zero one-clip gain for the {pair_clear['targets']} pairs that avoided digital endpoints "
          f"applies to a selected sample. The restriction changes which recordings and blocks contribute, "
          f"and redistributes the within-date weights across the remaining blocks and targets. This comparison "
          "cannot establish that clipping caused the full-cohort result or that the models are statistically "
          "equivalent. An operator learns the target's endpoint status only after recording it.")

    hardware = load(out/"hardware.json")
    fit, prediction = hardware["stage/fit.json"], hardware["stage/predict.json"]
    timing = {arm: next(v for key,v in hardware.items() if key.endswith("/"+arm+"-17-1-17-aligned.timing.json"))
              for arm in ("fused_flow","diffusion")}
    write("computation-results",
          "The signal transforms, statistical and neural fits, draws, scoring and sensitivities ran on a "
          "Thunderbolt-connected NVIDIA RTX 5000 Ada (32 GB). "
          f"Fitting and validation took {fit['wall_seconds']/60:.1f} min and held-out prediction took "
          f"{prediction['wall_seconds']/60:.1f} min. For the same {n} targets and 4,096 draws (one clip, seed 17), "
          f"the fused flow took {timing['fused_flow']['wall_seconds']:.2f} s and diffusion {timing['diffusion']['wall_seconds']:.2f} s. "
          f"Peak allocated GPU memory during fitting and held-out prediction was "
          f"{fit['peak_allocated_bytes']/2**30:.2f} and {prediction['peak_allocated_bytes']/2**30:.2f} GiB, respectively.")
