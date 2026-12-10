"""Format already measured outcomes and comparisons for the ICASIS manuscript."""
from collections import Counter
import csv

from .storage import RESULTS, load


def paper_text(gen, out, cohort, gains, decision, table, names):
    """All comparisons and sensitivity ranges are supplied by the CUDA scoring stage."""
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
          f"{held['count_or_class_changed']:,} targets. "
          f"Channel zero reached a digital endpoint in {quality['clips_with_rail_sample']:,} clips "
          f"({quality['percent_samples_at_rail']:.2f}\\% of all samples). "
          f"The digital-silence check flagged {quality['silent_clips']} clips. We retained valid extremes.")

    primary = gains["G1"]
    pct = abs(decision["percentage_wis_gain_at_one"])
    direction = "raised" if primary["mean"] < 0 else "lowered"
    change = "worsening" if primary["mean"] < 0 else "improvement"
    winners = [min(rows, key=lambda arm: value(arm, "wis"+str(k))) for k in (1,2,4)]
    if len(set(winners)) == 1:
        ranking = f"The {names[winners[0]].lower()} had the lowest score at each budget."
    else:
        ranking = f"The {names[winners[0]].lower()} had the lowest score at one clip."
    write("abstract-result",
          f"The held-out set contains {n:,} targets in {held['kept_blocks']:,} blocks on five dates. "
          f"With one earlier clip, adding AIS {direction} the weighted interval score from "
          f"{db(value('audio_flow','wis1'))} to {db(value('fused_flow','wis1'))} dB (a {pct:.1f}\\% {change}). "
          f"The fused model's nominal 80\\% intervals covered {100*value('fused_flow','coverage63'):.1f}\\% "
          f"of 63 Hz and {100*value('fused_flow','coverage125'):.1f}\\% of 125 Hz outcomes, compared with "
          f"{100*value('audio_flow','coverage63'):.1f}\\% and {100*value('audio_flow','coverage125'):.1f}\\% "
          f"using acoustics alone. The one-clip gain from adding AIS was {db(primary['mean'],signed=True)} dB, "
          f"and the four-clip gain was {db(gains['G4']['mean'],signed=True)} dB. "
          f"{ranking}")
    lo, hi = primary["range"]
    omissions = []
    for name, key in (("date","leave_day_range"), ("consecutive run","leave_run_range")):
        if primary[key]:
            low, high = primary[key]
            omissions.append(f"Omitting each {name} in turn gave {db(low)} to {db(high)} dB.")
    omission_text = "The sign persisted under every date and run omission (Table~\\ref{tab:influence})." if primary["leave_day_range"] and primary["leave_run_range"] and max(primary["leave_day_range"][-1], primary["leave_run_range"][-1]) < 0 else " ".join(omissions)
    masks = decision["one_clip_gain_mask_range"]
    ages = decision["median_latest_audio_age_seconds"]
    write("primary-results",
          f"Daily one-clip gains ranged from {db(lo)} to {db(hi)} dB, with a positive gain on "
          f"{primary['positive_dates']} of {D} dates (Fig.~\\ref{{fig:main}}). "
          f"The equal-date mean was {db(primary['mean'],signed=True)} dB. {omission_text} "
          f"Across the four predeclared acoustic masks, the one-clip mean gain ranged from {db(masks[0])} "
          f"to {db(masks[1])} dB. The weighted median age of the latest available audio was "
          f"{ages['1']:.0f} s at one clip and {ages['4']:.0f} s at four.")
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
    text = [f"The traffic-only flow scored {db(value('ais_flow','wis1'))} dB at every budget. "
            f"Removing the traffic distance penalty and mean shift from the fused flow changed one-clip WIS by "
            f"{db(decision['unadjusted_minus_adjusted_wis'],signed=True)} dB relative to the full adjustment."]
    if "outage" in paired:
        outage = paired["outage"]
        text.append(f"Hiding all five traffic rows in the designated outage blocks changed fused WIS by "
                    f"{db(outage['wis_change'],signed=True)} dB on {outage['targets']:,} paired targets at one clip.")
    if "wrong_time" in paired:
        wrong = paired["wrong_time"]
        text.append(f"Rotating complete panels between distinct blocks within a date, two-hour period and minute position "
                    f"changed WIS by {db(wrong['wis_change'],signed=True)} dB on {wrong['targets']:,} eligible targets. "
                    f"The donor changed a reported count or class in {held['wrong_time_changed_any_traffic_row']:,} of those panels.")
    write("control-results"," ".join(text))

    thresholds = load(out/"validation-lock.json")["thresholds_dbfs"]
    event_count = decision["joint_test_event_count"]
    text = (f"At one clip the fused flow's central 80\\% predictive intervals had weighted coverages of "
            f"{100*value('fused_flow','coverage63'):.1f}\\% and {100*value('fused_flow','coverage125'):.1f}\\% for "
            f"63 and 125 Hz, with mean widths of "
            f"{value('fused_flow','width63'):.2f} and {value('fused_flow','width125'):.2f} dB, respectively. "
            f"The corresponding acoustic-only widths were {value('audio_flow','width63'):.2f} and "
            f"{value('audio_flow','width125'):.2f} dB. Both bands exceeded their training thresholds "
            f"({db(thresholds[0],1)} and {db(thresholds[1],1)} dB re FS) in {event_count} of {n} test recordings.")
    with (out/"quality-sensitivity.csv").open() as stream:
        diagnostic = {r["subset"]: r for r in csv.DictReader(stream) if r["budget"] == "1"}
    clear = diagnostic["target_and_retained_context_rail_free"]
    flagged, other = diagnostic["flagged_date"], diagnostic["unflagged_date"]
    if clear["audio_minus_fused_wis_db"]:
        text += (f" Among {int(clear['targets']):,} targets for which both the earlier and later clip avoided "
                 f"the digital endpoints, the paired gain was {db(clear['audio_minus_fused_wis_db'],signed=True)} dB.")
    if flagged["audio_minus_fused_wis_db"] and other["audio_minus_fused_wis_db"]:
        text += (f" On the {flagged['dates']} test dates flagged by a broadband median shift of at least 6 dB, "
                 f"the gain was {db(flagged['audio_minus_fused_wis_db'],signed=True)} dB, compared with "
                 f"{db(other['audio_minus_fused_wis_db'],signed=True)} dB on the other {other['dates']} dates. "
                 "Both the sound field and the recording chain can affect broadband level.")
    write("calibration-results",text)
    day_events = max(event_days, key=lambda day: event_days[day]["joint_events"])
    write("model-results",
          f"At one clip, persistence scored {db(value('persistence','wis1'))} dB, near the acoustic-only flow's "
          f"{db(value('audio_flow','wis1'))} dB, and its 80\\% intervals covered "
          f"{100*value('persistence','coverage63'):.1f}\\% and {100*value('persistence','coverage125'):.1f}\\% of outcomes. "
          f"The fused Student $t$ scored {db(value('student','wis1'))} dB. Diffusion's corresponding score was "
          f"{db(value('diffusion','wis1'),1)} dB. Although its coverage approached 80\\%, mean interval widths reached "
          f"{value('diffusion','width63'):,.0f} and {value('diffusion','width125'):,.0f} dB. "
          f"The large diffusion error was already present on validation (one-clip WIS "
          f"{db(load(out/'validation-lock.json')['validation_wis']['diffusion'][0],1)} dB). "
          "This denoising fit produced uninformative intervals.")
    with (out/"outcome-levels.csv").open() as stream:
        medians = {(r["partition"],r["band_hz"]):float(r["median_dbfs"]) for r in csv.DictReader(stream)}
    write("level-shift",
          f"The test medians were {db(medians['test','63'],1)} and {db(medians['test','125'],1)} dB re FS "
          f"in the two bands, compared with {db(medians['train','63'],1)} and {db(medians['train','125'],1)} dB "
          f"during training. The joint event was concentrated on {date.fromisoformat(day_events).strftime('%B %d')}, "
          f"with {event_days[day_events]['joint_events']} of the {event_count} observed events. "
          "The recorded level distribution therefore shifted, and a single date supplies most of the examples "
          "available for evaluating joint high-noise predictions.")

    if primary["mean"]>0:
        main = "The primary contrast favored adding AIS at one clip under the predeclared equal-date weighting."
    else:
        main = "Adding AIS at one clip failed to improve the primary equal-date score on these dates."
    if gains["G1_minus_G4"]["mean"]>0:
        interaction = "The point estimate of the AIS gain was larger under the one-clip policy than under the four-clip policy."
    else:
        interaction = "The comparison with four clips offered no support for an increasing AIS gain as acoustic sampling became sparser."
    comp = decision["validation_comparator"]
    outcome = ("The fused flow met the prespecified joint criterion for an advantage on these dates."
               if decision["consistent_flow_advantage"] else
               "The fused flow fell short of the prespecified joint criterion for an advantage on these dates.")
    write("discussion-result",
          f"{main} {interaction} Validation chose {names[comp].lower()} as the conventional comparator. "
          f"Its one-clip WIS minus fused WIS was {db(decision['comparator_minus_flow_wis'],signed=True)} dB, and "
          f"its Brier score minus fused Brier was {db(decision['comparator_minus_flow_brier'],signed=True)}. {outcome} "
          "This criterion required a positive overall WIS difference and positive leave-one-date-out means, an improved "
          "joint-event Brier score, and at most five percentage points of additional coverage error per band.")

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
