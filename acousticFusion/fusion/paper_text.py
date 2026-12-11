"""Format already measured outcomes and comparisons for the ICASIS manuscript."""
from datetime import date
import csv

from .storage import BUDGETS, RESULTS, load


def count_word(number):
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    return words[number] if 0 <= number < len(words) else str(number)


def paper_text(gen, out, cohort, gains, decision, table, lock, validation_gain):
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
                  ("candidate_blocks","candidate_targets","kept_blocks","kept_targets","count_or_class_changed")}
        partition_counts[part] = totals
        cells = [label, dates[part]]+[f"{totals[k]:,}" for k in
                 ("candidate_blocks","candidate_targets","kept_blocks","kept_targets")]
        lines.append(" & ".join(cells)+r" \\")
    write("cohort-table","\n".join(lines+[r"\bottomrule\end{tabular}"]))
    held = partition_counts["test"]
    n = held["kept_targets"]
    D = len(gains["G1"]["daily"])
    quality = load(out/"waveform-quality.json")
    verified = quality["verified_clips"]
    if cohort["excluded"]:
        checked = (f"We checked {verified:,} recordings and excluded {len(cohort['excluded']):,} "
                   "after the waveform and duplicate checks.")
    else:
        checked = (f"All {verified:,} selected recordings passed the format and duration checks, and no two "
                   "had identical samples on the hydrophone channel used for the study.")
    write("qc-text",
          f"{checked} We also checked whether any sample reached the smallest or largest digital value "
          f"the recorder could store. Although {quality['clips_with_rail_sample']:,} clips reached one of "
          f"these limits at least once, such samples accounted for only {quality['percent_samples_at_rail']:.2f}\\% "
          "of the total. We kept all of these recordings in the main analysis and later examined how the "
          "comparison changed when neither the earlier nor the target recording reached a limit.")

    primary = gains["G1"]
    pct = abs(decision["percentage_wis_gain_at_one"])
    validation_days = sum(parts[d] == "validation" and counts[d].get("kept_targets",0) > 0 for d in counts)
    with (out/"quality-sensitivity.csv").open() as stream:
        diagnostic = {r["subset"]: r for r in csv.DictReader(stream) if r["budget"] == "1"}
    target_clear = diagnostic["target_rail_free"]
    pair_clear = diagnostic["target_and_retained_context_rail_free"]
    validation_effect = "improved" if validation_gain[1] > 0 else "worsened"
    test_effect = "worsened" if primary["mean"] < 0 else "improved"
    write("abstract-result",
          "A port hydrophone that records intermittently leaves gaps in the record of underwater noise. "
          "We ask whether vessel reports from the Automatic Identification System (AIS) help estimate what "
          "the hydrophone would record during those gaps. Our model combines recent sound readings with the "
          "traffic report available at the time of interest to generate plausible levels in two low-frequency "
          "bands. To measure what the report adds, we train a matched model using sound alone and compare both "
          f"estimates with the same later recording. We tested {count_word(len(rows))} methods at the Port of "
          "Valencia while varying how many earlier readings were available. With one earlier reading, adding AIS "
          f"{'helped' if validation_gain[1] > 0 else 'hurt'} slightly on the dates used for tuning but "
          f"{test_effect} the forecast score by {pct:.1f}\\% across {count_word(D)} held-out dates. The two "
          "models scored nearly alike among pairs in which neither recording reached a digital amplitude limit. "
          "Across the full test set, recent sound alone gave the best forecasts at every sampling level, "
          "providing a practical benchmark for deciding whether traffic reports improve monitoring at this receiver.")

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
    write("primary-results",
          f"Averaged across the {count_word(validation_days)} dates used for model tuning, adding AIS "
          f"{validation_effect} the one-clip weighted interval score by {abs(validation_gain[1]):.3f}~dB. "
          f"Across the {count_word(D)} held-out dates, it {test_effect} the score by {abs(primary['mean']):.3f}~dB "
          f"({pct:.1f}\\%). The same reversal occurred with two and four earlier readings "
          r"(Table~\ref{tab:gain-comparisons}A). We had expected traffic reports to be most useful when "
          "only one acoustic reading was available. That was the setting in which adding traffic carried "
          "the largest observed penalty.")
    write("calibration-results",
          f"At 125~Hz, adding traffic narrowed the nominal 80\\% interval from {value('audio_flow','width125'):.2f} "
          f"to {value('fused_flow','width125'):.2f}~dB, while the fraction of observations it covered fell from "
          f"{100*value('audio_flow','coverage125'):.1f}\\% to {100*value('fused_flow','coverage125'):.1f}\\%. "
          "The fused model thus gave a more confident forecast while missing more than half of the measured levels.")
    write("waveform-results",
          f"The size of the one-clip difference depended on which recordings were included. The AIS gain was "
          f"{db(primary['mean'],signed=True)}~dB for all {n} targets and "
          f"{db(target_clear['audio_minus_fused_wis_db'],signed=True)}~dB for the {target_clear['targets']} "
          "whose target recording avoided both digital limits. When both the earlier and target recordings "
          f"had to avoid the limits, the gain was {db(pair_clear['audio_minus_fused_wis_db'],signed=True)}~dB "
          f"for {pair_clear['targets']} pairs across all {count_word(int(pair_clear['dates']))} dates "
          r"(Table~\ref{tab:gain-comparisons}B). The models scored nearly alike in this selected group. "
          "The restriction also changes which blocks contribute and how they are weighted, so this comparison "
          "cannot establish that clipping caused the change or that the models are equivalent. An operator "
          "learns whether the target reached a limit only after it has been recorded.")
    favored_audio = sum(gain < 0 for gain in primary["daily"].values())
    write("date-results",
          f"With one earlier recording, {count_word(favored_audio)} of the {count_word(D)} test dates favored "
          "the acoustic-only model. The overall comparison continued to favor acoustics alone after omitting "
          r"any single date or any consecutive run of dates (Table~\ref{tab:influence}). The same direction "
          f"appeared under all {count_word(len(decision['one_clip_gain_by_mask']))} prespecified ways of "
          "selecting the earlier clip.")

    dates = sorted(primary["daily"])
    event_days = load(out/"events.json")
    peak_day = max(event_days, key=lambda day: event_days[day]["joint_events"])
    manifests = load(RESULTS/"audit/audit.json")["manifests"]
    monitoring_records = sum(m["rows"] for path, m in manifests.items() if path.startswith("Multi_Label_Monitoring/"))
    macros = {
        "MonitoringRecords": f"{monitoring_records:,}",
        "ForecastDraws": f"{lock['held_out_draws']:,}",
        "HeldCount": n,
        "HeldTrafficChanges": held["count_or_class_changed"],
        "TestDays": D,
        "GainInt": f"{gains['G1_minus_G4']['mean']:.3f}",
        "JointEvents": decision["joint_test_event_count"],
        "PeakEventCount": event_days[peak_day]["joint_events"],
        "PeakEventDate": date.fromisoformat(peak_day).strftime("%B %d"),
    }
    write("measured", "\n".join(r"\newcommand{\%s}{%s}" % item for item in macros.items()))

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
    write("model-results",
          "The acoustic-only flow had the lowest WIS at every sampling budget. With just one earlier clip, "
          "carrying the last reading forward was also competitive, and its nominal 80\\% intervals covered "
          "about four in five observations in both bands. Removing the proposed traffic adjustment slightly "
          "improved the fused model at all three sampling levels, and the acoustic-only model still had the "
          "lowest score. The fused flow gave a slightly better joint-event "
          "score than direct quantile prediction, while direct quantiles gave the better interval score. "
          "The diffusion fit had a large error on the tuning dates and produced intervals too wide to be "
          "useful on the held-out dates.")
    controls = decision["paired_controls"]
    control_text = []
    if "wrong_time" in controls:
        wrong = controls["wrong_time"]
        effect = "worsened" if wrong["wis_change"] > 0 else "improved"
        control_text.append(f"Giving the fitted model a traffic report from the wrong time {effect} its forecasts "
                            f"on the {wrong['targets']:,} targets eligible for that comparison.")
    if "outage" in controls:
        outage = controls["outage"]
        effect = "improved" if outage["wis_change"] < 0 else "worsened"
        control_text.append(f"On the {outage['targets']:,} targets used to simulate a feed outage, "
                            f"hiding the reports {effect} its score.")
    if "wrong_time" in controls:
        control_text.append("The timing of the report therefore mattered to the fitted model, even though "
                            "the model trained on sound alone performed better overall.")
    write("control-results", " ".join(control_text))
    with (out/"outcome-levels.csv").open() as stream:
        medians = {(r["partition"],r["band_hz"]):float(r["median_dbfs"]) for r in csv.DictReader(stream)}
    write("level-shift",
          f"At 63 and 125~Hz, median recorded levels were lower on test dates "
          f"({db(medians['test','63'],1)} and {db(medians['test','125'],1)}~dB re FS) than on tuning dates "
          f"({db(medians['validation','63'],1)} and {db(medians['validation','125'],1)}~dB re FS). "
          "This shift may help explain the reversal, but the sound field and the recording chain could "
          "both contribute and the experiment does not establish the cause.")

    write("discussion-result",
          "We asked what a vessel traffic report adds when a port already has a recent hydrophone reading. "
          "At Valencia, the model using recent sound alone gave the best overall forecasts of the levels "
          "recorded later, even when only one earlier clip was available. A hydrophone reading captures "
          "the combined sound reaching the receiver, including contributions that a vessel report cannot "
          "describe. For this station, that makes recent sound a practical starting point for estimating "
          "local noise during gaps in recording.\n\n"
          "Another port can use the same comparison to decide when its traffic reports add value. On new "
          "recording days that span quieter and louder conditions, the station can make two estimates for "
          "each selected window, one from recent sound and one that also uses the traffic report available "
          "at that time. Comparing both estimates with what the hydrophone recorded shows which source "
          "combination gives the more accurate forecast and how often its stated range contains the measured "
          "level. That gives the operator local evidence for deciding when to use AIS and how much confidence "
          "to place in the resulting noise estimate.")
