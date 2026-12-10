"""Report design support from manifest identifiers and AIS metadata without using acoustic outcomes."""
import csv
from collections import Counter
from pathlib import Path
from plan.audit_portia_blocks import CASE_STUDY_DATES, CLASSES, PRIMARY, read_archives, recording_start
from .cohort import PARTITION, schedule
from .storage import DATA, RESULTS, ROOT, candidates, key, load, save


def write_rows(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as output:
        writer = csv.DictWriter(output,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metadata_report():
    blocks = candidates()
    mapping = schedule(blocks)
    audit = load(RESULTS/"audit/audit.json")
    daily = []
    for day, original in sorted(audit["daily"].items()):
        subset = [b for b in blocks if b["day"]==day]
        row = {"day":day,"partition":PARTITION.get(day,"outside"),"blocks":len(subset),
               "earlier":4*len(subset),"targets":sum(len(b["target_ids"]) for b in subset),
               "multiple":original["strict_targets_with_multiple_vessels"]}
        row["outage_blocks"] = sum(b["block_start_utc"] in mapping["outage_blocks"] for b in subset)
        row["outage_targets"] = sum(len(b["target_ids"]) for b in subset if b["block_start_utc"] in mapping["outage_blocks"])
        row["wrong_time_targets"] = sum(t in mapping["wrong_time_donors"] for b in subset for t in b["target_ids"])
        daily.append(row)
    write_rows(RESULTS/"audit/dates.csv",daily)
    testids = [t for b in blocks if PARTITION[b["day"]]=="test" for t in b["target_ids"]]
    example = min(testids,key=lambda t:key("figure-main",t))
    block = next(b for b in blocks if example in b["target_ids"])
    pool,_ = read_archives(DATA,False,[PRIMARY])
    start = recording_start(block["context_ids"][0])//(600*10**9)*(600*10**9)
    order = mapping["orders"][block["block_start_utc"]]["17"]
    rows = []
    for slot,name in enumerate(block["context_ids"]+block["target_ids"]):
        row = pool[name][0][1]
        rows.append({"id":name,"seconds":(recording_start(name)-start)/1e9,"duration":3,"vessels":row["n_vessels"],
                     "role":"retained earlier" if slot==order[0] else "hidden earlier" if slot<4
                            else "selected target" if name==example else "other later"})
    write_rows(RESULTS/"audit/example.csv",rows)
    test = [r for r in daily if r["partition"]=="test"]
    from datetime import date
    columns = ("blocks","targets","multiple","outage_targets","wrong_time_targets")
    tex_rows = [" & ".join([date.fromisoformat(row["day"]).strftime("%b %d")] +
                           [str(row[c]) for c in columns]) + r" \\" for row in test]
    tex_rows.append(r"\midrule " + " & ".join(["Total"]+[str(sum(r[c] for r in test)) for c in columns])+r" \\")
    destination = ROOT/"manuscript/generated/metadata-rows.tex"
    destination.parent.mkdir(parents=True,exist_ok=True)
    header = [r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
              r"Date in 2025 & Blocks & Targets & Multiple vessels & Outage & Wrong time\\\midrule"]
    destination.write_text("\n".join(header+tex_rows+[r"\bottomrule\end{tabular}"])+"\n")
    save(RESULTS/"audit/control-support.json",{"status":"before_waveform_qc",
         "test_targets":len(testids),"test_blocks":sum(r["blocks"] for r in test),
         "outage_blocks":len(mapping["outage_blocks"]),"outage_targets":sum(r["outage_targets"] for r in test),
         "wrong_time_targets":len(mapping["wrong_time_donors"]),"unmatched":len(testids)-len(mapping["wrong_time_donors"]),
         "example_id_before_qc":example,"example_block_before_qc":block["block_start_utc"]})
