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
    pool,_ = read_archives(DATA,False,[PRIMARY])
    by_target = {name:b for b in blocks for name in b["target_ids"]}
    def signature(name):
        row = pool[name][0][1]
        return tuple(int(float(row[field])) for field in ("n_vessels",*CLASSES))
    changes = Counter()
    changes_any = Counter()
    for recipient, donor in mapping["wrong_time_donors"].items():
        rb, db = by_target[recipient], by_target[donor]
        differences = [signature(a)!=signature(b) for a,b in
                       zip(rb["context_ids"] + [recipient], db["context_ids"] + [donor])]
        changes[rb["day"]] += differences[-1]
        changes_any[rb["day"]] += any(differences)
    daily = []
    for day, original in sorted(audit["daily"].items()):
        subset = [b for b in blocks if b["day"]==day]
        row = {"day":day,"partition":PARTITION.get(day,"outside"),"blocks":len(subset),
               "earlier":4*len(subset),"targets":sum(len(b["target_ids"]) for b in subset),
               "multiple":original["strict_targets_with_multiple_vessels"]}
        row["outage_blocks"] = sum(b["block_start_utc"] in mapping["outage_blocks"] for b in subset)
        row["outage_targets"] = sum(len(b["target_ids"]) for b in subset if b["block_start_utc"] in mapping["outage_blocks"])
        row["wrong_time_targets"] = sum(t in mapping["wrong_time_donors"] for b in subset for t in b["target_ids"])
        row["wrong_time_changed_target_traffic"] = changes[day]
        row["wrong_time_changed_any_traffic_row"] = changes_any[day]
        daily.append(row)
    write_rows(RESULTS/"audit/dates.csv",daily)
    testids = [t for b in blocks if PARTITION[b["day"]]=="test" for t in b["target_ids"]]
    example = min(testids,key=lambda t:key("figure-main",t))
    block = next(b for b in blocks if example in b["target_ids"])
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
    (destination.parent/"traffic-control.tex").write_text(
        f"Among the {len(mapping['wrong_time_donors'])} matched targets, reassignment changes the vessel count "
        f"or class indicators in the target row for {sum(changes.values())}. Considering all five rows changes "
        f"at least one of those annotations for {sum(changes_any.values())} panels. These counts omit distance "
        "changes, so a panel with unchanged count and class can still differ in reported vessel range.\n")
    save(RESULTS/"audit/control-support.json",{"status":"before_waveform_qc",
         "test_targets":len(testids),"test_blocks":sum(r["blocks"] for r in test),
         "outage_blocks":len(mapping["outage_blocks"]),"outage_targets":sum(r["outage_targets"] for r in test),
         "wrong_time_targets":len(mapping["wrong_time_donors"]),"unmatched":len(testids)-len(mapping["wrong_time_donors"]),
         "wrong_time_changed_target_traffic":sum(changes.values()),"wrong_time_changed_any_traffic_row":sum(changes_any.values()),
         "example_id_before_qc":example,"example_block_before_qc":block["block_start_utc"]})
