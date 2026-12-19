#!/usr/bin/env python3
"""PORTIA study entry point; the hardware launcher is mandatory for numerical stages."""
import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fusion.storage import CANDIDATES,DATA,EXPERIMENT,EXTRA_ARM,RESULTS,RUN,code_hash,file_hash,load,prediction_dir,save,seal,verified,selected_ids
from fusion.archive import LEDGER,acquire
from fusion.cohort import cohort_files,freeze
from fusion.metadata import metadata_report

GPU=("checks","signal-qc","features","fit","predict","score","reconcile")
ACTIONS=("all","audit","acquire","freeze","metadata-figures","render","paper","status",*GPU)


def audit():
    with tempfile.TemporaryDirectory() as folder:
        dest=Path(folder)
        with (dest/"audit.json").open("w") as stdout:
            subprocess.run([sys.executable,str(ROOT/"plan/audit_portia_blocks.py"),"--archives",str(DATA),
                            "--selected",str(dest/"blocks.jsonl")],stdout=stdout,check=True)
        for name,canonical in (("blocks.jsonl",CANDIDATES),("audit.json",ROOT/"plan/portia_cross_task_audit.json")):
            if file_hash(dest/name)!=file_hash(canonical):
                raise ValueError(f"Manifest audit differs from predeclared input: {name}")
            (RESULTS/"audit").mkdir(parents=True,exist_ok=True)
            shutil.copyfile(dest/name,RESULTS/"audit"/name)
    metadata_report()


def feasibility_pdf(summary, destination):
    """Typeset an incomplete cohort's support without replacing the completed study."""
    folder = ROOT/"manuscript"
    preamble = (folder/"main.tex").read_text().split(r"\begin{document}", 1)[0]
    body = (r"\begin{document}\maketitle\section*{Cohort feasibility}" + "\n" + summary + "\n"
            r"\begin{figure}[ht]\centering\includegraphics[width=.93\linewidth]{figures/support.pdf}"
            r"\caption{Candidate targets and blocks from the manifest audit.}\end{figure}\end{document}")
    with tempfile.TemporaryDirectory(dir=RUN) as directory:
        source = Path(directory)/"feasibility.tex"
        source.write_text(preamble + body)
        subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode",
                        "-output-directory=" + directory, source], cwd=folder, check=True, stdout=subprocess.DEVNULL)
        shutil.copyfile(source.with_suffix(".pdf"), destination)


def build_paper():
    folder=ROOT/"manuscript"
    build=folder/"build"
    build.mkdir(exist_ok=True)
    from fusion.paper_text import block_hashes, data_blocks
    study_id = load(RESULTS/"current.json")["study"]
    out = RESULTS/"studies"/study_id
    receipt = load(out/"manuscript-data.json")
    table_sha = file_hash(out/"table.csv")
    source = (folder/"main.tex").read_text()
    if (receipt["study"] != study_id or receipt["cohort_sha256"] != file_hash(RESULTS/"cohort/frozen.json")
            or receipt["table_sha256"] != table_sha or load(out/"reconciliation.json")["table_sha256"] != table_sha
            or receipt["inline_blocks"] != block_hashes(data_blocks(source))
            or any(file_hash(ROOT/name) != sha for name, sha in receipt["files"].items())):
        raise ValueError("Regenerate the measured values, tables and figures for the current cohort before typesetting.")
    template_zip = folder/"vendor/icasis-latex.zip"
    with ZipFile(template_zip) as package:
        for name in ("spie.cls", "spiebib.bst"):
            if (folder/name).read_bytes() != package.read("spie-proceedings-style/" + name):
                raise ValueError(f"{name} differs from the official ICASIS LaTeX template")
    subprocess.run(["latexmk","-gg","-pdf","-interaction=nonstopmode","-halt-on-error",
                    "-file-line-error","-outdir=build","main.tex"],cwd=folder,check=True,stdout=subprocess.DEVNULL)
    metadata=subprocess.check_output(["pdfinfo","-f","1","-l","6","build/main.pdf"],cwd=folder,text=True)
    log=(build/"main.log").read_text(errors="replace")
    if not re.search(r"Pages:\s+6\b",metadata) or len(re.findall(r"^Page\s+\d+ size:.*\(A4\)$", metadata, re.M)) != 6:
        raise ValueError("The manuscript must be six pages including references on A4.\n"+metadata)
    if re.search(r"(?:Citation|Reference) .+ undefined|undefined references|Overfull \\[hv]box",log):
        raise ValueError("Unresolved reference or overfull box in manuscript/build/main.log")
    fonts=subprocess.check_output(["pdffonts","build/main.pdf"],cwd=folder,text=True).splitlines()[2:]
    if not fonts or any(line.split()[-5]!="yes" for line in fonts):
        raise ValueError("Nonembedded font in paper")
    shutil.copyfile(build/"main.pdf",folder/"main.pdf")
    save(RESULTS/"paper-build.json",{"sha256":file_hash(folder/"main.pdf"),"pages":6,"paper":"A4",
         "embedded_fonts":len(fonts),"has_held_out_results":True,
         "template_zip_sha256":file_hash(template_zip)})


def status(detail=False):
    status={"manifest_candidates":len(selected_ids()),"verified_wav_files":sum(load(p)["status"]=="verified_bytes" for p in (LEDGER/"members").glob("*.wav.json")),
            "closed_inventory":verified(LEDGER/"inventory.json"),"frozen_cohort":verified(RESULTS/"cohort/frozen.json"),
            "source_hash":code_hash()}
    try:
        cohort,work=cohort_files()
    except (ValueError,FileNotFoundError):
        work=None
    from fusion.storage import ARMS,BUDGETS,MASKS,SEEDS
    jobs=[(a,s,k,m,c) for a in ARMS for s in ((17,) if a=="persistence" else SEEDS)
          for k in BUDGETS for m in MASKS for c in (("aligned","outage","wrong_time") if m==17 else ("aligned",))]
    predictions = prediction_dir(work) if work is not None and verified(work/"lock.json") else None
    absent=[j for j in jobs if predictions is None or not verified(predictions/("-".join(map(str,j))+".pt"))]
    pointer = RESULTS / "current.json"
    current = load(pointer)["study"] if pointer.is_file() else None
    available_ids = {work.name} if work is not None else set()
    if EXPERIMENT and EXPERIMENT["source"] == "release" and not EXTRA_ARM:
        available_ids.add(EXPERIMENT["published_study"])
    status.update(validation_locked=work is not None and verified(work/"lock.json"),
                  expected_prediction_shards=len(jobs), completed_prediction_shards=len(jobs)-len(absent),
                  results_available=current in available_ids and (RESULTS/"studies"/current/"table.csv").is_file())
    if detail: status["missing_shards"]=absent
    return status


def run_gpu(stage):
    from plan.fusion_kernels import require_ada
    device=require_ada()
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    released = EXPERIMENT and EXPERIMENT["source"] == "release"
    if released and stage == "features":
        _, work = cohort_files()
        for part in ("train", "validation", "test"):
            for role in ("inputs", "labels"):
                if not verified(work/"features"/part/(role+".pt")):
                    raise ValueError(f"Missing or changed released tensor: {part}/{role}")
        print("Verified all six frozen feature and label tensors.")
        return
    if released and stage == "fit" and not EXTRA_ARM:
        _, work = cohort_files()
        if not verified(work/"lock.json") or file_hash(work/"lock.json") != EXPERIMENT["validation_lock_sha256"]:
            raise ValueError("Published validation lock differs from the initialized workspace")
        print("The published validation-selected fits are ready for prediction.")
        return
    from fusion.measure import signal_qc,features,measured
    from fusion.train import run_fits
    from fusion.forecast import predict
    from fusion.evaluate import score
    from fusion.checks import numerical_checks
    from fusion.reconcile import reconcile
    actions={"checks":numerical_checks,"signal-qc":signal_qc,"features":features,"fit":run_fits,
             "predict":predict,"score":score,"reconcile":reconcile}
    if released and EXTRA_ARM:
        from fusion.extension import fit_extension
        actions["fit"] = fit_extension
    from fusion.resume import stage_products, reuse_timing, record_timing
    path, products = stage_products(stage)
    if reuse_timing(path, products, stage):
        print(f"Reused checksum-verified {stage} products and their original hardware timing.", flush=True)
        return
    with measured(RUN/"hardware"/(stage+".json"),stage):
        actions[stage]()
    record_timing(stage)


def pipeline(args):
    launcher=ROOT/"plan/on_ada.py"
    script=Path(__file__).resolve()
    environment=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=":4096:8")
    from fusion.publication import Publisher,paths_for
    publisher=Publisher() if args.publish else None
    def milestone(stage,note=None):
        if publisher:
            publisher.checkpoint(stage,paths_for(stage),note)
    def run(command):
        subprocess.run([sys.executable,*map(str,command)],cwd=ROOT,check=True,env=environment)
    if EXPERIMENT:
        run([launcher, "--check", "--receipt", RUN/"preflight/ada.json"])
        stages = ["checks"]
        if EXPERIMENT["source"] == "wav":
            stages.extend(("audit", "acquire", "signal-qc", "freeze", "features"))
        stages.extend(("fit", "predict", "score", "reconcile", "render"))
        for stage in stages:
            command = [launcher, script, stage] if stage in GPU else [script, stage]
            if stage == "acquire":
                for option in ("parts_dir", "audio_dir"):
                    if value := getattr(args, option):
                        command.extend(("--"+option.replace("_", "-"), value.resolve()))
            run(command)
        return
    milestone("start","Resume from the main branch. Large local caches are excluded.")
    command=[sys.executable,str(launcher),"--check","--receipt",str(RUN/"preflight/ada.json")]
    probe=subprocess.run(command,cwd=ROOT,env=environment,text=True,capture_output=True)
    if probe.returncode:
        reason=(probe.stderr or probe.stdout).strip()
        save(RUN/"preflight/attempt.json",{"result":"failed","returncode":probe.returncode,"message":reason})
        milestone("preflight-failed",reason)
        raise SystemExit(reason)
    run([launcher,script,"checks"])
    run([script,"audit"])
    milestone("audit")
    extra=[]
    for attr,flag in (("parts_dir","--parts-dir"),("audio_dir","--audio-dir")):
        value=getattr(args,attr)
        if value: extra += [flag,Path(value).resolve()]
    run([script,"acquire",*extra])
    milestone("acquire")
    for stage in ("signal-qc","freeze","features","fit","predict","score","reconcile","render","paper"):
        run([launcher,script,stage] if stage in GPU else [script,stage])
        if stage in ("freeze","fit","predict"):
            milestone(stage)
        if stage == "freeze":
            cohort,_ = cohort_files()
            training_days = {b["day"] for b in cohort["blocks"] if cohort["partition"][b["day"]]=="train"}
            marker=RESULTS/"cohort/feasibility.md"
            if min(cohort["targets"].values())==0 or len(training_days)<3:
                totals=cohort["targets"]
                marker.parent.mkdir(parents=True,exist_ok=True)
                summary = (f"Waveform verification retained {totals['train']} training targets on {len(training_days)} training dates, "
                           f"{totals['validation']} validation targets and {totals['test']} held-out targets. "
                           "These counts do not support the prespecified date cross-fitting and held-out comparison.")
                marker.write_text("# Port of Valencia cohort feasibility\n\n" + summary + "\n")
                run([script,"metadata-figures"])
                feasibility_pdf(summary, marker.with_suffix(".pdf"))
                if publisher:
                    publisher.checkpoint("insufficient-cohort", [marker, marker.with_suffix(".pdf"), RESULTS/"cohort/frozen.json",
                                         RESULTS/"audit/dates.csv", ROOT/"manuscript/figures/support.pdf"],
                                         "Recorded the feasibility draft and date support for the incomplete cohort.")
                return
            marker.unlink(missing_ok=True)
            marker.with_suffix(".pdf").unlink(missing_ok=True)
    study = RESULTS/"studies"/load(RESULTS/"current.json")["study"]
    aggregate = file_hash(study/"table.csv")
    paper = file_hash(ROOT/"manuscript/main.pdf")
    for stage in ("score","reconcile","render","paper"):
        run([launcher,script,stage] if stage in GPU else [script,stage])
    if aggregate != file_hash(study/"table.csv") or paper != file_hash(ROOT/"manuscript/main.pdf"):
        raise ValueError("Clean score or paper build disagrees with the first build")
    save(study/"clean-rerun.json",{"table_sha256":aggregate,"paper_sha256":paper})
    from fusion.receipts import collect_receipts
    collect_receipts()
    milestone("paper","Reconciled against target-level exports and repeated the score and paper builds.")
    if publisher and publisher.last_push.returncode:
        raise SystemExit("Study finished locally. GitHub did not receive the final push.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=ACTIONS)
    parser.add_argument("--audio-dir",type=Path,help="Flat directory of original WAVs, verified against the public ZIP directory")
    parser.add_argument("--parts-dir",type=Path,help="Directory containing the seven public ZIP64 parts")
    parser.add_argument("--detail",action="store_true",help="List incomplete (arm,seed,budget,mask,AIS) tuples in status")
    parser.add_argument("--publish",action="store_true",help="Record compact milestones and push main to the ICASIS2027 origin during all")
    args=parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    os.environ.setdefault("MPLCONFIGDIR",str(RUN/"mpl-cache"))
    os.environ.setdefault("SOURCE_DATE_EPOCH","1796860800")
    os.environ.setdefault("FORCE_SOURCE_DATE","1")
    if EXPERIMENT:
        from fusion.workspace import check_workspace
        check_workspace(args.stage)
        if args.publish or args.stage == "paper":
            parser.error("Experiment stages write scientific outputs locally. Build the submitted paper from manuscript/.")
        if EXPERIMENT["source"] == "release" and args.stage in ("signal-qc", "freeze"):
            parser.error("This experiment uses the frozen feature release. Initialize with --from-wavs for waveform QC and a new freeze.")
    if args.stage=="all": return pipeline(args)
    if args.stage=="status":
        print(json.dumps(status(args.detail),indent=2)); return
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if args.stage in GPU: run_gpu(args.stage)
        elif args.stage=="audit": audit()
        elif args.stage=="acquire": acquire(args)
        elif args.stage=="freeze": freeze()
        elif args.stage=="paper": build_paper()
        else:
            from fusion.figures import metadata_figures,render_results
            if args.stage=="metadata-figures": metadata_figures()
            else: render_results()


if __name__=="__main__":
    main()
