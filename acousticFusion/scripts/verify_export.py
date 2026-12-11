"""Regenerate the publication tables, figures and paper from a clean main archive."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fusion.storage import RESULTS, RUN, file_hash, load, save


def run(*args, cwd=ROOT):
    subprocess.run(list(map(str, args)), cwd=cwd, check=True)


def main():
    if subprocess.check_output(["git","branch","--show-current"], cwd=ROOT, text=True).strip() != "main":
        raise ValueError("Verify the published main checkout")
    head = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    project = ROOT.name
    study = load(RESULTS/"current.json")["study"]
    out = RESULTS/"studies"/study
    RUN.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="portable-rebuild-", dir=RUN) as directory:
        dest = Path(directory)
        tarball = dest/"project.tar"
        run("git","archive","--format=tar","-o",tarball,head,project,cwd=ROOT.parent)
        run("tar","-xf",tarball,"-C",dest,
            "--exclude="+project+"/manuscript/main.pdf", "--exclude="+project+"/manuscript/figures",
            "--exclude="+project+"/manuscript/generated")
        clean = dest/project
        run(sys.executable,"plan/on_ada.py","scripts/study.py","reconcile",cwd=clean)
        run(sys.executable,"scripts/study.py","render",cwd=clean)
        run(sys.executable,"scripts/study.py","paper",cwd=clean)
        manuscript = Path("manuscript")
        source = (clean/manuscript/"main.tex").read_text()
        includes = re.findall(r"\\input\{(generated/[^}]+\.tex)\}", source)
        outputs = [manuscript/"main.pdf", *(manuscript/name for name in includes)]
        for name in ("main-result","support-after-qc","example-after-qc","calibration"):
            outputs.extend(Path("manuscript/figures")/(name+"."+fmt) for fmt in ("pdf","svg","png"))
        hashes = {str(f):file_hash(clean/f) for f in outputs}
        for f in outputs:
            if hashes[str(f)] != file_hash(ROOT/f):
                raise ValueError(f"Isolated regeneration differs: {f}")
        audit = load(clean/"results/studies"/study/"reconciliation.json")
        if audit["table_sha256"] != file_hash(out/"table.csv"):
            raise ValueError("Portable reconciliation used a different results table")
        save(out/"portable-rebuild.json", {
            "source_commit":head, "source":"git archive of main, excluding paper PDF, figure and generated directories",
            "raw_wav_cache_present":(clean/"data/audio").exists(), "local_training_checkpoints_present":(clean/"runs/study").exists(),
            "table_from_per_target_forecasts":audit, "identical_rebuilt_artifacts":hashes,
        })
        print(f"Portable main archive reproduced {len(outputs)} files and reconciled all eight rows.")


if __name__=="__main__":
    main()
