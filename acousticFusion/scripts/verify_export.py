"""Regenerate the publication tables, figures and paper from a clean main archive."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fusion.storage import RESULTS, RUN, file_hash, load, save
from fusion.paper_text import data_blocks, replace_data


def run(*args, cwd=ROOT):
    subprocess.run(list(map(str, args)), cwd=cwd, check=True)


def standalone_build(manuscript, destination):
    source = (manuscript/"main.tex").read_text()
    graphics = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", source)
    files = ["main.tex", "references.bib", "spie.cls", "spiebib.bst", *dict.fromkeys(graphics)]
    for name in files:
        target = destination/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(manuscript/name, target)
    result = subprocess.run(["latexmk", "-norc", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                            cwd=destination, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError("Standalone LaTeX build failed:\n" + result.stdout[-4000:])
    if file_hash(destination/"main.pdf") != file_hash(manuscript/"main.pdf"):
        raise ValueError("Standalone LaTeX PDF differs from the verified study build")
    return files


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
            "--exclude="+project+"/results/studies/"+study+"/manuscript-data.json")
        clean = dest/project
        master = clean/"manuscript/main.tex"
        source = master.read_text()
        master.write_text(replace_data(source, {name: "" for name in data_blocks(source)}))
        run(sys.executable,"plan/on_ada.py","scripts/study.py","reconcile",cwd=clean)
        run(sys.executable,"scripts/study.py","render",cwd=clean)
        run(sys.executable,"scripts/study.py","paper",cwd=clean)
        manuscript = Path("manuscript")
        dependencies = standalone_build(clean/manuscript, dest/"standalone")
        outputs = [manuscript/"main.tex", manuscript/"main.pdf",
                   Path("results/studies")/study/"manuscript-data.json"]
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
            "source_commit":head, "source":"git archive of main, rebuilding the inline data blocks, figures, render receipt and paper PDF",
            "raw_wav_cache_present":(clean/"data/audio").exists(), "local_training_checkpoints_present":(clean/"runs/study").exists(),
            "table_from_per_target_forecasts":audit, "identical_rebuilt_artifacts":hashes,
            "standalone_latex_inputs":dependencies, "standalone_pdf_sha256":file_hash(dest/"standalone/main.pdf"),
        })
        print(f"Portable archive reproduced {len(outputs)} files and reconciled all eight rows. "
              f"Standalone LaTeX built the same PDF from {len(dependencies)} files.")


if __name__=="__main__":
    main()
