"""Isolated output locations and immutable inputs for collaborator experiments."""
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_ID = "865a9d51bcc0a7ad0f33"
PUBLISHED = ROOT / "results/studies" / PUBLISHED_ID
RELEASE = PUBLISHED / "pretrained"
ENVIRONMENT = "ACOUSTIC_FUSION_EXPERIMENT"


def output_directory(value):
    path = Path(value).expanduser().resolve()
    allowed = ROOT / "experiments"
    if path in ROOT.parents or (path.is_relative_to(ROOT.parent)
                                and (path == allowed or not path.is_relative_to(allowed))):
        raise ValueError(f"Use a directory outside the checkout or a named directory under {allowed}")
    return path


def initialize(path, *, raw=False, arm=None, model_file=None):
    """Build in a temporary sibling and expose the workspace only when complete."""
    from .storage import PUBLISHED_ARMS, code_hash, file_hash, key, load, save, seal

    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Output directory is already in use: {path}. Run stages there or initialize a new directory.")
    if arm and (not re.fullmatch(r"[a-z][a-z0-9_]*", arm["name"]) or arm["name"] in PUBLISHED_ARMS):
        raise ValueError("Choose a new arm name using lowercase letters, digits and underscores")
    if raw and arm and arm["start"] != "scratch":
        raise ValueError("Use the released input design to continue archived optimizers or fine-tune archived weights.")
    if model_file:
        arm["module_sha256"] = file_hash(model_file)
    provenance = load(PUBLISHED / "provenance.json")
    lock_file = PUBLISHED / "validation-lock.json"
    frozen = ROOT / "results/cohort/frozen.json"
    if file_hash(lock_file) != provenance["settings_sha256"] or file_hash(frozen) != provenance["cohort_sha256"]:
        raise ValueError("The published cohort or validation lock differs from its provenance")
    config = {"schema": 1, "source": "wav" if raw else "release", "published_study": PUBLISHED_ID,
              "cohort_sha256": file_hash(frozen), "validation_lock_sha256": file_hash(lock_file),
              "release_manifest_sha256": file_hash(RELEASE/"SHA256SUMS"), "code_sha256": code_hash(), "arm": arm}
    config["study"] = key(json.dumps(config, sort_keys=True))[:20]
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".valencia-init-", dir=path.parent) as staging:
        dest = Path(staging) / "workspace"
        dest.mkdir()
        if model_file:
            shutil.copyfile(model_file, dest/"architecture.py")
            if file_hash(dest/"architecture.py") != arm["module_sha256"]:
                raise ValueError("Architecture source changed during initialization")
        if not raw:
            work = dest/"runs/study"/config["study"]
            for line in (RELEASE/"SHA256SUMS").read_text().splitlines():
                expected, name = line.split("  ", 1)
                source = RELEASE/name
                if file_hash(source) != expected or load(Path(str(source)+".sha256"))["sha256"] != expected:
                    raise ValueError(f"Released tensor differs from its checksum: {name}")
                target = work/name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                shutil.copyfile(str(source)+".sha256", str(target)+".sha256")
            for name in ("cohort", "audit"):
                shutil.copytree(ROOT/"results"/name, dest/"results"/name)
            if not arm:
                shutil.copyfile(lock_file, work/"lock.json")
                seal(work/"lock.json")
                # These published exports also support figures and reconciliation without prediction.
                shutil.copytree(PUBLISHED, dest/"results/studies"/PUBLISHED_ID,
                                ignore=shutil.ignore_patterns("pretrained"))
                save(dest/"results/current.json", {"study": PUBLISHED_ID})
        save(dest/"experiment.json", config)
        seal(dest/"experiment.json")
        os.rename(dest, path)
    return config


def check_workspace(stage):
    from .storage import EXPERIMENT, OUTPUT, code_hash, file_hash, verified
    if not EXPERIMENT:
        raise ValueError("Select an experiment output directory")
    if not verified(OUTPUT/"experiment.json"):
        raise ValueError("The saved experiment configuration has changed")
    if stage not in ("render", "reconcile", "status") and EXPERIMENT["code_sha256"] != code_hash():
        raise ValueError("Study code changed since initialization. Use a new directory for changed training or prediction code.")
    arm = EXPERIMENT["arm"]
    if arm and arm.get("module_sha256") and file_hash(OUTPUT/"architecture.py") != arm["module_sha256"]:
        raise ValueError("The registered architecture changed. Start a new experiment directory.")
