"""Atomic local study files. All experimental tensors belong on the selected GPU."""
import contextlib
import hashlib
import json
import os
import tempfile
from pathlib import Path

from .workspace import ENVIRONMENT, ROOT, output_directory

EXPERIMENT = None
OUTPUT = ROOT
if ENVIRONMENT in os.environ:
    OUTPUT = output_directory(os.environ[ENVIRONMENT])
    config_file = OUTPUT / "experiment.json"
    if not config_file.is_file():
        raise ValueError(f"Initialize {OUTPUT} with scripts/experiment.py first")
    EXPERIMENT = json.loads(config_file.read_text())
    if EXPERIMENT.get("schema") != 1:
        raise ValueError("Unrecognized experiment configuration")
RUN = OUTPUT / "runs"
DATA = ROOT / "data"
RESULTS = OUTPUT / "results"
CANDIDATES = ROOT / "plan/cross_task_blocks.jsonl"
BUDGETS = (1, 2, 4)
MASKS = (17, 29, 43, 71)
SEEDS = (17, 29, 43)
PUBLISHED_ARMS = ("persistence", "audio_flow", "ais_flow", "direct", "student", "fused_flow",
        "unadjusted_flow", "diffusion")


ARMS = PUBLISHED_ARMS
EXTRA_ARM = EXPERIMENT["arm"] if EXPERIMENT else None
if EXTRA_ARM:
    ARMS = (*ARMS, EXTRA_ARM["name"])


def source_arm(arm):
    return EXTRA_ARM["base"] if EXTRA_ARM and arm == EXTRA_ARM["name"] else arm


def digest(content):
    return hashlib.sha256(content).hexdigest()


def file_hash(path, algorithm="sha256"):
    result = hashlib.new(algorithm)
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def key(*values):
    return digest("|".join(map(str, values)).encode("ascii"))


def load(path):
    return json.loads(Path(path).read_text())


@contextlib.contextmanager
def temporary_target(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".partial")
    os.close(fd)
    temporary = Path(name)
    try:
        yield temporary
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_bytes(path, content):
    with temporary_target(path) as temporary:
        temporary.write_bytes(content)


def save(path, value):
    save_bytes(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def code_hash():
    files = sorted((ROOT / "fusion").glob("*.py"))
    files += [ROOT / "scripts/study.py", ROOT / "plan/on_ada.py", ROOT / "plan/fusion_kernels.py",
              ROOT / "plan/audit_portia_blocks.py"]
    return key(*(file_hash(path) for path in files))


def source_hash(*names):
    return key(*(key(name, file_hash(ROOT / name)) for name in sorted(names)))


def prediction_dir(work):
    # Locks include the chosen weights, seeds and exact training thresholds.
    return work / "predictions" / key(source_hash("fusion/forecast.py"), file_hash(work / "lock.json"))[:20]


def seal(path):
    save(Path(str(path) + ".sha256"), {"sha256": file_hash(path)})


def verified(path):
    path = Path(path)
    receipt = Path(str(path) + ".sha256")
    return path.is_file() and receipt.is_file() and load(receipt)["sha256"] == file_hash(path)


def tensor_save(path, value):
    import torch
    with temporary_target(path) as temporary:
        with temporary.open("wb") as output:
            torch.save(value, output)
    seal(path)


def tensor_load(path, device):
    import torch
    if not verified(path):
        raise ValueError(f"Missing or changed checkpoint: {path}")
    return torch.load(path, map_location=device, weights_only=True)


def candidates():
    return [json.loads(line) for line in CANDIDATES.read_text().splitlines()]


def selected_ids():
    return sorted({name for block in candidates() for name in block["context_ids"] + block["target_ids"]})
