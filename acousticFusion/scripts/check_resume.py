"""Verify interrupted diffusion training against an uninterrupted CUDA fit on artificial observations."""
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from fusion import train
from fusion.sampling import generator_for
from fusion.storage import RESULTS, RUN, save, tensor_load
from plan.fusion_kernels import require_ada


class InterruptedAtCheckpoint(Exception):
    pass


def main():
    device = require_ada()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = generator_for("resume-fixture")
    def fixture(tag):
        n = 24
        ids = {"ids": [f"{tag}-{i}" for i in range(n)]}
        x = torch.randn((n, 7), device=device, generator=generator)
        y = x[:, :2] + .1*torch.randn((n, 2), device=device, generator=generator)
        anchor = torch.zeros_like(y).expand(3, 2, n, 2)
        fields = (x.expand(3, 2, n, 7), anchor, torch.ones_like(anchor), anchor)
        weights = torch.full((n,), 1/n, device=device, dtype=torch.float64)
        return ids, y, fields, weights

    tr, y, X, w = fixture("train")
    va, yv, Xv, wv = fixture("validation")
    arguments = ("diffusion", 17, 32, tr, y, va, yv, {"threshold": y[0]}, (X, Xv), w, wv)
    original_save = train.tensor_save
    def interrupt_after_save(path, value):
        original_save(path, value)
        if path.name == "last.pt" and value["epoch"] == 2:
            raise InterruptedAtCheckpoint

    RUN.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="resume-qa-", dir=RUN) as directory:
        normal = Path(directory)/"uninterrupted"
        restarted = Path(directory)/"restarted"
        train.train_one(normal, *arguments)
        try:
            with patch.object(train, "tensor_save", interrupt_after_save):
                train.train_one(restarted, *arguments)
        except InterruptedAtCheckpoint:
            pass
        else:
            raise AssertionError("The checkpoint interruption was not exercised")
        train.train_one(restarted, *arguments)
        def result(folder):
            return tensor_load(train.fit_path(folder, "diffusion", 17, 32)/"fit.pt", device)
        a, b = result(normal), result(restarted)
        for name in a["model"]:
            torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)
        torch.testing.assert_close(a["validation"], b["validation"], rtol=0, atol=0)
        receipt = {"fixture":"artificial observations on the verified Ada", "family":"diffusion",
                   "interrupted_after_epoch":3, "state_tensors_checked":len(a["model"]),
                   "weight_match":"bitwise", "three_validation_WIS_values":"bitwise",
                   "gpu":torch.cuda.get_device_name(device)}
        save(RESULTS/"preflight/checkpoint-replay.json", receipt)
        print(receipt)


if __name__=="__main__":
    main()
