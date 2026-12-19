"""Interrupt a continuation of the released diffusion optimizer and check its restart on CUDA."""
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from fusion import train
from fusion.design import grouped_weights, precompute
from fusion.storage import tensor_load
from fusion.workspace import RELEASE
from plan.fusion_kernels import require_ada


class StopAfterEpoch(Exception):
    pass


def main():
    device = require_ada()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    arm, seed, setting = "diffusion", 17, 32
    parent_path = train.fit_path(RELEASE, arm, seed, setting)/"last.pt"
    parent = tensor_load(parent_path, device)
    data, y = train.inputs(RELEASE, "train", True)
    val, yv = train.inputs(RELEASE, "validation", True)
    full = tensor_load(RELEASE/"training-state.pt", device)
    folds = tensor_load(RELEASE/"crossfit.pt", device)
    assert folds["ids"] == data["ids"]
    caches = (precompute(data, arm, full, folds["folds"], folds["states"]), precompute(val, arm, full))
    args = (arm, seed, setting, data, y, val, yv, full, caches,
            grouped_weights(data["days"], data["blocks"]), grouped_weights(val["days"], val["blocks"]))
    options = {"start_last": parent_path, "epochs": 2, "patience": parent["stale"] + 3}
    save_checkpoint = train.tensor_save

    def stop(path, state):
        save_checkpoint(path, state)
        if path.name == "last.pt" and state["epoch"] == parent["epoch"] + 1:
            raise StopAfterEpoch

    with tempfile.TemporaryDirectory(prefix="valencia-continuation-") as tmp:
        runs = [Path(tmp)/name for name in ("uninterrupted", "restarted")]
        train.train_one(runs[0], *args, **options)
        try:
            with patch.object(train, "tensor_save", stop):
                train.train_one(runs[1], *args, **options)
        except StopAfterEpoch:
            pass
        else:
            raise AssertionError("The interruption was not exercised")
        train.train_one(runs[1], *args, **options)
        states = [tensor_load(train.fit_path(run, arm, seed, setting)/"last.pt", device) for run in runs]
        for state in states:
            assert state["epoch"] == parent["epoch"] + 2
            assert state["history"][:len(parent["history"])] == parent["history"]
            steps = state["optimizer"]["state"]
            assert all(s["step"].item() > parent["optimizer"]["state"][k]["step"].item() for k, s in steps.items())
        for field in ("model", "best_state", "rng", "cuda_rng", "best", "stale"):
            torch.testing.assert_close(states[0][field], states[1][field], rtol=0, atol=0)
        for key, moments in states[0]["optimizer"]["state"].items():
            torch.testing.assert_close(moments, states[1]["optimizer"]["state"][key], rtol=0, atol=0)
        for row, replay in zip(states[0]["history"], states[1]["history"], strict=True):
            assert row["wis_by_budget"] == replay["wis_by_budget"]
        print(f"Verified two additional epochs, including an interruption, on {torch.cuda.get_device_name(device)}. "
              "Final and best weights, optimizer moments, RNGs, stopping state and validation scores matched exactly.")


if __name__ == "__main__":
    main()
