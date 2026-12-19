"""Fit one additional arm on the released design, leaving all eight comparisons available."""

import torch
from plan.fusion_kernels import require_ada
from .cohort import cohort_files
from .design import grouped_weights, precompute
from .models import model
from .storage import (EXPERIMENT, EXTRA_ARM, SEEDS, file_hash, load, save, seal,
                      tensor_load)
from .train import candidate_settings, fit_path, inputs, train_one, validate
from .workspace import PUBLISHED


def fit_extension():
    device = require_ada()
    _, work = cohort_files()
    config = EXTRA_ARM
    name, base = config["name"], config["base"]
    lock_path = PUBLISHED / "validation-lock.json"
    if file_hash(lock_path) != EXPERIMENT["validation_lock_sha256"]:
        raise ValueError("The published validation lock changed")
    lock = load(lock_path)
    full = tensor_load(work/"training-state.pt", device)
    training, y = inputs(work, "train", True)
    validation, yv = inputs(work, "validation", True)
    folds = tensor_load(work/"crossfit.pt", device)
    if folds["ids"] != training["ids"]:
        raise ValueError("Cross-fitting rows do not match the training inputs")
    train_design = precompute(training, name, full, folds["folds"], folds["states"])
    val_design = precompute(validation, name, full)
    weights = grouped_weights(training["days"], training["blocks"])
    vweights = grouped_weights(validation["days"], validation["blocks"])
    start = config["start"]

    def fit(seed, setting):
        parent = fit_path(work, base, seed, setting)
        return train_one(work, name, seed, setting, training, y, validation, yv, full,
                         (train_design, val_design), weights, vweights,
                         start_last=parent/"last.pt" if start == "last" else None,
                         start_best=parent/"fit.pt" if start == "best" else None,
                         epochs=config["epochs"], patience=config["patience"],
                         learning_rate=config["learning_rate"])

    if start == "scratch":
        # The four reference flow arms shared a width picked across their validation scores.
        # A new independent architecture gets its own seed-17 validation sweep.
        options = candidate_settings(name)
        trials = {setting: fit(17, setting) for setting in options}
        chosen = min(options, key=lambda s: (trials[s].mean().item(), s))
        for setting, scores in trials.items():
            lock["tuning_wis_by_budget"][f"{name}-{setting}"] = scores.tolist()
    else:
        chosen = lock["settings"][base]
    final = [fit(seed, chosen) for seed in SEEDS]
    lock["settings"][name] = chosen
    lock["validation_wis"][name] = torch.stack(final).mean(0).tolist()
    for seed in SEEDS:
        selected = fit_path(work, name, seed, chosen)/"fit.pt"
        lock["fit_sha256"][f"{name}-{seed}"] = file_hash(selected)
    primary = tensor_load(fit_path(work, name, 17, chosen)/"fit.pt", device)
    net = model(name, primary["inputs"], chosen)
    net.load_state_dict(primary["model"])
    hi = validate(net, validation, yv, val_design, vweights, full, 8192, 17)
    lock["validation_mc"][name] = {"wis_4096": final[0].tolist(), "wis_8192": hi.tolist()}
    lock["extension"] = {"arm": config, "source_study": EXPERIMENT["published_study"],
                         "parent_lock_sha256": EXPERIMENT["validation_lock_sha256"],
                         "study_code_sha256": EXPERIMENT["code_sha256"],
                         "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__)}
    save(work/"lock.json", lock)
    seal(work/"lock.json")
