"""Verify stage-specific products before reusing their original measurement receipts."""
from .cohort import cohort_files, qc_dir
from .storage import RUN, file_hash, load, prediction_dir, save, seal, verified


def stage_products(stage):
    if stage == "signal-qc":
        directory = qc_dir()
        return directory/"stage-timing.json", [directory/"qc.json"]
    if stage not in ("features","fit","predict"):
        return None, []
    _, work = cohort_files()
    if stage == "features":
        products = [work/"features"/part/(role+".pt") for part in ("train","validation","test")
                    for role in ("inputs","labels")]
        return work/"features/stage-timing.json", products
    if stage == "fit":
        lock_path = work/"lock.json"
        products = [lock_path]
        if verified(lock_path):
            from .train import fit_path
            lock = load(lock_path)
            for name, expected in lock["state_sha256"].items():
                path = work/name
                if not verified(path) or file_hash(path) != expected:
                    return work/"fits/stage-timing.json", []
                products.append(path)
            for arm, setting in lock["settings"].items():
                for seed in lock["seeds"]:
                    path = fit_path(work,arm,seed,setting)/"fit.pt"
                    if not verified(path) or file_hash(path) != lock["fit_sha256"][f"{arm}-{seed}"]:
                        return work/"fits/stage-timing.json", []
                    products.append(path)
        return work/"fits/stage-timing.json", products
    from .forecast import jobs, pred_file
    directory = prediction_dir(work)
    return directory/"stage-timing.json", [directory/"checks.json", *[pred_file(work,j) for j in jobs()]]


def reuse_timing(path, products, stage):
    if path is None or not verified(path) or not products or not all(verified(p) for p in products):
        return False
    # A legitimate regeneration of a sealed product also invalidates the old stage receipt.
    cached = load(path)
    if cached["product_sha256"] != {str(p.relative_to(RUN)):file_hash(p) for p in products}:
        return False
    save(RUN/"hardware"/(stage+".json"), cached["timing"])
    return True


def record_timing(stage):
    path, products = stage_products(stage)
    if path is None:
        return
    if not products or not all(verified(p) for p in products):
        raise ValueError(f"The {stage} stage did not produce its verified products")
    save(path, {"timing":load(RUN/"hardware"/(stage+".json")),
                "product_sha256":{str(p.relative_to(RUN)):file_hash(p) for p in products}})
    seal(path)
