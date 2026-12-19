"""Collect compact provenance and actual CUDA profiler evidence without loading model weights."""
from collections import Counter

from .cohort import cohort_files
from .storage import RESULTS, RUN, file_hash, load, prediction_dir, save


def collect_receipts():
    cohort, work = cohort_files()
    out = RESULTS / "studies" / work.name
    profiles = {}
    for trace in sorted(work.rglob("*-trace.json")):
        events = load(trace)["traceEvents"]
        kernels = Counter(event.get("name", "unnamed") for event in events if event.get("cat") == "kernel")
        if not kernels:
            raise ValueError(f"The profiler recorded no CUDA kernels in {trace}")
        profiles[str(trace.relative_to(work))] = {
            "cuda_kernel_events": sum(kernels.values()), "distinct_kernel_names": len(kernels),
            "three_most_frequent": kernels.most_common(3), "local_trace_sha256": file_hash(trace),
        }
    expected = [work/"features"/part/"feature-trace.json" for part in ("train","validation","test")]
    expected += [path.parent/"fit-trace.json" for path in sorted((work/"fits").glob("*/hardware-fit.json"))]
    if any(str(path.relative_to(work)) not in profiles for path in expected):
        raise ValueError("Missing a feature or model-family CUDA trace")
    save(out/"kernel-profiles.json", profiles)
    epochs = {p.parent.name:load(p) for p in sorted((work/"fits").glob("*/epochs.json"))}
    save(out/"optimization-epochs.json", epochs)
    hardware = {p.stem:load(p) for p in sorted((RUN/"hardware").glob("*.json"))}
    stages = ("signal-qc", "features", "fit", "predict", "score", "reconcile")
    if any(s not in hardware for s in stages):
        raise ValueError("Missing GPU-stage timing receipt")
    save(out/"execution.json", {
        "gpu": hardware["fit"]["gpu"], "uuid": hardware["fit"]["uuid"], "connection": hardware["fit"]["connection"],
        "torch": hardware["fit"]["torch"], "cuda": hardware["fit"]["cuda"], "stages": hardware,
        "sum_scientific_stage_wall_seconds": sum(hardware[s]["wall_seconds"] for s in stages),
        "peak_torch_allocated_bytes": max(hardware[s]["peak_allocated_bytes"] for s in stages),
        "peak_torch_reserved_bytes": max(hardware[s]["peak_reserved_bytes"] for s in stages),
        "peak_definition": "Highest PyTorch CUDA allocation on this device in one scientific stage. "
                           "Reserved memory includes the CUDA caching allocator.",
        "elapsed_definition": "Synchronized wall time per stage, including its I/O. The sum includes "
                              "one score and reconciliation pass. Network acquisition and TeX are outside it.",
        "numerical_checks": load(prediction_dir(work)/"checks.json"),
    })
