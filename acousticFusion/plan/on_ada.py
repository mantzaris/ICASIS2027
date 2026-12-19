"""Run a Python study stage after verifying the selected physical NVIDIA GPU."""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


DEVICE_UUID = "GPU-10d1f16f-9e79-08bb-b2ba-3353c04422cf"
DEVICE_NAME = "NVIDIA RTX 5000 Ada Generation"


def selected_uuid():
    """Use the study workstation unless the caller explicitly selects a physical GPU."""
    return os.environ.get("ACOUSTIC_FUSION_GPU", DEVICE_UUID)


def check_device():
    selected = selected_uuid()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = selected
    fields = "name,uuid,memory.total,driver_version,pci.bus_id"
    result = subprocess.run(
        ["nvidia-smi", "-i", selected, "--query-gpu=" + fields,
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=20,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"nvidia-smi cannot access the selected GPU ({selected}). {detail}")
    rows = list(csv.reader(result.stdout.strip().splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 5:
        raise RuntimeError("Expected exactly one NVIDIA device record from nvidia-smi.")
    name, uuid, memory_mib, driver, bus = (value.strip() for value in rows[0])
    if uuid != selected or (uuid == DEVICE_UUID and name != DEVICE_NAME):
        raise RuntimeError(f"Unexpected physical GPU: {name} ({uuid}).")
    if uuid == DEVICE_UUID and not 30 * 1024 <= int(memory_mib) <= 33 * 1024:
        raise RuntimeError(f"Unexpected physical memory size: {memory_mib} MiB.")

    import torch

    if not torch.version.cuda or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA-enabled PyTorch must see exactly one usable GPU.")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    if props.name != name or f"GPU-{props.uuid}" != uuid:
        raise RuntimeError(f"PyTorch selected an unexpected device: {props}.")
    if uuid == DEVICE_UUID and not 30 * 2**30 <= props.total_memory <= 33 * 2**30:
        raise RuntimeError(f"Unexpected CUDA-visible memory on the original Ada: {props.total_memory} bytes.")
    # All numerical arrays, including the probe inputs, are created on the selected GPU.
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    indices = torch.arange(1024, device=device, dtype=torch.float32)
    tone = (2 * torch.pi * 32 * indices / 1024).sin()
    peak_bin = torch.fft.rfft(tone).abs().argmax()
    matrix = torch.eye(128, device=device, requires_grad=True)
    loss = (matrix @ matrix).square().sum()
    loss.backward()
    torch.cuda.synchronize(device)
    if peak_bin.item() != 32 or loss.item() != 128 or matrix.grad is None:
        raise RuntimeError("CUDA FFT or matrix/backward probe failed.")
    if not matrix.grad.is_cuda or not torch.allclose(matrix.grad, 4 * matrix.detach()):
        raise RuntimeError("CUDA matrix gradient failed its analytical check.")
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "result": "passed_device_probe",
        "model": name, "uuid": uuid, "pci_bus": bus,
        "nvidia_smi_memory_mib": int(memory_mib),
        "torch_visible_memory_bytes": props.total_memory,
        "driver": driver, "python": sys.executable, "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda, "logical_device": str(device),
        "fft_peak_bin": peak_bin.item(), "gradient_check": "passed",
        "probe_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "probe_seconds": round(time.perf_counter() - started, 5),
    }


def save_receipt(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(payload + "\n")
            output.flush()
            os.fsync(output.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="only run the CUDA device probe")
    parser.add_argument("--receipt", type=Path, help="save a successful preflight JSON receipt")
    parser.add_argument("script", nargs="?", type=Path, help="study stage to run on this GPU")
    parser.add_argument("stage_arguments", nargs=argparse.REMAINDER, help="arguments for that stage")
    args = parser.parse_args()
    if args.check == (args.script is not None):
        parser.error("choose either --check or a study script path")
    if args.script is not None and not args.script.is_file():
        parser.error(f"cannot find study script {args.script}")
    try:
        receipt = check_device()
        payload = json.dumps(receipt, sort_keys=True)
        if args.receipt:
            save_receipt(args.receipt, payload)
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"CUDA preflight failed: {error}", file=sys.stderr)
        return 2
    print(payload, file=sys.stderr, flush=True)
    if args.script is not None:
        # Replace this process so the stage owns its CUDA context and peak-memory counters.
        # The UUID selection survives exec. Stage code must explicitly place its work on CUDA.
        os.execv(sys.executable, [sys.executable, str(args.script), *args.stage_arguments])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
