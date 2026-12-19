"""Byte-exact WAV I/O, GPU signal QC, and partitioned feature/label stores."""
import hashlib
import os
import struct
import time
from contextlib import contextmanager, nullcontext

import torch
from plan.audit_portia_blocks import ARCHIVES, CLASSES, DISTANCES, PRIMARY, read_archives, recording_start
from plan.fusion_kernels import PortiaBands, require_ada
from plan.on_ada import DEVICE_UUID, selected_uuid
from .archive import CACHE, LEDGER
from .cohort import PARTITION, cohort_files, qc_dir
from .storage import DATA, RUN, file_hash, load, save, seal, tensor_save, verified
_PEAKS = []


@contextmanager
def measured(path, name):
    device = require_ada()
    torch.cuda.synchronize()
    if _PEAKS:
        _PEAKS[-1][0] = max(_PEAKS[-1][0], torch.cuda.max_memory_allocated(device))
        _PEAKS[-1][1] = max(_PEAKS[-1][1], torch.cuda.max_memory_reserved(device))
    torch.cuda.reset_peak_memory_stats(device)
    nested_peak = [0, 0]
    _PEAKS.append(nested_peak)
    wall = time.monotonic()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    try:
        yield
    finally:
        _PEAKS.pop()
        nested_peak[0] = max(nested_peak[0], torch.cuda.max_memory_allocated(device))
        nested_peak[1] = max(nested_peak[1], torch.cuda.max_memory_reserved(device))
        if _PEAKS:
            for i in range(2):
                _PEAKS[-1][i] = max(_PEAKS[-1][i], nested_peak[i])
    end.record()
    torch.cuda.synchronize()
    save(path, {"stage": name, "gpu": torch.cuda.get_device_name(device), "uuid": selected_uuid(),
                "connection": "Thunderbolt eGPU" if selected_uuid() == DEVICE_UUID else "unspecified", "torch": str(torch.__version__), "cuda": torch.version.cuda,
                "wall_seconds": time.monotonic() - wall, "cuda_ms": start.elapsed_time(end),
                "peak_allocated_bytes": nested_peak[0], "peak_reserved_bytes": nested_peak[1]})


def wav_content(raw):
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE" or len(raw) < 44:
        raise ValueError("invalid_riff")
    if struct.unpack_from("<I", raw, 4)[0] + 8 != len(raw):
        raise ValueError("riff_size_mismatch")
    fmt = data = None
    cursor = 12
    while cursor + 8 <= len(raw):
        tag, size = struct.unpack_from("<4sI", raw, cursor)
        cursor += 8
        if cursor + size > len(raw):
            raise ValueError("incomplete_chunk")
        if tag == b"fmt ":
            if fmt is not None:
                raise ValueError("duplicate_format")
            fmt = raw[cursor:cursor + size]
        if tag == b"data":
            if data is not None:
                raise ValueError("duplicate_data")
            data = raw[cursor:cursor + size]
        cursor += size + size % 2
    if fmt is None or len(fmt) < 16 or data is None:
        raise ValueError("missing_fmt_or_data")
    format_id, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", fmt)
    valid = bits
    if format_id == 65534:
        if len(fmt) < 40 or struct.unpack_from("<H", fmt, 16)[0] < 22 or fmt[24:40] != bytes.fromhex("0100000000001000800000aa00389b71"):
            raise ValueError("non_pcm_extensible")
        valid = struct.unpack_from("<H", fmt, 18)[0] or bits
    elif format_id != 1:
        raise ValueError("non_integer_pcm")
    if (channels, rate) != (4, 32000) or bits not in (16, 24, 32) or not 1 <= valid <= bits:
        raise ValueError("unsupported_format")
    if align != 4 * bits // 8 or byte_rate != rate * align or len(data) != 96000 * align:
        raise ValueError("wrong_frame_count_or_alignment")
    return data, bits, valid


def channel_zero(data, bits, device):
    # CPU view is used only as the byte-transfer buffer. Decode is performed on CUDA.
    raw = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device).view(-1, 4, bits // 8)[:, 0]
    value = raw[:, 0].to(torch.int32)
    for index in range(1, bits // 8):
        value = value | (raw[:, index].to(torch.int32) << (8 * index))
    return (value << (32 - bits)).contiguous()


def signal_qc():
    device, folder = require_ada(), qc_dir()
    inventory = load(LEDGER / "inventory.json")
    from plan.fusion_kernels import self_test
    self_test()
    report = {}
    with measured(folder / "hardware.json", "signal-qc"):
        for name, receipt in inventory.items():
            path = folder / "members" / (name + ".json")
            if verified(path):
                report[name] = load(path)
                continue
            if receipt["status"] != "verified_bytes":
                row = {"status": receipt["status"]}
            else:
                raw = (CACHE / name).read_bytes()
                if hashlib.sha256(raw).hexdigest() != receipt["sha256"]:
                    raise ValueError(f"Bad cache checksum: {name}. Rerun acquire.")
                try:
                    data, bits, valid = wav_content(raw)
                    pcm = channel_zero(data, bits, device)
                    if valid < bits and (pcm & ((1 << (32 - valid)) - 1)).any().item():
                        raise ValueError("nonzero_padding_bits")
                    canonical = pcm.cpu().numpy().astype("<i4", copy=False).tobytes()
                    signal = pcm.double() / 2**31
                    clipped = (pcm == -2**31) | (pcm == (2**31 - (1 << (32 - valid))))
                    row = {"status": "ok", "bits": bits, "valid_bits": valid, "channels": 4, "frames": 96000,
                           "sample_rate": 32000, "channel0_sha256": hashlib.sha256(canonical).hexdigest(),
                           "silent": not pcm.any().item(), "clipped_samples": int(clipped.sum().item()),
                           "rms_dbfs": float(10 * signal.square().mean().clamp_min(1e-12).log10().item())}
                except (ValueError, struct.error) as error:
                    row = {"status": str(error)}
            save(path, row)
            seal(path)
            report[name] = row
    # Descriptive flags only. Biological/physical source and deployed gain are unknown.
    from collections import defaultdict
    grouped = defaultdict(list)
    for name, row in report.items():
        if row["status"] == "ok":
            grouped[name[:8]].append(row)
    daily = {}
    for day, rows in sorted(grouped.items()):
        rms = torch.tensor([r["rms_dbfs"] for r in rows], device=device, dtype=torch.float64)
        median = rms.median()
        mad = (rms - median).abs().median()
        low = rms < median - 6 * 1.4826 * mad.clamp_min(.5)
        for row, flag in zip(rows, low.tolist()):
            row["low_relative_to_daily_floor"] = flag
        daily[day] = {"median_rms_dbfs": median.item(),"mad_db": mad.item(),"low_flags": int(low.sum().item()),
                      "clips_with_rail_sample": int(torch.tensor([r["clipped_samples"] for r in rows], device=device).gt(0).sum().item()),
                      "digital_silence": int(torch.tensor([r["silent"] for r in rows], device=device).sum().item())}
    if daily:
        medians = torch.tensor([r["median_rms_dbfs"] for r in daily.values()], device=device)
        for row,flag in zip(daily.values(),((medians-medians.median()).abs()>=6).tolist()):
            row["day_level_shift_at_least_6_db"] = flag
    save(folder / "day-flags.json", daily)
    save(folder / "qc.json", report)
    seal(folder / "qc.json")


def features():
    device = require_ada()
    cohort, work = cohort_files()
    bands = PortiaBands()
    inventory = load(LEDGER / "inventory.json")
    pool, _ = read_archives(DATA, False, [PRIMARY])
    for partition in ("train", "validation", "test"):
        folder = work / "features" / partition
        if all(verified(folder / (name + ".pt")) for name in ("inputs", "labels")):
            continue
        blocks = [b for b in cohort["blocks"] if PARTITION[b["day"]] == partition]
        if not blocks:
            raise ValueError(f"No surviving blocks in {partition}")
        folder.mkdir(parents=True, exist_ok=True)
        with measured(folder / "hardware.json", "features-" + partition):
            levels = {}
            names = [name for b in blocks for name in b["context_ids"] + b["target_ids"]]
            for start in range(0, len(names), 16):
                group = names[start:start + 16]
                signals = []
                for name in group:
                    raw = (CACHE / name).read_bytes()
                    if hashlib.sha256(raw).hexdigest() != inventory[name]["sha256"]:
                        raise ValueError(f"Waveform changed after QC: {name}")
                    data, bits, _ = wav_content(raw)
                    signals.append(channel_zero(data, bits, device))
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA]) if start == 0 else nullcontext() as trace:
                    outcome = bands(torch.stack(signals).double() / 2**31)
                    torch.cuda.synchronize()
                if start == 0:
                    trace.export_chrome_trace(str(folder / "feature-trace.json"))
                levels.update(zip(group, outcome.unbind()))
            ids, stamps, days, times, panels, histories, labels, ranks = [], [], [], [], [], [], [], []
            for block in blocks:
                early = block["context_ids"]
                for target in block["target_ids"]:
                    panel = []
                    for name in [*early, target]:
                        row = pool[name][0][1]
                        panel.append([float(row["n_vessels"]), *[float(row[k]) if row[k] else float("nan") for k in DISTANCES],
                                      *[float(row[k]) for k in CLASSES]])
                    panels.append(panel)
                    times.append([recording_start(n) for n in [*early, target]])
                    ids.append(target)
                    stamps.append(block["block_start_utc"])
                    days.append(block["day"])
                    ranks.append([cohort["orders"][stamps[-1]][str(seed)] for seed in (17, 29, 43, 71)])
                    histories.append(torch.stack([levels[n] for n in early]))
                    labels.append(levels[target])
            input_data = {"ids": ids, "blocks": stamps, "days": days,
                          "times": torch.tensor(times, device=device, dtype=torch.int64),
                          "panels": torch.tensor(panels, device=device, dtype=torch.float32),
                          "orders": torch.tensor(ranks, device=device), "levels": torch.stack(histories).float()}
            tensor_save(folder / "inputs.pt", input_data)
            tensor_save(folder / "labels.pt", {"ids": ids, "levels": torch.stack(labels).float()})
