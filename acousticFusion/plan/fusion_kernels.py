"""GPU kernels for equations (1) and (2) of the port-noise experiment.

Run the analytic checks through plan/on_ada.py. The caller supplies full-scale
channel-0 audio and out-of-fold or training-only predictions of the AIS mean.
"""

import argparse
import json
import math
import os

import torch
from torch import nn


def require_ada():
    if __package__:
        from .on_ada import selected_uuid
    else:
        from on_ada import selected_uuid

    if os.environ.get("CUDA_VISIBLE_DEVICES") != selected_uuid():
        raise RuntimeError("Start the study through plan/on_ada.py.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The selected GPU must be the only visible CUDA device.")
    device = torch.device("cuda:0")
    if f"GPU-{torch.cuda.get_device_properties(device).uuid}" != selected_uuid():
        raise RuntimeError("Logical cuda:0 must match the selected physical UUID.")
    return device


class PortiaBands(nn.Module):
    """Channel-0 full-scale [batch, 96000] to relative dB [batch, 2]."""

    def __init__(self):
        super().__init__()
        device = require_ada()
        rate = self.rate = 32000
        taper = torch.hann_window(rate, periodic=True, device=device, dtype=torch.float64)
        bins = torch.fft.rfftfreq(rate, 1.0 / rate, device=device, dtype=torch.float64)
        centers = torch.tensor([10**1.8, 10**2.1], device=device, dtype=torch.float64)
        lower = torch.maximum(bins - 0.5, centers[:, None] * 10**-0.05)
        upper = torch.minimum(bins + 0.5, centers[:, None] * 10**0.05)
        one_sided = torch.full_like(bins, 2)
        one_sided[0] = 1
        one_sided[-1] = 1
        self.register_buffer("window", taper)
        self.register_buffer("integration", (upper - lower).clamp_min(0) * one_sided
                             / (rate * taper.square().sum()))

    def forward(self, signal):
        if signal.device != self.window.device or not signal.is_cuda or not signal.is_floating_point():
            raise ValueError("Expected floating-point samples in full-scale units on the selected GPU.")
        if signal.ndim != 2 or signal.shape[-1] != 3 * self.rate:
            raise ValueError("Expected [batch, 96000] at 32 kHz.")
        frames = signal.to(torch.float64).unfold(-1, self.rate, self.rate // 2)
        centered = frames - frames.mean(dim=-1, keepdim=True)
        spectra = torch.fft.rfft(centered * self.window, dim=-1)
        powers = spectra.abs().square().mean(dim=1) @ self.integration.T
        return 10 * powers.clamp_min(1e-12).log10()


def traffic_adjusted_anchor(earlier_levels, ages_seconds, audio_available,
                            earlier_traffic, target_traffic, earlier_ais_available,
                            target_ais_available, earlier_mean, target_mean, *,
                            traffic_adjustment=True):
    """Return [batch, 2] dB anchors, with four aligned earlier slots per target.

    earlier_levels/earlier_mean: [batch, slots, 2], target_mean: [batch, 2].
    earlier_traffic/target_traffic: [batch, slots, features] / [batch, features].
    ages_seconds and earlier masks: [batch, slots], target mask: [batch].
    Row-missing target_mean must already be the training mean, in dB. Distances
    are standardized/imputed by the caller, with missingness indicators retained.
    """
    inputs = (earlier_levels, ages_seconds, audio_available, earlier_traffic, target_traffic,
              earlier_ais_available, target_ais_available, earlier_mean, target_mean)
    device = earlier_levels.device
    if not earlier_levels.is_cuda or any(value.device != device for value in inputs):
        raise ValueError("All inputs to the anchor must reside on the same CUDA device.")
    pair_available = earlier_ais_available & target_ais_available[:, None]
    if traffic_adjustment:
        difference = (earlier_traffic - target_traffic[:, None, :]).abs().mean(dim=-1)
        distance = torch.where(pair_available, difference, 0.0)
        shift = torch.where(pair_available[..., None], target_mean[:, None, :] - earlier_mean, 0.0)
        adjusted = earlier_levels + shift
        log_weight = -ages_seconds / 240.0 - distance
    else:
        adjusted = earlier_levels
        log_weight = -ages_seconds / 240.0
    weight = torch.where(audio_available, log_weight.exp(), 0.0)
    measured = torch.where(audio_available[..., None], adjusted, 0.0)
    return (target_mean + (weight[..., None] * measured).sum(dim=1)) / (1 + weight.sum(dim=1, keepdim=True))


def self_test():
    device = require_ada()
    bands = PortiaBands()
    time = torch.arange(96000, device=device, dtype=torch.float64) / 32000
    def waveform(hz):
        return 0.1 * (2 * torch.pi * hz * time).sin()
    at_126 = waveform(126)
    inputs = torch.stack((at_126, 2 * at_126, waveform(63), torch.zeros_like(time)))
    levels = bands(inputs)
    expected = 10 * math.log10(0.1**2 / 2)
    checks = [
        (levels[0, 1] - expected).abs() < 0.05,
        (levels[1, 1] - levels[0, 1] - 20 * math.log10(2)).abs() < 0.001,
        (levels[2, 0] - expected).abs() < 0.05,
        (levels[0, 0] < -100) & (levels[2, 1] < -100),
        torch.isclose(levels[3], torch.full_like(levels[3], -120)).all(),
    ]
    # Parseval on one centered, tapered frame with correct endpoint weights.
    frame = at_126[:bands.rate]
    tapered = (frame - frame.mean()) * bands.window
    power = torch.fft.rfft(tapered).abs().square()
    integrated = (power[0] + power[-1] + 2 * power[1:-1].sum()) / bands.rate
    checks.append(torch.isclose(integrated, tapered.square().sum(), rtol=1e-10))
    # A one-unit traffic distance gives a known analytic weight at zero lag.
    y = torch.tensor([[[2., 4.], [float("nan"), float("nan")]]], device=device)
    age = torch.zeros_like(y[..., 0])
    seen = torch.tensor([[True, False]], device=device)
    traffic = torch.zeros((1, 2, 1), device=device)
    current_traffic = torch.ones_like(traffic[:, 0])
    m = seen[:, 0]
    prior_mean = torch.zeros_like(y)
    current_mean = torch.tensor([[10., 12.]], device=device)
    common = (y, age, seen, traffic, current_traffic, seen, m, prior_mean, current_mean)
    adjusted = traffic_adjusted_anchor(*common)
    plain = traffic_adjusted_anchor(*common, traffic_adjustment=False)
    no_audio = traffic_adjusted_anchor(y, age, torch.zeros_like(seen), *common[3:])
    no_ais = traffic_adjusted_anchor(*common[:6], ~m, prior_mean, current_mean)
    paired_weight = math.exp(-1)
    expected_adjusted = current_mean + paired_weight * y[:, 0] / (1 + paired_weight)
    checks.extend((torch.isclose(adjusted, expected_adjusted).all(),
                   torch.isclose(plain, (current_mean + y[:, 0]) / 2).all(),
                   torch.isclose(no_audio, current_mean).all(), torch.isclose(no_ais, plain).all()))
    if not torch.stack(checks).all().item():
        raise RuntimeError("A port-noise CUDA kernel failed its analytical checks.")
    torch.cuda.synchronize()
    print(json.dumps({"study_kernels": "passed", "device": str(device),
                      "tone_126_hz_db": levels[0, 1].item(), "tone_63_hz_db": levels[2, 0].item(),
                      "silence_db": levels[3, 0].item(), "checks": len(checks)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", required=True, action="store_true")
    parser.parse_args()
    self_test()

