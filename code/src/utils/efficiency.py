"""Parameter counts, checkpoint size, and latency profiling."""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "total_params_m": float(total) / 1e6,
        "trainable_params_m": float(trainable) / 1e6,
    }


def checkpoint_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024) if path.exists() else 0.0


def _make_dummy(mode: str, full_size: int, roi_size: int, batch: int, device: torch.device):
    if mode == "dual":
        return (
            torch.randn(batch, 3, full_size, full_size, device=device),
            torch.randn(batch, 3, roi_size, roi_size, device=device),
        )
    if mode == "full":
        return torch.randn(batch, 3, full_size, full_size, device=device)
    return torch.randn(batch, 3, roi_size, roi_size, device=device)


def _forward(model: nn.Module, x) -> torch.Tensor:
    if isinstance(x, (tuple, list)):
        return model(x[0], x[1])
    return model(x)


@torch.no_grad()
def measure_latency(
    model: nn.Module,
    *,
    mode: str,
    full_size: int,
    roi_size: int,
    device: torch.device,
    batch_size: int = 1,
    warmup: int = 5,
    iters: int = 20,
) -> dict:
    model.eval()
    dummy = _make_dummy(mode, full_size, roi_size, batch_size, device)
    for _ in range(warmup):
        _forward(model, dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _forward(model, dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    per_image_ms = (elapsed / iters / batch_size) * 1000.0
    throughput = (batch_size * iters) / max(elapsed, 1e-12)
    return {
        "inference_latency_ms_per_image": float(per_image_ms),
        "throughput_img_per_s": float(throughput),
        "latency_batch_size": int(batch_size),
        "latency_iters": int(iters),
        "latency_device": str(device),
    }


def measure_flops_m(
    model: nn.Module,
    *,
    mode: str,
    full_size: int,
    roi_size: int,
    device: torch.device,
) -> float | None:
    try:
        from thop import profile
    except Exception:
        return None
    try:
        model.eval()
        dummy = _make_dummy(mode, full_size, roi_size, 1, device)
        if isinstance(dummy, tuple):
            macs, _ = profile(model, inputs=dummy, verbose=False)
        else:
            macs, _ = profile(model, inputs=(dummy,), verbose=False)
        return float(macs) / 1e6
    except Exception:
        return None


def build_efficiency_profile(
    model: nn.Module,
    *,
    config_id: str,
    mode: str,
    full_size: int,
    roi_size: int,
    device: torch.device,
    checkpoint_path: Path | None = None,
    batch_size: int = 1,
) -> dict:
    profile = {
        "config_id": config_id,
        "mode": mode,
        "full_size": int(full_size),
        "roi_size": int(roi_size),
    }
    profile.update(count_parameters(model))
    profile.update(
        measure_latency(
            model,
            mode=mode,
            full_size=full_size,
            roi_size=roi_size,
            device=device,
            batch_size=batch_size,
        )
    )
    flops = measure_flops_m(
        model, mode=mode, full_size=full_size, roi_size=roi_size, device=device
    )
    if flops is not None:
        profile["flops_m"] = flops
    if checkpoint_path is not None and checkpoint_path.exists():
        profile["checkpoint_size_mb"] = float(checkpoint_size_mb(checkpoint_path))
    return profile
