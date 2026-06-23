"""Diagnostics for activations and gradients."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TensorStats:
    mean: float
    std: float
    saturation: float | None = None


def activation_stats(tensor: torch.Tensor, saturation_threshold: float = 0.97) -> TensorStats:
    saturation = None
    if tensor.ndim > 0:
        saturation = float((tensor.abs() > saturation_threshold).float().mean().item())
    return TensorStats(
        mean=float(tensor.mean().item()),
        std=float(tensor.std().item()),
        saturation=saturation,
    )


def gradient_stats(parameters: list[torch.Tensor]) -> list[TensorStats]:
    stats: list[TensorStats] = []
    for p in parameters:
        if p.grad is None:
            continue
        stats.append(TensorStats(mean=float(p.grad.mean().item()), std=float(p.grad.std().item())))
    return stats
