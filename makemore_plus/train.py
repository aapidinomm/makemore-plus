"""Small training loop utilities."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from makemore_plus.data import Dataset
from makemore_plus.mlp import MakemoreMLP


@dataclass(frozen=True)
class TrainingConfig:
    max_steps: int = 20_000
    batch_size: int = 32
    learning_rate: float = 0.1
    decay_step: int = 10_000
    decay_learning_rate: float = 0.01
    seed: int = 2147483647


def train_model(
    model: MakemoreMLP,
    dataset: Dataset,
    config: TrainingConfig = TrainingConfig(),
    log_every: int = 1_000,
) -> list[float]:
    for p in model.parameters():
        p.requires_grad = True

    generator = torch.Generator().manual_seed(config.seed)
    losses: list[float] = []

    for step in range(config.max_steps):
        xb, yb = dataset.batches(config.batch_size, generator=generator)
        loss = model.loss(xb, yb)
        model.zero_grad()
        loss.backward()

        lr = config.learning_rate if step < config.decay_step else config.decay_learning_rate
        for p in model.parameters():
            p.data += -lr * p.grad

        if step % log_every == 0 or step == config.max_steps - 1:
            losses.append(float(loss.item()))

    return losses


@torch.no_grad()
def evaluate_loss(model: MakemoreMLP, dataset: Dataset) -> float:
    was_training = any(getattr(layer, "training", False) for layer in model.net.layers)
    model.eval()
    loss = model.loss(dataset.x, dataset.y).item()
    if was_training:
        model.train()
    return float(loss)
