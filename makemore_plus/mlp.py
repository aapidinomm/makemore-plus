"""Embedding MLP model from the makemore MLP and batch-norm lectures."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from makemore_plus.layers import BatchNorm1d, Linear, Sequential, Tanh


class MakemoreMLP:
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        embedding_dim: int = 10,
        hidden_dim: int = 200,
        use_batch_norm: bool = True,
        generator: torch.Generator | None = None,
    ):
        self.block_size = block_size
        self.embedding = torch.randn((vocab_size, embedding_dim), generator=generator)
        layers: list[object] = [
            Linear(block_size * embedding_dim, hidden_dim, bias=not use_batch_norm, generator=generator),
        ]
        if use_batch_norm:
            layers.append(BatchNorm1d(hidden_dim))
        layers.extend(
            [
                Tanh(),
                Linear(hidden_dim, vocab_size, generator=generator),
            ]
        )
        self.net = Sequential(layers)

        with torch.no_grad():
            self.net.layers[-1].weight *= 0.1

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding[x]
        return self.net(emb.view(emb.shape[0], -1))

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self(x), y)

    def parameters(self) -> list[torch.Tensor]:
        return [self.embedding] + self.net.parameters()

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def train(self) -> None:
        self.net.train()

    def eval(self) -> None:
        self.net.eval()
