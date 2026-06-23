"""Sampling helpers for trained name models."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from makemore_plus.mlp import MakemoreMLP
from makemore_plus.vocab import Vocab


@torch.no_grad()
def sample_names(
    model: MakemoreMLP,
    vocab: Vocab,
    count: int = 20,
    generator: torch.Generator | None = None,
) -> list[str]:
    model.eval()
    names: list[str] = []
    for _ in range(count):
        context = [vocab.special_index] * model.block_size
        chars: list[str] = []
        while True:
            x = torch.tensor([context], dtype=torch.long)
            logits = model(x)
            probs = F.softmax(logits, dim=1)
            ix = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
            if ix == vocab.special_index:
                break
            chars.append(vocab.itos[ix])
            context = context[1:] + [ix]
        names.append("".join(chars))
    return names
