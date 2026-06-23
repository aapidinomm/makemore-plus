"""Dataset creation for character-level language modeling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import torch

from makemore_plus.vocab import Vocab


DEFAULT_NAMES = [
    "emma",
    "olivia",
    "ava",
    "isabella",
    "sophia",
    "mia",
    "charlotte",
    "amelia",
    "harper",
    "evelyn",
    "liam",
    "noah",
    "oliver",
    "elijah",
    "james",
    "william",
    "benjamin",
    "lucas",
    "mason",
    "ethan",
]


@dataclass(frozen=True)
class Dataset:
    x: torch.Tensor
    y: torch.Tensor
    block_size: int
    vocab: Vocab

    def batches(
        self,
        batch_size: int,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ix = torch.randint(0, self.x.shape[0], (batch_size,), generator=generator)
        return self.x[ix], self.y[ix]


def load_names(path: str | Path | None = None) -> list[str]:
    """Load newline-separated names, or return a tiny built-in smoke-test list."""

    if path is None:
        return DEFAULT_NAMES.copy()
    text = Path(path).read_text(encoding="utf-8")
    return [line.strip().lower() for line in text.splitlines() if line.strip()]


def split_names(
    names: list[str],
    train_ratio: float = 0.8,
    dev_ratio: float = 0.1,
    seed: int = 2147483647,
) -> tuple[list[str], list[str], list[str]]:
    """Return train/dev/test splits with deterministic shuffling."""

    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 <= dev_ratio < 1.0:
        raise ValueError("dev_ratio must be between 0 and 1")
    if train_ratio + dev_ratio >= 1.0:
        raise ValueError("train_ratio + dev_ratio must be less than 1")

    shuffled = names.copy()
    random.Random(seed).shuffle(shuffled)
    n1 = int(train_ratio * len(shuffled))
    n2 = int((train_ratio + dev_ratio) * len(shuffled))
    return shuffled[:n1], shuffled[n1:n2], shuffled[n2:]


def build_dataset(names: list[str], block_size: int, vocab: Vocab | None = None) -> Dataset:
    """Build fixed-context next-character examples."""

    if block_size < 1:
        raise ValueError("block_size must be at least 1")
    vocab = vocab or Vocab.from_words(names)
    xs: list[list[int]] = []
    ys: list[int] = []

    for word in names:
        context = [vocab.special_index] * block_size
        for ch in word + ".":
            ix = vocab.stoi[ch]
            xs.append(context)
            ys.append(ix)
            context = context[1:] + [ix]

    return Dataset(
        x=torch.tensor(xs, dtype=torch.long),
        y=torch.tensor(ys, dtype=torch.long),
        block_size=block_size,
        vocab=vocab,
    )
