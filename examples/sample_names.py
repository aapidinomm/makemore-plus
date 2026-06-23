"""Train briefly and sample names from the model."""

from __future__ import annotations

import _bootstrap  # noqa: F401
import torch

from makemore_plus.data import build_dataset, load_names
from makemore_plus.mlp import MakemoreMLP
from makemore_plus.sample import sample_names
from makemore_plus.train import TrainingConfig, train_model
from makemore_plus.vocab import Vocab


def main() -> None:
    names = load_names()
    vocab = Vocab.from_words(names)
    dataset = build_dataset(names, block_size=3, vocab=vocab)
    generator = torch.Generator().manual_seed(2147483647)
    model = MakemoreMLP(vocab.size, dataset.block_size, generator=generator)
    train_model(model, dataset, TrainingConfig(max_steps=500, seed=2147483647), log_every=250)

    sample_generator = torch.Generator().manual_seed(7)
    for name in sample_names(model, vocab, count=10, generator=sample_generator):
        print(name)


if __name__ == "__main__":
    main()
