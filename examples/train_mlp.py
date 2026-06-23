"""Train a makemore MLP on names.

Use the built-in tiny dataset for a smoke test:

    python examples/train_mlp.py --max-steps 200

Use Karpathy's names.txt once downloaded:

    python examples/train_mlp.py --data data/names.txt --max-steps 20000
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import torch

from makemore_plus.data import build_dataset, load_names, split_names
from makemore_plus.mlp import MakemoreMLP
from makemore_plus.sample import sample_names
from makemore_plus.train import TrainingConfig, evaluate_loss, train_model
from makemore_plus.vocab import Vocab


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="Path to newline-separated names.txt")
    parser.add_argument("--block-size", type=int, default=3)
    parser.add_argument("--embedding-dim", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=2_000)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2147483647)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--no-batch-norm", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = load_names(args.data)
    train_names, dev_names, test_names = split_names(names, seed=args.seed)
    vocab = Vocab.from_words(names)

    train_data = build_dataset(train_names, args.block_size, vocab)
    dev_data = build_dataset(dev_names, args.block_size, vocab)
    test_data = build_dataset(test_names, args.block_size, vocab)

    generator = torch.Generator().manual_seed(args.seed)
    model = MakemoreMLP(
        vocab_size=vocab.size,
        block_size=args.block_size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        use_batch_norm=not args.no_batch_norm,
        generator=generator,
    )
    config = TrainingConfig(
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        decay_step=max(args.max_steps // 2, 1),
        seed=args.seed,
    )
    losses = train_model(model, train_data, config=config, log_every=max(args.max_steps // 10, 1))

    print(f"train examples: {train_data.x.shape[0]}")
    print(f"dev examples:   {dev_data.x.shape[0]}")
    print(f"test examples:  {test_data.x.shape[0]}")
    print(f"loss samples:   {[round(loss, 4) for loss in losses]}")
    print(f"train loss:     {evaluate_loss(model, train_data):.4f}")
    print(f"dev loss:       {evaluate_loss(model, dev_data):.4f}")
    print(f"test loss:      {evaluate_loss(model, test_data):.4f}")

    sample_generator = torch.Generator().manual_seed(args.seed + 1)
    for name in sample_names(model, vocab, args.samples, sample_generator):
        print(name)


if __name__ == "__main__":
    main()
