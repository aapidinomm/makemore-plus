"""Inspect BatchNorm behavior in train and eval modes."""

from __future__ import annotations

import _bootstrap  # noqa: F401
import torch

from makemore_plus.layers import BatchNorm1d


def main() -> None:
    generator = torch.Generator().manual_seed(123)
    bn = BatchNorm1d(4)
    x = torch.randn((16, 4), generator=generator) * 3 + 10

    train_out = bn(x)
    bn.eval()
    eval_out = bn(x)

    print(f"train mean: {train_out.mean(0).tolist()}")
    print(f"train std:  {train_out.std(0).tolist()}")
    print(f"eval mean:  {eval_out.mean(0).tolist()}")
    print(f"running mean: {bn.running_mean.tolist()}")


if __name__ == "__main__":
    main()
