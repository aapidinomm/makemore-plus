"""Check manual cross-entropy gradient against PyTorch autograd."""

from __future__ import annotations

import _bootstrap  # noqa: F401
import torch
import torch.nn.functional as F

from makemore_plus.manual_backprop import compare_grad, cross_entropy_backward


def main() -> None:
    generator = torch.Generator().manual_seed(42)
    logits = torch.randn((8, 5), generator=generator, requires_grad=True)
    targets = torch.randint(0, 5, (8,), generator=generator)
    loss = F.cross_entropy(logits, targets)
    loss.backward()

    manual = cross_entropy_backward(logits.detach(), targets)
    print(compare_grad("dlogits", manual, logits.grad))


if __name__ == "__main__":
    main()
