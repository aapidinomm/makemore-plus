import torch
import torch.nn.functional as F

from makemore_plus.manual_backprop import cross_entropy_backward


def test_cross_entropy_backward_matches_autograd() -> None:
    generator = torch.Generator().manual_seed(1)
    logits = torch.randn((4, 6), generator=generator, requires_grad=True)
    targets = torch.tensor([0, 2, 4, 5])

    F.cross_entropy(logits, targets).backward()
    manual = cross_entropy_backward(logits.detach(), targets)

    assert torch.allclose(manual, logits.grad)
