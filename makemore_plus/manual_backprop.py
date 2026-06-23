"""Manual backprop checks inspired by makemore part 4."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def cross_entropy_backward(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Return d(loss)/d(logits) for mean softmax cross entropy."""

    probs = F.softmax(logits, dim=1)
    dlogits = probs.clone()
    dlogits[torch.arange(targets.numel()), targets] -= 1
    dlogits /= targets.numel()
    return dlogits


def compare_grad(name: str, manual: torch.Tensor, reference: torch.Tensor, atol: float = 1e-8) -> str:
    exact = torch.equal(manual, reference)
    close = torch.allclose(manual, reference, atol=atol)
    maxdiff = (manual - reference).abs().max().item()
    return f"{name:20s} exact={str(exact):5s} close={str(close):5s} maxdiff={maxdiff:.3e}"
