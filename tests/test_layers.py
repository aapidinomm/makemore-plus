import torch

from makemore_plus.layers import BatchNorm1d, FlattenConsecutive, Linear, Sequential, Tanh


def test_linear_shape_and_parameters() -> None:
    layer = Linear(3, 4, generator=torch.Generator().manual_seed(1))
    x = torch.randn(2, 3)

    assert layer(x).shape == (2, 4)
    assert len(layer.parameters()) == 2


def test_batchnorm_normalizes_training_batch() -> None:
    bn = BatchNorm1d(3)
    x = torch.randn(32, 3) * 5 + 2
    out = bn(x)

    assert torch.allclose(out.mean(0), torch.zeros(3), atol=1e-6)
    assert torch.allclose(out.std(0), torch.ones(3), atol=1e-5)


def test_flatten_consecutive() -> None:
    x = torch.arange(2 * 4 * 3).view(2, 4, 3)
    layer = FlattenConsecutive(2)

    assert layer(x).shape == (2, 2, 6)


def test_sequential_collects_parameters() -> None:
    model = Sequential([Linear(3, 4), Tanh(), Linear(4, 2)])

    assert len(model.parameters()) == 4
