import torch

from makemore_plus.data import build_dataset
from makemore_plus.mlp import MakemoreMLP
from makemore_plus.sample import sample_names
from makemore_plus.train import TrainingConfig, train_model
from makemore_plus.vocab import Vocab


def test_mlp_forward_and_training_smoke() -> None:
    names = ["anna", "bob", "cara", "dora"]
    vocab = Vocab.from_words(names)
    dataset = build_dataset(names, block_size=3, vocab=vocab)
    model = MakemoreMLP(vocab.size, dataset.block_size, hidden_dim=16, generator=torch.Generator().manual_seed(1))

    loss_before = model.loss(dataset.x, dataset.y).item()
    train_model(model, dataset, TrainingConfig(max_steps=5, batch_size=4, seed=1), log_every=5)
    loss_after = model.loss(dataset.x, dataset.y).item()

    assert loss_after != loss_before


def test_sampling_returns_requested_count() -> None:
    names = ["anna", "bob"]
    vocab = Vocab.from_words(names)
    dataset = build_dataset(names, block_size=3, vocab=vocab)
    model = MakemoreMLP(vocab.size, dataset.block_size, hidden_dim=8, generator=torch.Generator().manual_seed(1))

    samples = sample_names(model, vocab, count=3, generator=torch.Generator().manual_seed(1))

    assert len(samples) == 3
