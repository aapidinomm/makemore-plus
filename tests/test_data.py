import torch

from makemore_plus.data import build_dataset, split_names
from makemore_plus.vocab import Vocab


def test_vocab_round_trip() -> None:
    vocab = Vocab.from_words(["anna", "bob"])

    assert vocab.decode(vocab.encode("anna")) == "anna"
    assert vocab.special_index == 0


def test_build_dataset_uses_rolling_context() -> None:
    vocab = Vocab.from_words(["ab"])
    dataset = build_dataset(["ab"], block_size=3, vocab=vocab)

    assert torch.equal(dataset.x[0], torch.tensor([0, 0, 0]))
    assert dataset.y.tolist() == [vocab.stoi["a"], vocab.stoi["b"], vocab.stoi["."]]
    assert dataset.x.tolist()[1] == [0, 0, vocab.stoi["a"]]


def test_split_names_is_deterministic() -> None:
    names = [f"name{i}" for i in range(20)]

    assert split_names(names, seed=1) == split_names(names, seed=1)
