"""Character vocabulary helpers for makemore-style name models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Vocab:
    """Bidirectional character vocabulary.

    The dot token is the special start/end token used in the makemore lectures.
    """

    stoi: dict[str, int]
    itos: dict[int, str]

    @classmethod
    def from_words(cls, words: list[str], special: str = ".") -> "Vocab":
        chars = sorted({ch for word in words for ch in word})
        tokens = [special] + [ch for ch in chars if ch != special]
        stoi = {ch: idx for idx, ch in enumerate(tokens)}
        itos = {idx: ch for ch, idx in stoi.items()}
        return cls(stoi=stoi, itos=itos)

    @property
    def size(self) -> int:
        return len(self.stoi)

    @property
    def special_index(self) -> int:
        return self.stoi["."]

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, indices: list[int]) -> str:
        return "".join(self.itos[i] for i in indices)
