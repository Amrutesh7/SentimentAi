"""Small JSON-serializable vocabulary fitted only on training text."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


_TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Split normalized text into words, retaining contractions/negations."""
    return _TOKEN_RE.findall(text.casefold())


class VocabularyTokenizer:
    """Map text to integer IDs using a stable, training-fitted vocabulary."""

    PAD_ID = 0
    OOV_ID = 1

    def __init__(self, max_vocab_size: int = 20000) -> None:
        if max_vocab_size < 3:
            raise ValueError(
                "max_vocab_size must allow PAD, OOV, and at least one token"
            )
        self.max_vocab_size = max_vocab_size
        self.word_index: dict[str, int] = {}

    @property
    def vocabulary_size(self) -> int:
        """Return the embedding input dimension, including reserved IDs."""
        return len(self.word_index) + 2

    def fit(self, texts: Iterable[str]) -> "VocabularyTokenizer":
        """Build vocabulary by descending frequency with lexical tie-breaking."""
        frequencies: Counter[str] = Counter()
        for text in texts:
            frequencies.update(tokenize(text))
        if not frequencies:
            raise ValueError(
                "Training text contains no word tokens after preprocessing."
            )
        token_limit = self.max_vocab_size - 2
        tokens = sorted(
            frequencies, key=lambda token: (-frequencies[token], token)
        )[:token_limit]
        self.word_index = {token: index + 2 for index, token in enumerate(tokens)}
        return self

    def texts_to_sequences(self, texts: Iterable[str]) -> list[list[int]]:
        """Convert texts to token IDs; unseen words map to the OOV ID."""
        if not self.word_index:
            raise ValueError("Tokenizer has no vocabulary; call fit() first")
        return [
            [self.word_index.get(token, self.OOV_ID) for token in tokenize(text)]
            for text in texts
        ]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe serialization of this tokenizer."""
        return {
            "max_vocab_size": self.max_vocab_size,
            "word_index": self.word_index,
            "pad_id": self.PAD_ID,
            "oov_id": self.OOV_ID,
        }

    def save(self, path: str | Path) -> None:
        """Save vocabulary as JSON rather than an unsafe pickle object."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "VocabularyTokenizer":
        """Load a tokenizer from its JSON vocabulary artifact."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tokenizer = cls(max_vocab_size=int(payload["max_vocab_size"]))
        tokenizer.word_index = {
            str(word): int(index)
            for word, index in payload["word_index"].items()
        }
        return tokenizer
