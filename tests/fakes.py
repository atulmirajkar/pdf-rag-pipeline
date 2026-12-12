"""Stand-ins for models, so unit tests run without downloading anything."""

import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from catalog_rag.embeddings import InputTooLongError


@dataclass(frozen=True, slots=True)
class FakeTokenCounter:
    """A token counter with whitespace tokens and a chosen text budget.

    It has the two members chunking reads from an embedding model, so chunk
    limits are tested without a tokenizer.
    """

    max_input_tokens: int

    def count_tokens(self, text: str) -> int:
        """Count whitespace-separated words."""
        return len(text.split())


class FakeEmbedder:
    """An embedder with deterministic vectors and whitespace tokens.

    The vector of a text is seeded from its SHA-256, so it is the same in every
    process, unlike the built-in hash, which is salted per process.
    The fake has no prefixes and no special tokens, so the whole window is
    available to the text.
    """

    def __init__(self, dimension: int = 8, window: int = 64) -> None:
        """Set the vector length and the most tokens an input may have."""
        self._dimension = dimension
        self._window = window

    @property
    def identity(self) -> str:
        """Name the fake by its shape, so two differently shaped fakes differ."""
        return f"fake-{self._dimension}d-{self._window}t@0"

    @property
    def dimension(self) -> int:
        """Length of every vector."""
        return self._dimension

    @property
    def max_input_tokens(self) -> int:
        """The whole window, since the fake adds no tokens of its own."""
        return self._window

    def count_tokens(self, text: str) -> int:
        """Count whitespace-separated words."""
        return len(text.split())

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Check every text against the window, then embed each one."""
        self._check_window(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a question the same way as a chunk."""
        return self.embed_documents([text])[0]

    def _check_window(self, texts: Sequence[str]) -> None:
        for index, text in enumerate(texts):
            token_count = self.count_tokens(text)
            if token_count > self.max_input_tokens:
                raise InputTooLongError(index, token_count, self.max_input_tokens)

    def _vector(self, text: str) -> list[float]:
        seed = hashlib.sha256(text.encode()).digest()
        rng = random.Random(seed)
        values = [rng.gauss(0.0, 1.0) for _ in range(self._dimension)]
        norm = math.hypot(*values)
        return [value / norm for value in values]
