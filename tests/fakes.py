"""Stand-ins for models, so unit tests run without downloading anything."""

import hashlib
import math
import random
import re
from collections.abc import Sequence

from catalog_rag.embeddings import InputTooLongError
from catalog_rag.rerank import DEFAULT_RERANKER, RerankerSpec


class FakeEmbedder:
    """An embedder with deterministic vectors and whitespace tokens.

    The vector of a text is seeded from its SHA-256, so it is the same in every
    process, unlike the built-in hash, which is salted per process.
    The fake has no prefixes and no special tokens, so the whole window is
    available to the text.
    Chunking tests pass it as the token counter, so `FakeEmbedder(window=510)`
    gives the text budget of bge-small without a tokenizer.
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


class FakeReranker:
    """A reranker that scores a passage by the question words it contains.

    The share of the question's distinct words found in the passage, from 0
    to 1, is mapped to -5 to 5, about the range of the real reranker's logits,
    so a test can build a winner and a loser around the default threshold.
    Tokens are whitespace-separated words, as in `FakeEmbedder`.
    """

    def __init__(self, window: int = 512) -> None:
        """Set the most tokens a question and passage pair may have."""
        self._window = window

    @property
    def spec(self) -> RerankerSpec:
        """A spec named "fake", with the default reranker's threshold."""
        return RerankerSpec("fake", "fake", "0" * 40, DEFAULT_RERANKER.min_score)

    @property
    def max_pair_tokens(self) -> int:
        """The window given at construction."""
        return self._window

    def count_pair_tokens(self, question: str, passage: str) -> int:
        """Count the whitespace-separated words of both texts."""
        return len(question.split()) + len(passage.split())

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        """Score each passage by the share of question words it contains."""
        wanted = _words(question)
        return [
            10 * len(wanted & _words(passage)) / max(len(wanted), 1) - 5
            for passage in passages
        ]


def _words(text: str) -> set[str]:
    # "Double-Hung:" holds the words "double" and "hung".
    return set(re.findall(r"[a-z0-9]+", text.lower()))
