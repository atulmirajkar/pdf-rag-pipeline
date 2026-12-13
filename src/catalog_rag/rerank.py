"""The cross-encoder reranker that orders the candidates of a question.

A cross-encoder reads the question and one candidate together, so it sees
which words of the Defender Double-Hung row answer "maximum width of a
double-hung window", where the embedder only compares two separate vectors.
Its score also means "relevant" consistently enough to gate on.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class RerankerSpec:
    """A reranker model, pinned, with its own gate threshold.

    Attributes:
        name: Short name, such as "ms-marco-minilm".
        model_id: The Hugging Face repository.
        revision: The pinned commit, so a model update cannot move scores.
        min_score: The best score at which a question counts as answered, in
            this model's logit scale; another reranker brings its own.
    """

    name: str
    model_id: str
    revision: str
    min_score: float


# Measured over 30 probe questions: the best rerank score separates answerable
# from unanswerable questions with an AUC of 0.98, against 0.88 for the cosine.
# 2.5 lies midway between the strongest rejected negative (1.89) and the
# weakest natural-language positive (3.21), and any value from 2.0 to 3.0 gave
# the same decisions.
# The revision is the repository's main commit on 2026-12-13, license
# Apache-2.0.
DEFAULT_RERANKER = RerankerSpec(
    name="ms-marco-minilm",
    model_id="cross-encoder/ms-marco-MiniLM-L-6-v2",
    revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
    min_score=2.5,
)


class Reranker(Protocol):
    """Scores how well each passage answers a question."""

    @property
    def spec(self) -> RerankerSpec:
        """The model, and the threshold its scores are gated on."""
        ...

    @property
    def max_pair_tokens(self) -> int:
        """The most tokens of a question and passage pair the model reads."""
        ...

    def count_pair_tokens(self, question: str, passage: str) -> int:
        """Count the tokens of a pair, special tokens included."""
        ...

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        """Score each passage against the question, higher is more relevant.

        Returns one score per passage, in passage order.
        """
        ...
