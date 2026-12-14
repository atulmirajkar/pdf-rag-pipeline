"""The cross-encoder reranker that orders the candidates of a question.

A cross-encoder reads the question and one candidate together, so it sees
which words of the Defender Double-Hung row answer "maximum width of a
double-hung window", where the embedder only compares two separate vectors.
Its score also means "relevant" consistently enough to gate on.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Literal, Protocol

from catalog_rag.embeddings import Tokenizer
from catalog_rag.huggingface_cache import load_cached_first
from catalog_rag.huggingface_download import model_unavailable

# Importing sentence-transformers loads torch, about 5 seconds, so it is
# imported for type hints only here and for real on the first model load.
if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt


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
# On the answer key and the extra corpus, the strongest rejected negatives,
# install time of a Defender double-hung and years of the Impervia warranty,
# score 2.48, and the weakest answerable question, the FL number of the
# Impervia sliding patio door, scores 4.44; 3.5 lies midway, and any value
# from 2.49 to 4.44 gave the same decisions.
# The revision is the repository's main commit on 2026-12-13, license
# Apache-2.0.
DEFAULT_RERANKER = RerankerSpec(
    name="ms-marco-minilm",
    model_id="cross-encoder/ms-marco-MiniLM-L-6-v2",
    revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
    min_score=3.5,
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


class PairScorer(Protocol):
    """The part of a loaded sentence-transformers cross-encoder the reranker uses."""

    @property
    def max_seq_length(self) -> int | None:
        """The most tokens of a pair the model reads, special tokens included."""
        ...

    @property
    def tokenizer(self) -> Tokenizer:
        """The tokenizer the model reads pairs with."""
        ...

    def predict(
        self,
        inputs: Sequence[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: Literal[True],
    ) -> "npt.NDArray[np.float32]":
        """Score each question and passage pair, in input order."""
        ...


def load_cross_encoder(spec: RerankerSpec) -> PairScorer:
    """Load a cross-encoder on the CPU at its pinned revision, returning raw logits.

    The CPU and float32 keep scores the same on every machine, as for the
    embedders, and remote code stays off because it would run Python from the
    model repository.
    The activation is set to identity because the model's config names none,
    so the score scale is a library default: today the raw logit, such as 8.78
    for Q2 against the Defender Double-Hung row.
    If a later release defaulted to a sigmoid, every score would fall between
    0 and 1, and the 3.5 threshold would refuse every question without error.
    A cached model loads without asking the Hub, see load_cached_first.

    Args:
        spec: The reranker to load.

    Returns:
        The loaded model.

    Raises:
        ModelUnavailableError: If the model is not in the local cache and
            cannot be downloaded, such as on a first run without network.
    """
    from sentence_transformers import CrossEncoder
    from torch import nn

    # mypy reads the CrossEncoder class as Any in sentence-transformers 6.3.0,
    # although its base classes are typed, so this typed variable is what
    # checks that the model has what the reranker uses.
    def load(local_files_only: bool) -> PairScorer:
        model: PairScorer = CrossEncoder(
            spec.model_id,
            revision=spec.revision,
            device="cpu",
            trust_remote_code=False,
            model_kwargs={"dtype": "float32"},
            activation_fn=nn.Identity(),
            local_files_only=local_files_only,
        )
        return model

    # A cache miss falls back to the Hub inside load_cached_first, so an
    # OSError here is the download's own failure, or a damaged model.
    try:
        return load_cached_first(load)
    except OSError as err:
        unavailable = model_unavailable(spec.model_id, err)
        if unavailable is None:
            raise
        raise unavailable from err


class CrossEncoderReranker:
    """Reranks with a local sentence-transformers cross-encoder, loaded on first use.

    Building one is free, so a refused query or a run with nothing to rerank
    never pays for loading the weights.
    """

    def __init__(
        self,
        spec: RerankerSpec = DEFAULT_RERANKER,
        load_model: Callable[[RerankerSpec], PairScorer] = load_cross_encoder,
    ) -> None:
        """Remember the model to load, without loading it.

        Args:
            spec: The reranker to score with.
            load_model: Loads the model; tests pass a fake.
        """
        self._spec = spec
        self._load_model = load_model

    @property
    def spec(self) -> RerankerSpec:
        """The model, and the threshold its scores are gated on."""
        return self._spec

    @property
    def max_pair_tokens(self) -> int:
        """The model's window for a pair, 512 for ms-marco-MiniLM-L-6-v2.

        Raises:
            RuntimeError: If the model does not report its window.
        """
        window = self._model.max_seq_length
        if window is None:
            raise RuntimeError(
                f"model {self._spec.model_id} does not report its window"
            )
        return window

    def count_pair_tokens(self, question: str, passage: str) -> int:
        """Count a pair's tokens as the model reads them.

        Args:
            question: The question, such as Q2 "What is the maximum width of
                a Defender Series double-hung window?".
            passage: The candidate with its context prefix.

        Returns:
            The tokens of both texts plus the 3 special tokens of
            "[CLS] question [SEP] passage [SEP]"; 39 for Q2 and the Defender
            Double-Hung row.
        """
        tokenizer = self._model.tokenizer
        return (
            len(tokenizer.tokenize(question))
            + len(tokenizer.tokenize(passage))
            + tokenizer.num_special_tokens_to_add(pair=True)
        )

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        """Score each passage against the question as a raw logit.

        Args:
            question: The question.
            passages: Candidates with their context prefix.

        Returns:
            One score per passage, in passage order, empty for no passages.
            Q2 scores 8.78 against the Defender Double-Hung row and 5.85
            against the Sliding row.
        """
        if not passages:
            return []
        # 32 is the library default, made explicit.
        scores = self._model.predict(
            [(question, passage) for passage in passages],
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        values: list[float] = scores.tolist()
        return values

    @cached_property
    def _model(self) -> PairScorer:
        return self._load_model(self._spec)
