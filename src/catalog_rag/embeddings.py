"""Embedding models, described by a spec and selected by name.

The same model must embed the chunks and the questions, so every model is
pinned to one commit of its repository, and its query and document prefixes
live in the spec and nowhere else.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Protocol, runtime_checkable

# Importing sentence-transformers loads torch, about 5 seconds, so it is
# imported for type hints only here and for real on the first model load.
# Chunking, storage and the unit tests import this module without paying that.
if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@dataclass(frozen=True, slots=True)
class EmbeddingSpec:
    """One local embedding model.

    Attributes:
        name: Short name used for selection, such as "bge-small".
        model_id: Hugging Face repository id, such as "BAAI/bge-small-en-v1.5".
        revision: Full commit hash of the repository, so the model files never
            change under a stored index.
        query_prefix: Text put before every question.
        document_prefix: Text put before every chunk.
    """

    name: str
    model_id: str
    revision: str
    query_prefix: str
    document_prefix: str


# Retrieval models are trained on asymmetric inputs, and some expect a marker
# saying which side they encode: e5 reads "passage: " before every chunk and
# bge an instruction before every question.
# Leaving a marker out lowers quality without any error.
MODELS: dict[str, EmbeddingSpec] = {
    spec.name: spec
    for spec in (
        EmbeddingSpec(
            name="bge-small",
            model_id="BAAI/bge-small-en-v1.5",
            revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            query_prefix="Represent this sentence for searching relevant passages: ",
            document_prefix="",
        ),
        EmbeddingSpec(
            name="e5-small",
            model_id="intfloat/e5-small-v2",
            revision="ffb93f3bd4047442299a41ebb6fa998a38507c52",
            query_prefix="query: ",
            document_prefix="passage: ",
        ),
        EmbeddingSpec(
            name="gte-small",
            model_id="thenlper/gte-small",
            revision="17e1f347d17fe144873b1201da91788898c639cd",
            query_prefix="",
            document_prefix="",
        ),
        EmbeddingSpec(
            name="minilm",
            model_id="sentence-transformers/all-MiniLM-L6-v2",
            revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            query_prefix="",
            document_prefix="",
        ),
    )
}

# bge-small found all 8 answer-key facts in the top 5, including the impact
# test footnote (ASTM D256) that the larger bge-base missed, and is fast on CPU.
DEFAULT_EMBEDDING_MODEL = "bge-small"


def spec_for(name: str) -> EmbeddingSpec:
    """Return the spec registered under a model name.

    Args:
        name: Short model name, such as "bge-small".

    Returns:
        The spec for that model.

    Raises:
        ValueError: If no model is registered under the name; the message
            lists the valid names.

    Example:
        >>> spec_for("e5-small").document_prefix
        'passage: '
    """
    try:
        return MODELS[name]
    except KeyError as err:
        valid = ", ".join(sorted(MODELS))
        raise ValueError(
            f"unknown embedding model {name!r}, choose one of: {valid}"
        ) from err


class InputTooLongError(ValueError):
    """An input has more tokens than the model reads.

    sentence-transformers cuts such input at the model window without a
    warning, so the end of a chunk, such as the last size columns of an
    821-token size-table row, would silently be missing from its vector.

    Attributes:
        index: Position of the input in the batch.
        token_count: Tokens in the input, without special tokens.
        limit: The most tokens an input may have.
    """

    def __init__(self, index: int, token_count: int, limit: int) -> None:
        """Build the error from the offending input's position and size."""
        super().__init__(
            f"input {index} has {token_count} tokens, over the limit of {limit}"
        )
        self.index = index
        self.token_count = token_count
        self.limit = limit


@runtime_checkable
class Embedder(Protocol):
    """Turns chunks and questions into vectors of one model.

    Chunking, storage and query depend on these members only, so they never
    import a model library, and a test can swap in a fake.
    The method names match LangChain's Embeddings interface.
    """

    @property
    def identity(self) -> str:
        """Model name and pinned revision, stored on every chunk."""
        ...

    @property
    def dimension(self) -> int:
        """Length of every vector."""
        ...

    @property
    def max_input_tokens(self) -> int:
        """The most tokens a chunk text may have, as counted by count_tokens."""
        ...

    def count_tokens(self, text: str) -> int:
        """Count the tokens of a text, without special tokens or prefixes."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed chunk texts, one unit-length vector per text, in input order.

        Raises:
            InputTooLongError: If any text is over max_input_tokens; nothing
                is embedded then.
        """
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed one question as a unit-length vector.

        Raises:
            InputTooLongError: If the question does not fit the model window.
        """
        ...


class SentenceEncoder(Protocol):
    """The part of a loaded sentence-transformers model the embedder uses."""

    def get_embedding_dimension(self) -> int | None:
        """Return the vector length, or None if the model does not say."""
        ...


def load_sentence_transformer(
    spec: EmbeddingSpec, device: str
) -> "SentenceTransformer":
    """Load a model at its pinned revision, as float32, without remote code.

    gte-small ships float16 weights and loads as float16 unless told
    otherwise, which is much slower on a CPU.
    Remote code would run Python from the model repository, so it stays off.

    Args:
        spec: The model to load.
        device: Torch device, such as "cpu" or "mps".

    Returns:
        The loaded model.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        spec.model_id,
        revision=spec.revision,
        device=device,
        trust_remote_code=False,
        model_kwargs={"dtype": "float32"},
    )


class SentenceTransformerEmbedder:
    """Embeds with a local sentence-transformers model, loaded on first use.

    Building one is free, so a CLI can pick a model, and an empty ingest or
    a run that only reads the identity, never pays for loading the weights.
    """

    def __init__(
        self,
        spec: EmbeddingSpec,
        device: str = "cpu",
        load_model: Callable[[EmbeddingSpec, str], SentenceEncoder] = (
            load_sentence_transformer
        ),
    ) -> None:
        """Remember the model to load, without loading it.

        Args:
            spec: The model to embed with.
            device: Torch device, CPU by default so results match everywhere.
            load_model: Loads the model; tests pass a fake.
        """
        self._spec = spec
        self._device = device
        self._load_model = load_model

    @property
    def identity(self) -> str:
        """Model name and pinned revision, stored on every chunk.

        Example: "bge-small@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a".
        """
        return f"{self._spec.name}@{self._spec.revision}"

    @property
    def dimension(self) -> int:
        """Length of every vector, read from the loaded model.

        Raises:
            RuntimeError: If the model does not report its dimension.
        """
        dimension = self._model.get_embedding_dimension()
        if dimension is None:
            raise RuntimeError(
                f"model {self._spec.model_id} does not report its embedding dimension"
            )
        return dimension

    @cached_property
    def _model(self) -> SentenceEncoder:
        return self._load_model(self._spec, self._device)
