"""Embedding models, described by a spec and selected by name.

The same model must embed the chunks and the questions, so every model is
pinned to one commit of its repository, and its query and document prefixes
live in the spec and nowhere else.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, cached_property
from typing import TYPE_CHECKING, Literal, Protocol

from catalog_rag.huggingface_cache import load_cached_first
from catalog_rag.huggingface_download import model_unavailable
from catalog_rag.tokens import TokenCounter

# Importing sentence-transformers loads torch, about 5 seconds, so it is
# imported for type hints only here and for real on the first model load.
# Chunking, storage and the unit tests import this module without paying that.
if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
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


class Embedder(TokenCounter, Protocol):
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


class Tokenizer(Protocol):
    """The part of a Hugging Face tokenizer the window check uses."""

    def tokenize(self, text: str) -> list[str]:
        """Split a text into tokens, without special tokens."""
        ...

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        """Return the special tokens added around an input, such as [CLS]."""
        ...


class SentenceEncoder(Protocol):
    """The part of a loaded sentence-transformers model the embedder uses."""

    @property
    def max_seq_length(self) -> int | None:
        """The most tokens the model reads, special tokens included."""
        ...

    @property
    def tokenizer(self) -> Tokenizer:
        """The tokenizer the model encodes with."""
        ...

    def get_embedding_dimension(self) -> int | None:
        """Return the vector length, or None if the model does not say."""
        ...

    def encode(
        self,
        inputs: Sequence[str],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: Literal[True],
        normalize_embeddings: bool,
    ) -> "npt.NDArray[np.float32]":
        """Encode texts, one row per text, in input order."""
        ...


def load_sentence_transformer(spec: EmbeddingSpec) -> "SentenceTransformer":
    """Load a model on the CPU at its pinned revision, as float32, without remote code.

    The library would otherwise pick a GPU when one is present, such as MPS on
    Apple Silicon, and vectors could then differ between machines.
    gte-small ships float16 weights and loads as float16 unless told
    otherwise, which is much slower on a CPU.
    Remote code would run Python from the model repository, so it stays off.
    A cached model loads without asking the Hub, see load_cached_first.

    Args:
        spec: The model to load.

    Returns:
        The loaded model.

    Raises:
        ModelUnavailableError: If the model is not in the local cache and
            cannot be downloaded, such as on a first run without network.
    """
    from sentence_transformers import SentenceTransformer

    def load(local_files_only: bool) -> "SentenceTransformer":
        return SentenceTransformer(
            spec.model_id,
            revision=spec.revision,
            device="cpu",
            trust_remote_code=False,
            model_kwargs={"dtype": "float32"},
            local_files_only=local_files_only,
        )

    # A cache miss falls back to the Hub inside load_cached_first, so an
    # OSError here is the download's own failure, or a damaged model.
    try:
        return load_cached_first(load)
    except OSError as err:
        unavailable = model_unavailable(spec.model_id, err)
        if unavailable is None:
            raise
        raise unavailable from err


class SentenceTransformerEmbedder:
    """Embeds with a local sentence-transformers model, loaded on first use.

    Building one is free, so a CLI can pick a model, and an empty ingest or
    a run that only reads the identity, never pays for loading the weights.
    """

    def __init__(
        self,
        spec: EmbeddingSpec,
        load_model: Callable[[EmbeddingSpec], SentenceEncoder] = (
            load_sentence_transformer
        ),
    ) -> None:
        """Remember the model to load, without loading it.

        Args:
            spec: The model to embed with.
            load_model: Loads the model; tests pass a fake.
        """
        self._spec = spec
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

    @property
    def max_input_tokens(self) -> int:
        """The most tokens a chunk text may have, as counted by count_tokens.

        The model window minus the special tokens and the document prefix,
        which take their share of every input: 512 - 2 = 510 for bge-small,
        and 2 less for e5-small's "passage: ".
        """
        return self._text_budget(self._spec.document_prefix)

    def count_tokens(self, text: str) -> int:
        """Count a text's tokens with the model's tokenizer.

        Args:
            text: Any text, such as a chunk with its context prefix.

        Returns:
            The token count, without special tokens or the model's prefixes.
        """
        return len(self._model.tokenizer.tokenize(text))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed chunk texts with the document prefix, in input order.

        Args:
            texts: Chunk texts, such as a Defender size-table row.

        Returns:
            One unit-length vector per text, empty for no texts.

        Raises:
            InputTooLongError: If any text is over max_input_tokens; nothing
                is encoded then, so a batch is never half embedded.
        """
        if not texts:
            return []
        limit = self.max_input_tokens
        for index, text in enumerate(texts):
            self._check_fits(index, text, limit)
        prefix = self._spec.document_prefix
        return self._encode([prefix + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        """Embed a question with the query prefix.

        Args:
            text: The question, such as "maximum width of a Defender
                double-hung window".

        Returns:
            A unit-length vector.

        Raises:
            InputTooLongError: If the question and the query prefix do not
                fit the window; a cut question would match the wrong chunks.
        """
        self._check_fits(0, text, self._text_budget(self._spec.query_prefix))
        return self._encode([self._spec.query_prefix + text])[0]

    def _text_budget(self, prefix: str) -> int:
        window = self._model.max_seq_length
        if window is None:
            raise RuntimeError(
                f"model {self._spec.model_id} does not report its window"
            )
        special_tokens = self._model.tokenizer.num_special_tokens_to_add()
        return window - special_tokens - self.count_tokens(prefix)

    def _check_fits(self, index: int, text: str, limit: int) -> None:
        # The model would cut a longer input at its window without a warning.
        token_count = self.count_tokens(text)
        if token_count > limit:
            raise InputTooLongError(index, token_count, limit)

    def _encode(self, inputs: Sequence[str]) -> list[list[float]]:
        # Normalized vectors make cosine similarity equal the dot product.
        # All four models normalize in their own pipeline already, asking
        # again keeps a future model without that step correct.
        # 32 is the library default, made explicit; the library sorts inputs
        # by length before batching, so short headings and long table rows
        # are not padded together.
        vectors = self._model.encode(
            inputs,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        rows: list[list[float]] = vectors.tolist()
        return rows

    @cached_property
    def _model(self) -> SentenceEncoder:
        return self._load_model(self._spec)


def get_embedder(name: str = DEFAULT_EMBEDDING_MODEL) -> Embedder:
    """Return the embedder for a model name, one shared instance per model.

    Every caller in a process gets the same instance, so the weights load at
    most once, however many times ingest or query asks for the model.

    Args:
        name: Short model name, such as "bge-small".

    Returns:
        The embedder; its model loads on first use.

    Raises:
        ValueError: If no model is registered under the name; the message
            lists the valid names.
    """
    # The cache sits on a helper keyed by the resolved name, so get_embedder()
    # and get_embedder("bge-small") share one instance instead of two.
    return _shared_embedder(name)


@cache
def _shared_embedder(name: str) -> Embedder:
    return SentenceTransformerEmbedder(spec_for(name))


def embedder_for_identity(identity: str) -> Embedder:
    """Return the embedder that produced vectors with a stored identity.

    A question must be embedded by the same model files as the stored chunks,
    or its vector is compared against numbers from a different model.

    Args:
        identity: The identity stored with the chunks, such as
            "bge-small@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a".

    Returns:
        The embedder for that model.

    Raises:
        ValueError: If this code cannot reproduce the identity: an unknown
            model, another revision of a known one, or a malformed value.
    """
    name, _, revision = identity.partition("@")
    spec = MODELS.get(name)
    if spec is None or spec.revision != revision:
        raise ValueError(
            f"the store was built with {identity!r}, which this code cannot "
            "reproduce; rebuild the store by running ingest.py"
        )
    return get_embedder(name)
