"""Tests for the embedder backed by a sentence-transformers model."""

import math
import re
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from catalog_rag.embeddings import (
    Embedder,
    EmbeddingSpec,
    InputTooLongError,
    SentenceTransformerEmbedder,
    load_sentence_transformer,
    spec_for,
)
from catalog_rag.huggingface_download import ModelUnavailableError

# Only the slow tests load the real library, importing it takes about 5 seconds.
if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

BGE_SMALL = spec_for("bge-small")
E5_SMALL = spec_for("e5-small")
QUESTION = "maximum width of a Defender double-hung window"
DOCLING_SNAPSHOTS = Path(__file__).parent / "fixtures" / "raw" / "docling"


@dataclass(slots=True)
class EncodeCall:
    """One call to the fake model's encode."""

    inputs: list[str]
    batch_size: int
    show_progress_bar: bool
    convert_to_numpy: bool
    normalize_embeddings: bool


@dataclass(frozen=True, slots=True)
class FakeTokenizer:
    """Whitespace tokens, with a chosen number of special tokens per input."""

    special_tokens: int = 2

    def tokenize(self, text: str) -> list[str]:
        """Split on whitespace."""
        return text.split()

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        """Return the special tokens added around one input."""
        return self.special_tokens


@dataclass(slots=True)
class FakeModel:
    """Stands in for a loaded model, with only what the embedder reads.

    The vector of a text is its length, so a test can tell which text a
    vector belongs to.
    """

    dimension: int | None = 384
    max_seq_length: int | None = 512
    tokenizer: FakeTokenizer = field(default_factory=FakeTokenizer)
    encode_calls: list[EncodeCall] = field(default_factory=list)

    def get_embedding_dimension(self) -> int | None:
        """Return the configured dimension."""
        return self.dimension

    def encode(
        self,
        inputs: Sequence[str],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: Literal[True],
        normalize_embeddings: bool,
    ) -> npt.NDArray[np.float32]:
        """Record the call and return one length vector per input."""
        self.encode_calls.append(
            EncodeCall(
                list(inputs),
                batch_size,
                show_progress_bar,
                convert_to_numpy,
                normalize_embeddings,
            )
        )
        return np.array([[len(text)] for text in inputs], dtype=np.float32)


@dataclass(slots=True)
class RecordingLoader:
    """Counts loads and remembers what each load was asked for."""

    model: FakeModel = field(default_factory=FakeModel)
    calls: list[EmbeddingSpec] = field(default_factory=list)

    def __call__(self, spec: EmbeddingSpec) -> FakeModel:
        """Record the request and hand back the fake model."""
        self.calls.append(spec)
        return self.model


def test_satisfies_the_protocol_without_loading() -> None:
    loader = RecordingLoader()

    # mypy rejects this assignment if a member is missing or has the wrong type.
    embedder: Embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=loader)

    assert embedder.identity.startswith("bge-small@")
    assert loader.calls == []


def test_building_and_reading_identity_load_nothing() -> None:
    loader = RecordingLoader()

    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=loader)
    _ = embedder.identity

    assert loader.calls == []


def test_first_dimension_read_loads_once() -> None:
    loader = RecordingLoader(model=FakeModel(dimension=384))
    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=loader)

    dimensions = [embedder.dimension, embedder.dimension]

    assert dimensions == [384, 384]
    assert loader.calls == [BGE_SMALL]


def test_model_without_a_dimension_raises() -> None:
    loader = RecordingLoader(model=FakeModel(dimension=None))
    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=loader)

    with pytest.raises(RuntimeError, match=re.escape("BAAI/bge-small-en-v1.5")):
        _ = embedder.dimension


def test_loader_uses_cpu_pinned_revision_float32_no_remote_code_and_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: dict[str, object] = {}

    def fake_sentence_transformer(model_id: str, **kwargs: object) -> str:
        received.update(model_id=model_id, **kwargs)
        return "model"

    fake_library = ModuleType("sentence_transformers")
    fake_library.SentenceTransformer = fake_sentence_transformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_library)

    load_sentence_transformer(BGE_SMALL)

    assert received == {
        "model_id": "BAAI/bge-small-en-v1.5",
        "revision": BGE_SMALL.revision,
        "device": "cpu",
        "trust_remote_code": False,
        "model_kwargs": {"dtype": "float32"},
        "local_files_only": True,
    }


def test_query_gets_the_query_prefix() -> None:
    model = FakeModel()
    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=lambda *_: model)

    embedder.embed_query(QUESTION)

    assert [call.inputs for call in model.encode_calls] == [
        [BGE_SMALL.query_prefix + QUESTION]
    ]


def test_documents_get_the_document_prefix_and_never_the_query_prefix() -> None:
    model = FakeModel()
    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=lambda *_: model)

    embedder.embed_documents(["Sliding", "Direct Set"])

    assert [call.inputs for call in model.encode_calls] == [["Sliding", "Direct Set"]]


def test_e5_marks_passages_and_queries() -> None:
    model = FakeModel()
    embedder = SentenceTransformerEmbedder(E5_SMALL, load_model=lambda *_: model)

    embedder.embed_documents(["Sliding"])
    embedder.embed_query(QUESTION)

    assert [call.inputs for call in model.encode_calls] == [
        ["passage: Sliding"],
        ["query: " + QUESTION],
    ]


def test_encode_is_asked_for_normalized_numpy_vectors_in_batches_of_32() -> None:
    model = FakeModel()
    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=lambda *_: model)

    embedder.embed_documents(["Sliding"])

    call = model.encode_calls[0]
    assert (call.batch_size, call.normalize_embeddings) == (32, True)
    assert (call.convert_to_numpy, call.show_progress_bar) == (True, False)


def test_empty_input_returns_nothing_without_loading() -> None:
    loader = RecordingLoader()
    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=loader)

    assert embedder.embed_documents([]) == []
    assert loader.calls == []


@pytest.mark.parametrize("count", [1, 32, 33])
def test_one_vector_per_text_in_input_order(count: int) -> None:
    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=lambda *_: FakeModel())
    texts = ["x" * length for length in range(count, 0, -1)]

    vectors = embedder.embed_documents(texts)

    assert vectors == [[float(len(text))] for text in texts]


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        # A window of 20 minus 2 special tokens.
        (BGE_SMALL, 18),
        # Also minus "passage: ", one whitespace token for the fake tokenizer.
        (E5_SMALL, 17),
    ],
)
def test_budget_is_window_minus_special_and_document_prefix_tokens(
    spec: EmbeddingSpec, expected: int
) -> None:
    model = FakeModel(max_seq_length=20)
    embedder = SentenceTransformerEmbedder(spec, load_model=lambda *_: model)

    assert embedder.max_input_tokens == expected


def test_count_tokens_leaves_out_special_tokens() -> None:
    model = FakeModel(tokenizer=FakeTokenizer(special_tokens=2))
    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=lambda *_: model)

    assert embedder.count_tokens("Vent Casement 17-1/2") == 3


def test_model_without_a_window_raises() -> None:
    model = FakeModel(max_seq_length=None)
    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=lambda *_: model)

    with pytest.raises(RuntimeError, match="window"):
        _ = embedder.max_input_tokens


def test_text_at_the_limit_is_encoded() -> None:
    model = FakeModel(max_seq_length=6)
    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=lambda *_: model)

    vectors = embedder.embed_documents(["one two three four"])

    assert len(vectors) == 1


def test_text_over_the_limit_raises_and_nothing_is_encoded() -> None:
    model = FakeModel(max_seq_length=6)
    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=lambda *_: model)

    with pytest.raises(InputTooLongError) as err:
        embedder.embed_documents(["fits", "one two three four five"])

    assert (err.value.index, err.value.token_count, err.value.limit) == (1, 5, 4)
    assert model.encode_calls == []


def test_question_is_checked_with_its_query_prefix() -> None:
    # The bge query prefix is 7 whitespace tokens, so a window of 12 leaves 3
    # tokens for the question after the 2 special tokens.
    model = FakeModel(max_seq_length=12)
    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=lambda *_: model)

    embedder.embed_query("maximum Defender width")
    with pytest.raises(InputTooLongError) as err:
        embedder.embed_query("maximum width of a window")

    assert (err.value.index, err.value.token_count, err.value.limit) == (0, 5, 3)
    assert len(model.encode_calls) == 1


@pytest.fixture(scope="session")
def bge_small_model() -> Iterator["SentenceTransformer"]:
    yield load_sentence_transformer(BGE_SMALL)


@pytest.mark.slow
def test_real_bge_small_has_384_float32_dimensions(
    bge_small: SentenceTransformerEmbedder, bge_small_model: "SentenceTransformer"
) -> None:
    assert bge_small.dimension == 384
    assert {str(p.dtype) for p in bge_small_model.parameters()} == {"torch.float32"}


@pytest.fixture(scope="session")
def bge_small(bge_small_model: "SentenceTransformer") -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(
        BGE_SMALL, load_model=lambda _spec: bge_small_model
    )


def snapshot_lines(count: int) -> list[str]:
    """Return the first non-empty lines of the Docling raw snapshots.

    They vary from a two-word heading to a ten-column table row, so a batch of
    them is padded unevenly, which is what batching could get wrong.
    """
    lines = [
        line
        for page in sorted(DOCLING_SNAPSHOTS.glob("*/p*.md"))
        for line in page.read_text().splitlines()
        if line.strip()
    ]
    return lines[:count]


@pytest.mark.slow
def test_real_vectors_have_unit_norm(bge_small: SentenceTransformerEmbedder) -> None:
    vectors = [
        *bge_small.embed_documents(snapshot_lines(33)),
        bge_small.embed_query(QUESTION),
    ]

    for vector in vectors:
        assert math.isclose(math.hypot(*vector), 1.0, abs_tol=1e-5)


@pytest.mark.slow
def test_real_batch_equals_one_at_a_time(
    bge_small: SentenceTransformerEmbedder,
) -> None:
    texts = snapshot_lines(33)

    batched = bge_small.embed_documents(texts)
    alone = [bge_small.embed_documents([text])[0] for text in texts]

    assert np.allclose(batched, alone, rtol=0, atol=1e-5)


@pytest.mark.slow
def test_real_vectors_are_repeatable(bge_small: SentenceTransformerEmbedder) -> None:
    assert bge_small.embed_query(QUESTION) == bge_small.embed_query(QUESTION)


@pytest.mark.slow
def test_real_budget_fills_the_window_exactly(
    bge_small: SentenceTransformerEmbedder, bge_small_model: "SentenceTransformer"
) -> None:
    # "window" is one bge token.
    text = " ".join(["window"] * 510)

    model_input = bge_small_model.tokenizer(text)["input_ids"]

    assert bge_small.max_input_tokens == 510
    assert bge_small.count_tokens(text) == 510
    assert len(model_input) == bge_small_model.max_seq_length == 512
    assert len(bge_small.embed_documents([text])) == 1


@pytest.mark.slow
def test_real_wide_size_table_row_raises(
    bge_small: SentenceTransformerEmbedder,
) -> None:
    # Modeled on the widest row of the 250 Series single-hung manual, 821 bge
    # tokens: one window style followed by 60 rough openings, 845 tokens.
    sizes = [
        f'{width}-1/2" x {height}-1/2"'
        for width in range(17, 41, 2)
        for height in range(23, 72, 12)
    ]
    row = "| Single-Hung | " + " | ".join(sizes) + " |"

    with pytest.raises(InputTooLongError) as err:
        bge_small.embed_documents([row])

    assert err.value.limit == 510
    assert err.value.token_count == 845


def defender_size_row(window_style: str) -> str:
    """Return one row of the Defender size table, as Docling wrote it.

    Docling splits the label across its line break, so the double-hung row
    starts with "Double- Hung".
    """
    page = DOCLING_SNAPSHOTS / "defender-series-vinyl-windows-spec-sheet.pdf" / "p2.md"
    for line in page.read_text().splitlines():
        if line.startswith(f"| {window_style} "):
            return line
    raise LookupError(window_style)


@pytest.mark.slow
@pytest.mark.parametrize("other_style", ["Sliding", "Single-Hung"])
def test_real_question_is_closest_to_its_own_row(
    bge_small: SentenceTransformerEmbedder, other_style: str
) -> None:
    # Single-Hung is the hard case: it differs from Double-Hung in one cell.
    rows = [defender_size_row("Double- Hung"), defender_size_row(other_style)]

    # One vector for the question, and a 2 x 384 array with one row per table row,
    # which unpacks into the Double-Hung vector and the other style's vector.
    question = np.array(bge_small.embed_query(QUESTION))
    own_row, other_row = np.array(bge_small.embed_documents(rows))

    # The vectors have norm 1, so the dot product is the cosine similarity that
    # pgvector ranks by: 0.699 for Double-Hung against 0.641 for Single-Hung
    # and 0.573 for Sliding.
    assert question @ own_row > question @ other_row


def test_a_failed_download_raises_one_line_naming_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreachable(model_id: str, **kwargs: object) -> str:
        raise OSError("We couldn't connect") from LocalEntryNotFoundError(
            "Got: ConnectError"
        )

    fake_library = ModuleType("sentence_transformers")
    fake_library.SentenceTransformer = unreachable  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_library)

    with pytest.raises(ModelUnavailableError, match=r"BAAI/bge-small-en-v1\.5"):
        load_sentence_transformer(BGE_SMALL)


def test_a_load_error_that_is_not_a_download_is_raised_as_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def damaged(model_id: str, **kwargs: object) -> str:
        raise OSError("Unable to load weights")

    fake_library = ModuleType("sentence_transformers")
    fake_library.SentenceTransformer = damaged  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_library)

    with pytest.raises(OSError, match="Unable to load weights"):
        load_sentence_transformer(BGE_SMALL)
