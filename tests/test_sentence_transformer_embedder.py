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

from catalog_rag.embeddings import (
    EmbeddingSpec,
    SentenceTransformerEmbedder,
    load_sentence_transformer,
    spec_for,
)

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


@dataclass(slots=True)
class FakeModel:
    """Stands in for a loaded model, with only what the embedder reads.

    The vector of a text is its length, so a test can tell which text a
    vector belongs to.
    """

    dimension: int | None = 384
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
    calls: list[tuple[EmbeddingSpec, str]] = field(default_factory=list)

    def __call__(self, spec: EmbeddingSpec, device: str) -> FakeModel:
        """Record the request and hand back the fake model."""
        self.calls.append((spec, device))
        return self.model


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
    assert loader.calls == [(BGE_SMALL, "cpu")]


def test_loader_gets_the_requested_device() -> None:
    loader = RecordingLoader()

    _ = SentenceTransformerEmbedder(BGE_SMALL, "mps", loader).dimension

    assert loader.calls == [(BGE_SMALL, "mps")]


def test_model_without_a_dimension_raises() -> None:
    loader = RecordingLoader(model=FakeModel(dimension=None))
    embedder = SentenceTransformerEmbedder(BGE_SMALL, load_model=loader)

    with pytest.raises(RuntimeError, match=re.escape("BAAI/bge-small-en-v1.5")):
        _ = embedder.dimension


def test_loader_pins_revision_forces_float32_and_refuses_remote_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: dict[str, object] = {}

    def fake_sentence_transformer(model_id: str, **kwargs: object) -> str:
        received.update(model_id=model_id, **kwargs)
        return "model"

    fake_library = ModuleType("sentence_transformers")
    fake_library.SentenceTransformer = fake_sentence_transformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_library)

    load_sentence_transformer(BGE_SMALL, "cpu")

    assert received == {
        "model_id": "BAAI/bge-small-en-v1.5",
        "revision": BGE_SMALL.revision,
        "device": "cpu",
        "trust_remote_code": False,
        "model_kwargs": {"dtype": "float32"},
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


@pytest.fixture(scope="session")
def bge_small_model() -> Iterator["SentenceTransformer"]:
    yield load_sentence_transformer(BGE_SMALL, "cpu")


@pytest.mark.slow
def test_real_bge_small_has_384_float32_dimensions(
    bge_small: SentenceTransformerEmbedder, bge_small_model: "SentenceTransformer"
) -> None:
    assert bge_small.dimension == 384
    assert {str(p.dtype) for p in bge_small_model.parameters()} == {"torch.float32"}


@pytest.fixture(scope="session")
def bge_small(bge_small_model: "SentenceTransformer") -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(
        BGE_SMALL, load_model=lambda _spec, _device: bge_small_model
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
