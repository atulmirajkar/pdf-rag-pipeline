"""Tests for the embedder backed by a sentence-transformers model."""

import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING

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


@dataclass(slots=True)
class FakeModel:
    """Stands in for a loaded model, with only what the embedder reads."""

    dimension: int | None = 384

    def get_embedding_dimension(self) -> int | None:
        """Return the configured dimension."""
        return self.dimension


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


@pytest.fixture(scope="session")
def bge_small_model() -> Iterator["SentenceTransformer"]:
    yield load_sentence_transformer(BGE_SMALL, "cpu")


@pytest.mark.slow
def test_real_bge_small_has_384_float32_dimensions(
    bge_small_model: "SentenceTransformer",
) -> None:
    embedder = SentenceTransformerEmbedder(
        BGE_SMALL, load_model=lambda _spec, _device: bge_small_model
    )

    assert embedder.dimension == 384
    assert {str(p.dtype) for p in bge_small_model.parameters()} == {"torch.float32"}
