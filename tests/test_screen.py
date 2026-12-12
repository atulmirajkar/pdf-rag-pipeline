"""Tests for the functions of the provided skeleton that delegate to the package."""

import math

import pytest
from fakes import FakeEmbedder

import screen

# The first columns of two rows of the Defender size table.
ROWS = ['| Double- Hung | 17.875" | 28.75" |', '| Sliding | 26.5" | 18" |']


def test_embed_texts_returns_the_default_embedders_document_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = FakeEmbedder()
    monkeypatch.setattr(screen, "get_embedder", lambda: embedder)

    assert screen.embed_texts(ROWS) == embedder.embed_documents(ROWS)


@pytest.mark.slow
def test_embed_texts_with_the_real_default_model() -> None:
    vectors = screen.embed_texts(ROWS)

    assert [len(vector) for vector in vectors] == [384, 384]
    assert all(math.isclose(math.hypot(*v), 1.0, abs_tol=1e-5) for v in vectors)
