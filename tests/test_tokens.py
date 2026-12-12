"""Tests for the chunk size limits read from the embedding model."""

import pytest
from fakes import FakeEmbedder

from catalog_rag.embeddings import Embedder, get_embedder
from catalog_rag.tokens import ChunkLimits, TokenCounter, chunk_limits


@pytest.mark.parametrize(
    ("max_input_tokens", "expected"),
    [
        # bge-small, gte-small: a 512 window minus [CLS] and [SEP].
        (510, ChunkLimits(max_tokens=410, target_tokens=307, min_tokens=40)),
        # e5-small: also minus its 2-token `passage: ` prefix.
        (508, ChunkLimits(max_tokens=408, target_tokens=306, min_tokens=40)),
        # all-MiniLM-L6-v2: a 256 window.
        (254, ChunkLimits(max_tokens=154, target_tokens=115, min_tokens=40)),
        # A small window: the minimum is capped at half the target, so two
        # merged short sections still fit the target.
        (160, ChunkLimits(max_tokens=60, target_tokens=45, min_tokens=22)),
        # One token of text left: the target is still at least one token.
        (101, ChunkLimits(max_tokens=1, target_tokens=1, min_tokens=0)),
    ],
)
def test_chunk_limits(max_input_tokens: int, expected: ChunkLimits) -> None:
    assert chunk_limits(FakeEmbedder(window=max_input_tokens)) == expected


@pytest.mark.parametrize("max_input_tokens", [100, 40, 0])
def test_window_without_room_for_text_raises(max_input_tokens: int) -> None:
    with pytest.raises(ValueError, match="context prefix"):
        chunk_limits(FakeEmbedder(window=max_input_tokens))


def as_token_counter(embedder: Embedder) -> TokenCounter:
    # mypy rejects this return if the Embedder protocol lacks a member that
    # chunking reads, so every embedder, real or fake, can size chunks.
    return embedder


def test_every_embedder_is_a_token_counter() -> None:
    counter = as_token_counter(FakeEmbedder(window=510))

    assert counter.max_input_tokens == 510
    assert counter.count_tokens('Vent Casement | Min. Width: 17-1/2"') == 6


@pytest.mark.slow
def test_chunk_limits_of_the_real_default_model() -> None:
    assert chunk_limits(get_embedder()) == ChunkLimits(
        max_tokens=410, target_tokens=307, min_tokens=40
    )
