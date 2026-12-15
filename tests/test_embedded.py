"""Tests for embedding chunks into the records both entry points store."""

import logging
from typing import Any

import pytest
from fakes import FakeEmbedder

from catalog_rag.chunking import context_prefix
from catalog_rag.embedded import EmbeddedChunk, embed_chunks
from catalog_rag.pages import PageChunk
from catalog_rag.store import StoredChunk

IMPERVIA = "impervia-spec-sheet-pros.pdf"
FOOTNOTE_2_ID = f"{IMPERVIA}::p3::footnote::1"


def _page_chunk(chunk_id: str, page: int, section: str, text: str) -> PageChunk:
    metadata: dict[str, Any] = {"source": IMPERVIA, "page": page, "section": section}
    return PageChunk(
        id=chunk_id,
        text=text,
        embed_text=context_prefix(metadata) + text,
        metadata=metadata,
    )


VENT_CASEMENT = _page_chunk(
    f"{IMPERVIA}::p2::table_row::2",
    2,
    "Product Specifications",
    'Vent Casement | Min. Width: 17-1/2" | Max. Width: 37-1/2"',
)
FOOTNOTE_2 = _page_chunk(
    FOOTNOTE_2_ID,
    3,
    "Footnotes",
    "2 Izod impact strength of the material using ASTM D256, Method C.",
)


def test_the_vector_is_of_the_embed_text_not_the_display_text() -> None:
    embedder = FakeEmbedder()

    (record,) = embed_chunks([VENT_CASEMENT], embedder)

    assert record.embedding == tuple(embedder.embed_query(VENT_CASEMENT.embed_text))
    assert record.embedding != tuple(embedder.embed_query(VENT_CASEMENT.text))
    assert record.text == VENT_CASEMENT.text


def test_every_record_names_the_embedder() -> None:
    embedder = FakeEmbedder()

    records = embed_chunks([VENT_CASEMENT, FOOTNOTE_2], embedder)

    assert [r.metadata["embedding_model"] for r in records] == [embedder.identity] * 2
    assert records[1].metadata["page"] == 3


def test_records_keep_the_chunk_order() -> None:
    records = embed_chunks([FOOTNOTE_2, VENT_CASEMENT], FakeEmbedder())

    assert [record.id for record in records] == [FOOTNOTE_2_ID, VENT_CASEMENT.id]


def test_the_input_chunk_metadata_is_not_changed() -> None:
    before = dict(VENT_CASEMENT.metadata)

    embed_chunks([VENT_CASEMENT], FakeEmbedder())

    assert VENT_CASEMENT.metadata == before


def test_no_chunks_give_no_records() -> None:
    assert embed_chunks([], FakeEmbedder()) == []


def test_a_record_is_a_stored_chunk() -> None:
    (record,) = embed_chunks([FOOTNOTE_2], FakeEmbedder())

    # mypy checks this assignment, so a field renamed on either side fails.
    stored: StoredChunk = record

    assert isinstance(stored, EmbeddedChunk)


def test_embedding_is_announced_with_the_chunk_count(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Embedding the 5338 chunks of the larger corpus takes over a minute.
    embedder = FakeEmbedder()

    with caplog.at_level(logging.INFO, logger="catalog_rag.embedded"):
        embed_chunks([VENT_CASEMENT, FOOTNOTE_2], embedder)

    model = embedder.identity.partition("@")[0]
    assert caplog.messages == [f"embedding 2 chunks with {model}"]
