"""Unit tests for searching the in-memory store."""

from typing import TYPE_CHECKING

import pytest
from store_records import (
    BGE_SMALL,
    E5_SMALL,
    FOOTNOTE_8,
    FOOTNOTE_8_ID,
    PARENT_ID,
    PARENT_TEXT,
    QUESTION,
    VENT_CASEMENT,
    VENT_CASEMENT_ID,
    Row,
    rows,
    table,
)

from catalog_rag.store import (
    MemoryStore,
    Store,
    StoredChunk,
    StoredRecord,
    StoreMismatchError,
    stored_metadata,
)

if TYPE_CHECKING:
    from screen import Chunk

    # mypy proves the provided chunk can be stored without a conversion.
    _provided_chunk: StoredChunk = Chunk(id="", text="", embedding=[])


def test_searching_an_empty_store_raises() -> None:
    store = MemoryStore([], [], BGE_SMALL)

    with pytest.raises(StoreMismatchError, match="in-memory store is empty"):
        store.search(QUESTION, k=1)


def test_embedding_model_of_an_empty_store_is_none() -> None:
    assert MemoryStore([], [], BGE_SMALL).embedding_model() is None


def test_a_chunk_of_another_dimension_is_rejected() -> None:
    short = Row(VENT_CASEMENT_ID, VENT_CASEMENT, [1.0, 0.0])

    with pytest.raises(StoreMismatchError, match=VENT_CASEMENT_ID):
        MemoryStore([short], [], BGE_SMALL)


def test_the_chunks_are_not_changed() -> None:
    chunks = rows()

    MemoryStore(chunks, [], BGE_SMALL).search(QUESTION, k=3)

    assert "embedding_model" not in chunks[0].metadata


def test_stored_metadata_adds_the_model() -> None:
    chunk = Row(FOOTNOTE_8_ID, FOOTNOTE_8, [0.6, 0.8, 0.0], {"kind": "footnote"})

    assert stored_metadata(chunk, BGE_SMALL.identity) == {
        "kind": "footnote",
        "embedding_model": BGE_SMALL.identity,
    }


def test_stored_metadata_keeps_the_same_model() -> None:
    chunk = Row(
        FOOTNOTE_8_ID,
        FOOTNOTE_8,
        [0.6, 0.8, 0.0],
        {"embedding_model": BGE_SMALL.identity},
    )

    assert stored_metadata(chunk, BGE_SMALL.identity) == {
        "embedding_model": BGE_SMALL.identity
    }


def test_stored_metadata_rejects_another_model() -> None:
    chunk = Row(
        FOOTNOTE_8_ID,
        FOOTNOTE_8,
        [0.6, 0.8, 0.0],
        {"embedding_model": E5_SMALL.identity},
    )

    with pytest.raises(StoreMismatchError, match=FOOTNOTE_8_ID):
        stored_metadata(chunk, BGE_SMALL.identity)


def test_memory_store_is_a_store() -> None:
    # mypy checks the assignment, so a missing or mistyped member fails.
    store: Store = MemoryStore(rows(), [table()], BGE_SMALL)

    assert store.embedding_model() == BGE_SMALL.identity


def test_records_returned_do_not_share_metadata_with_the_store() -> None:
    store = MemoryStore(rows(), [table()], BGE_SMALL)

    store.get([FOOTNOTE_8_ID])[0].metadata["page"] = 99
    parent = store.get_parent(PARENT_ID)
    assert parent is not None
    parent.metadata["page"] = 99

    assert store.get([FOOTNOTE_8_ID])[0].metadata["page"] == 3
    assert store.get_parent(PARENT_ID) == StoredRecord(
        PARENT_ID,
        PARENT_TEXT,
        {"source": "impervia-spec-sheet-pros.pdf", "page": 2},
    )


@pytest.mark.parametrize("origin", ["input", "search", "get"])
def test_editing_footnote_links_leaves_the_stored_links_intact(origin: str) -> None:
    method_id = "impervia-spec-sheet-pros.pdf::p3::footnote::1"
    claim = Row(
        "impervia-spec-sheet-pros.pdf::p1::body::1",
        "73x more impact resistant",
        QUESTION,
        {"footnote_ids": [method_id]},
    )
    store = MemoryStore([claim], [], BGE_SMALL)

    if origin == "input":
        metadata = claim.metadata
    elif origin == "search":
        metadata = store.search(QUESTION, k=1)[0].metadata
    else:
        metadata = store.get([claim.id])[0].metadata
    metadata["footnote_ids"].remove(method_id)

    assert store.get([claim.id])[0].metadata["footnote_ids"] == [method_id]


@pytest.mark.parametrize("kind", ["chunk", "parent"])
def test_a_repeated_id_is_rejected(kind: str) -> None:
    # Ids are the primary key; two records with one id is a chunking bug that
    # Postgres's upsert would hide by keeping the last one.
    chunks = rows() + rows()[:1] if kind == "chunk" else rows()
    parents = [table(), table()] if kind == "parent" else [table()]

    with pytest.raises(ValueError, match="appears twice"):
        MemoryStore(chunks, parents, BGE_SMALL)


def test_reads_share_one_snapshot_and_nest() -> None:
    store = MemoryStore(rows(), [table()], BGE_SMALL)

    with store.read(), store.read():
        assert store.get([FOOTNOTE_8_ID])[0].id == FOOTNOTE_8_ID
