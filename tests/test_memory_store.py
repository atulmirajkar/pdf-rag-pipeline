"""Unit tests for searching the in-memory store."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest

from catalog_rag.store import (
    MemoryStore,
    SearchResult,
    Store,
    StoredChunk,
    StoredParent,
    StoredRecord,
    StoreMismatchError,
    StoreModel,
    stored_metadata,
)

if TYPE_CHECKING:
    from screen import Chunk

    # mypy proves the provided chunk can be stored without a conversion.
    _provided_chunk: StoredChunk = Chunk(id="", text="", embedding=[])

BGE_SMALL = StoreModel("bge-small@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", 3)
E5_SMALL = StoreModel("e5-small@ffb93f3bd4047442299a41ebb6fa998a38507c52", 3)

VENT_CASEMENT_ID = "impervia-spec-sheet-pros.pdf::p2::table_row::2"
VENT_CASEMENT = (
    'Vent Casement | Min. Width: 17-1/2" | Min. Height: 20" | '
    'Max. Width: 37-1/2" | Max. Height: 79-1/2"'
)
FOOTNOTE_8_ID = "impervia-spec-sheet-pros.pdf::p3::footnote::7"
FOOTNOTE_8 = 'Vent casement with impact glass max width is 35-1/2".'
DOUBLE_HUNG_ID = "defender-series-vinyl-windows-spec-sheet.pdf::p2::table_row::1"
DOUBLE_HUNG = 'Double-Hung | Min. Width: 17.875"'


@dataclass(slots=True)
class Row:
    """A chunk as ingest hands it over, shaped like the provided Chunk."""

    id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


def rows() -> list[Row]:
    # Unit vectors, so each score is the dot product with the question below:
    # 1.0 for the vent casement row, 0.6 for footnote 8, 0.0 for Double-Hung.
    return [
        Row(DOUBLE_HUNG_ID, DOUBLE_HUNG, [0.0, 0.0, 1.0], {"page": 2}),
        Row(FOOTNOTE_8_ID, FOOTNOTE_8, [0.6, 0.8, 0.0], {"page": 3}),
        Row(VENT_CASEMENT_ID, VENT_CASEMENT, [1.0, 0.0, 0.0], {"page": 2}),
    ]


QUESTION = [1.0, 0.0, 0.0]


def ids(results: Sequence[SearchResult]) -> list[str]:
    return [result.id for result in results]


def test_search_returns_nearest_first_with_cosine_scores() -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    results = store.search(QUESTION, k=3)

    assert ids(results) == [VENT_CASEMENT_ID, FOOTNOTE_8_ID, DOUBLE_HUNG_ID]
    assert [result.score for result in results] == pytest.approx([1.0, 0.6, 0.0])


def test_search_returns_text_and_metadata_with_the_model() -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    [best] = store.search(QUESTION, k=1)

    assert best == SearchResult(
        id=VENT_CASEMENT_ID,
        text=VENT_CASEMENT,
        metadata={"page": 2, "embedding_model": BGE_SMALL.identity},
        score=best.score,
    )
    assert best.score == pytest.approx(1.0)


@pytest.mark.parametrize(("k", "expected"), [(1, 1), (2, 2), (3, 3), (10, 3)])
def test_search_returns_at_most_k(k: int, expected: int) -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    assert len(store.search(QUESTION, k=k)) == expected


@pytest.mark.parametrize("k", [0, -1])
def test_search_rejects_k_below_one(k: int) -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    with pytest.raises(ValueError, match="k must be at least 1"):
        store.search(QUESTION, k=k)


def test_equal_scores_are_ordered_by_id() -> None:
    # Editions of one product repeat rows word for word, so equal vectors are
    # common; ordering ties by id keeps results the same on every run and in
    # every store.
    later = Row("b.pdf::p1::body::0", "same text", [1.0, 0.0, 0.0])
    earlier = Row("a.pdf::p1::body::0", "same text", [1.0, 0.0, 0.0])
    store = MemoryStore([later, earlier], [], BGE_SMALL)

    assert ids(store.search(QUESTION, k=2)) == [earlier.id, later.id]


def test_search_rejects_a_vector_of_another_dimension() -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    with pytest.raises(StoreMismatchError, match="4 values, the store holds 3"):
        store.search([1.0, 0.0, 0.0, 0.0], k=1)


def test_searching_an_empty_store_raises() -> None:
    store = MemoryStore([], [], BGE_SMALL)

    with pytest.raises(StoreMismatchError, match="in-memory store is empty"):
        store.search(QUESTION, k=1)


def test_embedding_model_is_the_identity_of_a_filled_store() -> None:
    assert MemoryStore(rows(), [], BGE_SMALL).embedding_model() == BGE_SMALL.identity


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


def test_contains_matches_case_insensitively() -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    results = store.search(QUESTION, k=3, contains=["VENT CASEMENT"])

    # The row writes "Vent Casement", the footnote "Vent casement".
    assert ids(results) == [VENT_CASEMENT_ID, FOOTNOTE_8_ID]


def test_contains_matches_any_of_several_strings() -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    results = store.search(QUESTION, k=3, contains=["35-1/2", "17.875"])

    assert ids(results) == [FOOTNOTE_8_ID, DOUBLE_HUNG_ID]


def test_contains_filters_before_taking_k() -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    # The vent casement row scores highest but does not hold the string.
    results = store.search(QUESTION, k=1, contains=["17.875"])

    assert ids(results) == [DOUBLE_HUNG_ID]


def test_contains_without_a_match_returns_nothing() -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    assert store.search(QUESTION, k=3, contains=["12604"]) == []


def test_contains_an_empty_list_matches_nothing() -> None:
    # Rows holding any of no strings are none; a caller with no identifiers
    # skips the identifier search instead of getting a second dense search.
    store = MemoryStore(rows(), [], BGE_SMALL)

    assert store.search(QUESTION, k=3, contains=[]) == []


def test_contains_rejects_an_empty_string() -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    with pytest.raises(ValueError, match="empty string"):
        store.search(QUESTION, k=3, contains=["35-1/2", ""])


def test_contains_is_a_plain_substring() -> None:
    # Rejecting 126045 for 12604 is the query step's job, on the returned rows.
    fl_number = Row("a.pdf::p1::table_row::0", "FL #: 126045", [1.0, 0.0, 0.0])
    store = MemoryStore([fl_number], [], BGE_SMALL)

    assert ids(store.search(QUESTION, k=1, contains=["12604"])) == [fl_number.id]


@pytest.mark.parametrize("pattern", ["%", "_", "\\", "'", "17_1/2", "17%"])
def test_contains_treats_pattern_characters_literally(pattern: str) -> None:
    # SQL LIKE reads % and _ as wildcards and \ as an escape; the filter must
    # not, so the Postgres store gets the same cases.
    store = MemoryStore(rows(), [], BGE_SMALL)

    assert store.search(QUESTION, k=3, contains=[pattern]) == []


def test_contains_matches_a_quote_literally() -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    results = store.search(QUESTION, k=3, contains=['37-1/2"'])

    assert ids(results) == [VENT_CASEMENT_ID]


PARENT_ID = "impervia-spec-sheet-pros.pdf::p2::table::0"
PARENT_TEXT = "## Product Specifications\n\n| Style | Min. Width | ..."


@dataclass(frozen=True, slots=True)
class Table:
    """A table parent as chunking hands it over, frozen like its records."""

    id: str
    text: str
    source: str
    page: int


def table() -> Table:
    return Table(PARENT_ID, PARENT_TEXT, "impervia-spec-sheet-pros.pdf", 2)


def test_memory_store_is_a_store() -> None:
    # mypy checks the assignment, so a missing or mistyped member fails.
    store: Store = MemoryStore(rows(), [table()], BGE_SMALL)

    assert store.embedding_model() == BGE_SMALL.identity


def test_a_frozen_table_record_is_a_stored_parent() -> None:
    parent: StoredParent = table()

    assert parent.source == "impervia-spec-sheet-pros.pdf"


def test_get_returns_the_chunks_in_the_requested_order() -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    fetched = store.get([FOOTNOTE_8_ID, VENT_CASEMENT_ID])

    assert fetched == [
        StoredRecord(
            FOOTNOTE_8_ID,
            FOOTNOTE_8,
            {"page": 3, "embedding_model": BGE_SMALL.identity},
        ),
        StoredRecord(
            VENT_CASEMENT_ID,
            VENT_CASEMENT,
            {"page": 2, "embedding_model": BGE_SMALL.identity},
        ),
    ]


def test_get_skips_unknown_ids() -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    fetched = store.get(["missing.pdf::p1::footnote::0", FOOTNOTE_8_ID])

    assert [record.id for record in fetched] == [FOOTNOTE_8_ID]


def test_get_returns_a_repeated_id_once() -> None:
    store = MemoryStore(rows(), [], BGE_SMALL)

    fetched = store.get([FOOTNOTE_8_ID, VENT_CASEMENT_ID, FOOTNOTE_8_ID])

    assert [record.id for record in fetched] == [FOOTNOTE_8_ID, VENT_CASEMENT_ID]


def test_get_of_no_ids_is_empty() -> None:
    assert MemoryStore(rows(), [], BGE_SMALL).get([]) == []


def test_get_parent_returns_source_and_page_as_metadata() -> None:
    store = MemoryStore(rows(), [table()], BGE_SMALL)

    assert store.get_parent(PARENT_ID) == StoredRecord(
        PARENT_ID,
        PARENT_TEXT,
        {"source": "impervia-spec-sheet-pros.pdf", "page": 2},
    )


def test_get_parent_of_an_unknown_id_is_none() -> None:
    store = MemoryStore(rows(), [table()], BGE_SMALL)

    assert store.get_parent("impervia-spec-sheet-pros.pdf::p2::table::1") is None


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
