"""Integration tests for searching the Postgres store.

The cases are the in-memory store's, so both stores answer a question alike.
"""

from collections.abc import Sequence

import numpy as np
import pytest
from store_records import (
    BGE_SMALL,
    DOUBLE_HUNG_ID,
    FOOTNOTE_8_ID,
    QUESTION,
    VENT_CASEMENT,
    VENT_CASEMENT_ID,
    Row,
    rows,
    table,
)

from catalog_rag.pg_store import PgStore
from catalog_rag.store import (
    SearchResult,
    StoreMismatchError,
    StoreTables,
    empty_store_message,
)

pytestmark = pytest.mark.integration


def ids(results: Sequence[SearchResult]) -> list[str]:
    return [result.id for result in results]


def filled_store(url: str, tables: StoreTables, chunks: Sequence[Row]) -> PgStore:
    store = PgStore(url, tables.chunks)
    store.sync(chunks, [table()], BGE_SMALL)
    return store


@pytest.fixture
def store(pg_url: str, pg_tables: StoreTables) -> PgStore:
    """The answer-key rows: vent casement 1.0, footnote 8 0.6, Double-Hung 0.0."""
    return filled_store(pg_url, pg_tables, rows())


def test_search_returns_nearest_first_with_cosine_scores(store: PgStore) -> None:
    results = store.search(QUESTION, k=3)

    assert ids(results) == [VENT_CASEMENT_ID, FOOTNOTE_8_ID, DOUBLE_HUNG_ID]
    by_id = {row.id: row.embedding for row in rows()}
    expected = [float(np.dot(QUESTION, by_id[result.id])) for result in results]
    assert [result.score for result in results] == pytest.approx(expected, abs=1e-5)


def test_search_returns_text_and_metadata_with_the_model(store: PgStore) -> None:
    [best] = store.search(QUESTION, k=1)

    assert best == SearchResult(
        id=VENT_CASEMENT_ID,
        text=VENT_CASEMENT,
        metadata={"page": 2, "embedding_model": BGE_SMALL.identity},
        score=best.score,
    )


@pytest.mark.parametrize(("k", "expected"), [(1, 1), (2, 2), (3, 3), (10, 3)])
def test_search_returns_at_most_k(store: PgStore, k: int, expected: int) -> None:
    assert len(store.search(QUESTION, k=k)) == expected


@pytest.mark.parametrize("k", [0, -1])
def test_search_rejects_k_below_one(store: PgStore, k: int) -> None:
    with pytest.raises(ValueError, match="k must be at least 1"):
        store.search(QUESTION, k=k)


def test_equal_scores_are_ordered_by_id(pg_url: str, pg_tables: StoreTables) -> None:
    later = Row("b.pdf::p1::body::0", "same text", [1.0, 0.0, 0.0])
    earlier = Row("a.pdf::p1::body::0", "same text", [1.0, 0.0, 0.0])
    store = filled_store(pg_url, pg_tables, [later, earlier])

    assert ids(store.search(QUESTION, k=2)) == [earlier.id, later.id]


def test_search_rejects_a_vector_of_another_dimension(store: PgStore) -> None:
    # Postgres would raise "different vector dimensions 3 and 4" instead.
    with pytest.raises(StoreMismatchError, match="4 values, the store holds 3"):
        store.search([1.0, 0.0, 0.0, 0.0], k=1)


def test_searching_a_missing_store_raises(pg_url: str, pg_tables: StoreTables) -> None:
    with pytest.raises(StoreMismatchError) as caught:
        PgStore(pg_url, pg_tables.chunks).search(QUESTION, k=1)

    assert str(caught.value) == empty_store_message(pg_tables.chunks)


def test_searching_an_empty_store_raises(pg_url: str, pg_tables: StoreTables) -> None:
    store = filled_store(pg_url, pg_tables, [])

    with pytest.raises(StoreMismatchError) as caught:
        store.search(QUESTION, k=1)

    assert str(caught.value) == empty_store_message(pg_tables.chunks)


def test_embedding_model_is_the_identity_of_a_filled_store(store: PgStore) -> None:
    assert store.embedding_model() == BGE_SMALL.identity


def test_embedding_model_of_a_missing_or_empty_store_is_none(
    pg_url: str, pg_tables: StoreTables
) -> None:
    store = PgStore(pg_url, pg_tables.chunks)
    assert store.embedding_model() is None

    store.sync([], [], BGE_SMALL)
    assert store.embedding_model() is None


def test_contains_matches_case_insensitively(store: PgStore) -> None:
    results = store.search(QUESTION, k=3, contains=["VENT CASEMENT"])

    # The row writes "Vent Casement", the footnote "Vent casement".
    assert ids(results) == [VENT_CASEMENT_ID, FOOTNOTE_8_ID]


def test_contains_matches_any_of_several_strings(store: PgStore) -> None:
    results = store.search(QUESTION, k=3, contains=["35-1/2", "17.875"])

    assert ids(results) == [FOOTNOTE_8_ID, DOUBLE_HUNG_ID]


def test_contains_filters_before_taking_k(store: PgStore) -> None:
    # The vent casement row scores highest but does not hold the string.
    results = store.search(QUESTION, k=1, contains=["17.875"])

    assert ids(results) == [DOUBLE_HUNG_ID]


def test_contains_without_a_match_returns_nothing(store: PgStore) -> None:
    assert store.search(QUESTION, k=3, contains=["12604"]) == []


def test_contains_an_empty_list_matches_nothing(store: PgStore) -> None:
    assert store.search(QUESTION, k=3, contains=[]) == []


def test_contains_rejects_an_empty_string(store: PgStore) -> None:
    with pytest.raises(ValueError, match="empty string"):
        store.search(QUESTION, k=3, contains=["35-1/2", ""])


def test_contains_is_a_plain_substring(pg_url: str, pg_tables: StoreTables) -> None:
    fl_number = Row("a.pdf::p1::table_row::0", "FL #: 126045", [1.0, 0.0, 0.0])
    store = filled_store(pg_url, pg_tables, [fl_number])

    assert ids(store.search(QUESTION, k=1, contains=["12604"])) == [fl_number.id]


@pytest.mark.parametrize("pattern", ["%", "_", "\\", "'", "17_1/2", "17%"])
def test_contains_treats_pattern_characters_literally(
    store: PgStore, pattern: str
) -> None:
    # Under LIKE, % and _ would be wildcards and \ an escape, and 17_1/2 would
    # match the vent casement row's 17-1/2.
    assert store.search(QUESTION, k=3, contains=[pattern]) == []


def test_contains_matches_a_quote_literally(store: PgStore) -> None:
    results = store.search(QUESTION, k=3, contains=['37-1/2"'])

    assert ids(results) == [VENT_CASEMENT_ID]
