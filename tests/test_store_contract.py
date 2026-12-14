"""Store behavior shared by memory and Postgres."""

from collections.abc import Callable, Sequence

import pytest
from store_records import (
    BGE_SMALL,
    DOUBLE_HUNG_ID,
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

from catalog_rag.pg_store import PgStore
from catalog_rag.store import (
    MemoryStore,
    SearchResult,
    Store,
    StoredRecord,
    StoreMismatchError,
    StoreTables,
)

type StoreFactory = Callable[[Sequence[Row]], Store]


@pytest.fixture(
    params=["memory", pytest.param("postgres", marks=pytest.mark.integration)]
)
def make_store(request: pytest.FixtureRequest) -> StoreFactory:
    """Build stores from the same rows, opening Postgres only for its cases."""
    if request.param == "memory":
        return lambda chunks: MemoryStore(chunks, [table()], BGE_SMALL)

    url: str = request.getfixturevalue("pg_url")
    tables: StoreTables = request.getfixturevalue("pg_tables")

    def postgres_store(chunks: Sequence[Row]) -> Store:
        store = PgStore(url, tables.chunks)
        store.sync(chunks, [table()], BGE_SMALL)
        return store

    return postgres_store


@pytest.fixture
def store(make_store: StoreFactory) -> Store:
    """Populate the selected store with the three answer-key chunks."""
    return make_store(rows())


def ids(results: Sequence[SearchResult]) -> list[str]:
    return [result.id for result in results]


def test_search_returns_nearest_first_with_cosine_scores(store: Store) -> None:
    results = store.search(QUESTION, k=3)

    assert ids(results) == [VENT_CASEMENT_ID, FOOTNOTE_8_ID, DOUBLE_HUNG_ID]
    assert [result.score for result in results] == pytest.approx([1.0, 0.6, 0.0])


def test_search_returns_text_and_metadata_with_the_model(store: Store) -> None:
    [best] = store.search(QUESTION, k=1)

    assert best == SearchResult(
        id=VENT_CASEMENT_ID,
        text=VENT_CASEMENT,
        metadata={"page": 2, "embedding_model": BGE_SMALL.identity},
        score=best.score,
    )
    assert best.score == pytest.approx(1.0)


@pytest.mark.parametrize(("k", "expected"), [(1, 1), (2, 2), (3, 3), (10, 3)])
def test_search_returns_at_most_k(store: Store, k: int, expected: int) -> None:
    assert len(store.search(QUESTION, k=k)) == expected


@pytest.mark.parametrize("k", [0, -1])
def test_search_rejects_k_below_one(store: Store, k: int) -> None:
    with pytest.raises(ValueError, match="k must be at least 1"):
        store.search(QUESTION, k=k)


def test_equal_scores_are_ordered_by_id(make_store: StoreFactory) -> None:
    # Editions of one product repeat rows word for word, so equal vectors are
    # common; ordering ties by id keeps results the same on every run and in
    # every store.
    later = Row("b.pdf::p1::body::0", "same text", [1.0, 0.0, 0.0])
    earlier = Row("a.pdf::p1::body::0", "same text", [1.0, 0.0, 0.0])
    store = make_store([later, earlier])

    assert ids(store.search(QUESTION, k=2)) == [earlier.id, later.id]


def test_search_rejects_a_vector_of_another_dimension(store: Store) -> None:
    with pytest.raises(StoreMismatchError, match="4 values, the store holds 3"):
        store.search([1.0, 0.0, 0.0, 0.0], k=1)


def test_embedding_model_is_the_identity_of_a_filled_store(store: Store) -> None:
    assert store.embedding_model() == BGE_SMALL.identity


def test_contains_matches_case_insensitively(store: Store) -> None:
    results = store.search(QUESTION, k=3, contains=["VENT CASEMENT"])

    # The row writes "Vent Casement", the footnote "Vent casement".
    assert ids(results) == [VENT_CASEMENT_ID, FOOTNOTE_8_ID]


def test_contains_matches_any_of_several_strings(store: Store) -> None:
    results = store.search(QUESTION, k=3, contains=["35-1/2", "17.875"])

    assert ids(results) == [FOOTNOTE_8_ID, DOUBLE_HUNG_ID]


def test_contains_filters_before_taking_k(store: Store) -> None:
    # The vent casement row scores highest but does not hold the string.
    results = store.search(QUESTION, k=1, contains=["17.875"])

    assert ids(results) == [DOUBLE_HUNG_ID]


def test_contains_without_a_match_returns_nothing(store: Store) -> None:
    assert store.search(QUESTION, k=3, contains=["12604"]) == []


def test_contains_an_empty_list_matches_nothing(store: Store) -> None:
    # Rows holding any of no strings are none; a caller with no identifiers
    # skips the identifier search instead of getting a second dense search.
    assert store.search(QUESTION, k=3, contains=[]) == []


def test_contains_rejects_an_empty_string(store: Store) -> None:
    with pytest.raises(ValueError, match="empty string"):
        store.search(QUESTION, k=3, contains=["35-1/2", ""])


def test_contains_is_a_plain_substring(make_store: StoreFactory) -> None:
    # Rejecting 126045 for 12604 is the query step's job, on the returned rows.
    fl_number = Row("a.pdf::p1::table_row::0", "FL #: 126045", [1.0, 0.0, 0.0])
    store = make_store([fl_number])

    assert ids(store.search(QUESTION, k=1, contains=["12604"])) == [fl_number.id]


@pytest.mark.parametrize("pattern", ["%", "_", "\\", "'", "17_1/2", "17%"])
def test_contains_treats_pattern_characters_literally(
    store: Store, pattern: str
) -> None:
    # The filter treats SQL wildcard and escape characters as literal text.
    assert store.search(QUESTION, k=3, contains=[pattern]) == []


def test_contains_matches_a_quote_literally(store: Store) -> None:
    results = store.search(QUESTION, k=3, contains=['37-1/2"'])

    assert ids(results) == [VENT_CASEMENT_ID]


def test_get_returns_the_chunks_in_the_requested_order(store: Store) -> None:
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


def test_get_skips_unknown_ids(store: Store) -> None:
    fetched = store.get(["missing.pdf::p1::footnote::0", FOOTNOTE_8_ID])

    assert [record.id for record in fetched] == [FOOTNOTE_8_ID]


def test_get_returns_a_repeated_id_once(store: Store) -> None:
    fetched = store.get([FOOTNOTE_8_ID, VENT_CASEMENT_ID, FOOTNOTE_8_ID])

    assert [record.id for record in fetched] == [FOOTNOTE_8_ID, VENT_CASEMENT_ID]


def test_get_of_no_ids_is_empty(store: Store) -> None:
    assert store.get([]) == []


def test_get_parent_returns_source_and_page_as_metadata(store: Store) -> None:
    assert store.get_parent(PARENT_ID) == StoredRecord(
        PARENT_ID,
        PARENT_TEXT,
        {"source": "impervia-spec-sheet-pros.pdf", "page": 2},
    )


def test_get_parent_of_an_unknown_id_is_none(store: Store) -> None:
    assert store.get_parent("impervia-spec-sheet-pros.pdf::p2::table::1") is None
