"""Integration tests for fetching by id and one snapshot per query."""

import pytest
from store_records import (
    BGE_SMALL,
    FOOTNOTE_8,
    FOOTNOTE_8_ID,
    PARENT_ID,
    QUESTION,
    VENT_CASEMENT,
    VENT_CASEMENT_ID,
    Row,
    rows,
    table,
)

from catalog_rag.pg_store import PgStore
from catalog_rag.store import (
    Store,
    StoreMismatchError,
    StoreTables,
    empty_store_message,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def store(pg_url: str, pg_tables: StoreTables) -> PgStore:
    store = PgStore(pg_url, pg_tables.chunks)
    store.sync(rows(), [table()], BGE_SMALL)
    return store


def rewritten_footnote() -> list[Row]:
    """The answer-key rows after a re-ingest that rewrote footnote 8."""
    return [
        Row(row.id, "Footnote 8 rewritten", row.embedding, row.metadata)
        if row.id == FOOTNOTE_8_ID
        else row
        for row in rows()
    ]


def test_pg_store_is_a_store(store: PgStore) -> None:
    # mypy checks the assignment, so a missing or mistyped member fails.
    typed: Store = store

    assert typed.embedding_model() == BGE_SMALL.identity


def test_a_query_does_not_see_an_ingest_that_commits_while_it_runs(
    pg_url: str, pg_tables: StoreTables, store: PgStore
) -> None:
    other_ingest = PgStore(pg_url, pg_tables.chunks)

    with store.read():
        [before] = store.get([FOOTNOTE_8_ID])
        # Ids are position based, so after a re-ingest the same id can hold
        # another footnote; one query must not mix the two ingests.
        other_ingest.sync(rewritten_footnote(), [table()], BGE_SMALL)
        [during] = store.get([FOOTNOTE_8_ID])
        nearest = store.search(QUESTION, k=3)

    assert before.text == during.text == FOOTNOTE_8
    texts = {result.id: result.text for result in nearest}
    assert texts[FOOTNOTE_8_ID] == FOOTNOTE_8
    [after] = store.get([FOOTNOTE_8_ID])
    assert after.text == "Footnote 8 rewritten"


def test_reads_outside_a_query_see_each_commit(
    pg_url: str, pg_tables: StoreTables, store: PgStore
) -> None:
    store.get([FOOTNOTE_8_ID])

    PgStore(pg_url, pg_tables.chunks).sync(rewritten_footnote(), [], BGE_SMALL)

    assert store.get([FOOTNOTE_8_ID])[0].text == "Footnote 8 rewritten"
    assert store.get_parent(PARENT_ID) is None


def test_reads_nest(store: PgStore) -> None:
    with store.read(), store.read():
        assert store.get([FOOTNOTE_8_ID])[0].id == FOOTNOTE_8_ID
        assert store.search(QUESTION, k=1)[0].id == VENT_CASEMENT_ID
        assert store.get_parent(PARENT_ID) is not None
        assert store.embedding_model() == BGE_SMALL.identity


def test_a_query_of_a_missing_store_raises_on_entry(
    pg_url: str, pg_tables: StoreTables
) -> None:
    store = PgStore(pg_url, pg_tables.chunks)

    with pytest.raises(StoreMismatchError) as caught, store.read():
        pytest.fail("the block must not run")

    assert str(caught.value) == empty_store_message(pg_tables.chunks)


def test_a_failed_query_does_not_leave_its_snapshot_open(store: PgStore) -> None:
    with pytest.raises(StoreMismatchError), store.read():
        store.search([1.0, 0.0, 0.0, 0.0], k=1)

    # A new query reads again, outside and inside read().
    assert store.search(QUESTION, k=1)[0].id == VENT_CASEMENT_ID
    with store.read():
        assert store.get([VENT_CASEMENT_ID])[0].text == VENT_CASEMENT
