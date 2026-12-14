"""Integration tests for searching missing or empty Postgres stores."""

import pytest
from store_records import (
    BGE_SMALL,
    QUESTION,
    table,
)

from catalog_rag.pg_store import PgStore
from catalog_rag.store import (
    StoreMismatchError,
    StoreTables,
    empty_store_message,
)

pytestmark = pytest.mark.integration


def test_searching_a_missing_store_raises(pg_url: str, pg_tables: StoreTables) -> None:
    with pytest.raises(StoreMismatchError) as caught:
        PgStore(pg_url, pg_tables.chunks).search(QUESTION, k=1)

    assert str(caught.value) == empty_store_message(pg_tables.chunks)


def test_searching_an_empty_store_raises(pg_url: str, pg_tables: StoreTables) -> None:
    store = PgStore(pg_url, pg_tables.chunks)
    store.sync([], [table()], BGE_SMALL)

    with pytest.raises(StoreMismatchError) as caught:
        store.search(QUESTION, k=1)

    assert str(caught.value) == empty_store_message(pg_tables.chunks)


def test_embedding_model_of_a_missing_or_empty_store_is_none(
    pg_url: str, pg_tables: StoreTables
) -> None:
    store = PgStore(pg_url, pg_tables.chunks)
    assert store.embedding_model() is None

    store.sync([], [], BGE_SMALL)
    assert store.embedding_model() is None
