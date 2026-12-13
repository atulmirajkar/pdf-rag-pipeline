"""Integration tests for writing an ingest into the Postgres store."""

import time
from typing import Any

import pytest
from psycopg import sql
from store_records import (
    BGE_SMALL,
    DOUBLE_HUNG_ID,
    FOOTNOTE_8_ID,
    PARENT_ID,
    PARENT_TEXT,
    VENT_CASEMENT,
    VENT_CASEMENT_ID,
    Row,
    rows,
    table,
)

from catalog_rag.pg_store import (
    PgStore,
    StoreBusyError,
    StoreState,
    SyncReport,
    connect,
    read_state,
)
from catalog_rag.store import StoreTables
from catalog_rag.tables import TableParent

pytestmark = pytest.mark.integration

# id, text, metadata and the vector as Postgres prints it.
type StoredRow = tuple[str, str, dict[str, Any], str]


def stored_rows(url: str, table_name: str) -> list[StoredRow]:
    with connect(url) as conn:
        fetched = conn.execute(
            sql.SQL(
                "SELECT id, text, metadata, embedding::text FROM {} ORDER BY id"
            ).format(sql.Identifier(table_name))
        ).fetchall()
    return [(str(a), str(b), dict(c), str(d)) for a, b, c, d in fetched]


def stored_parents(url: str, table_name: str) -> list[tuple[str, str, dict[str, Any]]]:
    with connect(url) as conn:
        fetched = conn.execute(
            sql.SQL("SELECT id, text, metadata FROM {} ORDER BY id").format(
                sql.Identifier(table_name)
            )
        ).fetchall()
    return [(str(a), str(b), dict(c)) for a, b, c in fetched]


def test_a_first_sync_creates_the_store(pg_url: str, pg_tables: StoreTables) -> None:
    store = PgStore(pg_url, pg_tables.chunks)

    store.sync(rows(), [table()], BGE_SMALL)

    with connect(pg_url) as conn:
        assert read_state(conn, pg_tables) == StoreState(3, BGE_SMALL.identity)
    assert [row[0] for row in stored_rows(pg_url, pg_tables.chunks)] == sorted(
        row.id for row in rows()
    )


def test_every_row_names_the_model(pg_url: str, pg_tables: StoreTables) -> None:
    PgStore(pg_url, pg_tables.chunks).sync(rows(), [table()], BGE_SMALL)

    vent_casement = next(
        row
        for row in stored_rows(pg_url, pg_tables.chunks)
        if row[0] == VENT_CASEMENT_ID
    )
    assert vent_casement == (
        VENT_CASEMENT_ID,
        VENT_CASEMENT,
        {"page": 2, "embedding_model": BGE_SMALL.identity},
        "[1,0,0]",
    )


def test_parents_keep_source_and_page(pg_url: str, pg_tables: StoreTables) -> None:
    PgStore(pg_url, pg_tables.chunks).sync(rows(), [table()], BGE_SMALL)

    assert stored_parents(pg_url, pg_tables.parents) == [
        (
            PARENT_ID,
            PARENT_TEXT,
            {"source": "impervia-spec-sheet-pros.pdf", "page": 2},
        )
    ]


def test_a_second_identical_sync_changes_nothing(
    pg_url: str, pg_tables: StoreTables
) -> None:
    store = PgStore(pg_url, pg_tables.chunks)
    store.sync(rows(), [table()], BGE_SMALL)
    first = stored_rows(pg_url, pg_tables.chunks)

    store.sync(rows(), [table()], BGE_SMALL)

    assert stored_rows(pg_url, pg_tables.chunks) == first
    assert len(stored_parents(pg_url, pg_tables.parents)) == 1


def test_a_second_sync_rewrites_a_changed_row(
    pg_url: str, pg_tables: StoreTables
) -> None:
    store = PgStore(pg_url, pg_tables.chunks)
    store.sync(rows(), [table()], BGE_SMALL)
    changed = [
        Row(row.id, "Footnote 8 rewritten", row.embedding, row.metadata)
        if row.id == FOOTNOTE_8_ID
        else row
        for row in rows()
    ]

    store.sync(changed, [table()], BGE_SMALL)

    texts = {row[0]: row[1] for row in stored_rows(pg_url, pg_tables.chunks)}
    assert texts[FOOTNOTE_8_ID] == "Footnote 8 rewritten"
    assert len(texts) == 3


def test_the_report_counts_what_was_written(
    pg_url: str, pg_tables: StoreTables
) -> None:
    report = PgStore(pg_url, pg_tables.chunks).sync(rows(), [table()], BGE_SMALL)

    assert report == SyncReport(
        chunks_written=3,
        parents_written=1,
        chunks_deleted=0,
        parents_deleted=0,
        model=BGE_SMALL,
    )


def test_a_sync_waits_for_another_ingest_of_the_same_store(
    pg_url: str, pg_tables: StoreTables
) -> None:
    store = PgStore(pg_url, pg_tables.chunks, lock_timeout_seconds=1)
    with connect(pg_url) as other_ingest:
        # Another ingest of this store holds its lock until it commits.
        other_ingest.execute(
            "SELECT pg_advisory_xact_lock(hashtext(%s))", (pg_tables.chunks,)
        )
        started = time.monotonic()

        with pytest.raises(StoreBusyError) as caught:
            store.sync(rows(), [table()], BGE_SMALL)

        assert time.monotonic() - started == pytest.approx(1, abs=0.5)
        assert str(caught.value) == (
            f"store {pg_tables.chunks} is being written by another ingest, "
            "gave up after waiting 1 s"
        )

    # The other ingest has committed, so the lock is free.
    assert store.sync(rows(), [table()], BGE_SMALL).chunks_written == 3


def test_an_empty_ingest_creates_an_empty_store(
    pg_url: str, pg_tables: StoreTables
) -> None:
    report = PgStore(pg_url, pg_tables.chunks).sync([], [], BGE_SMALL)

    assert report.chunks_written == 0
    with connect(pg_url) as conn:
        assert read_state(conn, pg_tables) == StoreState(3, None)


def test_a_smaller_ingest_removes_the_stale_rows(
    pg_url: str, pg_tables: StoreTables
) -> None:
    store = PgStore(pg_url, pg_tables.chunks)
    store.sync(rows(), [table()], BGE_SMALL)
    # A chunking change gives the Defender table one row fewer, and the
    # Impervia table parent is no longer produced.
    smaller = [row for row in rows() if row.id != DOUBLE_HUNG_ID]

    report = store.sync(smaller, [], BGE_SMALL)

    assert [row[0] for row in stored_rows(pg_url, pg_tables.chunks)] == sorted(
        row.id for row in smaller
    )
    assert stored_parents(pg_url, pg_tables.parents) == []
    assert (report.chunks_deleted, report.parents_deleted) == (1, 1)


# Two files with the same name in different folders, so only the source path
# tells their rows apart.
DEALER_A = "dealer-a/spec.pdf"
DEALER_B = "dealer-b/spec.pdf"


def dealer_rows(source: str, count: int) -> list[Row]:
    return [
        Row(
            f"{source}::p1::body::{index}",
            f"{source} body {index}",
            [1.0, 0.0, 0.0],
            {"source": source, "page": 1},
        )
        for index in range(count)
    ]


def dealer_parent(source: str) -> TableParent:
    return TableParent(f"{source}::p1::table::0", f"{source} table", source, 1)


def dealer_ingest() -> tuple[list[Row], list[TableParent]]:
    return (
        dealer_rows(DEALER_A, 2) + dealer_rows(DEALER_B, 3),
        [dealer_parent(DEALER_A), dealer_parent(DEALER_B)],
    )


def test_a_failed_source_keeps_its_rows(pg_url: str, pg_tables: StoreTables) -> None:
    store = PgStore(pg_url, pg_tables.chunks)
    store.sync(*dealer_ingest(), BGE_SMALL)

    # dealer-a fails to convert, dealer-b now gives one chunk fewer.
    report = store.sync(
        dealer_rows(DEALER_B, 2),
        [dealer_parent(DEALER_B)],
        BGE_SMALL,
        failed_sources=frozenset({DEALER_A}),
    )

    assert [row[0] for row in stored_rows(pg_url, pg_tables.chunks)] == [
        f"{DEALER_A}::p1::body::0",
        f"{DEALER_A}::p1::body::1",
        f"{DEALER_B}::p1::body::0",
        f"{DEALER_B}::p1::body::1",
    ]
    assert [row[0] for row in stored_parents(pg_url, pg_tables.parents)] == [
        f"{DEALER_A}::p1::table::0",
        f"{DEALER_B}::p1::table::0",
    ]
    assert (report.chunks_deleted, report.parents_deleted) == (1, 0)


def test_a_removed_source_loses_every_row(pg_url: str, pg_tables: StoreTables) -> None:
    store = PgStore(pg_url, pg_tables.chunks)
    store.sync(*dealer_ingest(), BGE_SMALL)

    # dealer-a is removed from the docs folder.
    report = store.sync(dealer_rows(DEALER_B, 3), [dealer_parent(DEALER_B)], BGE_SMALL)

    assert all(
        row[0].startswith(DEALER_B) for row in stored_rows(pg_url, pg_tables.chunks)
    )
    assert [row[0] for row in stored_parents(pg_url, pg_tables.parents)] == [
        f"{DEALER_B}::p1::table::0"
    ]
    assert (report.chunks_deleted, report.parents_deleted) == (2, 1)


def test_a_stale_row_without_a_source_is_removed_when_a_source_failed(
    pg_url: str, pg_tables: StoreTables
) -> None:
    store = PgStore(pg_url, pg_tables.chunks)
    # The answer-key test rows carry no source in their metadata.
    store.sync(rows(), [], BGE_SMALL)

    report = store.sync([], [], BGE_SMALL, failed_sources=frozenset({DEALER_A}))

    assert stored_rows(pg_url, pg_tables.chunks) == []
    assert report.chunks_deleted == 3
