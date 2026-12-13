"""Tests for the Postgres store; those marked integration need the database."""

import socket

import psycopg
import pytest

from catalog_rag.pg_store import StoreUnavailableError, connect, drop_store
from catalog_rag.store import StoreTables, store_tables

START_HINT = "if it is not running, start it with: docker compose up -d --wait"


def closed_port() -> int:
    # Bind to a free port and release it, so nothing listens there.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


def test_an_unreachable_database_gives_one_line_naming_the_fix() -> None:
    port = closed_port()

    with pytest.raises(StoreUnavailableError) as caught:
        connect(f"postgresql://postgres:s3cret-pw@localhost:{port}/screen")

    assert str(caught.value) == (
        f"cannot connect to Postgres at localhost:{port}: Connection refused; "
        f"{START_HINT}"
    )
    assert isinstance(caught.value.__cause__, psycopg.OperationalError)


def test_the_message_never_shows_the_password() -> None:
    port = closed_port()

    with pytest.raises(StoreUnavailableError) as caught:
        connect(f"postgresql://postgres:s3cret-pw@localhost:{port}/screen")

    assert "s3cret-pw" not in str(caught.value)


@pytest.mark.integration
def test_a_wrong_password_names_the_reason(pg_url: str) -> None:
    wrong = pg_url.replace("postgres:postgres@", "postgres:wrong-pw@")
    assert wrong != pg_url

    with pytest.raises(StoreUnavailableError) as caught:
        connect(wrong)

    message = str(caught.value)
    assert message.startswith("cannot connect to Postgres at localhost:5432: ")
    assert 'password authentication failed for user "postgres"' in message
    assert "wrong-pw" not in message
    assert "\n" not in message


@pytest.mark.integration
def test_connect_opens_a_working_connection(pg_url: str) -> None:
    with connect(pg_url) as conn:
        row = conn.execute("SELECT 1").fetchone()

    assert row == (1,)


@pytest.mark.integration
def test_each_test_gets_its_own_store_name(pg_tables: StoreTables) -> None:
    assert pg_tables.chunks.startswith("t_")
    assert store_tables(pg_tables.chunks) == pg_tables
    assert pg_tables.chunks != "chunks"


@pytest.mark.integration
def test_drop_store_removes_both_tables(pg_url: str, pg_tables: StoreTables) -> None:
    with connect(pg_url) as conn:
        for table in (pg_tables.chunks, pg_tables.parents):
            conn.execute(
                psycopg.sql.SQL("CREATE TABLE {} (id text PRIMARY KEY)").format(
                    psycopg.sql.Identifier(table)
                )
            )

        drop_store(conn, pg_tables)

        for table in (pg_tables.chunks, pg_tables.parents):
            row = conn.execute("SELECT to_regclass(%s)", (table,)).fetchone()
            assert row == (None,)


@pytest.mark.integration
def test_drop_store_of_a_missing_store_does_nothing(
    pg_url: str, pg_tables: StoreTables
) -> None:
    with connect(pg_url) as conn:
        drop_store(conn, pg_tables)
