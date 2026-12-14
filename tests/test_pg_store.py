"""Tests for the Postgres store; those marked integration need the database."""

import socket
from unittest.mock import patch

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict
from psycopg.types.json import Jsonb
from store_records import Row

from catalog_rag.pg_store import (
    PgStore,
    StoreState,
    StoreUnavailableError,
    check_read,
    check_write,
    connect,
    drop_store,
    read_state,
    vector_dimension,
)
from catalog_rag.store import (
    StoreMismatchError,
    StoreModel,
    StoreTables,
    empty_store_message,
    store_tables,
)

START_HINT = "if it is not running, start it with: docker compose up -d --wait"


def closed_port() -> int:
    # Bind to a free port and release it, so nothing listens there.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


def test_parent_name_is_reserved_even_before_the_first_sync() -> None:
    # Creating this store first would let a later sync of chunks erase its vectors.
    with pytest.raises(ValueError, match="chunks_parents"):
        PgStore(table="chunks_parents")


def test_an_unreachable_database_gives_one_line_naming_the_fix() -> None:
    port = closed_port()

    # 127.0.0.1 rather than localhost: libpq also tries ::1 for localhost, and
    # the message names the first failure, which on a host without IPv6, such
    # as a Docker container, is "Cannot assign requested address".
    with pytest.raises(StoreUnavailableError) as caught:
        connect(f"postgresql://postgres:s3cret-pw@127.0.0.1:{port}/screen")

    assert str(caught.value) == (
        f"cannot connect to Postgres at 127.0.0.1:{port}: Connection refused; "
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

    # The server comes from DATABASE_URL: localhost on the host, db in Docker.
    parts = conninfo_to_dict(pg_url)
    server = f"{parts['host']}:{parts['port']}"
    message = str(caught.value)
    assert message.startswith(f"cannot connect to Postgres at {server}: ")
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


BGE_SMALL = StoreModel("bge-small@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", 384)
E5_SMALL = StoreModel("e5-small@ffb93f3bd4047442299a41ebb6fa998a38507c52", 384)
FAKE_768 = StoreModel("fake-768d-510t@0", 768)

MISSING = StoreState(dimension=None, identity=None)
EMPTY_384 = StoreState(dimension=384, identity=None)
HOLDS_BGE = StoreState(dimension=384, identity=BGE_SMALL.identity)


@pytest.mark.parametrize(
    ("column_type", "dimension"), [("vector(384)", 384), ("vector(3)", 3)]
)
def test_vector_dimension_reads_the_column_type(
    column_type: str, dimension: int
) -> None:
    assert vector_dimension("chunks", column_type) == dimension


@pytest.mark.parametrize("column_type", ["vector", "real[]", "halfvec(384)"])
def test_vector_dimension_rejects_other_column_types(column_type: str) -> None:
    with pytest.raises(StoreMismatchError, match=r"column chunks\.embedding is"):
        vector_dimension("chunks", column_type)


@pytest.mark.parametrize("state", [MISSING, EMPTY_384, HOLDS_BGE])
def test_a_write_of_the_same_model_or_into_nothing_passes(state: StoreState) -> None:
    check_write("chunks", state, BGE_SMALL)


@pytest.mark.parametrize(
    ("dimension", "identity"), [(383, BGE_SMALL.identity), (384, E5_SMALL.identity)]
)
def test_invalid_chunk_is_rejected_before_connecting(
    dimension: int, identity: str
) -> None:
    row = Row("spec.pdf::p1::body::0", "Double-Hung", [1.0] + [0.0] * (dimension - 1))
    row.metadata["embedding_model"] = identity
    with (
        patch("catalog_rag.pg_store.connect") as connect_mock,
        pytest.raises(StoreMismatchError),
    ):
        PgStore().sync([row], [], BGE_SMALL)
    connect_mock.assert_not_called()


def test_a_write_of_another_model_with_the_same_dimension_fails() -> None:
    # bge-small and e5-small both give 384 values, so only the identity
    # tells them apart.
    with pytest.raises(StoreMismatchError) as caught:
        check_write("chunks", HOLDS_BGE, E5_SMALL)

    assert BGE_SMALL.identity in str(caught.value)
    assert E5_SMALL.identity in str(caught.value)


def test_a_write_of_another_dimension_fails() -> None:
    with pytest.raises(StoreMismatchError, match=r"vector\(768\)"):
        check_write("chunks", HOLDS_BGE, FAKE_768)


def test_a_write_of_another_dimension_into_an_empty_table_fails() -> None:
    # Postgres would refuse every insert; rebuilding is the explicit fix.
    with pytest.raises(StoreMismatchError) as caught:
        check_write("chunks", EMPTY_384, FAKE_768)

    assert str(caught.value).startswith("table chunks holds no chunks vector(384)")


@pytest.mark.parametrize("state", [MISSING, EMPTY_384])
def test_a_read_of_an_empty_store_fails(state: StoreState) -> None:
    with pytest.raises(StoreMismatchError) as caught:
        check_read("chunks_e5_small", state)

    assert str(caught.value) == empty_store_message("chunks_e5_small")


def test_a_read_of_a_filled_store_gives_its_model() -> None:
    assert check_read("chunks", HOLDS_BGE) == BGE_SMALL


def create_chunk_table(conn: psycopg.Connection[tuple[object, ...]], name: str) -> None:
    conn.execute(
        psycopg.sql.SQL(
            "CREATE TABLE {} (id text PRIMARY KEY, text text NOT NULL, "
            "metadata jsonb NOT NULL, embedding vector(3))"
        ).format(psycopg.sql.Identifier(name))
    )


@pytest.mark.integration
def test_read_state_of_a_missing_store(pg_url: str, pg_tables: StoreTables) -> None:
    with connect(pg_url) as conn:
        assert read_state(conn, pg_tables) == MISSING


@pytest.mark.integration
def test_read_state_of_an_empty_store_has_only_the_dimension(
    pg_url: str, pg_tables: StoreTables
) -> None:
    with connect(pg_url) as conn:
        create_chunk_table(conn, pg_tables.chunks)

        assert read_state(conn, pg_tables) == StoreState(dimension=3, identity=None)


@pytest.mark.integration
def test_read_state_of_a_filled_store_has_the_model(
    pg_url: str, pg_tables: StoreTables
) -> None:
    with connect(pg_url) as conn:
        create_chunk_table(conn, pg_tables.chunks)
        conn.execute(
            psycopg.sql.SQL(
                "INSERT INTO {} VALUES ('a.pdf::p1::body::0', 'text', %s, '[1, 0, 0]')"
            ).format(psycopg.sql.Identifier(pg_tables.chunks)),
            (Jsonb({"embedding_model": BGE_SMALL.identity}),),
        )

        assert read_state(conn, pg_tables) == StoreState(3, BGE_SMALL.identity)


@pytest.mark.integration
def test_read_state_rejects_a_table_without_vectors(
    pg_url: str, pg_tables: StoreTables
) -> None:
    with connect(pg_url) as conn:
        conn.execute(
            psycopg.sql.SQL("CREATE TABLE {} (id text PRIMARY KEY)").format(
                psycopg.sql.Identifier(pg_tables.chunks)
            )
        )

        with pytest.raises(StoreMismatchError, match="has no embedding column"):
            read_state(conn, pg_tables)
