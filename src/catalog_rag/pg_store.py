"""The Postgres store: chunks and table parents in Postgres with pgvector."""

import os
import re
from dataclasses import dataclass

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from catalog_rag.store import (
    StoreMismatchError,
    StoreModel,
    StoreTables,
    empty_store_message,
    mismatch_message,
)

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/screen"
)

# libpq waits without limit by default, so a host that drops packets instead
# of refusing them would hang the command.
_CONNECT_TIMEOUT_SECONDS = 5

_START_HINT = "if it is not running, start it with: docker compose up -d --wait"


# The type Postgres reports for a pgvector column, such as "vector(384)".
_VECTOR_TYPE = re.compile(r"vector\((\d+)\)")

# Stands in for the model of a table that has no rows, in the mismatch message.
_NO_CHUNKS = "no chunks"


class StoreUnavailableError(Exception):
    """Postgres cannot be reached, or refuses the connection."""


@dataclass(frozen=True, slots=True)
class StoreState:
    """What a store holds, read before every write and every query.

    Attributes:
        dimension: Values per vector of the chunk table's `embedding` column,
            None when the table does not exist.
        identity: The `embedding_model` of the stored chunks, None when there
            are none.
    """

    dimension: int | None
    identity: str | None


def connect(url: str) -> psycopg.Connection[tuple[object, ...]]:
    """Open a connection, turning a failure into one line that names the fix.

    Args:
        url: A libpq URL, such as DATABASE_URL.

    Returns:
        An open connection, outside any transaction.

    Raises:
        StoreUnavailableError: If the connection fails, with the server and
            the reason but never the password, and the driver's error as its
            cause.
    """
    try:
        return psycopg.connect(url, connect_timeout=_CONNECT_TIMEOUT_SECONDS)
    except psycopg.OperationalError as err:
        raise StoreUnavailableError(
            f"cannot connect to Postgres at {_server(url)}: {_reason(err)}; "
            f"{_START_HINT}"
        ) from err


def drop_store(
    conn: psycopg.Connection[tuple[object, ...]], tables: StoreTables
) -> None:
    """Drop both tables of a store, if they exist, in the caller's transaction.

    Args:
        conn: An open connection.
        tables: The store to drop.
    """
    conn.execute(
        sql.SQL("DROP TABLE IF EXISTS {}, {}").format(
            sql.Identifier(tables.chunks), sql.Identifier(tables.parents)
        )
    )


def _server(url: str) -> str:
    """Name the server of a URL without its user or password.

    Args:
        url: A libpq URL.

    Returns:
        Host and port, libpq's defaults filled in.

    Example:
        >>> _server("postgresql://postgres:secret@localhost:5432/screen")
        'localhost:5432'
    """
    parts = conninfo_to_dict(url)
    return f"{parts.get('host', 'localhost')}:{parts.get('port', '5432')}"


def _reason(err: psycopg.OperationalError) -> str:
    r"""Shorten the driver's error to the reason the server gave.

    libpq writes one paragraph per address it tried (127.0.0.1 and ::1 for
    localhost), each "connection to server at ..., port 5432 failed: <reason>".
    The first line's reason is enough, with runs of spaces closed up.

    Args:
        err: The connection error.

    Returns:
        Such as 'password authentication failed for user "postgres"'.

    Example:
        >>> _reason(psycopg.OperationalError(
        ...     'connection failed: connection to server at "::1", port 5432 '
        ...     'failed: FATAL:  database "nodb" does not exist\nMultiple ...'
        ... ))
        'database "nodb" does not exist'
    """
    first_line = str(err).splitlines()[0] if str(err) else "unknown error"
    reason = first_line.rsplit("failed: ", 1)[-1]
    return re.sub(r"\s+", " ", reason.removeprefix("FATAL:")).strip()


def read_state(
    conn: psycopg.Connection[tuple[object, ...]], tables: StoreTables
) -> StoreState:
    """Read a store's vector dimension and model.

    The dimension comes from the system catalog, because
    `CREATE TABLE IF NOT EXISTS` keeps an existing `vector(384)` column
    silently when a 768-dimension model asks for `vector(768)`.
    One row is enough for the model, because every write is checked, so all
    rows share one model.

    Args:
        conn: An open connection.
        tables: The store to read.

    Returns:
        The store's state, with None for a missing table or an empty one.

    Raises:
        StoreMismatchError: If the chunk table has no `embedding` column, or
            one that is not a pgvector `vector(N)`.
    """
    # Step 1: does the chunk table exist? For a new comparison store such as
    # chunks_e5_small, not yet.
    exists = conn.execute("SELECT to_regclass(%s)", (tables.chunks,)).fetchone()
    if exists is None or exists[0] is None:
        return StoreState(dimension=None, identity=None)
    # Step 2: its vector column type, such as vector(384), from pg_attribute,
    # the catalog of every table's columns.
    column = conn.execute(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = to_regclass(%s) AND attname = 'embedding' "
        "AND NOT attisdropped",
        (tables.chunks,),
    ).fetchone()
    if column is None:
        raise StoreMismatchError(
            f"table {tables.chunks} has no embedding column, it is not a store"
        )
    dimension = vector_dimension(tables.chunks, str(column[0]))
    # Step 3: the model of any one stored chunk, such as bge-small@5c38ec7...
    model = conn.execute(
        sql.SQL("SELECT metadata->>'embedding_model' FROM {} LIMIT 1").format(
            sql.Identifier(tables.chunks)
        )
    ).fetchone()
    identity = None if model is None or model[0] is None else str(model[0])
    return StoreState(dimension=dimension, identity=identity)


def vector_dimension(table: str, column_type: str) -> int:
    """Read the dimension from a pgvector column type.

    Args:
        table: The chunk table, for the message.
        column_type: The type Postgres reports, such as "vector(384)".

    Returns:
        The number of values per vector.

    Raises:
        StoreMismatchError: If the type is not `vector(N)`, such as a bare
            `vector` or a `halfvec(384)` made by hand.

    Example:
        >>> vector_dimension("chunks", "vector(384)")
        384
    """
    match = _VECTOR_TYPE.fullmatch(column_type)
    if match is None:
        raise StoreMismatchError(
            f"column {table}.embedding is {column_type}, not vector(N)"
        )
    return int(match.group(1))


def check_write(table: str, state: StoreState, wanted: StoreModel) -> None:
    """Refuse to write one model's vectors into another model's store.

    | Store                    | Write                           |
    |--------------------------|---------------------------------|
    | missing                  | passes, the tables are created  |
    | empty, same dimension    | passes                          |
    | same model and dimension | passes                          |
    | other model or dimension | `StoreMismatchError`            |

    Args:
        table: The store's chunk table, for the message.
        state: What the store holds.
        wanted: The model of this write.

    Raises:
        StoreMismatchError: With the message that names both fixes.
    """
    if state.dimension is None:
        return
    same_dimension = state.dimension == wanted.dimension
    same_model = state.identity is None or state.identity == wanted.identity
    if same_dimension and same_model:
        return
    stored = StoreModel(state.identity or _NO_CHUNKS, state.dimension)
    raise StoreMismatchError(mismatch_message(table, stored, wanted))


def check_read(table: str, state: StoreState) -> StoreModel:
    """Make sure a store has chunks to search, and say which model they need.

    A query embeds the question with the model the store names, so there is
    no other model to compare with here; the vector's dimension is checked
    against the returned model when searching.

    Args:
        table: The store's chunk table, for the message.
        state: What the store holds.

    Returns:
        The store's model and dimension.

    Raises:
        StoreMismatchError: With the empty-store message, if the store is
            missing or holds no chunks.
    """
    if state.dimension is None or state.identity is None:
        raise StoreMismatchError(empty_store_message(table))
    return StoreModel(state.identity, state.dimension)
