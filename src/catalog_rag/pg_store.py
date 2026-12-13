"""The Postgres store: chunks and table parents in Postgres with pgvector."""

import os
import re

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from catalog_rag.store import StoreTables

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/screen"
)

# libpq waits without limit by default, so a host that drops packets instead
# of refusing them would hang the command.
_CONNECT_TIMEOUT_SECONDS = 5

_START_HINT = "if it is not running, start it with: docker compose up -d --wait"


class StoreUnavailableError(Exception):
    """Postgres cannot be reached, or refuses the connection."""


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
