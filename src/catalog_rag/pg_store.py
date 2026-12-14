"""The Postgres store: chunks and table parents in Postgres with pgvector."""

import os
import re
from collections.abc import Generator, Sequence, Set
from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from catalog_rag.store import (
    DEFAULT_TABLE,
    SearchResult,
    StoredChunk,
    StoredRecord,
    StoreMismatchError,
    StoreModel,
    StoreTables,
    check_question,
    check_search,
    check_unique_ids,
    check_vectors,
    empty_store_message,
    mismatch_message,
    parent_metadata,
    store_tables,
    stored_metadata,
)
from catalog_rag.tables import TableParent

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


class StoreBusyError(Exception):
    """Another ingest is writing the same store and did not finish in time."""


@dataclass(frozen=True, slots=True)
class SyncReport:
    """What one ingest wrote, for the ingest summary.

    Attributes:
        chunks_written: Chunk rows inserted or updated.
        parents_written: Table parent rows inserted or updated.
        chunks_deleted: Stale chunk rows removed, whose ids this ingest did not
            produce and whose file did not fail.
        parents_deleted: Stale table parent rows removed, by the same rule.
        model: The model the store holds after the write.
    """

    chunks_written: int
    parents_written: int
    chunks_deleted: int
    parents_deleted: int
    model: StoreModel

    def summary(self, table: str) -> str:
        """Describe the write in the one line the command lines print.

        Args:
            table: The store's chunk table, such as "chunks".

        Returns:
            The summary line.

        Example:
            >>> report = SyncReport(61, 1, 0, 2, StoreModel("bge-small@5c38ec7", 384))
            >>> print(report.summary("chunks"))  # doctest: +NORMALIZE_WHITESPACE
            store chunks: wrote 61 chunks and 1 parent,
            deleted 0 chunks and 2 parents, model bge-small@5c38ec7 vector(384)
        """
        return (
            f"store {table}: wrote {_count(self.chunks_written, 'chunk')} and "
            f"{_count(self.parents_written, 'parent')}, deleted "
            f"{_count(self.chunks_deleted, 'chunk')} and "
            f"{_count(self.parents_deleted, 'parent')}, model "
            f"{self.model.identity} vector({self.model.dimension})"
        )


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


class _ChunkRow(NamedTuple):
    """Parameters for a chunk upsert, in SQL placeholder order."""

    id: str
    text: str
    metadata: Jsonb
    embedding: npt.NDArray[np.float32]


class _ParentRow(NamedTuple):
    """Parameters for a table parent upsert, in SQL placeholder order."""

    id: str
    text: str
    metadata: Jsonb


def _prepare_rows(
    chunks: Sequence[StoredChunk], parents: Sequence[TableParent], model: StoreModel
) -> tuple[list[_ChunkRow], list[_ParentRow]]:
    """Check ingest input and prepare SQL parameters before connecting.

    Returns:
        Chunk rows and table parent rows in input order.
    """
    check_unique_ids(chunk.id for chunk in chunks)
    check_unique_ids(parent.id for parent in parents)
    check_vectors(chunks, model.dimension)
    chunk_rows = [
        _ChunkRow(
            chunk.id,
            chunk.text,
            Jsonb(stored_metadata(chunk, model.identity)),
            np.asarray(chunk.embedding, dtype=np.float32),
        )
        for chunk in chunks
    ]
    parent_rows = [
        _ParentRow(parent.id, parent.text, Jsonb(parent_metadata(parent)))
        for parent in parents
    ]
    return chunk_rows, parent_rows


class PgStore:
    """A store in Postgres: a chunk table and its parent table.

    Each call opens its own connection, except inside `read()`, where all
    reads of one query share one connection and one snapshot.
    A CLI run makes one sync or one query, so there is no connection to keep
    open between calls.
    One instance serves one thread, since `read()` holds its snapshot on it.
    """

    def __init__(
        self,
        url: str = DATABASE_URL,
        table: str = DEFAULT_TABLE,
        lock_timeout_seconds: float = 60,
    ) -> None:
        """Name the store; nothing connects until the first call.

        Args:
            url: The database, DATABASE_URL by default.
            table: The chunk table, such as "chunks" or "chunks_e5_small".
            lock_timeout_seconds: How long a sync waits for another ingest of
                the same store before giving up.

        Raises:
            ValueError: If the table name is not a valid store name.
        """
        self._url = url
        self._tables = store_tables(table)
        self._lock_timeout_seconds = lock_timeout_seconds
        # The open snapshot while a query runs inside read(), else None.
        self._snapshot: _Snapshot | None = None

    def sync(
        self,
        chunks: Sequence[StoredChunk],
        parents: Sequence[TableParent],
        model: StoreModel,
        failed_sources: Set[str] = frozenset(),
        rebuild: bool = False,
    ) -> SyncReport:
        """Write one ingest into the store, in one transaction.

        Afterwards the store holds exactly this ingest's rows, plus the last
        good rows of the files that failed to convert.
        Readers see the old content or the new, never a mix, and a failure
        leaves the old content.

        Args:
            chunks: Every chunk of the ingest, with its vector.
            parents: Every table parent of the ingest.
            model: The model that embedded the chunks.
            failed_sources: Sources, relative to the docs root, that failed to
                convert in this ingest, such as "dealer-a/spec.pdf".
            rebuild: Drop the store first and create it for this model, such
                as after switching from bge-small to e5-base. The failed
                sources' rows go with it, since they hold the old model.

        Returns:
            What was written.

        Raises:
            StoreMismatchError: If the store holds another model or dimension
                and rebuild is False, a chunk names another model, or a
                chunk's vector has another number of values than the model.
            ValueError: If two chunks or two parents share an id.
            StoreBusyError: If another ingest of this store holds it longer
                than the lock timeout.
            StoreUnavailableError: If Postgres cannot be reached.
        """
        # Step 1: prepare the rows before opening a connection or taking a lock.
        chunk_rows, parent_rows = _prepare_rows(chunks, parents, model)
        with connect(self._url) as conn, conn.transaction():
            # Step 2: one writer per store. A second ingest of chunks waits
            # here holding nothing, so the two cannot deadlock.
            self._lock(conn)
            # Step 3: compare the store with this run's model before creating
            # or writing anything in it, so bge-small rows never meet
            # e5-small vectors. The vector type must exist to read the store.
            # A rebuild drops the store first, inside this transaction, so a
            # failed rebuild leaves the old tables.
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(conn)
            if rebuild:
                drop_store(conn, self._tables)
            check_write(self._tables.chunks, read_state(conn, self._tables), model)
            # Step 4: create the tables of a new store, such as chunks_e5_small.
            _create_tables(conn, self._tables, model.dimension)
            # Step 5: upsert on the stable id, so a rerun rewrites the same rows.
            _upsert_rows(conn, self._tables, chunk_rows, parent_rows)
            # Step 6: remove the rows this ingest did not write, such as
            # body::6 of a page that now gives 6 body chunks instead of 7.
            failed = sorted(failed_sources)
            chunks_deleted = _delete_stale(
                conn, self._tables.chunks, [row.id for row in chunk_rows], failed
            )
            parents_deleted = _delete_stale(
                conn, self._tables.parents, [row.id for row in parent_rows], failed
            )
        return SyncReport(
            chunks_written=len(chunk_rows),
            parents_written=len(parent_rows),
            chunks_deleted=chunks_deleted,
            parents_deleted=parents_deleted,
            model=model,
        )

    @contextmanager
    def read(self) -> Generator[None, None, None]:
        """Give the reads of one query one snapshot of the store.

        A query reads several times: dense search, identifier search, a row's
        footnotes, its table parent.
        Ids are position based, so after a re-ingest
        "impervia-spec-sheet-pros.pdf::p3::footnote::7" can name another
        footnote; without one snapshot a result could be shown with a
        footnote from another ingest.
        The transaction is `READ ONLY`, so a query can never write, and takes
        no lock, so an ingest commits while queries run.
        A nested read() joins the open one.

        Yields:
            Nothing; the store's methods use the snapshot until the block ends.

        Raises:
            StoreMismatchError: If the store is missing or empty.
            StoreUnavailableError: If Postgres cannot be reached.
        """
        if self._snapshot is not None:
            yield
            return
        with connect(self._url) as conn:
            # Both settings apply to the transaction the first statement opens,
            # and REPEATABLE READ fixes the snapshot at that statement.
            conn.read_only = True
            conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            model = self._checked_model(conn)
            self._snapshot = _Snapshot(conn, model)
            try:
                yield
            finally:
                self._snapshot = None

    def embedding_model(self) -> str | None:
        """Return the model the stored chunks were embedded with.

        Returns:
            Such as "bge-small@5c38ec7...", None for a missing or empty store.

        Raises:
            StoreUnavailableError: If Postgres cannot be reached.
        """
        if self._snapshot is not None:
            return self._snapshot.model.identity
        with connect(self._url) as conn:
            return read_state(conn, self._tables).identity

    def search(
        self,
        vector: Sequence[float],
        k: int,
        contains: Sequence[str] | None = None,
    ) -> list[SearchResult]:
        """Return the k chunks nearest to a question vector, by exact scan.

        There is no vector index: at 6609 chunks an exact scan takes about
        10 ms, and an HNSW index dropped an answer-key result from the top 5
        in 3 of 5 builds.

        Args:
            vector: The question's vector, unit length, from the store's model.
            k: How many results to return, at least 1.
            contains: When given, only chunks whose text holds at least one of
                these strings, ignoring case, such as ["12604", "0.15-0.47"]
                for the identifiers of a question.

        Returns:
            Up to k results, highest score first, equal scores by id.

        Raises:
            ValueError: If k is below 1 or contains holds an empty string.
            StoreMismatchError: If the store is missing or empty, or the
                vector has another dimension.
            StoreUnavailableError: If Postgres cannot be reached.
        """
        check_search(k, contains)
        with self._reading() as (conn, model):
            # A 768-value e5-base question meets a clear message instead of
            # Postgres's "different vector dimensions 384 and 768".
            check_question(vector, model)
            # Rows holding any of no strings are none.
            if contains is not None and not contains:
                return []
            # The exact scan, ties ordered by id as in MemoryStore.
            fetched = conn.execute(
                _search_query(self._tables.chunks, contains),
                {
                    "q": np.asarray(vector, dtype=np.float32),
                    "k": k,
                    "contains": list(contains or []),
                },
            ).fetchall()
        return [
            SearchResult(str(row[0]), str(row[1]), dict(row[2]), float(row[3]))
            for row in fetched
        ]

    def get(self, ids: Sequence[str]) -> list[StoredRecord]:
        """Return the chunks with these ids, such as a row's footnotes.

        Args:
            ids: Chunk ids, such as a row's `footnote_ids`.

        Returns:
            The chunks in the order of ids, each once, unknown ids skipped.

        Raises:
            StoreMismatchError: If the store is missing or empty.
            StoreUnavailableError: If Postgres cannot be reached.
        """
        if not ids:
            return []
        with self._reading() as (conn, _model):
            fetched = conn.execute(
                sql.SQL("SELECT id, text, metadata FROM {} WHERE id = ANY(%s)").format(
                    sql.Identifier(self._tables.chunks)
                ),
                (list(ids),),
            ).fetchall()
        by_id = {
            str(row[0]): StoredRecord(str(row[0]), str(row[1]), dict(row[2]))
            for row in fetched
        }
        # dict.fromkeys drops repeated ids and keeps the first position.
        return [by_id[chunk_id] for chunk_id in dict.fromkeys(ids) if chunk_id in by_id]

    def get_parent(self, parent_id: str) -> StoredRecord | None:
        """Return a table parent, such as the whole table of a matched row.

        Args:
            parent_id: A row's `parent_id`, such as
                "impervia-spec-sheet-pros.pdf::p2::table::0".

        Returns:
            The parent with its `source` and `page`, None for an unknown id.

        Raises:
            StoreMismatchError: If the store is missing or empty.
            StoreUnavailableError: If Postgres cannot be reached.
        """
        with self._reading() as (conn, _model):
            row = conn.execute(
                sql.SQL("SELECT id, text, metadata FROM {} WHERE id = %s").format(
                    sql.Identifier(self._tables.parents)
                ),
                (parent_id,),
            ).fetchone()
        return (
            None
            if row is None
            else StoredRecord(str(row[0]), str(row[1]), dict(row[2]))
        )

    @contextmanager
    def _reading(
        self,
    ) -> Generator[tuple[psycopg.Connection[TupleRow], StoreModel], None, None]:
        """Give one read the query's snapshot, or its own connection outside one.

        Yields:
            A connection that can read vectors, and the store's model.

        Raises:
            StoreMismatchError: If the store is missing or empty.
            StoreUnavailableError: If Postgres cannot be reached.
        """
        if self._snapshot is not None:
            yield self._snapshot.conn, self._snapshot.model
            return
        with connect(self._url) as conn:
            yield conn, self._checked_model(conn)

    def _checked_model(self, conn: psycopg.Connection[TupleRow]) -> StoreModel:
        """Check the store has chunks and prepare the connection to read them.

        Args:
            conn: A new connection.

        Returns:
            The store's model.

        Raises:
            StoreMismatchError: If the store is missing or empty.
        """
        model = check_read(self._tables.chunks, read_state(conn, self._tables))
        # The vector type exists now, since the table holds a vector column.
        register_vector(conn)
        return model

    def _lock(self, conn: psycopg.Connection[TupleRow]) -> None:
        """Take the store's write lock until commit, waiting a bounded time.

        Args:
            conn: A connection inside the sync's transaction.

        Raises:
            StoreBusyError: If the lock is not free within the timeout.
        """
        timeout_ms = round(self._lock_timeout_seconds * 1000)
        conn.execute(
            "SELECT set_config('lock_timeout', %s, true)", (f"{timeout_ms}ms",)
        )
        try:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtext(%s))", (self._tables.chunks,)
            )
        except psycopg.errors.LockNotAvailable as err:
            raise StoreBusyError(
                f"store {self._tables.chunks} is being written by another ingest, "
                f"gave up after waiting {self._lock_timeout_seconds:g} s"
            ) from err


def _upsert_rows(
    conn: psycopg.Connection[TupleRow],
    tables: StoreTables,
    chunk_rows: Sequence[_ChunkRow],
    parent_rows: Sequence[_ParentRow],
) -> None:
    """Write chunks and table parents in the caller's transaction.

    Args:
        conn: The open connection with the store's writer lock held.
        tables: The chunk and table parent tables.
        chunk_rows: The prepared chunk parameters, including vectors.
        parent_rows: The prepared parameters for whole tables.
    """
    with conn.cursor() as cursor:
        cursor.executemany(
            sql.SQL(
                "INSERT INTO {} (id, text, metadata, embedding) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (id) DO UPDATE SET "
                "text = EXCLUDED.text, metadata = EXCLUDED.metadata, "
                "embedding = EXCLUDED.embedding"
            ).format(sql.Identifier(tables.chunks)),
            chunk_rows,
        )
        cursor.executemany(
            sql.SQL(
                "INSERT INTO {} (id, text, metadata) VALUES (%s, %s, %s) "
                "ON CONFLICT (id) DO UPDATE SET "
                "text = EXCLUDED.text, metadata = EXCLUDED.metadata"
            ).format(sql.Identifier(tables.parents)),
            parent_rows,
        )


def _delete_stale(
    conn: psycopg.Connection[TupleRow],
    table: str,
    kept_ids: list[str],
    failed_sources: list[str],
) -> int:
    """Delete the rows of a table that this ingest did not write.

    A row is stale when its id is not among this ingest's ids, unless its
    source failed to convert: a damaged "dealer-a/spec.pdf" keeps its last
    good rows, while a healthy "dealer-b/spec.pdf" in the same run loses the
    ids it no longer produces.
    A row without a source cannot belong to a failed file, so it is deleted
    when stale; a plain `source <> ALL(failed)` would be NULL for it and keep
    it whenever any file failed.

    Args:
        conn: A connection inside the sync's transaction.
        table: The chunk table or the parent table.
        kept_ids: Every id this ingest wrote into the table.
        failed_sources: Sources that failed to convert.

    Returns:
        The number of rows deleted.
    """
    cursor = conn.execute(
        sql.SQL(
            "DELETE FROM {} WHERE NOT id = ANY(%s) "
            "AND NOT coalesce(metadata->>'source' = ANY(%s), false)"
        ).format(sql.Identifier(table)),
        (kept_ids, failed_sources),
    )
    return cursor.rowcount


def _search_query(table: str, contains: Sequence[str] | None) -> sql.Composed:
    """Build the nearest-chunk query, with the substring filter when asked.

    The filter is `strpos`, a plain substring like Python's `in`, so the `%`
    and `_` of a string such as "17_1/2" are not wildcards as under `LIKE`,
    and both stores return the same rows.
    The strings themselves are parameters, never part of the SQL text.

    Args:
        table: The chunk table.
        contains: The strings a row must hold one of, or None for no filter.

    Returns:
        The query, with parameters q, k and contains.

    Example:
        >>> _search_query("chunks", ["12604"]).as_string()[:60]
        'SELECT id, text, metadata, 1 - (embedding <=> %(q)s) FROM "c'
    """
    where = sql.SQL("")
    if contains is not None:
        where = sql.SQL(
            "WHERE EXISTS (SELECT 1 FROM unnest(%(contains)s::text[]) AS s "
            "WHERE strpos(lower(text), lower(s)) > 0) "
        )
    return sql.SQL(
        "SELECT id, text, metadata, 1 - (embedding <=> %(q)s) FROM {} {}"
        "ORDER BY embedding <=> %(q)s, id LIMIT %(k)s"
    ).format(sql.Identifier(table), where)


def _create_tables(
    conn: psycopg.Connection[TupleRow], tables: StoreTables, dimension: int
) -> None:
    """Create a store's two tables when they do not exist yet.

    The chunk table has the shape the provided `pg_save` creates, so
    `pg_load` and `display_store` read it unchanged.

    Args:
        conn: A connection inside the sync's transaction.
        tables: The store.
        dimension: Values per vector, 384 for bge-small.
    """
    conn.execute(
        sql.SQL(
            "CREATE TABLE IF NOT EXISTS {} (id text PRIMARY KEY, "
            "text text NOT NULL, metadata jsonb NOT NULL DEFAULT '{{}}', "
            "embedding vector({}))"
        ).format(sql.Identifier(tables.chunks), sql.Literal(dimension))
    )
    conn.execute(
        sql.SQL(
            "CREATE TABLE IF NOT EXISTS {} (id text PRIMARY KEY, "
            "text text NOT NULL, metadata jsonb NOT NULL DEFAULT '{{}}')"
        ).format(sql.Identifier(tables.parents))
    )


@dataclass(frozen=True, slots=True)
class _Snapshot:
    """The connection and model of a query running inside `PgStore.read()`.

    Attributes:
        conn: The connection whose transaction holds the snapshot.
        model: The store's model, checked once when the query began.
    """

    conn: psycopg.Connection[TupleRow]
    model: StoreModel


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


def connect(url: str) -> psycopg.Connection[TupleRow]:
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


def drop_store(conn: psycopg.Connection[TupleRow], tables: StoreTables) -> None:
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


def read_state(conn: psycopg.Connection[TupleRow], tables: StoreTables) -> StoreState:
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
