"""Store names, model checks and their messages, shared by every store.

A store is a pair of tables, chunks and their table parents, holding vectors
of exactly one embedding model.
Several stores live side by side, one per model, such as `chunks` for
bge-small and `chunks_e5_small` for a comparison run.
This module imports no database driver, so in-memory use never loads one.
"""

import heapq
import re
from collections.abc import Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from catalog_rag.embeddings import MODELS
from catalog_rag.tables import TableParent

DEFAULT_TABLE = "chunks"
_PARENT_SUFFIX = "_parents"

# Lowercase letters, digits and underscores, so a name never needs quoting.
# 41 characters plus "_parents" stays well under Postgres's 63-byte limit.
_TABLE_NAME = re.compile(r"[a-z_][a-z0-9_]{0,40}")


class StoreMismatchError(Exception):
    """The store holds another model or dimension, or nothing at all."""


@dataclass(frozen=True, slots=True)
class StoreTables:
    """The two tables of one store.

    Attributes:
        chunks: Searchable chunks with their vectors, such as "chunks".
        parents: Whole tables, never searched by vector, such as
            "chunks_parents".
    """

    chunks: str
    parents: str


@dataclass(frozen=True, slots=True)
class StoreModel:
    """The embedding model a store holds, or a run uses.

    Attributes:
        identity: Model name and pinned revision, such as
            "bge-small@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a".
        dimension: Values per vector, 384 for bge-small.
    """

    identity: str
    dimension: int


def store_tables(name: str) -> StoreTables:
    """Validate a store name and derive its parent table.

    The name comes from a command-line flag and ends up in SQL, so it is
    checked here, before any statement is built.

    Args:
        name: The chunk table, such as "chunks" or "chunks_e5_small".

    Returns:
        The store's chunk and parent tables.

    Raises:
        ValueError: If the name is not 1 to 41 lowercase letters, digits or
            underscores starting with a letter or underscore, or if it ends
            in the reserved suffix `_parents`.

    Example:
        >>> store_tables("chunks_e5_small")
        StoreTables(chunks='chunks_e5_small', parents='chunks_e5_small_parents')
    """
    if _TABLE_NAME.fullmatch(name) is None:
        raise ValueError(
            f"invalid table name {name!r}: use 1 to 41 lowercase letters, "
            "digits or underscores, starting with a letter or underscore"
        )
    # Rebuilding chunks_parents would drop the complete tables used by chunks.
    if name.endswith(_PARENT_SUFFIX):
        raise ValueError(
            f"invalid table name {name!r}: {_PARENT_SUFFIX!r} is reserved "
            "for parent tables"
        )
    return StoreTables(chunks=name, parents=f"{name}{_PARENT_SUFFIX}")


def mismatch_message(table: str, stored: StoreModel, wanted: StoreModel) -> str:
    """Explain a model mismatch and name both ways out.

    bge-small and e5-small both give 384 values, so Postgres would accept the
    other model's vectors silently; the message names the identities, not
    only the dimensions.
    Both commands name the wanted model, because a bare --rebuild runs the
    default bge-small and an e5-small run would meet the same refusal again.
    The second store gets another table than this one, so a bge-small store
    in chunks_e5_small is not advised to keep both in chunks_e5_small.

    Args:
        table: The store's chunk table.
        stored: The model the store holds.
        wanted: The model this run uses.

    Returns:
        Three lines: what differs, how to rebuild this store, and how to keep
        both models in separate stores.

    Example:
        >>> print(mismatch_message(
        ...     "chunks",
        ...     StoreModel("bge-small@5c38ec7", 384),
        ...     StoreModel("e5-small@ffb93f3", 384),
        ... ))  # doctest: +NORMALIZE_WHITESPACE
        table chunks holds bge-small@5c38ec7 vector(384),
            this run uses e5-small@ffb93f3 vector(384).
        Rebuild it with: python ingest.py --rebuild --embedding-model e5-small
        or keep both with: python ingest.py --embedding-model e5-small
            --table chunks_e5_small
    """
    model_name = wanted.identity.split("@", 1)[0]
    model = f"--embedding-model {model_name}"
    separate = _table_for_model(model_name)
    if separate == table:
        separate = f"{separate}_alt"
    return (
        f"table {table} holds {stored.identity} vector({stored.dimension}), "
        f"this run uses {wanted.identity} vector({wanted.dimension}).\n"
        f"Rebuild it with: {_ingest_command(table, '--rebuild', model)}\n"
        f"or keep both with: {_ingest_command(separate, model)}"
    )


def empty_store_message(table: str, model_name: str | None = None) -> str:
    """Say that a store has nothing to search and how to fill it.

    Args:
        table: The store's chunk table.
        model_name: The model the run asked for, such as "e5-small", None
            for the default.

    Returns:
        One line, such as "store chunks is empty, run: python ingest.py".
    """
    options = () if model_name is None else (f"--embedding-model {model_name}",)
    return f"store {table} is empty, run: {_ingest_command(table, *options)}"


def unknown_model_message(table: str, identity: str, model_name: str | None) -> str:
    """Say that a store's model is gone from this code and how to rebuild it.

    A store at an older revision, such as "e5-small@ffb93f3", is rebuilt
    with the same model, an unknown one with the asked or default model.

    Args:
        table: The store's chunk table.
        identity: The model identity the store holds.
        model_name: The model the run asked for, None when not given.

    Returns:
        Two lines: the identity, and the rebuild command for this table.

    Example:
        >>> print(unknown_model_message("dealer", "e5-small@ffb93f3", None))
        ... # doctest: +NORMALIZE_WHITESPACE
        table dealer holds e5-small@ffb93f3, which this code cannot reproduce.
        Rebuild it with: python ingest.py --rebuild --embedding-model e5-small
            --table dealer
    """
    stored_name = identity.split("@", 1)[0]
    if model_name is None and stored_name in MODELS:
        model_name = stored_name
    options = () if model_name is None else (f"--embedding-model {model_name}",)
    command = _ingest_command(table, "--rebuild", *options)
    return (
        f"table {table} holds {identity}, which this code cannot reproduce.\n"
        f"Rebuild it with: {command}"
    )


def _ingest_command(table: str, *options: str) -> str:
    """Build the ingest command line that writes to a store.

    Args:
        table: The store's chunk table, left out when it is the default.
        *options: Options before the table, such as "--rebuild".

    Returns:
        Such as "python ingest.py --rebuild --table chunks_e5_small".

    Example:
        >>> _ingest_command("chunks", "--rebuild", "--embedding-model e5-small")
        'python ingest.py --rebuild --embedding-model e5-small'
    """
    parts = ["python ingest.py", *options]
    if table != DEFAULT_TABLE:
        parts.append(f"--table {table}")
    return " ".join(parts)


def _table_for_model(model_name: str) -> str:
    """Name the comparison store of a model, the way the harness names them.

    Args:
        model_name: The model name without revision, such as "e5-small".

    Returns:
        A valid table name, such as "chunks_e5_small".

    Example:
        >>> _table_for_model("fake-384d-510t")
        'chunks_fake_384d_510t'
    """
    return f"{DEFAULT_TABLE}_" + re.sub(r"[^a-z0-9_]", "_", model_name.lower())


class StoredChunk(Protocol):
    """A chunk with its vector, as ingest hands it to a store.

    The provided `screen.Chunk` has these fields; the store names them here
    instead of importing `screen`, which imports the store to save chunks.
    """

    @property
    def id(self) -> str:
        """Such as "impervia-spec-sheet-pros.pdf::p2::table_row::2"."""
        ...

    @property
    def text(self) -> str:
        """The display text, without the embedding prefix."""
        ...

    @property
    def metadata(self) -> Mapping[str, Any]:
        """Source, page, kind and the other keys chunking writes."""
        ...

    @property
    def embedding(self) -> Sequence[float]:
        """The chunk's vector, unit length."""
        ...


@dataclass(frozen=True, slots=True)
class SearchResult:
    """One stored chunk and how close it is to a question.

    Attributes:
        id: Such as "impervia-spec-sheet-pros.pdf::p2::table_row::2".
        text: The display text, without the embedding prefix.
        metadata: The chunk's metadata, with the store's `embedding_model`.
        score: Cosine similarity with the question, 1 - cosine distance.
    """

    id: str
    text: str
    metadata: dict[str, Any]
    score: float


def stored_metadata(chunk: StoredChunk, identity: str) -> dict[str, Any]:
    """Return a chunk's metadata as a store keeps it, with the model stamped.

    Every store writes the identity itself, so the model a store checks and
    the model its rows name cannot disagree.

    Args:
        chunk: The chunk to store.
        identity: The model the store holds, such as "bge-small@5c38ec7...".

    Returns:
        A copy of the chunk's metadata with `embedding_model` set to identity.

    Raises:
        StoreMismatchError: If the chunk already names another model.
    """
    named = chunk.metadata.get("embedding_model")
    if named is not None and named != identity:
        raise StoreMismatchError(
            f"chunk {chunk.id} was embedded with {named}, the store holds {identity}"
        )
    return {**chunk.metadata, "embedding_model": identity}


@dataclass(frozen=True, slots=True)
class StoredRecord:
    """A stored chunk or table parent, fetched by id, with no score.

    A row of `chunks` and a row of `chunks_parents` have the same columns
    apart from the vector, so one record serves both.

    Attributes:
        id: Such as "impervia-spec-sheet-pros.pdf::p3::footnote::7".
        text: The display text, or for a parent the whole table.
        metadata: A chunk's metadata with the store's `embedding_model`, or a
            parent's `source` and `page`.
    """

    id: str
    text: str
    metadata: dict[str, Any]


def parent_metadata(parent: TableParent) -> dict[str, Any]:
    """Return the metadata a store keeps for a table parent.

    `source` lets a file that failed to convert keep its parents: when
    `dealer-a/spec.pdf` fails, its rows are kept and still point to them.

    Args:
        parent: The table parent from chunking.

    Returns:
        Its `source` and `page`, the keys a chunk's metadata uses for them.
    """
    return {"source": parent.source, "page": parent.page}


class Store(Protocol):
    """The reads a query makes, the same on every store."""

    def read(self) -> AbstractContextManager[None]:
        """Make every read inside the block see one ingest."""
        ...

    def embedding_model(self) -> str | None:
        """Return the model the store holds, None when it is empty."""
        ...

    def search(
        self,
        vector: Sequence[float],
        k: int,
        contains: Sequence[str] | None = None,
    ) -> list[SearchResult]:
        """Return the k chunks nearest to a question vector."""
        ...

    def get(self, ids: Sequence[str]) -> list[StoredRecord]:
        """Return the chunks with these ids, in this order."""
        ...

    def get_parent(self, parent_id: str) -> StoredRecord | None:
        """Return a table parent, None when there is none with this id."""
        ...


class MemoryStore:
    """Search chunks held in memory, the way the Postgres store searches.

    Query logic is tested on this store without a database, and
    `query.py --store memory` uses it, so it returns the same results: exact
    cosine similarity, ties ordered by id.

    Chunks are held in two parallel parts, row i of each being chunk i:
    the vectors as one matrix, so the scores are a single matrix-vector
    product, and the rows that a search returns.
    For 6609 chunks of 384 values a search takes 1.5 ms, the product 0.5 ms
    of it, where a Python loop over the vectors takes 200 ms.
    The same records are also indexed by id, for fetching a row's footnotes
    and its table parent.
    """

    def __init__(
        self,
        chunks: Sequence[StoredChunk],
        parents: Iterable[TableParent],
        model: StoreModel,
    ) -> None:
        """Hold the chunks, their vectors and the table parents.

        Args:
            chunks: The chunks of one ingest, vectors from one model.
            parents: The table parents of the same ingest.
            model: The model that embedded the chunks.

        Raises:
            StoreMismatchError: If a chunk's vector has another dimension or
                its metadata names another model.
            ValueError: If two chunks or two parents share an id.
        """
        self._model = model
        # Copy nested metadata on the way in and out. Otherwise editing a
        # result's footnote_ids can unlink the Impervia claim from its test method.
        self._rows = [
            StoredRecord(
                chunk.id, chunk.text, deepcopy(stored_metadata(chunk, model.identity))
            )
            for chunk in chunks
        ]
        self._vectors = _vector_matrix(chunks, model.dimension)
        # The same records by id, for fetching footnotes and parents.
        self._chunks_by_id = _index_by_id(self._rows)
        self._parents_by_id = _index_by_id(
            [
                StoredRecord(parent.id, parent.text, parent_metadata(parent))
                for parent in parents
            ]
        )

    def read(self) -> AbstractContextManager[None]:
        """Return a block for a query's reads, which needs nothing here.

        Nothing writes to an in-memory store while a query runs, so every read
        already sees the same chunks.
        """
        return nullcontext()

    def embedding_model(self) -> str | None:
        """Return the model the chunks were embedded with, None when empty."""
        return self._model.identity if self._rows else None

    def search(
        self,
        vector: Sequence[float],
        k: int,
        contains: Sequence[str] | None = None,
    ) -> list[SearchResult]:
        """Return the k chunks nearest to a question vector.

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
            StoreMismatchError: If the store is empty or the vector has
                another dimension.
        """
        check_search(k, contains)
        if not self._rows:
            raise StoreMismatchError(
                "the in-memory store is empty: no chunks were ingested"
            )
        check_question(vector, self._model)
        # Both sides are unit vectors, so the dot product is the cosine
        # similarity that Postgres reports as 1 - cosine distance.
        scores = self._vectors @ np.asarray(vector, dtype=np.float64)
        # Positions of the chunks a search may return, all of them without
        # contains.
        candidates: Sequence[int] = range(len(self._rows))
        if contains is not None:
            candidates = [
                i for i in candidates if _holds_any(self._rows[i].text, contains)
            ]
        # Highest score first, then id: the k smallest (-score, id) pairs.
        nearest = heapq.nsmallest(
            k,
            candidates,
            key=lambda i: (-scores[i], self._rows[i].id),
        )
        return [
            SearchResult(
                self._rows[i].id,
                self._rows[i].text,
                deepcopy(self._rows[i].metadata),
                float(scores[i]),
            )
            for i in nearest
        ]

    def get(self, ids: Sequence[str]) -> list[StoredRecord]:
        """Return the chunks with these ids, such as a row's footnotes.

        Args:
            ids: Chunk ids, such as a row's `footnote_ids`.

        Returns:
            The chunks in the order of ids, each once, unknown ids skipped.
        """
        fetched: list[StoredRecord] = []
        # dict.fromkeys drops repeated ids and keeps the first position.
        for chunk_id in dict.fromkeys(ids):
            record = self._chunks_by_id.get(chunk_id)
            if record is not None:
                fetched.append(_detached(record))
        return fetched

    def get_parent(self, parent_id: str) -> StoredRecord | None:
        """Return a table parent, such as the whole table of a matched row.

        Args:
            parent_id: A row's `parent_id`, such as
                "impervia-spec-sheet-pros.pdf::p2::table::0".

        Returns:
            The parent with its `source` and `page`, None for an unknown id.
        """
        record = self._parents_by_id.get(parent_id)
        return None if record is None else _detached(record)


def check_unique_ids(ids: Iterable[str]) -> None:
    """Refuse an ingest in which two chunks or two parents share an id.

    Ids are the primary key, so two records with one id are a chunking bug
    that an upsert would hide by keeping the last one.

    Args:
        ids: The ids of the chunks, or of the parents, of one ingest.

    Raises:
        ValueError: If an id appears twice, naming it.

    Example:
        >>> check_unique_ids(["a.pdf::p1::body::0", "a.pdf::p1::body::0"])
        Traceback (most recent call last):
        ...
        ValueError: id a.pdf::p1::body::0 appears twice
    """
    seen: set[str] = set()
    for record_id in ids:
        if record_id in seen:
            raise ValueError(f"id {record_id} appears twice")
        seen.add(record_id)


def check_vectors(chunks: Iterable[StoredChunk], dimension: int) -> None:
    """Refuse a chunk whose vector has another number of values than the model.

    Args:
        chunks: The chunks of one ingest.
        dimension: The values every vector must have, 384 for bge-small.

    Raises:
        StoreMismatchError: If a vector has another number of values, naming
            the chunk.
    """
    for chunk in chunks:
        if len(chunk.embedding) != dimension:
            raise StoreMismatchError(
                f"chunk {chunk.id} has {len(chunk.embedding)} values, "
                f"the store holds {dimension}"
            )


def check_search(k: int, contains: Sequence[str] | None) -> None:
    """Refuse search arguments that no store can answer as asked.

    Args:
        k: How many results the search should return.
        contains: The strings a result must hold one of, or None.

    Raises:
        ValueError: If k is below 1, or contains holds an empty string, which
            every chunk holds.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if contains is not None and "" in contains:
        raise ValueError("contains holds an empty string, which matches every chunk")


def check_question(vector: Sequence[float], model: StoreModel) -> None:
    """Refuse a question vector from a model of another dimension.

    Args:
        vector: The question's vector.
        model: The model the store holds.

    Raises:
        StoreMismatchError: If the vector has another number of values, such
            as 768 from e5-base against a bge-small store of 384.
    """
    if len(vector) != model.dimension:
        raise StoreMismatchError(
            f"the question vector has {len(vector)} values, the store holds "
            f"{model.dimension} ({model.identity})"
        )


def _index_by_id(records: Sequence[StoredRecord]) -> dict[str, StoredRecord]:
    """Index records by id, refusing a repeated id.

    Args:
        records: Chunks or parents.

    Returns:
        Each record under its id.

    Raises:
        ValueError: If an id appears twice.
    """
    check_unique_ids(record.id for record in records)
    return {record.id: record for record in records}


def _detached(record: StoredRecord) -> StoredRecord:
    """Copy a record's metadata, so a caller cannot change the store's copy.

    Args:
        record: A record held by the store.

    Returns:
        An equal record with its own metadata dict.
    """
    return StoredRecord(record.id, record.text, deepcopy(record.metadata))


def _holds_any(text: str, strings: Sequence[str]) -> bool:
    r"""Tell whether a text holds any of the strings, ignoring case.

    A plain substring, the same test as `strpos(lower(text), lower(s)) > 0` in
    Postgres, so `%`, `_` and `\` are ordinary characters and both stores
    return the same rows.
    Whole-token matching is left to the caller: "12604" is also found in
    "FL #: 126045".

    Args:
        text: A chunk's display text.
        strings: The strings to look for, none empty.

    Returns:
        True when at least one string occurs in the text.

    Example:
        >>> _holds_any('Max. Width: 37-1/2"', ["37-1/2", "12604"])
        True
    """
    lowered = text.lower()
    return any(string.lower() in lowered for string in strings)


def _vector_matrix(
    chunks: Sequence[StoredChunk], dimension: int
) -> npt.NDArray[np.float64]:
    """Stack the chunk vectors into one matrix, one row per chunk.

    Args:
        chunks: The chunks, in store order.
        dimension: The values every vector must have.

    Returns:
        A matrix of shape (len(chunks), dimension), also for no chunks.

    Raises:
        StoreMismatchError: If a vector has another number of values.

    Example:
        >>> from types import SimpleNamespace
        >>> _vector_matrix([SimpleNamespace(id="a", embedding=[0.6, 0.8])], 2)
        array([[0.6, 0.8]])
    """
    check_vectors(chunks, dimension)
    matrix = np.array([chunk.embedding for chunk in chunks], dtype=np.float64)
    return matrix.reshape(len(chunks), dimension)
