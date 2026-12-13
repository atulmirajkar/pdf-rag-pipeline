"""Store names, model checks and their messages, shared by every store.

A store is a pair of tables, chunks and their table parents, holding vectors
of exactly one embedding model.
Several stores live side by side, one per model, such as `chunks` for
bge-small and `chunks_e5_small` for a comparison run.
This module imports no database driver, so in-memory use never loads one.
"""

import re
from dataclasses import dataclass

DEFAULT_TABLE = "chunks"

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
            underscores, starting with a letter or underscore.

    Example:
        >>> store_tables("chunks_e5_small")
        StoreTables(chunks='chunks_e5_small', parents='chunks_e5_small_parents')
    """
    if _TABLE_NAME.fullmatch(name) is None:
        raise ValueError(
            f"invalid table name {name!r}: use 1 to 41 lowercase letters, "
            "digits or underscores, starting with a letter or underscore"
        )
    return StoreTables(chunks=name, parents=f"{name}_parents")


def mismatch_message(table: str, stored: StoreModel, wanted: StoreModel) -> str:
    """Explain a model mismatch and name both ways out.

    bge-small and e5-small both give 384 values, so Postgres would accept the
    other model's vectors silently; the message names the identities, not
    only the dimensions.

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
        Rebuild it with: python ingest.py --rebuild
        or keep both with: python ingest.py --embedding-model e5-small
            --table chunks_e5_small
    """
    model_name = wanted.identity.split("@", 1)[0]
    return (
        f"table {table} holds {stored.identity} vector({stored.dimension}), "
        f"this run uses {wanted.identity} vector({wanted.dimension}).\n"
        f"Rebuild it with: {_ingest_command(table, '--rebuild')}\n"
        f"or keep both with: python ingest.py --embedding-model {model_name} "
        f"--table {_table_for_model(model_name)}"
    )


def empty_store_message(table: str) -> str:
    """Say that a store has nothing to search and how to fill it.

    Args:
        table: The store's chunk table.

    Returns:
        One line, such as "store chunks is empty, run: python ingest.py".
    """
    return f"store {table} is empty, run: {_ingest_command(table)}"


def _ingest_command(table: str, flag: str | None = None) -> str:
    """Build the ingest command line that writes to a store.

    Args:
        table: The store's chunk table, left out when it is the default.
        flag: An extra flag, such as "--rebuild".

    Returns:
        Such as "python ingest.py --rebuild --table chunks_e5_small".

    Example:
        >>> _ingest_command("chunks", "--rebuild")
        'python ingest.py --rebuild'
    """
    parts = ["python ingest.py"]
    if flag is not None:
        parts.append(flag)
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
