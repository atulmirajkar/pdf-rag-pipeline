"""Open the store a command line names, with the embedder of its chunks.

query.py and evaluate.py both answer questions from either store, so they
share this one way to open it: the same model checks and the same messages.
"""

import logging
from pathlib import Path
from typing import Literal

from catalog_rag.embedded import embed_chunks
from catalog_rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    Embedder,
    embedder_for_identity,
    get_embedder,
)
from catalog_rag.pages import prepare_corpus
from catalog_rag.pg_store import DATABASE_URL, PgStore
from catalog_rag.registry import CONVERTERS, DEFAULT_CONVERTER
from catalog_rag.store import (
    DEFAULT_TABLE,
    MemoryStore,
    Store,
    StoreMismatchError,
    StoreModel,
    empty_store_message,
    mismatch_message,
    unknown_model_message,
)

logger = logging.getLogger(__name__)

# The repository's docs folder; the package is installed in editable mode, so
# this resolves to the checkout.
DEFAULT_DOCS = Path(__file__).resolve().parents[2] / "docs"

# The Postgres store that ingest.py fills, or a docs folder ingested now.
type StoreKind = Literal["postgres", "memory"]


def open_store(
    kind: StoreKind, table: str | None, docs: Path | None, named: str | None
) -> tuple[Store, Embedder]:
    """Open a store, with the embedder of its chunks.

    Args:
        kind: "postgres" for the store ingest.py filled, "memory" to ingest
            docs in this process.
        table: The Postgres chunk table, None for "chunks"; not read for a
            memory store.
        docs: The docs folder of a memory store, None for docs/; not read
            for Postgres.
        named: The --embedding-model given: for Postgres only checked against
            the store's model, for memory the model to embed with, None for
            bge-small.

    Returns:
        The store and the embedder its chunks were embedded with.

    Raises:
        StoreMismatchError: If the Postgres store is empty or holds another
            model than the one named.
        StoreUnavailableError: If Postgres cannot be reached.
        NotADirectoryError: If the docs of a memory store are not a folder.
    """
    if kind == "memory":
        return _memory_store(docs or DEFAULT_DOCS, named)
    chosen = table or DEFAULT_TABLE
    store = PgStore(DATABASE_URL, chosen)
    return store, _store_embedder(store, chosen, named)


def _memory_store(docs: Path, named: str | None) -> tuple[Store, Embedder]:
    """Convert, chunk and embed a docs folder into a store in this process.

    The same steps as `ingest.py`, so the store holds the chunks a Postgres
    store of the same folder holds, and answers alike.
    A file that fails to convert or chunk is left out with a warning, as
    `ingest.py` leaves it out.

    Args:
        docs: The docs root, such as docs/.
        named: The --embedding-model given, None for bge-small.

    Returns:
        The store and the embedder its chunks were embedded with.

    Raises:
        NotADirectoryError: If docs is not a folder.
    """
    embedder = get_embedder(named or DEFAULT_EMBEDDING_MODEL)
    corpus = prepare_corpus(docs, CONVERTERS[DEFAULT_CONVERTER], embedder)
    for source in sorted(corpus.failed_sources):
        logger.warning("left out %s, it failed to convert or chunk", source)
    store = MemoryStore(
        embed_chunks(corpus.records.chunks, embedder),
        corpus.records.parents,
        StoreModel(embedder.identity, embedder.dimension),
    )
    return store, embedder


def _store_embedder(store: PgStore, table: str, named: str | None) -> Embedder:
    """Return the embedder of the store's model, checking a named one agrees.

    bge-small and e5-small both give 384 values, so a question embedded by the
    other model would still be searched and match the wrong chunks; the store
    records its model, and the question follows it.

    Args:
        store: The store to query.
        table: Its chunk table, for the messages.
        named: The --embedding-model given, None when not given.

    Returns:
        The embedder the store's chunks were embedded with.

    Raises:
        StoreMismatchError: If the store is empty or missing, holds a model
            this code cannot reproduce, or another model than the one named.
    """
    identity = store.embedding_model()
    if identity is None:
        raise StoreMismatchError(empty_store_message(table, named))
    try:
        embedder = embedder_for_identity(identity)
    except ValueError as err:
        raise StoreMismatchError(unknown_model_message(table, identity, named)) from err
    if named is None:
        return embedder
    wanted = get_embedder(named)
    if wanted.identity != identity:
        raise StoreMismatchError(
            mismatch_message(
                table,
                StoreModel(identity, embedder.dimension),
                StoreModel(wanted.identity, wanted.dimension),
            )
        )
    return embedder
