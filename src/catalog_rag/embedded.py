"""Embed chunks into the records that `screen.py` and `ingest.py` store.

Both entry points embed the same way here, so a chunk stored by one is the
same row as the chunk stored by the other.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from catalog_rag.embeddings import Embedder
from catalog_rag.pages import PageChunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EmbeddedChunk:
    """One chunk with its vector, ready for a store.

    Attributes:
        id: Such as "impervia-spec-sheet-pros.pdf::p2::table_row::2".
        text: The display text, without the context prefix.
        metadata: The chunk's metadata plus "embedding_model", the identity
            of the model that made the vector.
        embedding: The vector of the chunk's embed_text.
    """

    id: str
    text: str
    metadata: dict[str, Any]
    embedding: tuple[float, ...]


def embed_chunks(
    chunks: Sequence[PageChunk], embedder: Embedder
) -> list[EmbeddedChunk]:
    """Embed each chunk's embed_text and name the model in its metadata.

    The vector is of embed_text, not text: the Vent Casement row's text
    'Vent Casement | Min. Width: 17-1/2" | ...' names no product, and its
    prefix "impervia spec sheet pros | page 2 | Product Specifications | "
    is what ties it to Impervia.
    The model's identity is stamped on every record, so a store built with
    one model is never searched with another.
    The chunk count and model are logged at INFO before embedding starts.

    Args:
        chunks: Chunks from the chunker, each within the model's budget.
        embedder: The model to embed with.

    Returns:
        One record per chunk, in input order.
        The input chunks' metadata is left unchanged.

    Raises:
        InputTooLongError: If an embed_text is over the model's token budget.
    """
    # The 5338 chunks of the larger corpus take over a minute, so the run says
    # what it is doing; the identity's name part, such as "bge-small", is
    # enough here, and the store's summary prints the pinned revision.
    model = embedder.identity.partition("@")[0]
    logger.info("embedding %d chunks with %s", len(chunks), model)
    vectors = embedder.embed_documents([chunk.embed_text for chunk in chunks])
    return attach_embeddings(chunks, vectors, embedder.identity)


def attach_embeddings(
    chunks: Sequence[PageChunk], vectors: Sequence[Sequence[float]], identity: str
) -> list[EmbeddedChunk]:
    """Pair each chunk with its vector and stamp the selected model identity.

    Split from embed_chunks so a caller can time the encoder on its own, as
    the model comparison does, and still build the same records as ingest.

    Args:
        chunks: The chunks in encoder input order.
        vectors: The vectors in the same order as chunks.
        identity: The model identity written to metadata.

    Returns:
        Embedded records in input order with copied metadata.

    Raises:
        ValueError: If there is a different number of vectors and chunks.
    """
    return [
        EmbeddedChunk(
            id=chunk.id,
            text=chunk.text,
            metadata=chunk.metadata | {"embedding_model": identity},
            embedding=tuple(vector),
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
