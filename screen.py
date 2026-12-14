#!/usr/bin/env python3
"""Ingest product spec sheets and display their embedded chunks.

`ingest` loads PDF, Markdown and text files, chunks their pages and fills
`STORE` and `PARENTS`. It embeds each chunk's context prefix and text using
the default local model. The compatibility helpers `load_documents`,
`chunk_text` and `embed_texts` expose the same pipeline steps separately.

Run
---
    python screen.py                  # ingest ./docs and display the store
    python screen.py --docs other/    # use another folder
    python screen.py --full           # show full chunk text and all vector values
    python screen.py --store postgres # also persist to / read back from pgvector
                                      # (start it first: docker compose up -d --wait)

A file that fails to load or chunk is named on stderr as "failed: <source>"
and the run exits 1, while the other files are still ingested and displayed.
A model that is not in the local cache and cannot be downloaded ends the run
with one line naming it, and exit 1.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from collections.abc import Iterable, Sequence, Set
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from catalog_rag import convert
from catalog_rag.embedded import embed_chunks
from catalog_rag.embeddings import get_embedder
from catalog_rag.huggingface_download import ModelUnavailableError
from catalog_rag.pages import chunk_document, prepare_corpus
from catalog_rag.pg_store import DATABASE_URL, PgStore, SyncReport
from catalog_rag.registry import CONVERTERS, DEFAULT_CONVERTER
from catalog_rag.store import DEFAULT_TABLE, StoreModel
from catalog_rag.tables import TableParent

logger = logging.getLogger(__name__)

# Pages of a PDF in one Document.text are separated by a form feed, the page
# break character that pdftotext also writes, so chunk_text can number them.
PAGE_BREAK = "\f"

# The provided name, kept for readers of the skeleton; every command line
# shares the one default.
DEFAULT_DOCS_DIR = convert.DEFAULT_DOCS


# --------------------------------------------------------------------------- #
# Data model (provided)
# --------------------------------------------------------------------------- #
@dataclass
class Document:
    """A source document loaded from disk."""

    path: Path
    text: str


@dataclass
class Chunk:
    """One embedded chunk held in memory."""

    id: str  # e.g. dealer-a/spec.pdf::p2::table_row::0
    text: str  # Display text without the context prefix.
    embedding: list[float]  # Vector of the context prefix and display text.
    metadata: dict[str, Any] = field(default_factory=dict)
    # Includes source, page, kind, section, footnote IDs, parent ID, OCR flag
    # and the embedding model identity.


# Chunks from the most recent ingest, including retained chunks of failed files.
STORE: list[Chunk] = []
# The whole tables that table-row chunks point to with their ``parent_id``,
# stored but not embedded, filled by ``ingest`` next to ``STORE``.
PARENTS: dict[str, TableParent] = {}
# Sources of the last ingest that failed to load or chunk, such as a damaged
# "dealer-a/spec.pdf", so pg_save keeps their previous rows in Postgres too.
FAILED_SOURCES: set[str] = set()


# --------------------------------------------------------------------------- #
# Ingestion and compatibility helpers
# --------------------------------------------------------------------------- #
def load_documents(docs_dir: Path) -> list[Document]:
    """Read every supported file under ``docs_dir`` and return Documents.

    PDFs are converted to markdown per page with the default converter
    (Docling), `.md` and `.txt` files are read as one page.
    A PDF's pages are joined with a form feed, so ``chunk_text`` can number
    them again.

    - Recursion: subfolders are walked, `docs/dealer-a/spec.pdf` included.
    - Encoding errors: a `.md` or `.txt` file that is not UTF-8, or a PDF that
      fails to convert, is logged and left out, never read with replacement
      characters; the other files still load.
    - Empty files: kept with empty text, they give no chunks.
    - Deterministic order: sorted by the path relative to ``docs_dir``.

    Args:
        docs_dir: The docs root.

    Returns:
        One Document per loaded file.

    Raises:
        NotADirectoryError: If ``docs_dir`` is not a folder.
    """
    loaded = convert.load_documents(docs_dir, CONVERTERS[DEFAULT_CONVERTER])
    return [
        Document(
            path=document.path,
            text=PAGE_BREAK.join(page.markdown for page in document.pages),
        )
        for document in loaded.documents
    ]


def chunk_text(text: str, source: str) -> list[dict[str, Any]]:
    """Split ``text`` into chunks.

    The text is one document's markdown, its pages separated by form feeds.

    Why ``ingest`` does not call this function:
    a chunk records whether its page was read by OCR, and that flag is per
    page, but this function only receives the text and the source.
    The provided ``Document(path, text)`` has no field for it either, so the
    flag is lost on the way through ``load_documents`` and here.
    The 250 Series B2B spec sheet shows why it matters: Docling reads its
    outlined pages with OCR, 57 of its chunks are flagged, and a broken digit
    in an OCR'd size table must stay recognizable as OCR text.
    So ``ingest`` passes the loaded pages, each with its flag, straight to
    the chunker, and the chunks made here always say ``ocr`` False.
    Everything else matches: the same chunker, the same ids, pages and links.

    - Chunk size: read from the default embedding model, bge-small: at most
      410 tokens of text after a 100-token budget for the context prefix,
      about 307 tokens when a section is cut, sections under 40 merge.
    - Overlap: none; a long section is cut only between paragraphs and list
      items, and no paragraph in the answer key or the extra corpus is longer
      than a chunk, so no sentence is cut and nothing is repeated.
    - Structure: a heading starts a section, and its heading goes before the
      chunk's text when it is embedded; each table row is a chunk of its own
      that repeats its column headers (`Vent Casement | Max. Width: 37-1/2"`);
      each footnote is a chunk, linked from the claims that cite it.
    - Very short sections merge with the next under both headings
      (`Grilles / Window Hardware`); very long ones are cut between
      paragraphs, and a table row too wide is cut into column groups that
      repeat the row label.

    Args:
        text: The document's markdown, pages separated by form feeds.
        source: The file's path relative to the docs root, with extension.

    Returns:
        One dict per chunk: "id", "text", "embed_text" (the context prefix and
        the text, what is embedded) and the metadata keys "source", "page",
        "kind", "section", "footnote_ids", "parent_id" and "ocr".
    """
    if not text:
        return []
    pages = tuple(
        convert.PageMarkdown(page_number=number, markdown=markdown, ocr=False)
        for number, markdown in enumerate(text.split(PAGE_BREAK), start=1)
    )
    document = convert.LoadedDocument(source=source, path=Path(source), pages=pages)
    records = chunk_document(document, get_embedder())
    return [
        {"id": chunk.id, "text": chunk.text, "embed_text": chunk.embed_text}
        | chunk.metadata
        for chunk in records.chunks
    ]


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return one embedding vector per input text, in the same order.

    The default local model embeds the texts as documents, in batches of 32,
    with every vector of the model's dimension and norm 1.
    A local model has no rate limits or network errors once it is downloaded.

    Args:
        texts: Chunk texts, each within the model's token budget.

    Returns:
        One vector per text, in input order.

    Raises:
        InputTooLongError: If a text is longer than the model's token budget,
            instead of the model silently cutting its end.
    """
    return get_embedder().embed_documents(texts)


def ingest(docs_dir: Path) -> None:
    """Load, chunk and embed the documents, updating ``STORE``.

    The pages go from the loader to the chunker directly, so each chunk keeps
    its page and whether that page was read by OCR.
    Each chunk's embed_text, its context prefix and text, is embedded, and
    its metadata names the model (``embedding_model``), so a store built with
    one model is never searched with another.

    Safe to call twice: ``STORE`` and ``PARENTS`` are replaced by this run's
    records, whose ids are stable, so a second run gives the same records and
    no duplicates.
    A file that fails to load or chunk keeps its previous records, as the
    Postgres store does, and a file no longer in ``docs_dir`` loses them.

    Args:
        docs_dir: The docs root.

    Raises:
        NotADirectoryError: If ``docs_dir`` is not a folder.
    """
    # The typed loader and chunker are called directly instead of
    # load_documents and chunk_text above, because a Document's single text
    # cannot carry each page's OCR flag: the 250 Series B2B spec sheet's
    # outlined pages are read with OCR, and their chunks must say so.
    embedder = get_embedder()
    corpus = prepare_corpus(docs_dir, CONVERTERS[DEFAULT_CONVERTER], embedder)
    failed = corpus.failed_sources
    records = embed_chunks(corpus.records.chunks, embedder)
    kept = [chunk for chunk in STORE if chunk.metadata["source"] in failed]
    # Only a file ingested earlier in this process has chunks to keep: in a
    # fresh `python screen.py` a failing broken.pdf keeps none, and the loader
    # has already logged its failure.
    kept_counts = Counter(chunk.metadata["source"] for chunk in kept)
    for source, count in sorted(kept_counts.items()):
        logger.warning(
            "Kept %d previous chunks of %s, it failed to ingest", count, source
        )
    STORE[:] = kept + [
        Chunk(
            id=record.id,
            text=record.text,
            embedding=list(record.embedding),
            metadata=record.metadata,
        )
        for record in records
    ]
    kept_parents = {
        parent.id: parent for parent in PARENTS.values() if parent.source in failed
    }
    PARENTS.clear()
    PARENTS.update(kept_parents)
    PARENTS.update((parent.id, parent) for parent in corpus.records.parents)
    FAILED_SOURCES.clear()
    FAILED_SOURCES.update(failed)


# --------------------------------------------------------------------------- #
# Display (provided)
# --------------------------------------------------------------------------- #
def display_store(
    store: list[Chunk] | None = None,
    full: bool = False,
    preview_chars: int = 80,
    preview_dims: int = 6,
) -> None:
    """Pretty-print the in-memory embeddings and their metadata."""
    store = STORE if store is None else store
    if not store:
        print("The store is empty - nothing has been ingested yet.")
        return

    dims = {len(c.embedding) for c in store}
    sources = {c.metadata.get("source", "?") for c in store}
    lengths = [len(c.text) for c in store]
    print("=" * 72)
    print(
        f"Chunks: {len(store)}   Sources: {len(sources)}   "
        f"Embedding dims: {sorted(dims)}"
    )
    print(
        f"Chunk length (chars): min={min(lengths)} "
        f"avg={sum(lengths) // len(lengths)} max={max(lengths)}"
    )
    if len(dims) > 1:
        print("WARNING: inconsistent embedding dimensionality!")
    print("=" * 72)

    for i, c in enumerate(store):
        text = c.text.replace("\n", "\\n")
        if not full and len(text) > preview_chars:
            text = text[:preview_chars] + "..."
        vec = c.embedding if full else c.embedding[:preview_dims]
        vec_str = ", ".join(f"{v:.4f}" for v in vec)
        if not full and len(c.embedding) > preview_dims:
            vec_str += ", ..."
        norm = sum(v * v for v in c.embedding) ** 0.5
        print(f"[{i}] id={c.id}")
        print(f"    text     : {text}")
        print(f"    embedding: dim={len(c.embedding)} norm={norm:.4f} [{vec_str}]")
        for k, v in sorted(c.metadata.items()):
            print(f"    meta.{k}: {v}")
        print("-" * 72)


# --------------------------------------------------------------------------- #
# Optional Postgres / pgvector store (provided)
#
# Use it or ignore it: ``ingest`` still fills the in-memory ``STORE``. With
# ``--store postgres`` the chunks in ``STORE`` are additionally upserted into
# the ``chunks`` table (idempotent on ``id``) and then read back for display.
# Start the database with: docker compose up -d --wait
# --------------------------------------------------------------------------- #
def pg_save(
    chunks: list[Chunk],
    url: str = DATABASE_URL,
    parents: Iterable[TableParent] = (),
    failed_sources: Set[str] = frozenset(),
) -> SyncReport | None:
    """Write ``chunks`` into the Postgres store ``chunks``, as ``ingest.py`` does.

    One checked transaction, so the skeleton and the ingest command share one
    write path: the store ends up holding exactly these chunks and parents,
    plus the previous rows of the failed sources, and a store built with
    another model is refused instead of mixed.
    The model is the one the chunks name in their ``embedding_model``.

    Args:
        chunks: Every chunk of the ingest, such as ``STORE``.
        url: The database, DATABASE_URL by default.
        parents: Every table parent of the ingest, such as ``PARENTS``.
        failed_sources: Sources whose previous rows stay, such as
            ``FAILED_SOURCES``.

    Returns:
        What the write did, or None when there were no chunks and nothing was
        written, such as when the only file, broken.pdf, failed to load.

    Raises:
        ValueError: If the first chunk names no embedding model, or two chunks
            or parents share an id.
        StoreMismatchError: If the chunks name different models, or the store
            holds another model or dimension.
        StoreUnavailableError: If Postgres cannot be reached.
    """
    # No chunk names a model to check the store against, so nothing is
    # written, as the provided function did.
    if not chunks:
        return None
    first = chunks[0]
    identity = first.metadata.get("embedding_model")
    if not isinstance(identity, str):
        raise ValueError(f"chunk {first.id} names no embedding model")
    return PgStore(url).sync(
        chunks,
        list(parents),
        StoreModel(identity, len(first.embedding)),
        failed_sources=failed_sources,
    )


def pg_load(url: str = DATABASE_URL) -> list[Chunk]:
    """Read all chunks back from Postgres (empty list if table is missing)."""
    import psycopg
    from pgvector.psycopg import register_vector

    with psycopg.connect(url) as conn:
        # to_regclass always returns one row, holding NULL when the table is missing.
        row = conn.execute("SELECT to_regclass('public.chunks')").fetchone()
        if row is None or row[0] is None:
            return []
        # Only now: in a database where no store was ever written the vector
        # type does not exist yet, and register_vector would fail.
        register_vector(conn)
        rows = conn.execute(
            "SELECT id, text, metadata, embedding FROM chunks ORDER BY id"
        ).fetchall()
    return [
        # pgvector 0.5 returns a Vector, which is not iterable.
        Chunk(id=r[0], text=r[1], metadata=r[2], embedding=r[3].to_list())
        for r in rows
    ]


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    """Ingest the docs folder, optionally persist to Postgres, and display the store.

    Args:
        argv: Arguments without the program name, or None for sys.argv.

    Returns:
        0 when every file was ingested, 1 when a file was left out, and the
        other files are still ingested, saved and displayed, or when a model
        could not be downloaded.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--docs",
        type=Path,
        default=DEFAULT_DOCS_DIR,
        help="folder containing documents to ingest",
    )
    parser.add_argument(
        "--full", action="store_true", help="show full chunk text and complete vectors"
    )
    parser.add_argument(
        "--store",
        choices=["memory", "postgres"],
        default="memory",
        help="memory (default) or also persist to pgvector",
    )
    args = parser.parse_args(argv)

    try:
        ingest(args.docs)
    except ModelUnavailableError as err:
        # One line naming the model and the network, instead of a traceback
        # per file that would blame the files.
        print(err, file=sys.stderr)
        return 1
    if args.store == "postgres":
        report = pg_save(STORE, DATABASE_URL, PARENTS.values(), FAILED_SOURCES)
        if report is None:
            print("Nothing written to Postgres: no chunks were built.")
        else:
            print(report.summary(DEFAULT_TABLE))
        print("Displaying the rows read back from Postgres.")
        display_store(pg_load(DATABASE_URL), full=args.full)
    else:
        display_store(full=args.full)
    for source in sorted(FAILED_SOURCES):
        print(f"failed: {source}", file=sys.stderr)
    return 1 if FAILED_SOURCES else 0


if __name__ == "__main__":
    sys.exit(main())
