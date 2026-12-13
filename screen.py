#!/usr/bin/env python3
"""AI backend developer screening exercise.

Goal
----
Ingest the documents in ``docs/`` into an in-memory vector store: split each
document into sensible chunks, embed each chunk, and keep the chunk text,
embedding and metadata together in memory.

What you need to do
-------------------
Fill in every function marked ``TODO(candidate)``:

  1. ``load_documents``  - read the files from the docs folder
  2. ``chunk_text``      - split a document into chunks (this is the part we
                           care about most; justify your strategy in comments)
  3. ``embed_texts``     - turn chunk texts into embedding vectors
  4. ``ingest``          - wire it all together and fill ``STORE``

``display_store`` is already provided and prints whatever you put in ``STORE``,
so you can check your work. Do not change the ``Chunk`` fields it relies on,
but you may add extra metadata keys.

Run
---
    python screen.py                  # ingest ./docs and display the store
    python screen.py --docs other/    # use another folder
    python screen.py --full           # show full chunk text and all vector values
    python screen.py --store postgres # also persist to / read back from pgvector
                                      # (start it first: docker compose up -d --wait)

You may use any libraries or embedding provider you like (add them to
``requirements.txt``). If you have no API access, a local model is fine, and a
clearly-labelled fake embedding is acceptable as a last resort - tell us why.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from catalog_rag import convert
from catalog_rag.embeddings import get_embedder
from catalog_rag.pages import chunk_document, chunk_documents
from catalog_rag.registry import CONVERTERS, DEFAULT_CONVERTER
from catalog_rag.tables import TableParent

logger = logging.getLogger(__name__)

# Pages of a PDF in one Document.text are separated by a form feed, the page
# break character that pdftotext also writes, so chunk_text can number them.
PAGE_BREAK = "\f"

DEFAULT_DOCS_DIR = Path(__file__).parent / "docs"
SUPPORTED_SUFFIXES = {".md", ".txt"}
DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/screen"
)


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

    id: str  # unique, stable id, e.g. "<doc>::<index>"
    text: str  # the chunk content
    embedding: list[float]  # the vector for ``text``
    metadata: dict[str, Any] = field(default_factory=dict)
    # Suggested metadata: source, chunk_index, char_start, char_end, section
    # heading, token_count ... add whatever you think is useful for retrieval.


# The in-memory store. ``ingest`` must populate this.
STORE: list[Chunk] = []
# The whole tables that table-row chunks point to with their ``parent_id``,
# stored but not embedded, filled by ``ingest`` next to ``STORE``.
PARENTS: dict[str, TableParent] = {}


# --------------------------------------------------------------------------- #
# TODO(candidate): implement these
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
    """Load, chunk and embed all documents, appending Chunks to ``STORE``.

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
    loaded = convert.load_documents(docs_dir, CONVERTERS[DEFAULT_CONVERTER])
    embedder = get_embedder()
    corpus = chunk_documents(loaded.documents, embedder)
    failed = loaded.failed_sources | corpus.failed_sources
    for source in sorted(failed):
        logger.warning("Kept the previous chunks of %s, it failed to ingest", source)

    chunks = corpus.records.chunks
    vectors = embed_texts([chunk.embed_text for chunk in chunks])
    kept = [chunk for chunk in STORE if chunk.metadata["source"] in failed]
    STORE[:] = kept + [
        Chunk(
            id=chunk.id,
            text=chunk.text,
            embedding=vector,
            metadata=chunk.metadata | {"embedding_model": embedder.identity},
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    kept_parents = {
        parent.id: parent for parent in PARENTS.values() if parent.source in failed
    }
    PARENTS.clear()
    PARENTS.update(kept_parents)
    PARENTS.update((parent.id, parent) for parent in corpus.records.parents)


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
def pg_save(chunks: list[Chunk], url: str = DATABASE_URL) -> None:
    """Upsert ``chunks`` into Postgres, creating the table if needed."""
    import psycopg
    from pgvector.psycopg import register_vector

    if not chunks:
        return
    dim = len(chunks[0].embedding)
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        # NOTE: the vector column dimension is fixed when the table is created.
        # If you change embedding models, run: docker compose down -v
        conn.execute(
            f"CREATE TABLE IF NOT EXISTS chunks ("
            f"id text PRIMARY KEY, text text NOT NULL, "
            f"metadata jsonb NOT NULL DEFAULT '{{}}', embedding vector({dim}))"
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (id, text, metadata, embedding) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (id) DO UPDATE SET "
                "text = EXCLUDED.text, metadata = EXCLUDED.metadata, "
                "embedding = EXCLUDED.embedding",
                [
                    (c.id, c.text, json.dumps(c.metadata, default=str), c.embedding)
                    for c in chunks
                ],
            )


def pg_load(url: str = DATABASE_URL) -> list[Chunk]:
    """Read all chunks back from Postgres (empty list if table is missing)."""
    import psycopg
    from pgvector.psycopg import register_vector

    with psycopg.connect(url) as conn:
        register_vector(conn)
        # to_regclass always returns one row, holding NULL when the table is missing.
        row = conn.execute("SELECT to_regclass('public.chunks')").fetchone()
        if row is None or row[0] is None:
            return []
        rows = conn.execute(
            "SELECT id, text, metadata, embedding FROM chunks ORDER BY id"
        ).fetchall()
    return [
        Chunk(id=r[0], text=r[1], metadata=r[2], embedding=[float(x) for x in r[3]])
        for r in rows
    ]


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    """Ingest the docs folder, optionally persist to Postgres, and display the store."""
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
    args = parser.parse_args()

    ingest(args.docs)
    if args.store == "postgres":
        pg_save(STORE)
        print(f"Saved {len(STORE)} chunks to Postgres; displaying rows read back.")
        display_store(pg_load(), full=args.full)
    else:
        display_store(full=args.full)


if __name__ == "__main__":
    main()
