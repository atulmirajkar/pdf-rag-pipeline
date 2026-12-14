#!/usr/bin/env python3
"""Ingest a docs folder into the Postgres store: load, chunk, embed and write.

    python ingest.py                                    # docs/ into "chunks"
    python ingest.py --embedding-model e5-small --table chunks_e5_small
    python ingest.py --rebuild --embedding-model e5-small
    python ingest.py --dump-chunks --docs corpus_extra  # print, write nothing

The store ends up holding exactly this run's chunks and table parents, so a
rerun gives the same rows and a file removed from the folder loses its rows.
A file that fails to convert or to chunk keeps its previous rows and is
logged, and the run exits 1 listing it, so one damaged PDF does not hide the
rest of the catalog.
A store that refuses the write, such as one built with another model, ends the
run with its one-line message and exit 1, and is left unchanged.

`--dump-chunks` prints every chunk and table parent as JSON lines on stdout
instead, embedding and writing nothing.
Both modes print a count table per source and page on stderr.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from catalog_rag.dump import count_table, json_lines
from catalog_rag.embedded import embed_chunks
from catalog_rag.embeddings import DEFAULT_EMBEDDING_MODEL, MODELS, get_embedder
from catalog_rag.pages import prepare_corpus
from catalog_rag.pg_store import (
    DATABASE_URL,
    PgStore,
    StoreBusyError,
    StoreUnavailableError,
    SyncReport,
)
from catalog_rag.registry import CONVERTERS, DEFAULT_CONVERTER
from catalog_rag.store import DEFAULT_TABLE, StoreMismatchError, StoreModel

DEFAULT_DOCS = Path(__file__).parent / "docs"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ingest command line.

    Args:
        argv: Arguments without the program name, or None for sys.argv.

    Returns:
        0 when every file was chunked and written, 1 when a file was left out
        or the store refused the write.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    # A dump writes nothing, so "--dump-chunks --rebuild" must not look as if
    # it rebuilt the store.
    if args.dump_chunks and (args.table is not None or args.rebuild):
        parser.error("--dump-chunks writes nothing, it takes no --table or --rebuild")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    embedder = get_embedder(args.embedding_model)
    try:
        corpus = prepare_corpus(args.docs, CONVERTERS[args.converter], embedder)
    except NotADirectoryError as err:
        parser.error(str(err))
    failed = corpus.failed_sources

    if args.dump_chunks:
        for line in json_lines(corpus.records):
            print(line)
    for line in count_table(corpus.records):
        print(line, file=sys.stderr)
    if not args.dump_chunks:
        table = args.table or DEFAULT_TABLE
        try:
            report = PgStore(DATABASE_URL, table).sync(
                embed_chunks(corpus.records.chunks, embedder),
                corpus.records.parents,
                StoreModel(embedder.identity, embedder.dimension),
                failed_sources=failed,
                rebuild=args.rebuild,
            )
        except (StoreMismatchError, StoreUnavailableError, StoreBusyError) as err:
            # The message already names the fix, such as "--rebuild" or
            # "docker compose up -d --wait", so a traceback adds nothing.
            print(err, file=sys.stderr)
            return 1
        print(summary(table, report), file=sys.stderr)
    for source in sorted(failed):
        print(f"failed: {source}", file=sys.stderr)
    return 1 if failed else 0


def _parser() -> argparse.ArgumentParser:
    # The whole module docstring is the help, so --help shows the examples
    # and what a failed file or a refused write does, with its line breaks.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--docs",
        type=Path,
        default=DEFAULT_DOCS,
        help="the folder to ingest, docs/ by default",
    )
    parser.add_argument(
        "--converter",
        choices=sorted(CONVERTERS),
        default=DEFAULT_CONVERTER,
        help=f"the PDF converter, {DEFAULT_CONVERTER} by default",
    )
    parser.add_argument(
        "--embedding-model",
        choices=sorted(MODELS),
        default=DEFAULT_EMBEDDING_MODEL,
        help="the model that sizes and embeds the chunks, "
        f"{DEFAULT_EMBEDDING_MODEL} by default",
    )
    parser.add_argument(
        "--table", help=f"the store's chunk table, {DEFAULT_TABLE} by default"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="drop the store first, such as after switching models",
    )
    parser.add_argument(
        "--dump-chunks",
        action="store_true",
        help="print chunks and parents as JSON lines, embedding and writing nothing",
    )
    return parser


def summary(table: str, report: SyncReport) -> str:
    """Describe one write in a line, printed on stderr after the count table.

    Args:
        table: The store's chunk table, such as "chunks".
        report: What the write did.

    Returns:
        The summary line.

    Example:
        >>> report = SyncReport(61, 1, 0, 2, StoreModel("bge-small@5c38ec7", 384))
        >>> print(summary("chunks", report))  # doctest: +NORMALIZE_WHITESPACE
        store chunks: wrote 61 chunks and 1 parent,
        deleted 0 chunks and 2 parents, model bge-small@5c38ec7 vector(384)
    """
    return (
        f"store {table}: wrote {_count(report.chunks_written, 'chunk')} and "
        f"{_count(report.parents_written, 'parent')}, deleted "
        f"{_count(report.chunks_deleted, 'chunk')} and "
        f"{_count(report.parents_deleted, 'parent')}, model "
        f"{report.model.identity} vector({report.model.dimension})"
    )


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


if __name__ == "__main__":
    sys.exit(main())
