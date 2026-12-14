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
So does a model that is not in the local cache and cannot be downloaded, such
as on a first run without network.

`--dump-chunks` prints every chunk and table parent as JSON lines on stdout
instead, embedding and writing nothing.
Both modes print a count table per source and page on stderr.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from catalog_rag.cli_logging import configure_logging
from catalog_rag.dump import count_table, json_lines
from catalog_rag.embedded import embed_chunks
from catalog_rag.embeddings import DEFAULT_EMBEDDING_MODEL, MODELS, get_embedder
from catalog_rag.huggingface_download import ModelUnavailableError
from catalog_rag.pages import prepare_corpus
from catalog_rag.pg_store import (
    DATABASE_URL,
    PgStore,
    StoreBusyError,
    StoreUnavailableError,
)
from catalog_rag.registry import CONVERTERS, DEFAULT_CONVERTER
from catalog_rag.store import DEFAULT_TABLE, StoreMismatchError, StoreModel

DEFAULT_DOCS = Path(__file__).parent / "docs"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ingest command line.

    Args:
        argv: Arguments without the program name, or None for sys.argv.

    Returns:
        0 when every file was chunked and written, 1 when a file was left out,
        a model could not be downloaded or the store refused the write.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    # A dump writes nothing, so "--dump-chunks --rebuild" must not look as if
    # it rebuilt the store.
    if args.dump_chunks and (args.table is not None or args.rebuild):
        parser.error("--dump-chunks writes nothing, it takes no --table or --rebuild")
    configure_logging()

    embedder = get_embedder(args.embedding_model)
    try:
        corpus = prepare_corpus(args.docs, CONVERTERS[args.converter], embedder)
    except NotADirectoryError as err:
        parser.error(str(err))
    except ModelUnavailableError as err:
        # The message names the model and the network as the fix, and each
        # file's traceback would blame the files instead.
        print(err, file=sys.stderr)
        return 1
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
        except (
            StoreMismatchError,
            StoreUnavailableError,
            StoreBusyError,
            ModelUnavailableError,
        ) as err:
            # The message already names the fix, such as "--rebuild" or
            # "docker compose up -d --wait", so a traceback adds nothing.
            # Embedding loads the model, so its download can fail here too.
            print(err, file=sys.stderr)
            return 1
        print(report.summary(table), file=sys.stderr)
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
    # Docling is the only converter a run needs: pymupdf4llm interleaves the
    # halves of two-up pages such as Impervia p2, so --help does not offer it.
    parser.add_argument(
        "--converter",
        choices=sorted(CONVERTERS),
        default=DEFAULT_CONVERTER,
        help=argparse.SUPPRESS,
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


if __name__ == "__main__":
    sys.exit(main())
