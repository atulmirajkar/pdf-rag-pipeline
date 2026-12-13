#!/usr/bin/env python3
"""Ingest a docs folder: load, convert and chunk every supported file.

Embedding the chunks and writing them to the store are the next steps of
ingest; until they are built, `--dump-chunks` is required, and the run prints
every chunk and table parent as JSON lines on stdout and a count table on
stderr, embedding nothing.

    python ingest.py --dump-chunks                     # docs/ with Docling
    python ingest.py --dump-chunks --docs corpus_extra --converter pymupdf4llm

A file that fails to convert or to chunk is left out and logged, and the run
exits 1 listing it, so one damaged PDF does not hide the rest of the catalog.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from catalog_rag.convert import load_documents
from catalog_rag.dump import count_table, json_lines
from catalog_rag.embeddings import DEFAULT_EMBEDDING_MODEL, MODELS, get_embedder
from catalog_rag.pages import chunk_documents
from catalog_rag.registry import CONVERTERS, DEFAULT_CONVERTER

DEFAULT_DOCS = Path(__file__).parent / "docs"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ingest command line.

    Args:
        argv: Arguments without the program name, or None for sys.argv.

    Returns:
        0 when every file was chunked, 1 when a file was left out.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument(
        "--converter", choices=sorted(CONVERTERS), default=DEFAULT_CONVERTER
    )
    parser.add_argument(
        "--embedding-model",
        choices=sorted(MODELS),
        default=DEFAULT_EMBEDDING_MODEL,
        help="the model whose window sets the chunk sizes",
    )
    parser.add_argument(
        "--dump-chunks",
        action="store_true",
        required=True,
        help="print chunks and parents instead of embedding them, "
        "required until ingest embeds and stores",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    try:
        loaded = load_documents(args.docs, CONVERTERS[args.converter])
    except NotADirectoryError as err:
        parser.error(str(err))
    # Only the model's tokenizer is used here, to size the chunks.
    corpus = chunk_documents(loaded.documents, get_embedder(args.embedding_model))

    for line in json_lines(corpus.records):
        print(line)
    for line in count_table(corpus.records):
        print(line, file=sys.stderr)
    failed = sorted(loaded.failed_sources | corpus.failed_sources)
    for source in failed:
        print(f"failed: {source}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
