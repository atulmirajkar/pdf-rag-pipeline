#!/usr/bin/env python3
"""Answer a question from the product catalog with ranked chunks and citations.

    python query.py "What is the maximum width of a Defender Series double-hung window?"
    python query.py "Which product is FL 17355?" -k 3
    python query.py "..." --table chunks_e5_small     # built with e5-small
    python query.py "..." --json                      # whole, for programs
    python query.py "..." --store memory --docs docs  # no database

The question is embedded with the model the Postgres store was built with, so
no model flag is needed; --embedding-model only checks that the store holds it.
--store memory converts, chunks and embeds --docs in this process, with
--embedding-model or bge-small, and answers as the Postgres store of the same
chunks does; it is slow, since every file is converted on every call.
A question the documents do not answer prints "No relevant results" and exits
0; a store that cannot be searched prints its one-line message and exits 1.

An answer starts with a legend, then the results, best first, each with a
header line such as:

    #1  rerank 8.17  cosine 0.850  <source>  p2  table_row  <id>

  rerank: relevance scored by the cross-encoder, which orders the results;
          the question is answered when the best scores 3.5 or more, or when
          an identifier in it, such as FL 17355, is among the results.
  cosine: similarity of the question and chunk embeddings, which shortlisted
          the 20 nearest chunks, plus every chunk holding such an identifier.
  then the source PDF, the page, the chunk kind (body, table_row, footnote,
  ...) and the chunk id.
Under the header comes the chunk text, then the footnotes and table attached
to it, each with its own citation; --json has the same response whole.
"""

import argparse
import sys
from collections.abc import Sequence

from catalog_rag.cli_arguments import (
    add_query_arguments,
    add_store_arguments,
    check_arguments,
)
from catalog_rag.cli_logging import configure_logging
from catalog_rag.huggingface_download import ModelUnavailableError
from catalog_rag.output import response_json, text_lines
from catalog_rag.pg_store import StoreUnavailableError
from catalog_rag.rerank import CrossEncoderReranker
from catalog_rag.search import QueryOptions, run_query
from catalog_rag.store import StoreMismatchError
from catalog_rag.store_opening import open_store


def main(argv: Sequence[str] | None = None) -> int:
    """Run the query command line.

    Args:
        argv: Arguments without the program name, or None for sys.argv.

    Returns:
        0 when the question was answered or refused, 1 when the store could
        not be searched or a model could not be downloaded.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    _check_args(parser, args)
    configure_logging()

    reranker = CrossEncoderReranker()
    try:
        store, embedder = open_store(
            args.store, args.table, args.docs, args.embedding_model
        )
        options = QueryOptions(args.k, args.min_score)
        response = run_query(args.question, store, embedder, reranker, options)
    except (StoreMismatchError, StoreUnavailableError, ModelUnavailableError) as err:
        # The message already names the fix, such as "run: python ingest.py"
        # or "docker compose up -d --wait", so a traceback adds nothing.
        # The embedder, the reranker and, for --store memory, Docling load
        # their models here, so a failed download ends up here too.
        print(err, file=sys.stderr)
        return 1
    except NotADirectoryError as err:
        parser.error(str(err))
    if args.json:
        print(response_json(response))
        return 0
    threshold = reranker.spec.min_score if args.min_score is None else args.min_score
    for line in text_lines(response, threshold):
        print(line)
    return 0


def _check_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse arguments that would be ignored or cannot be answered.

    Args:
        parser: Reports a refusal as a usage error, exit 2.
        args: The parsed arguments.
    """
    if not args.question.strip():
        parser.error("the question is empty")
    check_arguments(parser, args)


def _parser() -> argparse.ArgumentParser:
    # The whole module docstring is the help, so --help shows the examples
    # and explains the two scores on each result, with its line breaks.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("question", help="the question, in quotes")
    add_query_arguments(parser)
    add_store_arguments(parser)
    parser.add_argument(
        "--json", action="store_true", help="print the whole response as JSON"
    )
    return parser


if __name__ == "__main__":
    sys.exit(main())
