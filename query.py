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
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from catalog_rag.embedded import embed_chunks
from catalog_rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    MODELS,
    Embedder,
    embedder_for_identity,
    get_embedder,
)
from catalog_rag.huggingface_download import ModelUnavailableError
from catalog_rag.output import response_json, text_lines
from catalog_rag.pages import prepare_corpus
from catalog_rag.pg_store import DATABASE_URL, PgStore, StoreUnavailableError
from catalog_rag.registry import CONVERTERS, DEFAULT_CONVERTER
from catalog_rag.rerank import DEFAULT_RERANKER, CrossEncoderReranker
from catalog_rag.search import DEFAULT_K, QueryOptions, run_query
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

DEFAULT_DOCS = Path(__file__).parent / "docs"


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
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    reranker = CrossEncoderReranker()
    try:
        store, embedder = _open_store(args)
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
    if args.k < 1:
        parser.error(f"-k must be 1 or more, got {args.k}")
    # Each store has its own source of chunks, so a flag of the other store
    # would be ignored silently.
    if args.store == "memory" and args.table is not None:
        parser.error("--table names a Postgres store, --store memory reads --docs")
    if args.store == "postgres" and args.docs is not None:
        parser.error("--docs is read with --store memory; ingest.py fills Postgres")


def _open_store(args: argparse.Namespace) -> tuple[Store, Embedder]:
    """Open the store the arguments name, with the embedder of its chunks.

    Args:
        args: The parsed arguments.

    Returns:
        The Postgres store and its recorded model, or a store of --docs
        ingested in this process.

    Raises:
        StoreMismatchError: If the Postgres store is empty or holds another
            model than --embedding-model.
        StoreUnavailableError: If Postgres cannot be reached.
        NotADirectoryError: If --docs is not a folder.
    """
    if args.store == "memory":
        return _memory_store(args.docs or DEFAULT_DOCS, args.embedding_model)
    table = args.table or DEFAULT_TABLE
    store = PgStore(DATABASE_URL, table)
    return store, _store_embedder(store, table, args.embedding_model)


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


def _parser() -> argparse.ArgumentParser:
    # The whole module docstring is the help, so --help shows the examples
    # and explains the two scores on each result, with its line breaks.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("question", help="the question, in quotes")
    parser.add_argument(
        "-k", type=int, default=DEFAULT_K, help=f"results shown, {DEFAULT_K} by default"
    )
    parser.add_argument(
        "--min-score",
        type=float,
        help="the reranker's answer threshold, "
        f"{DEFAULT_RERANKER.min_score} by default; override it for experiments",
    )
    parser.add_argument(
        "--table", help=f"the store's chunk table, {DEFAULT_TABLE} by default"
    )
    parser.add_argument(
        "--embedding-model",
        choices=sorted(MODELS),
        help="check that the Postgres store was built with this model, "
        "or embed --docs with it for --store memory; by default the model the "
        f"Postgres store was built with, and {DEFAULT_EMBEDDING_MODEL} for "
        "--store memory",
    )
    parser.add_argument(
        "--json", action="store_true", help="print the whole response as JSON"
    )
    parser.add_argument(
        "--store",
        choices=["postgres", "memory"],
        default="postgres",
        help="the Postgres store filled by ingest.py, or --docs ingested now, "
        "postgres by default",
    )
    parser.add_argument(
        "--docs", type=Path, help="the docs folder for --store memory, docs/ by default"
    )
    return parser


if __name__ == "__main__":
    sys.exit(main())
