#!/usr/bin/env python3
"""Answer a question from the product catalog with ranked chunks and citations.

    python query.py "What is the maximum width of a Defender Series double-hung window?"
    python query.py "Which product is FL 17355?" -k 3
    python query.py "..." --table chunks_e5_small     # a store built with e5-small

The question is embedded with the model the store was built with, so no
model flag is needed; --embedding-model only checks that the store holds it.
Each result shows its rank, rerank score, cosine, source, page, kind and id,
then its text, then the footnotes and table it needs, each with its own page.
A question the documents do not answer prints "No relevant results" and exits
0; a store that cannot be searched prints its one-line message and exits 1.
"""

import argparse
import logging
import sys
from collections.abc import Sequence

from catalog_rag.embeddings import (
    MODELS,
    Embedder,
    embedder_for_identity,
    get_embedder,
)
from catalog_rag.output import text_lines
from catalog_rag.pg_store import DATABASE_URL, PgStore, StoreUnavailableError
from catalog_rag.rerank import CrossEncoderReranker
from catalog_rag.search import DEFAULT_K, QueryOptions, run_query
from catalog_rag.store import (
    DEFAULT_TABLE,
    StoreMismatchError,
    StoreModel,
    empty_store_message,
    mismatch_message,
)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the query command line.

    Args:
        argv: Arguments without the program name, or None for sys.argv.

    Returns:
        0 when the question was answered or refused, 1 when the store could
        not be searched.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.question.strip():
        parser.error("the question is empty")
    if args.k < 1:
        parser.error(f"-k must be 1 or more, got {args.k}")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    table = args.table or DEFAULT_TABLE
    store = PgStore(DATABASE_URL, table)
    reranker = CrossEncoderReranker()
    try:
        embedder = _store_embedder(store, table, args.embedding_model)
        response = run_query(
            args.question,
            store,
            embedder,
            reranker,
            QueryOptions(args.k, args.min_score),
        )
    except (StoreMismatchError, StoreUnavailableError) as err:
        # The message already names the fix, such as "run: python ingest.py"
        # or "docker compose up -d --wait", so a traceback adds nothing.
        print(err, file=sys.stderr)
        return 1
    threshold = reranker.spec.min_score if args.min_score is None else args.min_score
    for line in text_lines(response, threshold):
        print(line)
    return 0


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
        StoreMismatchError: If the store is empty or missing, or holds
            another model than the one named.
    """
    identity = store.embedding_model()
    if identity is None:
        raise StoreMismatchError(empty_store_message(table))
    embedder = embedder_for_identity(identity)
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
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("question", help="the question, in quotes")
    parser.add_argument(
        "-k", type=int, default=DEFAULT_K, help=f"results shown, {DEFAULT_K} by default"
    )
    parser.add_argument(
        "--min-score",
        type=float,
        help="override the reranker's answer threshold, for experiments",
    )
    parser.add_argument(
        "--table", help=f"the store's chunk table, {DEFAULT_TABLE} by default"
    )
    parser.add_argument(
        "--embedding-model",
        choices=sorted(MODELS),
        help="check that the store was built with this model",
    )
    return parser


if __name__ == "__main__":
    sys.exit(main())
