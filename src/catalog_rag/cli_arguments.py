"""Command-line flags shared by query.py and evaluate.py.

Both answer questions from the same stores with the same query options, so
the flags, their help and the checks that refuse a flag of the other store
are written once.
"""

import argparse
from pathlib import Path

from catalog_rag.embeddings import DEFAULT_EMBEDDING_MODEL, MODELS
from catalog_rag.rerank import DEFAULT_RERANKER
from catalog_rag.search import DEFAULT_K
from catalog_rag.store import DEFAULT_TABLE


def add_query_arguments(parser: argparse.ArgumentParser) -> None:
    """Add -k and --min-score, the options of every query.

    Args:
        parser: The command line's parser.
    """
    parser.add_argument(
        "-k", type=int, default=DEFAULT_K, help=f"results shown, {DEFAULT_K} by default"
    )
    parser.add_argument(
        "--min-score",
        type=float,
        help="the reranker's answer threshold, "
        f"{DEFAULT_RERANKER.min_score} by default; override it for experiments",
    )


def add_store_arguments(parser: argparse.ArgumentParser) -> None:
    """Add --store, --table, --docs and --embedding-model.

    Args:
        parser: The command line's parser.
    """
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
        "--store",
        choices=["postgres", "memory"],
        default="postgres",
        help="the Postgres store filled by ingest.py, or --docs ingested now, "
        "postgres by default",
    )
    parser.add_argument(
        "--docs", type=Path, help="the docs folder for --store memory, docs/ by default"
    )


def check_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse a k below 1 and a flag of the store not chosen.

    Each store has its own source of chunks, so --table with --store memory,
    or --docs with Postgres, would be ignored silently.

    Args:
        parser: Reports a refusal as a usage error, exit 2.
        args: Parsed with both groups of flags above.
    """
    if args.k < 1:
        parser.error(f"-k must be 1 or more, got {args.k}")
    if args.store == "memory" and args.table is not None:
        parser.error("--table names a Postgres store, --store memory reads --docs")
    if args.store == "postgres" and args.docs is not None:
        parser.error("--docs is read with --store memory; ingest.py fills Postgres")
