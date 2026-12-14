#!/usr/bin/env python3
"""Measure retrieval on the golden set: hits, MRR and refusals per category.

    python evaluate.py                    # the Postgres store ingest.py filled
    python evaluate.py --store memory     # docs/ ingested in this process
    python evaluate.py --table chunks_e5_small

Every question of eval/golden_set.json runs through the same run_query as
query.py.
A fact counts when a printed result, or a footnote or table printed under
it, holds its words at its source and page; its result rank is that
result's number, and its dense rank is where cosine similarity alone put the
chunk holding it, before the reranker.

The report gives, per category and overall:
  in top k:  facts a printed result shows
  at 1:      facts the first result shows
  MRR:       mean of 1 / result rank, a missed fact counting 0
  dense MRR: the same in cosine order, as if the reranker were off
  answered:  answerable questions the gate answered
  refused:   negatives the gate refused
then the incorrect questions with each fact's place, the known failures with
the reason they are accepted, and the latency per question after one
warm-up question.
It exits 0 when the run completes, 1 when the store cannot be searched or a
model cannot be downloaded.
"""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from catalog_rag.cli_arguments import (
    add_query_arguments,
    add_store_arguments,
    check_arguments,
)
from catalog_rag.cli_logging import configure_logging
from catalog_rag.convert import DEFAULT_DOCS
from catalog_rag.embeddings import Embedder
from catalog_rag.evaluation import QuestionOutcome, score_question
from catalog_rag.evaluation_report import RunInfo, report_lines
from catalog_rag.golden import DEFAULT_GOLDEN_SET, GoldenQuestion, load_golden_set
from catalog_rag.huggingface_download import ModelUnavailableError
from catalog_rag.pg_store import StoreUnavailableError
from catalog_rag.rerank import CrossEncoderReranker, Reranker
from catalog_rag.search import (
    QueryOptions,
    candidates,
    question_identifiers,
    run_query,
)
from catalog_rag.store import DEFAULT_TABLE, Store, StoreMismatchError
from catalog_rag.store_opening import open_store


def main(argv: Sequence[str] | None = None) -> int:
    """Run the evaluation command line.

    Args:
        argv: Arguments without the program name, or None for sys.argv.

    Returns:
        0 when the run completed, 1 when the store could not be searched or a
        model could not be downloaded.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    check_arguments(parser, args)
    try:
        questions = load_golden_set(args.golden)
    except (OSError, ValueError) as err:
        parser.error(f"cannot read the golden set {args.golden}: {err}")
    configure_logging()

    reranker = CrossEncoderReranker()
    options = QueryOptions(args.k, args.min_score)
    try:
        store, embedder = open_store(
            args.store, args.table, args.docs, args.embedding_model
        )
        outcomes = _run(questions, store, embedder, reranker, options)
    except (StoreMismatchError, StoreUnavailableError, ModelUnavailableError) as err:
        # The message already names the fix, as query.py prints it; for
        # --store memory, Docling and the embedder load their models here.
        print(err, file=sys.stderr)
        return 1
    except NotADirectoryError as err:
        parser.error(str(err))
    min_score = reranker.spec.min_score if args.min_score is None else args.min_score
    run = RunInfo(
        _store_label(args),
        embedder.identity,
        reranker.spec.model_id,
        min_score,
        args.k,
    )
    for line in report_lines(outcomes, run):
        print(line)
    return 0


def _run(
    questions: Sequence[GoldenQuestion],
    store: Store,
    embedder: Embedder,
    reranker: Reranker,
    options: QueryOptions,
) -> list[QuestionOutcome]:
    """Ask every golden question and score what came back.

    Step 1: one untimed warm-up on the first question, since the first
    inference pays for torch's setup (846 to 1017 ms against a p50 near
    300 ms on docs/).
    Step 2: per question, time run_query alone, as query.py runs it.
    Step 3: outside the timing, the candidate pool by cosine for the dense
    ranks; run_query does not return it, and adding it there would put
    evaluation code in the query path.

    Args:
        questions: The golden set, in file order.
        store: The opened store.
        embedder: The model its chunks were embedded with.
        reranker: The cross-encoder, or a fake in tests.
        options: k and the threshold override.

    Returns:
        One outcome per question, in file order.
    """
    # Step 1: warm-up, not counted.
    if questions:
        run_query(questions[0].text, store, embedder, reranker, options)
    outcomes: list[QuestionOutcome] = []
    for question in questions:
        # Step 2: the timed query.
        start = time.perf_counter()
        response = run_query(question.text, store, embedder, reranker, options)
        seconds = time.perf_counter() - start
        # Step 3: the pool in cosine order, untimed.
        vector = embedder.embed_query(question.text)
        with store.read():
            pool = candidates(store, vector, question_identifiers(question.text))
        outcomes.append(score_question(question, response, pool, seconds))
    return outcomes


def _store_label(args: argparse.Namespace) -> str:
    """Name the store for the report, such as "postgres table chunks"."""
    if args.store == "memory":
        return f"memory of {args.docs or DEFAULT_DOCS}"
    return f"postgres table {args.table or DEFAULT_TABLE}"


def _parser() -> argparse.ArgumentParser:
    # The whole module docstring is the help, with its examples and columns.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=DEFAULT_GOLDEN_SET,
        help="the golden set, eval/golden_set.json by default",
    )
    add_query_arguments(parser)
    add_store_arguments(parser)
    return parser


if __name__ == "__main__":
    sys.exit(main())
