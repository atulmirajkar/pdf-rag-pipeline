#!/usr/bin/env python3
"""Compare embedding models on the answer key, each in its own store.

The docs are converted once, the expensive step, then each model chunks them
with its own token budget, as ingest would, embeds the chunks into its own
in-memory store, and answers the questions of SAMPLE_QUESTIONS.md.

    python scripts/compare_embeddings.py
    python scripts/compare_embeddings.py --models bge-small,e5-small

The answer key is a smoke test, not a selection tool: 8 questions over about
75 chunks do not separate the models.
"""

import argparse
import logging
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from catalog_rag.convert import LoadedDocument, load_documents
from catalog_rag.embeddings import MODELS, Embedder, get_embedder
from catalog_rag.pages import PageChunk, chunk_document
from catalog_rag.registry import CONVERTERS, DEFAULT_CONVERTER
from catalog_rag.store import MemoryStore, SearchResult, StoreModel
from catalog_rag.tables import TableParent

DEFAULT_DOCS = Path(__file__).parent.parent / "docs"
TOP_K = 5


@dataclass(frozen=True, slots=True)
class Question:
    """An answer-key question and the facts its answer must show.

    Attributes:
        id: Such as "Q4", as numbered in SAMPLE_QUESTIONS.md.
        text: The question as a salesperson asks it.
        facts: Strings the top results must hold, matched ignoring case.
            The rank is that of the first chunk holding the first fact.
    """

    id: str
    text: str
    facts: tuple[str, ...]


ANSWER_KEY = (
    Question(
        "Q1",
        "How many insulating air chambers can a Defender Series frame have?",
        ("18 insulating",),
    ),
    Question(
        "Q2",
        "What is the maximum width of a Defender Series double-hung window?",
        ("53.125",),
    ),
    Question(
        "Q3",
        "What warning applies to window screens on the Defender Series?",
        ("will not stop",),
    ),
    Question(
        "Q4",
        "How much more impact-resistant is Impervia fiberglass than Andersen "
        "Fibrex, and how was it tested?",
        ("73x", "D256"),
    ),
    Question(
        "Q5",
        "What temperature range is Impervia fiberglass tested to?",
        ("-40",),
    ),
    Question(
        "Q6",
        "Which Impervia windows use the Easy-Slide Operator, and what is the "
        "alternative?",
        ("Easy-Slide", "fold-away"),
    ),
    Question(
        "Q7",
        "What is the FL approval number for the Impervia sliding patio door?",
        ("39352",),
    ),
    Question(
        "Q8",
        "Compare the solid frame colors offered by Defender Series and Impervia.",
        ("Bronze", "Brown", "Black"),
    ),
)
# The answer key's negative case: the documents hold no prices.
NEGATIVE = "What does a Defender Series window cost per square foot?"


@dataclass(frozen=True, slots=True)
class EmbeddedChunk:
    """A chunk with its vector, in the shape a store takes."""

    id: str
    text: str
    metadata: Mapping[str, Any]
    embedding: Sequence[float]


@dataclass(frozen=True, slots=True)
class EmbeddedCorpus:
    """One model's store and what building it cost.

    Attributes:
        store: The chunks embedded by one model, searched by that model only.
        chunk_count: How many chunks the model's token budget produced.
        encode_seconds: Wall time of embedding every chunk.
    """

    store: MemoryStore
    chunk_count: int
    encode_seconds: float


@dataclass(frozen=True, slots=True)
class ModelReport:
    """How one model did on the answer key.

    The last two scores ask whether one fixed score cutoff could tell an
    answerable question from one the documents cannot answer.
    That works only when the negative top score sits clearly below the
    weakest correct score.
    For bge-small it does not: the price question's best chunk scores 0.747,
    above the 0.702 of a real answer, so a cutoff that rejects the price
    question also rejects that answer.

    Attributes:
        model: The model's identity, name and pinned revision.
        dimension: Length of its vectors.
        max_input_tokens: The most tokens a chunk text may have.
        chunk_count: How many chunks its budget produced.
        encode_seconds: Wall time of embedding every chunk.
        question_ids: The questions, in the order asked, such as "Q4".
        fact_ranks: Per question, the rank of the first chunk holding its
            first fact, None when no chunk holds it.
        in_top: Per question, whether all its facts sit in the top 5.
        fact_mrr: Mean of 1 / rank over the questions, 0 for no rank.
        weakest_correct_score: How weakly a real answer can match its
            question: per question, the score of the first chunk holding its
            first fact, then the lowest of those, None when no question found
            one.
        negative_top_score: How strongly a question the documents cannot
            answer still matches: the best chunk's score for "What does a
            Defender Series window cost per square foot?", since the PDFs
            hold no prices.
    """

    model: str
    dimension: int
    max_input_tokens: int
    chunk_count: int
    encode_seconds: float
    question_ids: tuple[str, ...]
    fact_ranks: tuple[int | None, ...]
    in_top: tuple[bool, ...]
    fact_mrr: float
    weakest_correct_score: float | None
    negative_top_score: float

    @property
    def facts_found(self) -> int:
        """How many questions have all their facts in the top 5."""
        return sum(self.in_top)


def fact_rank(results: Sequence[SearchResult], fact: str) -> int | None:
    """Return the 1-based rank of the first result holding a fact.

    Args:
        results: Search results, best first.
        fact: The string to find, matched ignoring case.

    Returns:
        The rank, or None when no result holds the fact.

    Example:
        >>> hits = [SearchResult("a", 'Max. Width: 53.125"', {}, 0.9)]
        >>> fact_rank(hits, "53.125"), fact_rank(hits, "39352")
        (1, None)
    """
    wanted = fact.lower()
    for rank, result in enumerate(results, start=1):
        if wanted in result.text.lower():
            return rank
    return None


def facts_in_top(results: Sequence[SearchResult], facts: Iterable[str], k: int) -> bool:
    """Return whether every fact is held by one of the first k results.

    Q4 needs both "73x" from Impervia p1 and "D256" from its footnote on p3,
    so one chunk alone does not answer it.

    Args:
        results: Search results, best first.
        facts: The strings to find, matched ignoring case.
        k: How many results a reader sees.

    Returns:
        True when each fact is in at least one of the first k results.
    """
    top = " ".join(result.text.lower() for result in results[:k])
    return all(fact.lower() in top for fact in facts)


def build_store(
    documents: Sequence[LoadedDocument], embedder: Embedder
) -> EmbeddedCorpus:
    """Chunk the documents with one model's budget and embed them in a store.

    Each model gets its own store, so no search ever compares vectors of two
    models.

    Args:
        documents: The loaded docs, converted once for every model.
        embedder: The model to chunk for and embed with.

    Returns:
        The model's store, its chunk count and the encode time.

    Raises:
        ValueError: If a document cannot be chunked within the model's budget.
    """
    chunks: list[PageChunk] = []
    parents: list[TableParent] = []
    for document in documents:
        records = chunk_document(document, embedder)
        chunks.extend(records.chunks)
        parents.extend(records.parents)
    started = time.perf_counter()
    vectors = embedder.embed_documents([chunk.embed_text for chunk in chunks])
    encode_seconds = time.perf_counter() - started
    embedded = [
        EmbeddedChunk(chunk.id, chunk.text, chunk.metadata, vector)
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    model = StoreModel(embedder.identity, embedder.dimension)
    return EmbeddedCorpus(
        MemoryStore(embedded, parents, model), len(chunks), encode_seconds
    )


def compare_model(
    documents: Sequence[LoadedDocument],
    embedder: Embedder,
    questions: Sequence[Question] = ANSWER_KEY,
    negative: str = NEGATIVE,
) -> ModelReport:
    """Build one model's store and score it on the questions.

    Args:
        documents: The loaded docs.
        embedder: The model to compare.
        questions: The questions with their facts.
        negative: A question the documents cannot answer.

    Returns:
        The model's row of the comparison.
    """
    corpus = build_store(documents, embedder)
    ranks: list[int | None] = []
    correct_scores: list[float] = []
    in_top: list[bool] = []
    for question in questions:
        # Every chunk, ranked, so a fact below the top 5 still gets its rank.
        results = corpus.store.search(
            embedder.embed_query(question.text), k=corpus.chunk_count
        )
        rank = fact_rank(results, question.facts[0])
        ranks.append(rank)
        if rank is not None:
            correct_scores.append(results[rank - 1].score)
        in_top.append(facts_in_top(results, question.facts, TOP_K))
    (negative_top,) = corpus.store.search(embedder.embed_query(negative), k=1)
    return ModelReport(
        model=embedder.identity,
        dimension=embedder.dimension,
        max_input_tokens=embedder.max_input_tokens,
        chunk_count=corpus.chunk_count,
        encode_seconds=corpus.encode_seconds,
        question_ids=tuple(question.id for question in questions),
        fact_ranks=tuple(ranks),
        in_top=tuple(in_top),
        fact_mrr=sum(1 / rank for rank in ranks if rank is not None) / len(ranks),
        weakest_correct_score=min(correct_scores, default=None),
        negative_top_score=negative_top.score,
    )


def format_report(reports: Sequence[ModelReport]) -> list[str]:
    """Lay the reports out as a header line and one line per model.

    Args:
        reports: One report per model, in the order asked for.

    Returns:
        Lines ready to print, the per-question ranks last.
    """
    lines = [
        f"{'model':<52} {'dim':>4} {'budget':>6} {'chunks':>6} {'encode s':>8} "
        f"{'facts top 5':>11} {'fact MRR':>8} {'weakest':>7} {'negative':>8}  "
        "per question: facts in top 5 (Y/n), fact rank"
    ]
    for report in reports:
        found = f"{report.facts_found}/{len(report.fact_ranks)}"
        weakest = (
            "-"
            if report.weakest_correct_score is None
            else f"{report.weakest_correct_score:.3f}"
        )
        # Such as "Q4:n1": the 73x chunk ranks first, the D256 footnote is
        # not in the top 5.
        per_question = " ".join(
            f"{question_id}:{'Y' if found_all else 'n'}{'-' if rank is None else rank}"
            for question_id, found_all, rank in zip(
                report.question_ids, report.in_top, report.fact_ranks, strict=True
            )
        )
        lines.append(
            f"{report.model:<52} {report.dimension:>4} {report.max_input_tokens:>6} "
            f"{report.chunk_count:>6} {report.encode_seconds:>8.2f} {found:>11} "
            f"{report.fact_mrr:>8.2f} {weakest:>7} {report.negative_top_score:>8.3f}  "
            f"{per_question}"
        )
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Run the comparison command line.

    Args:
        argv: Arguments without the program name, or None for sys.argv.

    Returns:
        0 when every file loaded, 1 when a file failed to convert.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--models",
        default=",".join(MODELS),
        help=f"comma-separated model names, from {', '.join(MODELS)}",
    )
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument(
        "--converter", choices=sorted(CONVERTERS), default=DEFAULT_CONVERTER
    )
    args = parser.parse_args(argv)
    names = args.models.split(",")
    unknown = [name for name in names if name not in MODELS]
    if unknown:
        parser.error(f"unknown models: {', '.join(unknown)}")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    loaded = load_documents(args.docs, CONVERTERS[args.converter])
    if loaded.failed_sources:
        print(
            f"failed to convert: {', '.join(sorted(loaded.failed_sources))}",
            file=sys.stderr,
        )
        return 1
    reports = [compare_model(loaded.documents, get_embedder(name)) for name in names]
    for line in format_report(reports):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
