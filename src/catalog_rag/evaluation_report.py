"""The text report of an evaluation run, kept apart from the scoring.

The report reads top down: what was run, one row per category and overall,
the questions to look at, the accepted failures, and the time per question.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from catalog_rag.evaluation import (
    FactOutcome,
    QuestionOutcome,
    Summary,
    failures,
    summarize,
)


@dataclass(frozen=True, slots=True)
class RunInfo:
    """What a run used, printed first so a copied report says what it measured.

    Attributes:
        store: Such as "postgres table chunks" or "memory of docs".
        embedding: The store's embedding identity, such as "bge-small".
        reranker: The cross-encoder's model id.
        min_score: The gate's threshold, 3.5 unless overridden.
        k: How many results each question printed.
    """

    store: str
    embedding: str
    reranker: str
    min_score: float
    k: int


def report_lines(outcomes: Sequence[QuestionOutcome], run: RunInfo) -> list[str]:
    """Build the report of one run, line by line.

    Step 1: the run header.
    Step 2: the summary table, a row per category in file order, then
    overall.
    Step 3: the incorrect questions without a recorded reason, each fact
    with where it was shown and its dense rank.
    Step 4: the known failures with their recorded reasons, such as N5.
    Step 5: the latency over the timed questions.

    Args:
        outcomes: One per golden question, in file order.
        run: What the run used.

    Returns:
        The lines, without newlines.
    """
    found = failures(outcomes)
    # Step 1: header.
    lines = [
        f"store {run.store}, embedding {run.embedding}, reranker {run.reranker},"
        f" min_score {run.min_score}, k {run.k}",
        "",
    ]
    # Step 2: summary table.
    header = ("category", "questions", f"in top {run.k}", "at 1", "MRR")
    lines.append(_row(*header, "dense MRR", "answered", "refused"))
    lines.extend(_summary_row(summary) for summary in summarize(outcomes, run.k))
    # Step 3: incorrect questions to read.
    lines.append("")
    lines.extend(_question_block("incorrect questions", found.unexpected, run.k))
    # Step 4: accepted failures.
    lines.append("")
    lines.extend(_question_block("known failures", found.known, run.k))
    # Step 5: latency.
    lines.append("")
    lines.append(_latency_line([outcome.seconds for outcome in outcomes]))
    return lines


def _row(*cells: str) -> str:
    """Lay out one table line: a wide label, then right-aligned columns."""
    label, *rest = cells
    return (f"{label:<18}" + "".join(f"{cell:>11}" for cell in rest)).rstrip()


def _summary_row(summary: Summary) -> str:
    """One category row, "-" where there is nothing to count."""
    return _row(
        summary.label,
        str(summary.questions),
        str(summary.facts_in_top_k),
        str(summary.facts_at_1),
        _mean(summary.mrr),
        _mean(summary.dense_mrr),
        str(summary.answered),
        str(summary.refused),
    )


def _mean(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _question_block(
    title: str, outcomes: Sequence[QuestionOutcome], k: int
) -> list[str]:
    """List questions with their decision and each fact's place.

    Args:
        title: "incorrect questions" or "known failures".
        outcomes: The questions to list.
        k: How many results were printed, for a missed fact.

    Returns:
        "<title>: none", or the title and an indented block per question,
        such as "  Q6 answered, best score 5.74 (score): ..." and under it
        "    Easy-Slide: not in the top 5, dense 25".
    """
    if not outcomes:
        return [f"{title}: none"]
    lines = [f"{title}:"]
    for outcome in outcomes:
        decision = "answered" if outcome.answered else "refused"
        lines.append(
            f"  {outcome.question.id} {decision}, best score"
            f" {outcome.best_score:.2f} ({outcome.reason}): {outcome.question.text}"
        )
        lines.extend(f"    {_fact_place(fact, k)}" for fact in outcome.facts)
        if outcome.question.known_failure is not None:
            lines.append(f"    accepted: {outcome.question.known_failure}")
    return lines


def _fact_place(outcome: FactOutcome, k: int) -> str:
    """Say where a fact was printed and where cosine alone put it.

    Args:
        outcome: The fact's outcome.
        k: How many results were printed.

    Returns:
        Such as "ASTM D256: result 1, in impervia-spec-sheet-pros.pdf::p3::
        footnote::1, dense 8" for Q4, whose footnote is printed under the
        73x claim, or "Easy-Slide: not in the top 5, dense 25".
    """
    terms = " + ".join(outcome.fact.terms)
    match outcome.found:
        case None:
            shown = f"not in the top {k}"
        case found if found.shown_in is None:
            shown = f"result {found.rank}"
        case found:
            shown = f"result {found.rank}, in {found.shown_in}"
    dense = "not in the pool" if outcome.dense_rank is None else outcome.dense_rank
    return f"{terms}: {shown}, dense {dense}"


def _latency_line(seconds: Sequence[float]) -> str:
    """Report p50, p95 and max of the timed questions, by nearest rank.

    Nearest rank takes a measured value rather than interpolating between
    two, so with 30 questions p95 is the 29th fastest.

    Args:
        seconds: The wall time of each timed question.

    Returns:
        Such as "latency per question: p50 299 ms, p95 347 ms, max 408 ms,
        30 questions after one warm-up".
    """
    if not seconds:
        return "latency per question: no questions timed"
    ordered = sorted(seconds)

    def rank(share: float) -> int:
        return round(ordered[math.ceil(share * len(ordered)) - 1] * 1000)

    return (
        f"latency per question: p50 {rank(0.5)} ms, p95 {rank(0.95)} ms,"
        f" max {round(ordered[-1] * 1000)} ms,"
        f" {len(ordered)} questions after one warm-up"
    )
