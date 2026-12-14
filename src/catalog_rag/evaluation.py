"""Scoring of golden questions against what a query returned.

Pure functions over values: a query response, the candidate pool by cosine
and the golden labels; no model and no database, so every rule is unit
tested on hand-built results.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain

from catalog_rag.golden import Fact, FoundAt, GoldenQuestion, holds, result_rank
from catalog_rag.search import GateReason, QueryResponse
from catalog_rag.store import SearchResult


@dataclass(frozen=True, slots=True)
class FactOutcome:
    """Where one fact ended up, after the full pipeline and by cosine alone.

    Attributes:
        fact: The labelled fact, such as Impervia p3 "ASTM D256" for Q4.
        found: The printed result that shows it and where in it, None when
            no printed result does.
        dense_rank: The 1-based position of the first pool chunk holding it,
            with the pool ordered by cosine before reranking and before
            footnotes are attached; None when the pool does not hold it.
            Q4's footnote 2 is 8th, so vector search alone would not show it.
    """

    fact: Fact
    found: FoundAt | None
    dense_rank: int | None


@dataclass(frozen=True, slots=True)
class QuestionOutcome:
    """One golden question's outcome: the gate's decision and its facts.

    Attributes:
        question: The golden question.
        answered: The gate's decision.
        reason: Why, from the gate: "score", "identifier" or "below
            threshold".
        best_score: The best rerank score, such as 6.17 for N5 financing.
        identifier_pass: Whether the gate's second rule alone answers it.
            An identifier is an exact code or value written in the question,
            such as an FL number (17355), a U-factor range (0.15-0.47) or a
            test code (D256).
            The gate answers when the best rerank score reaches the
            threshold, or, failing that, when one of the top results holds
            the question's identifier as a whole value, because the reranker
            scores a bare number low: X2 "Which product is FL 17355?" scores
            0.65, yet the Defender Sliding row with FL 17355 ranks first.
            True means the second rule answers it at any threshold, so the
            gate sweep keeps X1 to X3 answered.
        facts: One outcome per labelled fact, empty for a negative.
        seconds: The wall time of the query.
    """

    question: GoldenQuestion
    answered: bool
    reason: GateReason
    best_score: float
    identifier_pass: bool
    facts: tuple[FactOutcome, ...]
    seconds: float

    @property
    def correct(self) -> bool:
        """Answered with every fact shown for a positive, refused for a negative.

        Q4 is correct only when both the 73x claim and the ASTM D256 footnote
        are printed; N5 financing is not correct, because it is answered.
        """
        # Negative: the PDFs hold no answer, so correct means refused.
        if not self.question.answerable:
            return not self.answered
        # Positive: answered, with every labelled fact printed.
        return self.answered and all(fact.found is not None for fact in self.facts)


def score_question(
    question: GoldenQuestion,
    response: QueryResponse,
    pool: Sequence[SearchResult],
    identifier_pass: bool,
    seconds: float,
) -> QuestionOutcome:
    """Score one question from its query response and its candidate pool.

    Args:
        question: The golden question that was asked.
        response: What run_query returned for it.
        pool: The candidate pool ordered by cosine, as `candidates` returns
            it, for the dense ranks.
        identifier_pass: Whether the gate answers it because a top result
            holds the question's exact code or value, such as FL 17355,
            whatever the score; the runner reads it from a run_query with an
            unreachable threshold, where only that rule can answer.
        seconds: The wall time of the run_query call.

    Returns:
        The outcome, with each fact's result rank and dense rank.
    """
    facts = tuple(
        FactOutcome(fact, result_rank(response, fact), _dense_rank(pool, fact))
        for fact in question.facts
    )
    return QuestionOutcome(
        question,
        response.answered,
        response.reason,
        response.best_score,
        identifier_pass,
        facts,
        seconds,
    )


def _dense_rank(pool: Sequence[SearchResult], fact: Fact) -> int | None:
    """Find the first pool chunk that holds a fact, counting from 1.

    Only the chunk's own text counts: footnotes are attached after
    reranking, so in the pool Q4's footnote 2 stands on its own, 8th.

    Args:
        pool: Candidates ordered by cosine, best first.
        fact: The fact to look for.

    Returns:
        The 1-based position, or None when no chunk in the pool holds it.

    Example:
        >>> fact = Fact("impervia.pdf", 3, ("ASTM D256",))
        >>> meta = {"source": "impervia.pdf", "page": 3}
        >>> pool = [
        ...     SearchResult("a", "Footnote 1: strength", meta, 0.69),
        ...     SearchResult("b", "Footnote 2: ASTM D256, Method C.", meta, 0.64),
        ... ]
        >>> _dense_rank(pool, fact), _dense_rank(pool[:1], fact)
        (2, None)
    """
    for position, candidate in enumerate(pool, start=1):
        source, page = candidate.metadata["source"], candidate.metadata["page"]
        if holds(source, page, candidate.text, fact):
            return position
    return None


@dataclass(frozen=True, slots=True)
class Rate:
    """A count out of a total, printed as a count so few questions show.

    Attributes:
        hits: How many met the condition, such as 9 negatives refused.
        total: Out of how many, such as 11 negatives.
    """

    hits: int
    total: int

    @property
    def value(self) -> float | None:
        """The share, None when there is nothing to count."""
        return self.hits / self.total if self.total else None

    def __str__(self) -> str:
        """Such as "9/11", or "-" for a category with nothing to count."""
        return f"{self.hits}/{self.total}" if self.total else "-"


@dataclass(frozen=True, slots=True)
class Summary:
    """One report row: a category, or every question overall.

    Attributes:
        label: The category, such as "footnote", or "overall".
        questions: How many questions the row covers.
        facts_in_top_k: Facts a printed result shows.
        facts_at_1: Facts the first printed result shows.
        mrr: Mean of 1 / result rank over facts, a miss counting 0; None for
            a row without facts, such as "out-of-scope".
        dense_mrr: The same over dense ranks, counting only those within k,
            as if the cosine order were printed; None without facts.
        answered: Answerable questions the gate answered.
        refused: Negatives the gate refused.
    """

    label: str
    questions: int
    facts_in_top_k: Rate
    facts_at_1: Rate
    mrr: float | None
    dense_mrr: float | None
    answered: Rate
    refused: Rate


@dataclass(frozen=True, slots=True)
class Failures:
    """The incorrect questions, new ones apart from accepted ones.

    Attributes:
        unexpected: Incorrect without a recorded reason, the ones to read.
        known: Incorrect as recorded in the golden set, such as N5
            financing, answered at 6.17.
    """

    unexpected: tuple[QuestionOutcome, ...]
    known: tuple[QuestionOutcome, ...]


def summarize(outcomes: Sequence[QuestionOutcome], k: int) -> tuple[Summary, ...]:
    """Summarize outcomes per category, in file order, then overall.

    Each question is in one category, so the category rows add up to the
    overall row.

    Args:
        outcomes: One per golden question, in file order.
        k: How many results are printed, for the dense MRR.

    Returns:
        A row per category that has questions, then the "overall" row.
    """
    by_category: dict[str, list[QuestionOutcome]] = {}
    for outcome in outcomes:
        by_category.setdefault(outcome.question.category, []).append(outcome)
    rows = [_summary(label, group, k) for label, group in by_category.items()]
    return (*rows, _summary("overall", outcomes, k))


def failures(outcomes: Sequence[QuestionOutcome]) -> Failures:
    """Split the incorrect questions into unexpected and known ones.

    Args:
        outcomes: One per golden question, in file order.

    Returns:
        The incorrect outcomes, in file order, split by whether the golden
        set records a known failure for them.
    """
    incorrect = [outcome for outcome in outcomes if not outcome.correct]
    return Failures(
        unexpected=tuple(o for o in incorrect if o.question.known_failure is None),
        known=tuple(o for o in incorrect if o.question.known_failure is not None),
    )


def _summary(label: str, outcomes: Sequence[QuestionOutcome], k: int) -> Summary:
    """Build one row from its outcomes.

    Step 1: the facts of every answerable question; Q4 adds two, the 73x
    claim and the ASTM D256 footnote.
    Step 2: rates and the two MRRs over those facts; a dense rank past k
    counts 0, so Q4's footnote at dense 8 adds nothing to the dense MRR.
    Step 3: the gate's decisions, answered for positives, refused for
    negatives.

    Args:
        label: The row's label.
        outcomes: The outcomes the row covers.
        k: How many results are printed.

    Returns:
        The row.
    """
    # Step 1: every fact of the row.
    facts = list(chain.from_iterable(outcome.facts for outcome in outcomes))
    # Step 2: where the facts were printed, and where cosine alone put them.
    shown = [fact.found.rank for fact in facts if fact.found is not None]
    dense = [
        fact.dense_rank
        for fact in facts
        if fact.dense_rank is not None and fact.dense_rank <= k
    ]
    mrr = sum(1 / rank for rank in shown) / len(facts) if facts else None
    dense_mrr = sum(1 / rank for rank in dense) / len(facts) if facts else None
    # Step 3: the gate against the label.
    positives = [o for o in outcomes if o.question.answerable]
    negatives = [o for o in outcomes if not o.question.answerable]
    return Summary(
        label=label,
        questions=len(outcomes),
        facts_in_top_k=Rate(len(shown), len(facts)),
        facts_at_1=Rate(shown.count(1), len(facts)),
        mrr=mrr,
        dense_mrr=dense_mrr,
        answered=Rate(sum(o.answered for o in positives), len(positives)),
        refused=Rate(sum(not o.answered for o in negatives), len(negatives)),
    )
