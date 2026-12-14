"""Scoring of golden questions against what a query returned.

Pure functions over values: a query response, the candidate pool by cosine
and the golden labels; no model and no database, so every rule is unit
tested on hand-built results.
"""

from collections.abc import Sequence
from dataclasses import dataclass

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
