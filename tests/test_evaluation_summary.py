"""Tests for the per-category summary of golden question outcomes."""

import pytest

from catalog_rag.evaluation import (
    FactOutcome,
    Failures,
    QuestionOutcome,
    Rate,
    failures,
    summarize,
)
from catalog_rag.golden import Category, Fact, FoundAt, GoldenQuestion
from catalog_rag.search import GateReason

DEFENDER = "defender-series-vinyl-windows-spec-sheet.pdf"
IMPERVIA = "impervia-spec-sheet-pros.pdf"
K = 5


def outcome(
    qid: str,
    category: Category,
    answered: bool,
    facts: tuple[tuple[Fact, int | None, int | None], ...] = (),
    known_failure: str | None = None,
) -> QuestionOutcome:
    """Build an outcome from (fact, result rank, dense rank) triples."""
    question = GoldenQuestion(
        qid, f"{qid}?", category, tuple(f for f, _, _ in facts), known_failure, None
    )
    fact_outcomes = tuple(
        FactOutcome(fact, FoundAt(rank, None) if rank else None, dense)
        for fact, rank, dense in facts
    )
    reason: GateReason = "score" if answered else "below threshold"
    return QuestionOutcome(question, answered, reason, 5.0, fact_outcomes, 0.3)


# Measured on docs/: Q4's footnote is dense 8, Q6's Easy-Slide is shown 2nd,
# X2's FL 17355 row is dense 21, N5 is answered, N10 refused.
Q4 = outcome(
    "Q4",
    "footnote",
    True,
    (
        (Fact(IMPERVIA, (1,), ("73x",)), 1, 1),
        (Fact(IMPERVIA, (3,), ("ASTM D256",)), 1, 8),
    ),
)
Q6 = outcome(
    "Q6",
    "body",
    True,
    (
        (Fact(IMPERVIA, (1,), ("Easy-Slide",)), 2, 2),
        (Fact(IMPERVIA, (2,), ("fold-away",)), 1, 1),
    ),
)
X2 = outcome("X2", "identifier", True, ((Fact(DEFENDER, (2,), ("17355",)), 1, 21),))
N5 = outcome("N5", "missing-attribute", True, known_failure="scores 6.17")
N10 = outcome("N10", "out-of-scope", False)
OUTCOMES = [Q4, Q6, X2, N5, N10]


@pytest.mark.parametrize(
    ("rate", "text", "value"),
    [
        (Rate(19, 19), "19/19", 1.0),
        (Rate(9, 11), "9/11", 9 / 11),
        # A category without positives has nothing to answer.
        (Rate(0, 0), "-", None),
    ],
)
def test_a_rate_prints_as_a_count(rate: Rate, text: str, value: float | None) -> None:
    assert (str(rate), rate.value) == (text, value)


def test_one_row_per_category_in_file_order_then_overall() -> None:
    rows = summarize(OUTCOMES, K)

    assert [row.label for row in rows] == [
        "footnote",
        "body",
        "identifier",
        "missing-attribute",
        "out-of-scope",
        "overall",
    ]
    assert sum(row.questions for row in rows[:-1]) == rows[-1].questions == 5


def test_the_overall_row_averages_over_facts() -> None:
    overall = summarize(OUTCOMES, K)[-1]

    # Result ranks 1, 1, 2, 1, 1: MRR (1 + 1 + 0.5 + 1 + 1) / 5.
    # Dense ranks 1, 8, 2, 1, 21; ranks past 5 count 0: (1 + 0.5 + 1) / 5.
    assert overall.mrr == pytest.approx(0.9)
    assert overall.dense_mrr == pytest.approx(0.5)
    assert (
        overall.label,
        overall.questions,
        overall.facts_in_top_k,
        overall.facts_at_1,
        overall.answered,
        overall.refused,
    ) == ("overall", 5, Rate(5, 5), Rate(4, 5), Rate(3, 3), Rate(1, 2))


def test_a_missed_fact_counts_zero() -> None:
    missed = outcome(
        "Q6", "body", True, ((Fact(IMPERVIA, (1,), ("Easy-Slide",)), None, 25),)
    )

    body = summarize([missed], K)[0]

    assert (body.facts_in_top_k, body.mrr, body.dense_mrr) == (Rate(0, 1), 0.0, 0.0)


def test_a_negative_category_has_no_fact_metrics() -> None:
    near = summarize(OUTCOMES, K)[3]

    assert (near.label, near.facts_in_top_k, near.mrr, near.answered) == (
        "missing-attribute",
        Rate(0, 0),
        None,
        Rate(0, 0),
    )
    assert near.refused == Rate(0, 1)


def test_known_failures_are_listed_apart_from_new_ones() -> None:
    q6_refused = outcome(
        "Q6", "body", False, ((Fact(IMPERVIA, (2,), ("fold-away",)), None, 1),)
    )

    assert failures([Q4, q6_refused, N5, N10]) == Failures(
        unexpected=(q6_refused,), known=(N5,)
    )
