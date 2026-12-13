"""Tests for the gate that answers a question or refuses it."""

import pytest

from catalog_rag.search import GateDecision, Reranked, gate
from catalog_rag.store import SearchResult

DEFENDER = "defender-series-vinyl-windows-spec-sheet.pdf"
MIN_SCORE = 3.5


def reranked(chunk_id: str, text: str, rerank_score: float) -> Reranked:
    return Reranked(SearchResult(chunk_id, text, {}, 0.5), rerank_score)


# X2 "Which product is FL 17355?": the Sliding row ranks first but scores low,
# because a bare number gives the reranker little to judge.
SLIDING = reranked(
    f"{DEFENDER}::p2::table_row::2",
    'Sliding | Min. Width: 26.5" | Performance Values - FL #: 17355, 17793',
    0.65,
)
DOUBLE_HUNG = reranked(
    f"{DEFENDER}::p2::table_row::1", 'Double- Hung | Max. Width: 53.125"', 0.40
)
SINGLE_HUNG = reranked(
    f"{DEFENDER}::p2::table_row::0", 'Single-Hung | Max. Width: 53.125"', 0.30
)


@pytest.mark.parametrize(
    ("best", "expected"),
    [
        (MIN_SCORE, GateDecision(True, "score", MIN_SCORE)),
        (8.17, GateDecision(True, "score", 8.17)),
        # N3 on the real chunks: install time of a Defender double-hung.
        (2.48, GateDecision(False, "below threshold", 2.48)),
    ],
)
def test_the_best_score_against_the_threshold(
    best: float, expected: GateDecision
) -> None:
    ranked = [reranked(DOUBLE_HUNG.candidate.id, DOUBLE_HUNG.candidate.text, best)]

    assert gate(ranked, [], MIN_SCORE, k=5) == expected


def test_an_identifier_in_the_top_k_answers_below_the_threshold() -> None:
    decision = gate([SLIDING, DOUBLE_HUNG], ["17355"], MIN_SCORE, k=5)

    assert decision == GateDecision(True, "identifier", 0.65)


def test_an_identifier_only_outside_the_top_k_refuses() -> None:
    decision = gate([DOUBLE_HUNG, SINGLE_HUNG, SLIDING], ["17355"], MIN_SCORE, k=2)

    assert decision == GateDecision(False, "below threshold", 0.40)


def test_the_identifier_must_be_a_whole_value() -> None:
    longer = reranked("dealer-a/spec.pdf::p1::table_row::0", "FL #: 173550", 0.65)

    decision = gate([longer], ["17355"], MIN_SCORE, k=5)

    assert decision.answered is False


def test_a_score_above_the_threshold_is_the_reason_even_with_an_identifier() -> None:
    sliding = reranked(SLIDING.candidate.id, SLIDING.candidate.text, 4.0)

    assert gate([sliding], ["17355"], MIN_SCORE, k=5).reason == "score"


def test_no_candidates_is_an_error() -> None:
    # An empty store raises its own message before the gate; an empty pool
    # here means a caller skipped that check.
    with pytest.raises(ValueError, match="no candidates"):
        gate([], ["17355"], MIN_SCORE, k=5)
