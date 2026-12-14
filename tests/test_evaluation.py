"""Tests for scoring a golden question against one query's outcome."""

import pytest

from catalog_rag.evaluation import FactOutcome, QuestionOutcome, score_question
from catalog_rag.golden import Fact, FoundAt, GoldenQuestion
from catalog_rag.search import Expansion, QueryResponse, Result
from catalog_rag.store import SearchResult

IMPERVIA = "impervia-spec-sheet-pros.pdf"
CLAIM_ID = f"{IMPERVIA}::p1::body::1"
FOOTNOTE_2_ID = f"{IMPERVIA}::p3::footnote::1"
FOOTNOTE_2_TEXT = (
    "Footnote 2: Impact testing performance based on testing 10 samples of each"
    " material using ASTM D256, Method C."
)
CLAIM_TEXT = (
    "Pella's fiberglass is 73x more impact-resistant than Andersen's Fibrex windows."
)

TESTED_73X = Fact(IMPERVIA, 1, ("73x",))
ASTM_D256 = Fact(IMPERVIA, 3, ("ASTM D256",))
Q4 = GoldenQuestion(
    "Q4",
    "How much more impact-resistant is Impervia fiberglass than Andersen Fibrex,"
    " and how was it tested?",
    "footnote",
    (TESTED_73X, ASTM_D256),
    None,
    None,
)
N1 = GoldenQuestion(
    "N1",
    "What does a Defender Series window cost per square foot?",
    "missing-attribute",
    (),
    None,
    None,
)


def pooled(chunk_id: str, text: str, score: float) -> SearchResult:
    page = int(chunk_id.split("::p")[1].split("::")[0])
    return SearchResult(chunk_id, text, {"source": IMPERVIA, "page": page}, score)


# Q4's candidate pool by cosine on docs/, first 8: footnote 2 is 8th, so
# vector search alone would not show it in the top 5.
Q4_POOL = [
    pooled(CLAIM_ID, CLAIM_TEXT, 0.809),
    pooled(f"{IMPERVIA}::p2::body::0", "Pella's proprietary fiberglass vs.", 0.802),
    pooled(f"{IMPERVIA}::p1::body::2", "Fiberglass windows and patio doors", 0.691),
    pooled(f"{IMPERVIA}::p3::footnote::0", "Footnote 1: Pella's proprietary", 0.686),
    pooled(f"{IMPERVIA}::p1::body::0", "Achieve commercial-grade strength", 0.680),
    pooled(f"{IMPERVIA}::p3::footnote::3", "Footnote 4: In testing performed", 0.663),
    pooled(f"{IMPERVIA}::p2::body::2", "InsulShield Low-E Glass", 0.654),
    pooled(FOOTNOTE_2_ID, FOOTNOTE_2_TEXT, 0.637),
]
FOOTNOTE_2 = Expansion(FOOTNOTE_2_ID, IMPERVIA, 3, "footnote", FOOTNOTE_2_TEXT)
CLAIM_RESULT = Result(
    1, CLAIM_ID, IMPERVIA, 1, "body", None, CLAIM_TEXT, 7.59, 0.809, (FOOTNOTE_2,)
)
ANSWERED = QueryResponse(Q4.text, True, "score", 7.59, (CLAIM_RESULT,))
REFUSED = QueryResponse(Q4.text, False, "below threshold", -0.65, ())


def test_each_fact_gets_its_result_rank_and_dense_rank() -> None:
    outcome = score_question(Q4, ANSWERED, Q4_POOL, False, 0.31)

    assert outcome.facts == (
        FactOutcome(TESTED_73X, FoundAt(1, None), 1),
        FactOutcome(ASTM_D256, FoundAt(1, FOOTNOTE_2_ID), 8),
    )


def test_a_fact_outside_the_pool_has_no_dense_rank() -> None:
    # Q4's ASTM D256 footnote is 8th; a pool of the first 5 leaves it out.
    outcome = score_question(Q4, ANSWERED, Q4_POOL[:5], False, 0.31)

    assert outcome.facts[1].dense_rank is None


def test_the_gate_decision_and_the_timing_are_kept() -> None:
    outcome = score_question(Q4, ANSWERED, Q4_POOL, True, 0.31)

    assert (
        outcome.question,
        outcome.answered,
        outcome.reason,
        outcome.best_score,
        outcome.identifier_pass,
        outcome.seconds,
    ) == (Q4, True, "score", 7.59, True, 0.31)


# Result 1 without its footnote: the 73x claim is shown, the test method not.
CLAIM_ONLY = QueryResponse(
    Q4.text,
    True,
    "score",
    7.59,
    (Result(1, CLAIM_ID, IMPERVIA, 1, "body", None, CLAIM_TEXT, 7.59, 0.809, ()),),
)


@pytest.mark.parametrize(
    ("question", "response", "correct"),
    [
        pytest.param(Q4, ANSWERED, True, id="positive-answered-all-facts"),
        pytest.param(Q4, CLAIM_ONLY, False, id="positive-missing-a-fact"),
        pytest.param(Q4, REFUSED, False, id="positive-refused"),
        pytest.param(N1, REFUSED, True, id="negative-refused"),
        pytest.param(N1, ANSWERED, False, id="negative-answered"),
    ],
)
def test_correct_means_answered_with_every_fact_or_refused(
    question: GoldenQuestion, response: QueryResponse, correct: bool
) -> None:
    outcome: QuestionOutcome = score_question(question, response, Q4_POOL, False, 0.3)

    assert outcome.correct is correct
