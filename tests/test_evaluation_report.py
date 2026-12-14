"""Tests for the text report of an evaluation run."""

from catalog_rag.evaluation import FactOutcome, QuestionOutcome
from catalog_rag.evaluation_report import RunInfo, report_lines
from catalog_rag.golden import Category, Fact, FoundAt, GoldenQuestion
from catalog_rag.search import GateReason

IMPERVIA = "impervia-spec-sheet-pros.pdf"
FOOTNOTE_2_ID = f"{IMPERVIA}::p3::footnote::1"
RUN = RunInfo(
    store="postgres table chunks",
    embedding="bge-small",
    reranker="cross-encoder/ms-marco-MiniLM-L-6-v2",
    min_score=3.5,
    k=5,
)


def outcome(
    qid: str,
    category: Category,
    answered: bool,
    best_score: float,
    facts: tuple[FactOutcome, ...] = (),
    known_failure: str | None = None,
) -> QuestionOutcome:
    question = GoldenQuestion(
        qid, f"{qid}?", category, tuple(f.fact for f in facts), known_failure, None
    )
    reason: GateReason = "score" if answered else "below threshold"
    return QuestionOutcome(question, answered, reason, best_score, facts, 0.3)


# Measured on docs/: Q4's footnote shown under result 1, dense 8.
Q4 = outcome(
    "Q4",
    "footnote",
    True,
    7.59,
    (
        FactOutcome(Fact(IMPERVIA, (1,), ("73x",)), FoundAt(1, None), 1),
        FactOutcome(Fact(IMPERVIA, (3,), ("ASTM D256",)), FoundAt(1, FOOTNOTE_2_ID), 8),
    ),
)
# Q6 with Easy-Slide missed, as a regression would show it.
Q6_MISSED = outcome(
    "Q6",
    "body",
    True,
    5.74,
    (
        FactOutcome(Fact(IMPERVIA, (1,), ("Easy-Slide",)), None, 25),
        FactOutcome(Fact(IMPERVIA, (2,), ("fold-away",)), FoundAt(1, None), 1),
    ),
)
N5 = outcome(
    "N5",
    "missing-attribute",
    True,
    6.17,
    known_failure="on-topic warranty wording scores 6.17",
)
N10 = outcome("N10", "out-of-scope", False, -11.17)


def section(lines: list[str], title: str) -> list[str]:
    """The lines from a title line up to the next blank line."""
    start = next(n for n, line in enumerate(lines) if line.startswith(title))
    end = next((n for n in range(start, len(lines)) if not lines[n]), len(lines))
    return lines[start:end]


def test_the_header_names_what_was_run() -> None:
    lines = report_lines([Q4, N10], RUN)

    assert lines[0] == (
        "store postgres table chunks, embedding bge-small,"
        " reranker cross-encoder/ms-marco-MiniLM-L-6-v2, min_score 3.5, k 5"
    )


def test_one_row_per_category_then_overall() -> None:
    table = section(report_lines([Q4, Q6_MISSED, N5, N10], RUN), "category")

    assert table[0].split() == [
        "category", "questions", "in", "top", "5", "at", "1",
        "MRR", "dense", "MRR", "answered", "refused",
    ]  # fmt: skip
    assert [row.split() for row in table[1:]] == [
        ["footnote", "1", "2/2", "2/2", "1.000", "0.500", "1/1", "-"],
        ["body", "1", "1/2", "1/2", "0.500", "0.500", "1/1", "-"],
        ["missing-attribute", "1", "-", "-", "-", "-", "-", "0/1"],
        ["out-of-scope", "1", "-", "-", "-", "-", "-", "1/1"],
        ["overall", "4", "3/4", "3/4", "0.750", "0.500", "2/2", "1/2"],
    ]


def test_an_incorrect_question_lists_each_fact() -> None:
    lines = section(report_lines([Q4, Q6_MISSED, N10], RUN), "incorrect")

    assert lines == [
        "incorrect questions:",
        "  Q6 answered, best score 5.74 (score): Q6?",
        "    Easy-Slide: not in the top 5, dense 25",
        "    fold-away: result 1, dense 1",
    ]


def test_a_known_failure_shows_its_recorded_reason() -> None:
    lines = section(report_lines([Q4, N5], RUN), "known failures")

    assert lines == [
        "known failures:",
        "  N5 answered, best score 6.17 (score): N5?",
        "    accepted: on-topic warranty wording scores 6.17",
    ]


def test_a_run_without_incorrect_questions_says_so() -> None:
    lines = report_lines([Q4, N10], RUN)

    assert "incorrect questions: none" in lines
    assert "known failures: none" in lines


def test_the_found_footnote_is_printed_with_its_id() -> None:
    q4_missing_claim = outcome(
        "Q4",
        "footnote",
        True,
        7.59,
        (
            FactOutcome(Q4.facts[0].fact, None, 1),
            Q4.facts[1],
        ),
    )

    assert f"    ASTM D256: result 1, in {FOOTNOTE_2_ID}, dense 8" in report_lines(
        [q4_missing_claim], RUN
    )


def test_latency_is_over_every_question() -> None:
    timed = [
        outcome("N10", "out-of-scope", False, -11.17),
        outcome("N9", "out-of-scope", False, -10.98),
    ]
    timed = [
        QuestionOutcome(o.question, o.answered, o.reason, o.best_score, (), s)
        for o, s in zip(timed, (0.299, 0.408), strict=True)
    ]

    assert report_lines(timed, RUN)[-1] == (
        "latency per question: p50 299 ms, p95 408 ms, max 408 ms,"
        " 2 questions after one warm-up"
    )
