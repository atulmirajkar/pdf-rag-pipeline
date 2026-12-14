"""Tests for the golden set: the evaluation questions and their facts."""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from catalog_rag.golden import DEFAULT_GOLDEN_SET, Fact, GoldenQuestion, load_golden_set

DEFENDER = "defender-series-vinyl-windows-spec-sheet.pdf"
IMPERVIA = "impervia-spec-sheet-pros.pdf"

# Q8 needs both documents; N5 is a negative the gate answers, recorded as such.
Q8: dict[str, Any] = {
    "id": "Q8",
    "category": "multi-document",
    "question": (
        "Compare the solid frame colors offered by Defender Series and Impervia."
    ),
    "note": "Brown alone also matches Impervia's hardware finishes on page 2.",
    "facts": [
        {"source": DEFENDER, "pages": [2], "terms": ["Bronze"]},
        {"source": IMPERVIA, "pages": [2], "terms": ["Brown Exterior"]},
    ],
}
N5: dict[str, Any] = {
    "id": "N5",
    "category": "missing-attribute",
    "question": "Does Pella offer financing for Defender Series windows?",
    "facts": [],
    "known_failure": "on-topic warranty wording scores 6.17",
}


def write_set(path: Path, questions: list[dict[str, Any]]) -> Path:
    file = path / "golden_set.json"
    file.write_text(json.dumps({"questions": questions}))
    return file


def test_a_question_loads_with_every_field(tmp_path: Path) -> None:
    q8, n5 = load_golden_set(write_set(tmp_path, [Q8, N5]))

    assert q8 == GoldenQuestion(
        id="Q8",
        text=Q8["question"],
        category="multi-document",
        facts=(
            Fact(DEFENDER, (2,), ("Bronze",)),
            Fact(IMPERVIA, (2,), ("Brown Exterior",)),
        ),
        known_failure=None,
        note=Q8["note"],
    )
    assert (n5.facts, n5.known_failure, n5.note) == ((), N5["known_failure"], None)


def test_a_question_with_facts_is_answerable(tmp_path: Path) -> None:
    q8, n5 = load_golden_set(write_set(tmp_path, [Q8, N5]))

    assert (q8.answerable, n5.answerable) == (True, False)


def _set_key(key: str, value: object) -> Callable[[dict[str, Any]], None]:
    def change(question: dict[str, Any]) -> None:
        question[key] = value

    return change


def _set_fact_key(key: str, value: object) -> Callable[[dict[str, Any]], None]:
    def change(question: dict[str, Any]) -> None:
        question["facts"][0][key] = value

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(_set_key("category", "near-miss"), "category", id="category"),
        pytest.param(_set_key("known_falure", "x"), "known_falure", id="unknown-key"),
        pytest.param(_set_key("question", " "), "question", id="empty-question"),
        pytest.param(
            _set_key("known_failure", 3), "known_failure", id="failure-not-text"
        ),
        pytest.param(_set_key("note", ["x"]), "note", id="note-not-text"),
        pytest.param(_set_key("facts", []), "no facts", id="positive-no-facts"),
        pytest.param(_set_key("facts", "Bronze"), "facts", id="facts-not-list"),
        pytest.param(_set_key("category", "out-of-scope"), "negative", id="negative"),
        pytest.param(_set_fact_key("source", ""), "source", id="no-source"),
        pytest.param(_set_fact_key("pages", [0]), "pages", id="page-0"),
        pytest.param(_set_fact_key("pages", ["2"]), "pages", id="page-text"),
        pytest.param(_set_fact_key("pages", [True]), "pages", id="page-bool"),
        pytest.param(_set_fact_key("pages", []), "pages", id="no-pages"),
        pytest.param(_set_fact_key("pages", 2), "pages", id="pages-not-list"),
        pytest.param(_set_fact_key("pages", [2, 2]), "pages", id="page-repeated"),
        pytest.param(_set_fact_key("terms", []), "terms", id="no-terms"),
        pytest.param(_set_fact_key("terms", [""]), "terms", id="empty-term"),
        # One page used to be "page"; the old key is refused, not ignored.
        pytest.param(_set_fact_key("page", 2), "page", id="unknown-fact-key"),
    ],
)
def test_a_bad_question_is_refused_naming_it(
    tmp_path: Path, change: Callable[[dict[str, Any]], None], message: str
) -> None:
    question = copy.deepcopy(Q8)
    change(question)

    with pytest.raises(ValueError, match=rf"Q8.*{message}"):
        load_golden_set(write_set(tmp_path, [question, N5]))


def test_a_question_without_an_id_is_refused(tmp_path: Path) -> None:
    question = {key: value for key, value in Q8.items() if key != "id"}

    with pytest.raises(ValueError, match="needs an id"):
        load_golden_set(write_set(tmp_path, [question]))


def test_a_repeated_id_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"Q8.*repeated"):
        load_golden_set(write_set(tmp_path, [Q8, N5, Q8]))


def test_a_question_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="object"):
        load_golden_set(write_set(tmp_path, [Q8, "N5"]))  # type: ignore[list-item]


def test_a_file_without_questions_is_refused(tmp_path: Path) -> None:
    file = tmp_path / "golden_set.json"
    file.write_text(json.dumps({"question": [Q8]}))

    with pytest.raises(ValueError, match="questions"):
        load_golden_set(file)


# The shipped set: the answer key and the probe questions, labelled by fact.
SHIPPED_CATEGORIES = {
    "table": ["Q2", "Q7", "P1", "P4"],
    "body": ["Q1", "Q5", "Q6", "P2", "P3", "P8"],
    "footnote": ["Q3", "Q4", "P5", "P6", "P7"],
    "multi-document": ["Q8"],
    "identifier": ["X1", "X2", "X3"],
    "missing-attribute": [f"N{n}" for n in range(1, 8)],
    "out-of-scope": [f"N{n}" for n in range(8, 12)],
}


def test_the_shipped_set_holds_the_30_questions_in_order() -> None:
    questions = load_golden_set(DEFAULT_GOLDEN_SET)

    assert [q.id for q in questions] == [
        *(f"Q{n}" for n in range(1, 9)),
        *(f"P{n}" for n in range(1, 9)),
        *(f"X{n}" for n in range(1, 4)),
        *(f"N{n}" for n in range(1, 12)),
    ]
    assert sum(q.answerable for q in questions) == 19


def test_the_shipped_set_puts_each_question_in_its_category() -> None:
    questions = load_golden_set(DEFAULT_GOLDEN_SET)

    by_category: dict[str, list[str]] = {}
    for question in questions:
        by_category.setdefault(question.category, []).append(question.id)
    assert by_category == SHIPPED_CATEGORIES


def test_the_shipped_known_failures_are_n5_and_n6() -> None:
    questions = load_golden_set(DEFAULT_GOLDEN_SET)

    assert [q.id for q in questions if q.known_failure] == ["N5", "N6"]


def test_every_shipped_fact_names_a_file_in_docs() -> None:
    docs = Path(__file__).parents[1] / "docs"
    questions = load_golden_set(DEFAULT_GOLDEN_SET)

    sources = {fact.source for q in questions for fact in q.facts}
    assert sources == {DEFENDER, IMPERVIA}
    assert all((docs / source).is_file() for source in sources)


def test_a_fact_stated_on_two_pages_accepts_both() -> None:
    by_id = {q.id: q for q in load_golden_set(DEFAULT_GOLDEN_SET)}

    # Impervia says 73x on p1 and p2, and Easy-Slide on p1 and under the
    # "Casement & Awning" heading on p2.
    assert by_id["Q4"].facts[0] == Fact(IMPERVIA, (1, 2), ("73x",))
    assert by_id["Q6"].facts[0] == Fact(IMPERVIA, (1, 2), ("Easy-Slide",))
