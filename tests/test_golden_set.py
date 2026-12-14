"""Tests for the golden set: the evaluation questions and their facts."""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from catalog_rag.golden import Fact, GoldenQuestion, load_golden_set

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
        {"source": DEFENDER, "page": 2, "terms": ["Bronze"]},
        {"source": IMPERVIA, "page": 2, "terms": ["Brown Exterior"]},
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
            Fact(DEFENDER, 2, ("Bronze",)),
            Fact(IMPERVIA, 2, ("Brown Exterior",)),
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
        pytest.param(_set_fact_key("page", 0), "page", id="page-0"),
        pytest.param(_set_fact_key("page", "2"), "page", id="page-text"),
        pytest.param(_set_fact_key("page", True), "page", id="page-bool"),
        pytest.param(_set_fact_key("terms", []), "terms", id="no-terms"),
        pytest.param(_set_fact_key("terms", [""]), "terms", id="empty-term"),
        pytest.param(_set_fact_key("pages", 2), "pages", id="unknown-fact-key"),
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
