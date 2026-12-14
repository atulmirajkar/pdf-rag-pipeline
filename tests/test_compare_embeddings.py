"""Tests for the embedding model comparison harness."""

import re
from pathlib import Path

import pytest
from compare_embeddings import (
    ANSWER_KEY,
    Question,
    build_store,
    compare_model,
    fact_rank,
    facts_in_top,
    format_report,
    main,
)
from fakes import FakeEmbedder

from catalog_rag.convert import LoadedDocument, load_documents
from catalog_rag.registry import CONVERTERS, DEFAULT_CONVERTER
from catalog_rag.store import SearchResult

DOCS = Path(__file__).parent.parent / "docs"

# Modeled on Defender p1 and Impervia p2, one short page per file.
DEFENDER_PAGE = (
    "# Frame\n\nThe multi-chambered frame has up to 18 insulating air chambers."
)
IMPERVIA_PAGE = "# Hardware\n\nThe sliding patio door has FL #: 39352."
CHAMBERS = Question("Q1", "How many air chambers?", ("18 insulating",))
FL_NUMBER = Question("Q7", "What is the FL number?", ("39352",))
PRICE = "What does a Defender Series window cost per square foot?"


def fake(dimension: int = 8) -> FakeEmbedder:
    """A fake with bge-small's text budget, room for the context prefix."""
    return FakeEmbedder(dimension=dimension, window=510)


def result(text: str, score: float) -> SearchResult:
    return SearchResult(id=text, text=text, metadata={}, score=score)


RANKED = [
    result('Double-Hung | Max. Width: 53.125"', 0.9),
    result("Up to 18 insulating air chambers", 0.8),
    result("Footnote 4: a screen will not stop a child", 0.7),
]


@pytest.mark.parametrize(
    ("fact", "rank"),
    [
        ("18 insulating", 2),
        ("53.125", 1),
        # Matched ignoring case, as a reader would.
        ("WILL NOT STOP", 3),
        ("39352", None),
    ],
)
def test_fact_rank_is_the_first_result_holding_the_fact(
    fact: str, rank: int | None
) -> None:
    assert fact_rank(RANKED, fact) == rank


@pytest.mark.parametrize(
    ("facts", "k", "found"),
    [
        (("53.125",), 1, True),
        (("53.125", "will not stop"), 2, False),
        (("53.125", "will not stop"), 3, True),
        (("39352",), 3, False),
    ],
)
def test_facts_in_top_needs_every_fact_within_k(
    facts: tuple[str, ...], k: int, found: bool
) -> None:
    assert facts_in_top(RANKED, facts, k) is found


def small_corpus(tmp_path: Path) -> tuple[LoadedDocument, ...]:
    (tmp_path / "defender.md").write_text(DEFENDER_PAGE)
    (tmp_path / "impervia.md").write_text(IMPERVIA_PAGE)
    loaded = load_documents(tmp_path, CONVERTERS[DEFAULT_CONVERTER])
    return loaded.documents


def test_each_model_gets_its_own_store(tmp_path: Path) -> None:
    documents = small_corpus(tmp_path)
    small, large = fake(8), fake(16)

    for embedder in (small, large):
        corpus = build_store(documents, embedder)
        results = corpus.store.search(embedder.embed_query(PRICE), k=5)

        assert corpus.chunk_count == len(results) == 2
        assert {r.metadata["embedding_model"] for r in results} == {embedder.identity}


def test_comparison_rejects_a_missing_vector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    embedder = fake()
    monkeypatch.setattr(embedder, "embed_documents", lambda texts: [])
    with pytest.raises(ValueError, match="shorter"):
        build_store(small_corpus(tmp_path), embedder)


def test_report_holds_one_row_per_model_with_its_shape(tmp_path: Path) -> None:
    documents = small_corpus(tmp_path)
    questions = (CHAMBERS, FL_NUMBER)

    reports = [
        compare_model(documents, fake(dimension), questions, PRICE)
        for dimension in (8, 16)
    ]

    assert [(r.dimension, r.max_input_tokens) for r in reports] == [(8, 510), (16, 510)]
    for report in reports:
        # Two chunks, so every fact is in the top 5 and ranks 1 or 2.
        assert report.facts_found == 2
        assert all(rank in (1, 2) for rank in report.fact_ranks)
        assert 0.5 <= report.fact_mrr <= 1.0
        assert report.weakest_correct_score is not None
        assert -1.0 <= report.negative_top_score <= 1.0
        assert report.encode_seconds >= 0.0


def test_a_fact_in_no_chunk_scores_zero_and_has_no_rank(tmp_path: Path) -> None:
    missing = Question("Q2", "Maximum width?", ("53.125",))

    report = compare_model(small_corpus(tmp_path), fake(), (missing,), PRICE)

    assert report.fact_ranks == (None,)
    assert report.facts_found == 0
    assert report.fact_mrr == 0.0
    assert report.weakest_correct_score is None


def test_format_report_has_a_header_and_a_line_per_model(tmp_path: Path) -> None:
    documents = small_corpus(tmp_path)
    missing = Question("Q2", "Maximum width?", ("53.125",))
    reports = [
        compare_model(documents, fake(d), (CHAMBERS, missing), PRICE) for d in (8, 16)
    ]

    lines = format_report(reports)

    assert len(lines) == 3
    assert "fact MRR" in lines[0]
    assert lines[1].startswith("fake-8d-510t@0")
    assert "1/2" in lines[1]
    # Per question: Y when its facts are in the top 5, then its fact rank.
    assert re.search(r"Q1:Y[12] Q2:n-$", lines[1])


def test_unknown_model_name_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--models", "bge-small,no-such-model"])

    assert exit_info.value.code == 2
    assert "no-such-model" in capsys.readouterr().err


@pytest.mark.slow
def test_every_answer_key_fact_is_in_a_chunk_of_the_docs() -> None:
    loaded = load_documents(DOCS, CONVERTERS[DEFAULT_CONVERTER])

    report = compare_model(loaded.documents, fake(), ANSWER_KEY)

    # Random fake vectors rank anything anywhere, but a fact that no chunk
    # holds would have no rank at all.
    assert len(report.fact_ranks) == 8
    assert None not in report.fact_ranks
