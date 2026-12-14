"""Tests for the embedding model comparison harness."""

import re
from pathlib import Path

import pytest
from compare_embeddings import (
    ANSWER_KEY,
    NEGATIVE,
    build_store,
    compare_model,
    facts_in_top,
    format_report,
    main,
)
from fakes import FakeEmbedder

from catalog_rag.convert import LoadedDocument, load_documents
from catalog_rag.golden import Fact, GoldenQuestion
from catalog_rag.registry import CONVERTERS, DEFAULT_CONVERTER
from catalog_rag.store import SearchResult

DOCS = Path(__file__).parent.parent / "docs"

# Modeled on Defender p1 and Impervia p2, one short page per file.
DEFENDER_PAGE = (
    "# Frame\n\nThe multi-chambered frame has up to 18 insulating air chambers."
)
IMPERVIA_PAGE = "# Hardware\n\nThe sliding patio door has FL #: 39352."
DEFENDER = "defender-series-vinyl-windows-spec-sheet.pdf"
CHAMBERS_FACT = Fact("defender.md", (1,), ("18 insulating",))
WIDTH_FACT = Fact("defender.md", (1,), ("53.125",))


def question(qid: str, text: str, *facts: Fact) -> GoldenQuestion:
    return GoldenQuestion(qid, text, "body", facts, None, None)


CHAMBERS = question("Q1", "How many air chambers?", CHAMBERS_FACT)
FL_NUMBER = question(
    "Q7", "What is the FL number?", Fact("impervia.md", (1,), ("39352",))
)
PRICE = "What does a Defender Series window cost per square foot?"


def fake(dimension: int = 8) -> FakeEmbedder:
    """A fake with bge-small's text budget, room for the context prefix."""
    return FakeEmbedder(dimension=dimension, window=510)


def result(text: str, page: int, score: float) -> SearchResult:
    return SearchResult(text, text, {"source": DEFENDER, "page": page}, score)


# Defender: the Double-Hung row on page 2, the chambers and footnote 4 on page 1.
RANKED = [
    result('Double-Hung | Max. Width: 53.125"', 2, 0.9),
    result("Up to 18 insulating air chambers", 1, 0.8),
    result("Footnote 4: a screen will not stop a child", 1, 0.7),
]
WIDTH = Fact(DEFENDER, (2,), ("53.125",))
WARNING = Fact(DEFENDER, (1,), ("will not stop",))


@pytest.mark.parametrize(
    ("facts", "k", "found"),
    [
        ((WIDTH,), 1, True),
        ((WIDTH, WARNING), 2, False),
        ((WIDTH, WARNING), 3, True),
        # The right words on the wrong page are not the fact.
        ((Fact(DEFENDER, (1,), ("53.125",)),), 3, False),
    ],
)
def test_facts_in_top_needs_every_fact_within_k(
    facts: tuple[Fact, ...], k: int, found: bool
) -> None:
    assert facts_in_top(RANKED, facts, k) is found


def test_the_answer_key_is_q1_to_q8_of_the_golden_set() -> None:
    assert [q.id for q in ANSWER_KEY] == [f"Q{n}" for n in range(1, 9)]
    assert NEGATIVE == "What does a Defender Series window cost per square foot?"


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
    missing = question("Q2", "Maximum width?", WIDTH_FACT)

    report = compare_model(small_corpus(tmp_path), fake(), (missing,), PRICE)

    assert report.fact_ranks == (None,)
    assert report.facts_found == 0
    assert report.fact_mrr == 0.0
    assert report.weakest_correct_score is None


def test_format_report_has_a_header_and_a_line_per_model(tmp_path: Path) -> None:
    documents = small_corpus(tmp_path)
    missing = question("Q2", "Maximum width?", WIDTH_FACT)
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
