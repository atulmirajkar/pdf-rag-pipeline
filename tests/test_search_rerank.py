"""Tests for reranking the candidate pool on the text ingest embedded."""

import logging
from collections.abc import Sequence
from pathlib import Path

import pytest
from fakes import FakeEmbedder, FakeReranker
from snapshots import normalized_snapshot

from catalog_rag.convert import LoadedDocument, PageMarkdown
from catalog_rag.pages import chunk_document
from catalog_rag.search import Reranked, passage, rerank
from catalog_rag.store import SearchResult

IMPERVIA = "impervia-spec-sheet-pros.pdf"
QUESTION = "vent casement min width"
VENT_CASEMENT = SearchResult(
    id=f"{IMPERVIA}::p2::table_row::2",
    text='Vent Casement | Min. Width: 17-1/2" | Max. Width: 37-1/2"',
    metadata={"source": IMPERVIA, "page": 2, "section": "Product Specifications"},
    score=0.71,
)
VENT_AWNING = SearchResult(
    id=f"{IMPERVIA}::p2::table_row::4",
    text='Vent Awning | Min. Width: 20" | Max. Width: 47-1/2"',
    metadata={"source": IMPERVIA, "page": 2, "section": "Product Specifications"},
    score=0.74,
)
FOOTNOTE_8 = SearchResult(
    id=f"{IMPERVIA}::p3::footnote::7",
    text='Vent casement with impact glass max width is 35-1/2".',
    metadata={"source": IMPERVIA, "page": 3, "section": None},
    score=0.69,
)


class RecordingReranker(FakeReranker):
    """The fake reranker, remembering the passages it was asked to score."""

    def __init__(self, window: int = 512) -> None:
        """Start with no calls."""
        super().__init__(window)
        self.passages: list[str] = []

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        """Record the passages, then score them as the fake does."""
        self.passages.extend(passages)
        return super().score(question, passages)


def test_the_rebuilt_passage_is_the_text_ingest_embedded() -> None:
    pages = tuple(
        PageMarkdown(
            page_number=n, markdown=normalized_snapshot(IMPERVIA, n), ocr=False
        )
        for n in (1, 2, 3)
    )
    document = LoadedDocument(IMPERVIA, Path("docs") / IMPERVIA, pages)
    chunks = chunk_document(document, FakeEmbedder(window=510)).chunks

    assert chunks
    for chunk in chunks:
        assert passage(chunk.metadata, chunk.text) == chunk.embed_text


def test_the_reranker_reads_the_prefixed_text_without_a_document_prefix() -> None:
    reranker = RecordingReranker()

    rerank(QUESTION, [VENT_CASEMENT], reranker)

    assert reranker.passages == [
        "impervia spec sheet pros | page 2 | Product Specifications | "
        + VENT_CASEMENT.text
    ]
    # e5-small embeds chunks as "passage: ...", an instruction for that
    # embedder only.
    assert not reranker.passages[0].startswith("passage: ")


def test_candidates_come_back_by_rerank_score_with_their_cosine() -> None:
    reranked = rerank(
        QUESTION, [FOOTNOTE_8, VENT_AWNING, VENT_CASEMENT], FakeReranker()
    )

    # The Vent Casement row holds all 4 question words, the other two hold 3
    # and tie, so the page 2 row comes before the page 3 footnote.
    assert [(r.candidate.id, r.rerank_score) for r in reranked] == [
        (VENT_CASEMENT.id, 5.0),
        (VENT_AWNING.id, 2.5),
        (FOOTNOTE_8.id, 2.5),
    ]
    assert reranked[0].candidate.score == 0.71


def test_equal_rerank_scores_are_ordered_by_id() -> None:
    reranked = rerank(
        "Bronze", [FOOTNOTE_8, VENT_CASEMENT, VENT_AWNING], FakeReranker()
    )

    assert {r.rerank_score for r in reranked} == {-5.0}
    assert [r.candidate.id for r in reranked] == sorted(
        [FOOTNOTE_8.id, VENT_CASEMENT.id, VENT_AWNING.id]
    )


def test_an_over_window_pair_is_logged_by_id_and_still_scored(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 4 question words and 21 passage words exceed a 24-token window.
    reranker = FakeReranker(window=24)

    with caplog.at_level(logging.WARNING, logger="catalog_rag.search"):
        reranked = rerank(QUESTION, [VENT_CASEMENT], reranker)

    assert len(reranked) == 1
    assert VENT_CASEMENT.id in caplog.text
    assert "25 tokens" in caplog.text


def test_a_pair_inside_the_window_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="catalog_rag.search"):
        rerank(QUESTION, [VENT_CASEMENT], FakeReranker(window=25))

    assert caplog.text == ""


def test_an_empty_pool_reranks_to_nothing() -> None:
    reranked: list[Reranked] = rerank(QUESTION, [], FakeReranker())

    assert reranked == []
