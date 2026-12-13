"""Tests for running one question through the whole query pipeline."""

from collections.abc import Generator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Any

import pytest
from fakes import FakeEmbedder, FakeReranker
from store_records import PARENT_ID, table

from catalog_rag.chunking import context_prefix
from catalog_rag.embedded import embed_chunks
from catalog_rag.pages import PageChunk
from catalog_rag.search import QueryOptions, QueryResponse, Result, run_query
from catalog_rag.store import (
    MemoryStore,
    SearchResult,
    Store,
    StoredRecord,
    StoreMismatchError,
    StoreModel,
)

IMPERVIA = "impervia-spec-sheet-pros.pdf"
VENT_CASEMENT_ID = f"{IMPERVIA}::p2::table_row::2"
VENT_CASEMENT = 'Vent Casement | Min. Width: 17-1/2" | Max. Width: 37-1/2"'
VENT_DOUBLE_HUNG_ID = f"{IMPERVIA}::p2::table_row::4"
CLAIM_ID = f"{IMPERVIA}::p1::body::1"
FOOTNOTE_2_ID = f"{IMPERVIA}::p3::footnote::1"
DEALER_COPY_ID = "dealer-a/impervia.pdf::p2::table_row::2"


def chunk(
    chunk_id: str,
    text: str,
    kind: str,
    section: str | None,
    links: tuple[list[str], str | None] = ([], None),
) -> PageChunk:
    source, page = chunk_id.split("::")[0], int(chunk_id.split("::")[1][1:])
    metadata: dict[str, Any] = {
        "source": source,
        "page": page,
        "ocr": False,
        "kind": kind,
        "section": section,
        "footnote_ids": links[0],
        "parent_id": links[1],
    }
    return PageChunk(chunk_id, text, context_prefix(metadata) + text, metadata)


CHUNKS = [
    chunk(
        VENT_CASEMENT_ID,
        VENT_CASEMENT,
        "table_row",
        "Product Specifications",
        ([], PARENT_ID),
    ),
    chunk(
        VENT_DOUBLE_HUNG_ID,
        'Vent Double-Hung | Min. Width: 17-1/2" | Max. Width: 47-1/2"',
        "table_row",
        "Product Specifications",
        ([], PARENT_ID),
    ),
    chunk(
        CLAIM_ID,
        "73x more impact resistant than Andersen Fibrex",
        "body",
        None,
        ([FOOTNOTE_2_ID], None),
    ),
    chunk(
        FOOTNOTE_2_ID,
        "Footnote 2: Impact testing performance based on testing 10 samples of "
        "each material using ASTM D256, Method C.",
        "footnote",
        None,
    ),
]

EMBEDDER = FakeEmbedder(window=510)
MODEL = StoreModel(EMBEDDER.identity, EMBEDDER.dimension)


def store(chunks: Sequence[PageChunk] = CHUNKS) -> MemoryStore:
    return MemoryStore(embed_chunks(chunks, EMBEDDER), [table()], MODEL)


def ask(
    question: str, options: QueryOptions | None = None, into: Store | None = None
) -> QueryResponse:
    return run_query(question, into or store(), EMBEDDER, FakeReranker(), options)


def test_an_answered_question_lists_ranked_results_with_their_citation() -> None:
    response = ask("vent casement max width")

    assert (response.answered, response.reason, response.best_score) == (
        True,
        "score",
        5.0,
    )
    first = response.results[0]
    assert isinstance(first, Result)
    assert (first.rank, first.id, first.source, first.page) == (
        1,
        VENT_CASEMENT_ID,
        IMPERVIA,
        2,
    )
    assert (first.kind, first.section, first.text) == (
        "table_row",
        "Product Specifications",
        VENT_CASEMENT,
    )
    assert first.rerank_score == 5.0
    assert -1.0 <= first.vector_score <= 1.0
    assert [r.rank for r in response.results] == [1, 2, 3, 4]


def test_results_carry_their_expansions() -> None:
    response = ask("vent casement max width")

    # Both Vent rows are results, so the page 2 table goes under the first.
    by_id = {r.id: r for r in response.results}
    assert [e.id for e in by_id[VENT_CASEMENT_ID].expansions] == [PARENT_ID]
    assert by_id[VENT_DOUBLE_HUNG_ID].expansions == ()


def test_k_limits_the_results_and_a_hidden_footnote_is_attached() -> None:
    response = ask("73x more impact resistant fibrex", QueryOptions(k=1))

    assert [r.id for r in response.results] == [CLAIM_ID]
    assert [e.id for e in response.results[0].expansions] == [FOOTNOTE_2_ID]


def test_identical_text_from_two_sources_gives_two_results() -> None:
    copy = chunk(
        DEALER_COPY_ID,
        VENT_CASEMENT,
        "table_row",
        "Product Specifications",
    )
    response = ask("vent casement max width", into=store([*CHUNKS, copy]))

    sources = [(r.id, r.source) for r in response.results[:2]]
    assert sorted(sources) == sorted(
        [(VENT_CASEMENT_ID, IMPERVIA), (DEALER_COPY_ID, "dealer-a/impervia.pdf")]
    )


def test_a_refused_question_has_no_results() -> None:
    response = ask("What does a Defender Series window cost per square foot?")

    assert (response.answered, response.reason, response.results) == (
        False,
        "below threshold",
        (),
    )
    assert response.best_score < 3.5


@pytest.mark.parametrize(
    ("min_score", "answered"),
    [(-10.0, True), (100.0, False)],
)
def test_a_min_score_override_wins_over_the_spec(
    min_score: float, answered: bool
) -> None:
    response = ask("vent casement double", QueryOptions(min_score=min_score))

    assert response.answered is answered


def test_an_empty_store_raises_its_message() -> None:
    with pytest.raises(StoreMismatchError, match="empty"):
        ask("vent casement max width", into=MemoryStore([], [], MODEL))


@pytest.mark.parametrize("question", ["", "   "])
def test_an_empty_question_is_refused_before_any_work(question: str) -> None:
    with pytest.raises(ValueError, match="question is empty"):
        ask(question)


def test_k_below_one_is_refused() -> None:
    with pytest.raises(ValueError, match="k must be 1 or more"):
        ask("vent casement", QueryOptions(k=0))


class RecordingStore:
    """A store that records whether each read happens inside `read()`."""

    def __init__(self, inner: MemoryStore) -> None:
        """Wrap a store."""
        self._inner = inner
        self._depth = 0
        self.reads: list[tuple[str, bool]] = []
        self.snapshots = 0

    @contextmanager
    def _snapshot(self) -> Generator[None, None, None]:
        self.snapshots += 1
        self._depth += 1
        try:
            with self._inner.read():
                yield
        finally:
            self._depth -= 1

    def read(self) -> AbstractContextManager[None]:
        """Count the snapshot and delegate."""
        return self._snapshot()

    def embedding_model(self) -> str | None:
        """Record and delegate."""
        self.reads.append(("embedding_model", self._depth > 0))
        return self._inner.embedding_model()

    def search(
        self, vector: Sequence[float], k: int, contains: Sequence[str] | None = None
    ) -> list[SearchResult]:
        """Record and delegate."""
        self.reads.append(("search", self._depth > 0))
        return self._inner.search(vector, k, contains)

    def get(self, ids: Sequence[str]) -> list[StoredRecord]:
        """Record and delegate."""
        self.reads.append(("get", self._depth > 0))
        return self._inner.get(ids)

    def get_parent(self, parent_id: str) -> StoredRecord | None:
        """Record and delegate."""
        self.reads.append(("get_parent", self._depth > 0))
        return self._inner.get_parent(parent_id)


def test_every_read_of_a_query_sees_one_snapshot() -> None:
    recording = RecordingStore(store())

    ask("vent casement max width", QueryOptions(k=4), into=recording)

    assert recording.snapshots == 1
    assert {name for name, _ in recording.reads} >= {"search", "get_parent"}
    assert all(inside for _, inside in recording.reads)
