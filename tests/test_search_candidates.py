"""Tests for the candidate pool: dense top k plus the identifier lane."""

from collections.abc import Sequence
from contextlib import AbstractContextManager

import pytest
from store_records import (
    BGE_SMALL,
    DOUBLE_HUNG,
    DOUBLE_HUNG_ID,
    FOOTNOTE_8,
    FOOTNOTE_8_ID,
    QUESTION,
    VENT_CASEMENT,
    VENT_CASEMENT_ID,
    Row,
)

from catalog_rag.search import candidates
from catalog_rag.store import MemoryStore, SearchResult, Store, StoredRecord

IMPERVIA = "impervia-spec-sheet-pros.pdf"
SLIDING_OX_ID = f"{IMPERVIA}::p2::table_row::6"
SLIDING_OX = (
    'Sliding Window (OX, XO) | Min. Width: 23-1/2" | Performance Values - FL #: 12604'
)
SLIDING_XOX_ID = f"{IMPERVIA}::p2::table_row::7"
SLIDING_XOX = (
    'Sliding Window (XOX) | Min. Width: 47-1/2" | Performance Values - FL #: 12604'
)
# A longer number that holds "12604" as a substring only.
OTHER_FL_ID = "dealer-a/spec.pdf::p1::table_row::0"
OTHER_FL = "Patio Door | FL #: 126045"


def store() -> MemoryStore:
    """Rows whose cosine with QUESTION = [1, 0, 0] is their first value.

    In cosine order: Vent Casement 1.0, footnote 8 0.8, Sliding XOX 0.352,
    Sliding OX 0.28, then FL 126045 and Double-Hung at 0.0, tied and so
    ordered by id.
    """
    return MemoryStore(
        [
            Row(VENT_CASEMENT_ID, VENT_CASEMENT, [1.0, 0.0, 0.0], {"page": 2}),
            Row(FOOTNOTE_8_ID, FOOTNOTE_8, [0.8, 0.6, 0.0], {"page": 3}),
            Row(SLIDING_XOX_ID, SLIDING_XOX, [0.352, 0.936, 0.0], {"page": 2}),
            Row(SLIDING_OX_ID, SLIDING_OX, [0.28, 0.96, 0.0], {"page": 2}),
            Row(OTHER_FL_ID, OTHER_FL, [0.0, 0.6, 0.8], {"page": 1}),
            Row(DOUBLE_HUNG_ID, DOUBLE_HUNG, [0.0, 0.0, 1.0], {"page": 2}),
        ],
        [],
        BGE_SMALL,
    )


class RecordingStore:
    """A store that remembers the contains filter of every search."""

    def __init__(self, inner: MemoryStore) -> None:
        """Wrap a store."""
        self._inner = inner
        self.searches: list[Sequence[str] | None] = []

    def read(self) -> AbstractContextManager[None]:
        """Delegate."""
        return self._inner.read()

    def embedding_model(self) -> str | None:
        """Delegate."""
        return self._inner.embedding_model()

    def search(
        self, vector: Sequence[float], k: int, contains: Sequence[str] | None = None
    ) -> list[SearchResult]:
        """Record the filter, then delegate."""
        self.searches.append(contains)
        return self._inner.search(vector, k, contains)

    def get(self, ids: Sequence[str]) -> list[StoredRecord]:
        """Delegate."""
        return self._inner.get(ids)

    def get_parent(self, parent_id: str) -> StoredRecord | None:
        """Delegate."""
        return self._inner.get_parent(parent_id)


def ids(pool: Sequence[SearchResult]) -> list[str]:
    return [result.id for result in pool]


def test_without_identifiers_only_the_dense_top_k_is_searched() -> None:
    recording = RecordingStore(store())
    checked: Store = recording

    pool = candidates(checked, QUESTION, [], k=2)

    assert ids(pool) == [VENT_CASEMENT_ID, FOOTNOTE_8_ID]
    assert recording.searches == [None]


def test_the_lane_adds_rows_holding_an_identifier_beyond_the_dense_top_k() -> None:
    recording = RecordingStore(store())

    pool = candidates(recording, QUESTION, ["12604"], k=2)

    assert recording.searches == [None, ["12604"]]
    assert ids(pool) == [VENT_CASEMENT_ID, FOOTNOTE_8_ID, SLIDING_XOX_ID, SLIDING_OX_ID]


def test_the_lane_drops_a_row_holding_the_digits_inside_a_longer_number() -> None:
    # The lane fetches XOX, OX and FL 126045; the last holds 12604 only as
    # part of 126045.
    pool = candidates(store(), QUESTION, ["12604"], k=3)

    assert OTHER_FL_ID not in ids(pool)


def test_a_dense_row_is_kept_without_an_identifier_check() -> None:
    pool = candidates(store(), QUESTION, ["12604"], k=5)

    assert OTHER_FL_ID in ids(pool)


def test_a_row_found_by_both_searches_appears_once_in_cosine_order() -> None:
    pool = candidates(store(), QUESTION, ["12604"], k=3)

    assert ids(pool) == [VENT_CASEMENT_ID, FOOTNOTE_8_ID, SLIDING_XOX_ID, SLIDING_OX_ID]


def test_every_candidate_keeps_its_cosine() -> None:
    pool = candidates(store(), QUESTION, ["12604"], k=2)

    scores = {result.id: result.score for result in pool}
    assert scores[SLIDING_XOX_ID] == pytest.approx(0.352)
    assert scores[SLIDING_OX_ID] == pytest.approx(0.28)


def test_any_of_several_identifiers_brings_a_row_in() -> None:
    pool = candidates(store(), QUESTION, ["17355", "12604"], k=1)

    assert ids(pool) == [VENT_CASEMENT_ID, SLIDING_XOX_ID]
