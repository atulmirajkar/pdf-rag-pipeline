"""Tests for attaching footnotes and tables under the results that need them."""

import logging
from collections.abc import Sequence

import pytest
from store_records import BGE_SMALL, PARENT_ID, PARENT_TEXT, Row, table

from catalog_rag.search import Expansion, Reranked, expand
from catalog_rag.store import MemoryStore, SearchResult, StoredRecord

IMPERVIA = "impervia-spec-sheet-pros.pdf"
FOOTNOTE_2_ID = f"{IMPERVIA}::p3::footnote::1"
FOOTNOTE_2 = (
    "Footnote 2: Impact testing performance based on testing 10 samples of each "
    "material using ASTM D256, Method C."
)
FOOTNOTE_3_ID = f"{IMPERVIA}::p3::footnote::2"
FOOTNOTE_3 = (
    "Footnote 3: Pella Impervia windows and patio doors have a performance class "
    "of LC or higher."
)
FOOTNOTE_6_ID = f"{IMPERVIA}::p3::footnote::5"
FOOTNOTE_6 = (
    "Footnote 6: Tensile testing performance based on testing 5 samples of each "
    "material using ASTM D638 test methodology."
)
CLAIM_ID = f"{IMPERVIA}::p1::body::1"
COMPARISON_ID = f"{IMPERVIA}::p2::body::0"
VENT_CASEMENT_ID = f"{IMPERVIA}::p2::table_row::2"
VENT_DOUBLE_HUNG_ID = f"{IMPERVIA}::p2::table_row::4"


def footnote(chunk_id: str, text: str) -> Row:
    return Row(chunk_id, text, [0.0, 1.0, 0.0], {"source": IMPERVIA, "page": 3})


def store() -> MemoryStore:
    return MemoryStore(
        [
            footnote(FOOTNOTE_2_ID, FOOTNOTE_2),
            footnote(FOOTNOTE_3_ID, FOOTNOTE_3),
            footnote(FOOTNOTE_6_ID, FOOTNOTE_6),
        ],
        [table()],
        BGE_SMALL,
    )


def result(
    chunk_id: str, footnote_ids: list[str], parent_id: str | None = None
) -> Reranked:
    metadata = {"footnote_ids": footnote_ids, "parent_id": parent_id}
    return Reranked(SearchResult(chunk_id, "text", metadata, 0.5), 5.0)


def expansion(chunk_id: str, text: str) -> Expansion:
    return Expansion(chunk_id, IMPERVIA, 3, "footnote", text)


def test_a_result_gets_its_footnotes_in_link_order_with_their_page() -> None:
    claim = result(CLAIM_ID, [FOOTNOTE_3_ID, FOOTNOTE_2_ID])

    assert expand([claim], store()) == [
        (expansion(FOOTNOTE_3_ID, FOOTNOTE_3), expansion(FOOTNOTE_2_ID, FOOTNOTE_2))
    ]


def test_a_footnote_marked_twice_in_one_result_is_attached_once() -> None:
    # A body chunk lists a footnote once per marker in its text.
    claim = result(CLAIM_ID, [FOOTNOTE_2_ID, FOOTNOTE_3_ID, FOOTNOTE_2_ID])

    assert [[e.id for e in under] for under in expand([claim], store())] == [
        [FOOTNOTE_2_ID, FOOTNOTE_3_ID]
    ]


def test_a_footnote_linked_by_two_results_is_attached_under_each() -> None:
    # Impervia's 73x claim on page 1 and its comparison on page 2 both rest on
    # footnote 2, the ASTM D256 impact test.
    claim = result(CLAIM_ID, [FOOTNOTE_2_ID, FOOTNOTE_3_ID])
    comparison = result(COMPARISON_ID, [FOOTNOTE_2_ID, FOOTNOTE_6_ID])

    expanded = expand([claim, comparison], store())

    assert [[e.id for e in under] for under in expanded] == [
        [FOOTNOTE_2_ID, FOOTNOTE_3_ID],
        [FOOTNOTE_2_ID, FOOTNOTE_6_ID],
    ]


def test_a_footnote_that_is_itself_a_result_is_not_repeated() -> None:
    claim = result(CLAIM_ID, [FOOTNOTE_2_ID, FOOTNOTE_3_ID])
    footnote_result = result(FOOTNOTE_2_ID, [])

    expanded = expand([claim, footnote_result], store())

    assert [[e.id for e in under] for under in expanded] == [[FOOTNOTE_3_ID], []]


def test_two_results_of_one_table_get_the_table_once_under_the_first() -> None:
    vent_casement = result(VENT_CASEMENT_ID, [], PARENT_ID)
    claim = result(CLAIM_ID, [])
    vent_double_hung = result(VENT_DOUBLE_HUNG_ID, [], PARENT_ID)

    expanded = expand([vent_casement, claim, vent_double_hung], store())

    assert expanded == [
        (Expansion(PARENT_ID, IMPERVIA, 2, "table", PARENT_TEXT),),
        (),
        (),
    ]


def test_one_row_of_a_table_gets_no_table() -> None:
    vent_casement = result(VENT_CASEMENT_ID, [], PARENT_ID)

    assert expand([vent_casement, result(CLAIM_ID, [])], store()) == [(), ()]


def test_no_results_expand_to_nothing() -> None:
    assert expand([], store()) == []


def test_a_missing_footnote_is_logged_and_skipped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    gone = f"{IMPERVIA}::p3::footnote::40"
    claim = result(CLAIM_ID, [gone, FOOTNOTE_2_ID])

    with caplog.at_level(logging.WARNING, logger="catalog_rag.search"):
        expanded = expand([claim], store())

    assert [[e.id for e in under] for under in expanded] == [[FOOTNOTE_2_ID]]
    assert gone in caplog.text
    assert CLAIM_ID in caplog.text


def test_a_missing_table_is_logged_and_skipped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    gone = f"{IMPERVIA}::p2::table::9"
    rows = [result(VENT_CASEMENT_ID, [], gone), result(VENT_DOUBLE_HUNG_ID, [], gone)]

    with caplog.at_level(logging.WARNING, logger="catalog_rag.search"):
        expanded = expand(rows, store())

    assert expanded == [(), ()]
    assert gone in caplog.text


class RecordingStore(MemoryStore):
    """The in-memory store, remembering the ids of every get."""

    def __init__(self) -> None:
        """Hold the same footnotes and table as `store()`."""
        super().__init__(
            [
                footnote(FOOTNOTE_2_ID, FOOTNOTE_2),
                footnote(FOOTNOTE_3_ID, FOOTNOTE_3),
                footnote(FOOTNOTE_6_ID, FOOTNOTE_6),
            ],
            [table()],
            BGE_SMALL,
        )
        self.gets: list[list[str]] = []

    def get(self, ids: Sequence[str]) -> list[StoredRecord]:
        """Record the ids, then fetch."""
        self.gets.append(list(ids))
        return super().get(ids)


def test_a_footnote_linked_twice_is_fetched_once() -> None:
    recording = RecordingStore()
    claim = result(CLAIM_ID, [FOOTNOTE_2_ID, FOOTNOTE_3_ID])
    comparison = result(COMPARISON_ID, [FOOTNOTE_2_ID, FOOTNOTE_6_ID])

    expand([claim, comparison], recording)

    assert recording.gets == [[FOOTNOTE_2_ID, FOOTNOTE_3_ID, FOOTNOTE_6_ID]]
