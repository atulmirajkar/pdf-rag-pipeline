"""Tests for chunk ids."""

import pytest

from catalog_rag.chunking import ChunkKind, chunk_id


@pytest.mark.parametrize(
    ("source", "page", "kind", "index", "expected"),
    [
        (
            "impervia-spec-sheet-pros.pdf",
            2,
            "table_row",
            2,
            "impervia-spec-sheet-pros.pdf::p2::table_row::2",
        ),
        (
            "impervia-spec-sheet-pros.pdf",
            2,
            "table",
            0,
            "impervia-spec-sheet-pros.pdf::p2::table::0",
        ),
        ("dealer-a/spec.pdf", 1, "body", 0, "dealer-a/spec.pdf::p1::body::0"),
        (
            "impervia-spec-sheet-pros.pdf",
            3,
            "footnote",
            7,
            "impervia-spec-sheet-pros.pdf::p3::footnote::7",
        ),
    ],
)
def test_chunk_id_has_four_parts(
    source: str, page: int, kind: ChunkKind, index: int, expected: str
) -> None:
    assert chunk_id(source, page, kind, index) == expected


def test_chunk_id_splits_back_into_its_parts() -> None:
    parts = chunk_id("dealer-a/spec.pdf", 11, "table_row", 4).split("::")
    assert parts == ["dealer-a/spec.pdf", "p11", "table_row", "4"]


@pytest.mark.parametrize(
    ("page", "index"),
    [(0, 0), (-1, 0), (1, -1)],
)
def test_chunk_id_rejects_page_below_one_and_negative_index(
    page: int, index: int
) -> None:
    with pytest.raises(ValueError):
        chunk_id("spec.pdf", page, "body", index)


def test_chunk_id_rejects_source_with_double_colon() -> None:
    with pytest.raises(ValueError, match="::"):
        chunk_id("a::b.pdf", 1, "body", 0)
