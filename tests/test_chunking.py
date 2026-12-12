"""Tests for chunk ids and the context prefix."""

from collections.abc import Mapping
from typing import Any

import pytest

from catalog_rag.chunking import ChunkKind, chunk_id, context_prefix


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


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        (
            {
                "source": "impervia-spec-sheet-pros.pdf",
                "page": 2,
                "section": "Product Specifications",
            },
            "impervia spec sheet pros | page 2 | Product Specifications | ",
        ),
        (
            {"source": "dealer-a/spec.pdf", "page": 1, "section": "Sizes"},
            "spec | page 1 | Sizes | ",
        ),
        (
            {"source": "Pella_250-Series.PDF", "page": 3, "section": "Glass"},
            "Pella 250 Series | page 3 | Glass | ",
        ),
        (
            {"source": "dealer__a--spec.pdf", "page": 1, "section": "Glass"},
            "dealer a spec | page 1 | Glass | ",
        ),
    ],
)
def test_context_prefix_reads_title_page_and_section(
    metadata: Mapping[str, Any], expected: str
) -> None:
    assert context_prefix(metadata) == expected


@pytest.mark.parametrize(
    "metadata",
    [
        {"source": "defender-series-spec-sheet.pdf", "page": 1},
        {"source": "defender-series-spec-sheet.pdf", "page": 1, "section": None},
        {"source": "defender-series-spec-sheet.pdf", "page": 1, "section": ""},
    ],
)
def test_context_prefix_leaves_out_a_missing_section(
    metadata: Mapping[str, Any],
) -> None:
    assert context_prefix(metadata) == "defender series spec sheet | page 1 | "


def test_context_prefix_ignores_other_metadata() -> None:
    metadata = {
        "source": "impervia-spec-sheet-pros.pdf",
        "page": 3,
        "kind": "footnote",
        "footnote_no": 2,
    }
    assert context_prefix(metadata) == "impervia spec sheet pros | page 3 | "


@pytest.mark.parametrize("missing", ["source", "page"])
def test_context_prefix_rejects_metadata_without_source_or_page(
    missing: str,
) -> None:
    metadata = {"source": "spec.pdf", "page": 1, "section": "Glass"}
    del metadata[missing]
    with pytest.raises(KeyError, match=missing):
        context_prefix(metadata)


@pytest.mark.parametrize(
    "metadata",
    [
        {"source": "spec.pdf", "page": "2"},
        {"source": "spec.pdf", "page": True},
        {"source": None, "page": 2},
        {"source": "spec.pdf", "page": 2, "section": 7},
    ],
)
def test_context_prefix_rejects_wrong_value_types(
    metadata: Mapping[str, Any],
) -> None:
    with pytest.raises(TypeError):
        context_prefix(metadata)


def test_context_prefix_rejects_page_below_one() -> None:
    with pytest.raises(ValueError, match="page"):
        context_prefix({"source": "spec.pdf", "page": 0})
