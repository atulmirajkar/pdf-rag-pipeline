"""Tests for chunk ids and the context prefix."""

from collections.abc import Mapping
from typing import Any

import pytest
from fakes import FakeEmbedder
from snapshots import linked_body

from catalog_rag.chunking import (
    BodyChunk,
    ChunkKind,
    body_chunks,
    chunk_id,
    context_prefix,
)
from catalog_rag.sections import Section, split_sections

IMPERVIA = "impervia-spec-sheet-pros.pdf"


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


# Whitespace tokens with max_tokens 20, target_tokens 15 and min_tokens 7, so
# every count in these tests can be checked by eye.
SMALL = FakeEmbedder(window=120)
# bge-small's text budget: max_tokens 410, target_tokens 307, min_tokens 40.
BGE_SMALL = FakeEmbedder(window=510)


def words(count: int, word: str = "word") -> str:
    """A unit of count whitespace tokens."""
    return " ".join([word] * count)


def test_section_that_fits_is_one_chunk_of_its_units() -> None:
    section = Section(heading="Glass", units=(words(4), words(5)), tables=())
    assert body_chunks([section], SMALL) == (
        BodyChunk(section="Glass", text=f"{words(4)}\n\n{words(5)}"),
    )


def test_short_sections_merge_forward_under_their_combined_headings() -> None:
    sections = [
        # A heading without body, as Defender p2 `## Grilles`.
        Section(heading="Grilles", units=(), tables=()),
        Section(heading="Window Hardware", units=(words(3),), tables=()),
        Section(heading="Colors", units=(words(6),), tables=()),
        # The merged chunk reached min_tokens, so this one starts a new chunk.
        Section(heading="Glass", units=(words(2),), tables=()),
    ]
    assert body_chunks(sections, SMALL) == (
        BodyChunk(
            section="Grilles / Window Hardware / Colors",
            text=f"{words(3)}\n\n{words(6)}",
        ),
        # A page's last section stays short when nothing follows it.
        BodyChunk(section="Glass", text=words(2)),
    )


def test_section_at_minimum_skips_counting_the_merge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = words(7, "a"), words(8, "b")
    sections = [Section("Colors", (first,), ()), Section("Glass", (second,), ())]
    counted: list[str] = []

    def count(text: str) -> int:
        counted.append(text)
        return SMALL.count_tokens(text)

    counter = FakeEmbedder(window=120)
    monkeypatch.setattr(counter, "count_tokens", count)
    assert body_chunks(sections, counter) == (
        BodyChunk("Colors", first),
        BodyChunk("Glass", second),
    )
    assert f"{first}\n\n{second}" not in counted


def test_short_section_merges_when_it_exactly_fits_the_maximum() -> None:
    first, second = words(6, "a"), words(14, "b")
    sections = [Section("Colors", (first,), ()), Section("Glass", (second,), ())]
    assert body_chunks(sections, SMALL) == (
        BodyChunk("Colors / Glass", f"{first}\n\n{second}"),
    )


def test_short_section_stays_apart_when_the_merge_would_be_over_max() -> None:
    sections = [
        Section(heading="Colors", units=(words(6),), tables=()),
        Section(heading="Glass", units=(words(8), words(7)), tables=()),
    ]
    chunks = body_chunks(sections, SMALL)
    assert [chunk.section for chunk in chunks] == ["Colors", "Glass"]


def test_body_before_the_first_heading_has_no_section() -> None:
    sections = [Section(heading=None, units=(words(9),), tables=())]
    assert body_chunks(sections, SMALL) == (BodyChunk(section=None, text=words(9)),)


def test_oversize_section_splits_between_units_up_to_the_target() -> None:
    units = (words(6, "a"), words(6, "b"), words(6, "c"), words(6, "d"))
    section = Section(heading="Supporting documents", units=units, tables=())
    chunks = body_chunks([section], SMALL)
    # 24 tokens is over 20; units pack up to 15, nothing is repeated.
    assert chunks == (
        BodyChunk(section="Supporting documents", text=f"{units[0]}\n\n{units[1]}"),
        BodyChunk(section="Supporting documents", text=f"{units[2]}\n\n{units[3]}"),
    )


def test_unit_over_target_but_within_max_is_a_piece_of_its_own() -> None:
    units = (words(4, "a"), words(17, "b"), words(4, "c"))
    chunks = body_chunks([Section(heading="Warranty", units=units, tables=())], SMALL)
    assert [chunk.text for chunk in chunks] == list(units)


def test_unit_over_max_raises() -> None:
    section = Section(heading="Warranty", units=(words(21),), tables=())
    with pytest.raises(ValueError, match=r"^unit 'word word .* is over 20 tokens$"):
        body_chunks([section], SMALL)


@pytest.mark.parametrize(
    "section",
    [
        # A heading without body at the end of a page, 250 Series fixed p13
        # `## GLAZING OPTIONS`, has no text to embed.
        Section(heading="GLAZING OPTIONS", units=(), tables=()),
        # A page that holds only a table has no body text.
        Section(heading=None, units=(), tables=("| Style | Width |",)),
    ],
)
def test_section_without_units_gives_no_chunk(section: Section) -> None:
    assert body_chunks([section], SMALL) == ()


def test_impervia_page_2_merges_its_short_sections() -> None:
    chunks = body_chunks(split_sections(linked_body(IMPERVIA, 2)), BGE_SMALL)
    # `Additional Glass Options` is 30 fake tokens, under min_tokens 40, so it
    # merges with `Foam Insulation Options` (11); at 41 the merge stops before
    # `Color & Finishes`.
    glass = next(chunk for chunk in chunks if "Tempered glass" in chunk.text)
    assert glass.section == "Additional Glass Options / Foam Insulation Options"
    assert glass.text.startswith("Tempered glass")
    assert glass.text.endswith(
        "Optional foam-insulated frame and sash are available to increase "
        "energy efficiency."
    )
    assert all(chunk.text for chunk in chunks)


def test_impervia_frame_colors_stay_under_color_and_finishes() -> None:
    chunks = body_chunks(split_sections(linked_body(IMPERVIA, 2)), BGE_SMALL)
    # `Solid-Color:` and `Dual-Color:` are lines of `Color & Finishes`, so
    # the color lists no longer merge forward into the Easy-Slide paragraph.
    colors = next(chunk for chunk in chunks if "Solid-Color:" in chunk.text)
    assert colors.section is not None
    assert colors.section.endswith("Color & Finishes")
    assert "White Interior with Brown Exterior" in colors.text
    assert "Easy-Slide" not in colors.text
