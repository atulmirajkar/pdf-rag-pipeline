"""Tests for parsing pipe tables and writing one text per row.

Inputs are Docling's normalized answer-key tables, or modeled on the local-only
extra corpus where named.
"""

import pytest
from fakes import FakeEmbedder
from snapshots import normalized_snapshot

from catalog_rag.tables import (
    ParsedTable,
    TableParent,
    TablePlace,
    parse_table,
    row_text,
    table_lines,
    table_records,
)
from catalog_rag.tokens import CONTEXT_PREFIX_BUDGET

IMPERVIA = "impervia-spec-sheet-pros.pdf"
DEFENDER = "defender-series-vinyl-windows-spec-sheet.pdf"
# bge-small's text budget, so no answer-key row splits.
BGE_SMALL = FakeEmbedder(window=510)


def table_block(source: str, page_number: int) -> str:
    """The table lines of an answer-key page that holds a single table."""
    lines = normalized_snapshot(source, page_number).split("\n")
    return "\n".join(line for line in lines if line.startswith("|"))


def test_impervia_table_parses_headers_and_rows() -> None:
    table = parse_table(table_block(IMPERVIA, 2))
    assert table is not None
    assert table.headers[:3] == (
        "Window & Patio Door Styles",
        "Min. Width",
        "Min. Height",
    )
    # Docling joins the group header into each column it spans.
    assert table.headers[-1] == "Performance Values - FL #"
    assert [row[0] for row in table.rows] == [
        "Vent Awning",
        "Fixed Awning",
        "Vent Casement",
        "Fixed Casement",
        "Vent Double-Hung",
        "Vent Single-Hung",
        "Sliding Window (OX, XO)",
        "Sliding Window (XOX)",
        "Fixed Frame Direct Set",
        "Sliding Patio Door (One Panel)",
        "Sliding Patio Door (Two Panel)",
        "Sliding Patio Door (Three Panel)",
    ]
    assert all(len(row) == len(table.headers) for row in table.rows)


def test_impervia_vent_casement_row_text() -> None:
    table = parse_table(table_block(IMPERVIA, 2))
    assert table is not None
    # The 8 after 37-1/2" is footnote 8, a marker Docling does not mark in
    # table cells, so it stays a plain digit in the value.
    assert row_text(table.headers, table.rows[2]) == (
        'Vent Casement | Min. Width: 17-1/2" | Min. Height: 20" | '
        'Max. Width: 37-1/2" 8 | Max. Height: 79-1/2" | '
        "Design Pressure: +50/-50 | Performance Values - U-Factor: 0.20-0.48 | "
        "Performance Values - SHGC: 0.18-0.55 | Performance Values - HVHZ: No | "
        "Performance Values - FL #: 35278"
    )


def test_defender_row_keeps_rejoined_style_and_listed_values() -> None:
    table = parse_table(table_block(DEFENDER, 2))
    assert table is not None
    assert len(table.rows) == 5
    text = row_text(table.headers, table.rows[1])
    assert text.startswith('Double-Hung | Min. Width: 17.875" | ')
    assert text.endswith("Performance Values - FL #: 17822, 17234, 17791, 18148")


def test_padded_cells_are_trimmed() -> None:
    block = (
        "| Style        |   Width |\n"
        "|--------------|---------|\n"
        '| Vent Awning  |     20" |'
    )
    assert parse_table(block) == ParsedTable(
        headers=("Style", "Width"), rows=(("Vent Awning", '20"'),)
    )


@pytest.mark.parametrize(
    "block",
    [
        # A one-column table holds prose or a list of sizes, not header and
        # value pairs (250 Series fixed manual p7).
        "| Product Selection Guide |\n|---|\n| Sizes and performance data |",
        # A header with no data rows, such as the Encompass color names.
        "| WHITE | ALMOND 3 | FOSSIL |\n|-------|----------|--------|",
        # No separator line, so markdown does not read it as a table.
        '| Style | Width |\n| Vent Awning | 20" |',
    ],
)
def test_block_that_is_not_a_usable_table_gives_none(block: str) -> None:
    assert parse_table(block) is None


@pytest.mark.parametrize(
    ("headers", "cells", "expected"),
    [
        # An empty value cell adds no pair (250 Series B2B p2 FRAME / INSTALL).
        (
            ("Window Styles", "MIN. - WIDTH", "FRAME / INSTALL"),
            ("Awning Dual-Pane Vent", '16"', ""),
            'Awning Dual-Pane Vent | MIN. - WIDTH: 16"',
        ),
        # A value under an empty header is written without one.
        (
            ("Glazing Thickness", "", "NFRC Certified"),
            ('3/4"', "Advanced Low-E IG", "PEL-A-291-00158-00003"),
            '3/4" | Advanced Low-E IG | NFRC Certified: PEL-A-291-00158-00003',
        ),
        # An empty row label, a vertically merged cell, is left out.
        (
            ("Glazing Thickness", "Type of Glazing", "Product #"),
            ("", "with grilles-between-the-glass", "PEL-A-291-00158-00004"),
            "Type of Glazing: with grilles-between-the-glass | "
            "Product #: PEL-A-291-00158-00004",
        ),
        # A spanning group label copied into every column is written once.
        (
            ("Glazing Thickness", "Type of Glazing", "Product #", "Ext."),
            ("Fixed - Dual-Pane 3mm Glass",) * 3 + ("",),
            "Fixed - Dual-Pane 3mm Glass",
        ),
        # Two equal values in a data row are both kept (250 Series fixed p10).
        (
            ("Call Out", "Width (Inches)", "Height (Inches)"),
            ("3-0/3-0", "35-1/2", "35-1/2"),
            "3-0/3-0 | Width (Inches): 35-1/2 | Height (Inches): 35-1/2",
        ),
        # Repeated header names keep a pair each.
        (
            ("Style", "Zone", "Zone"),
            ("Fixed", "N", "CA"),
            "Fixed | Zone: N | Zone: CA",
        ),
    ],
)
def test_row_text(
    headers: tuple[str, ...], cells: tuple[str, ...], expected: str
) -> None:
    assert row_text(headers, cells) == expected


def test_row_text_rejects_cells_that_do_not_match_the_headers() -> None:
    with pytest.raises(ValueError):
        row_text(("Style", "Width"), ("Vent Awning",))


def impervia_place(table_index: int = 0, first_row_index: int = 0) -> TablePlace:
    return TablePlace(
        source=IMPERVIA,
        page_number=2,
        table_index=table_index,
        first_row_index=first_row_index,
    )


def impervia_with_cell_links(vent_casement_width: str) -> str:
    """The Impervia table as a converter that marks cell footnotes writes it.

    Docling writes footnote 8 after the Vent Casement max width as a plain
    digit, `37-1/2" 8`, so the linked form is put in its place.
    """
    block = table_block(IMPERVIA, 2)
    assert block.count('37-1/2" 8 ') == 1
    return block.replace('37-1/2" 8 ', vent_casement_width)


def test_parent_holds_the_section_heading_and_the_table() -> None:
    block = table_block(IMPERVIA, 2)
    records = table_records(
        block, "Product Specifications", impervia_place(), BGE_SMALL
    )
    assert records is not None
    # The parent keeps its file and page, so a storage sync that keeps a
    # failed file's rows can keep its parents too, matched by source.
    assert records.parent == TableParent(
        id=f"{IMPERVIA}::p2::table::0",
        text=f"## Product Specifications\n\n{block}",
        source=IMPERVIA,
        page=2,
    )


def test_every_row_points_to_the_parent_with_its_page_wide_id() -> None:
    records = table_records(
        table_block(IMPERVIA, 2), "Product Specifications", impervia_place(), BGE_SMALL
    )
    assert records is not None
    assert [row.id for row in records.rows] == [
        f"{IMPERVIA}::p2::table_row::{index}" for index in range(12)
    ]
    assert {row.parent_id for row in records.rows} == {records.parent.id}
    vent_casement = records.rows[2]
    assert vent_casement.text.startswith('Vent Casement | Min. Width: 17-1/2" | ')
    assert vent_casement.footnote_ids == ()


def test_later_table_on_a_page_continues_the_ids() -> None:
    # The lifestyle casement manual p20 holds four tables, the second one's
    # rows follow the first one's 10 rows.
    records = table_records(
        table_block(DEFENDER, 2),
        None,
        TablePlace(source=DEFENDER, page_number=2, table_index=1, first_row_index=10),
        BGE_SMALL,
    )
    assert records is not None
    assert records.parent.id == f"{DEFENDER}::p2::table::1"
    assert [row.id for row in records.rows] == [
        f"{DEFENDER}::p2::table_row::{index}" for index in range(10, 15)
    ]


def test_parent_without_a_section_is_the_table_alone() -> None:
    block = table_block(DEFENDER, 2)
    records = table_records(block, None, impervia_place(), BGE_SMALL)
    assert records is not None
    assert records.parent.text == block


def test_cell_link_becomes_the_rows_footnote_and_leaves_the_text() -> None:
    block = impervia_with_cell_links('37-1/2"<sup data-fn="3:7">8</sup>')
    records = table_records(
        block, "Product Specifications", impervia_place(), BGE_SMALL
    )
    assert records is not None
    vent_casement = records.rows[2]
    assert 'Max. Width: 37-1/2" | ' in vent_casement.text
    assert vent_casement.footnote_ids == (f"{IMPERVIA}::p3::footnote::7",)
    # The other rows link nothing, and the parent keeps no link tokens.
    assert [row.id for row in records.rows if row.footnote_ids] == [vent_casement.id]
    assert "data-fn" not in records.parent.text
    assert '37-1/2"' in records.parent.text


@pytest.mark.parametrize(
    ("cell", "ids"),
    [
        # Two links in one cell keep their order.
        (
            '37-1/2"<sup data-fn="3:7">8</sup><sup data-fn="3:0">1</sup>',
            (f"{IMPERVIA}::p3::footnote::7", f"{IMPERVIA}::p3::footnote::0"),
        ),
        # The same footnote linked twice is listed once.
        (
            '37-1/2"<sup data-fn="3:7">8</sup>, 35"<sup data-fn="3:7">8</sup>',
            (f"{IMPERVIA}::p3::footnote::7",),
        ),
        # A marker no footnote was found for links nothing.
        ('37-1/2"<sup>6</sup>', ()),
    ],
)
def test_cell_links(cell: str, ids: tuple[str, ...]) -> None:
    records = table_records(
        impervia_with_cell_links(cell), None, impervia_place(), BGE_SMALL
    )
    assert records is not None
    assert records.rows[2].footnote_ids == ids


def test_unlinked_marker_stays_in_the_row_text() -> None:
    block = impervia_with_cell_links('37-1/2"<sup>6</sup>')
    records = table_records(block, None, impervia_place(), BGE_SMALL)
    assert records is not None
    assert 'Max. Width: 37-1/2"<sup>6</sup> | ' in records.rows[2].text


def test_header_link_is_removed_and_links_no_row() -> None:
    block = table_block(IMPERVIA, 2).replace(
        "| Max. Width   |", '| Max. Width<sup data-fn="3:7">8</sup> |'
    )
    records = table_records(block, None, impervia_place(), BGE_SMALL)
    assert records is not None
    assert 'Max. Width: 37-1/2" 8 | ' in records.rows[2].text
    assert all(row.footnote_ids == () for row in records.rows)
    assert "data-fn" not in records.parent.text


def test_block_that_is_not_a_usable_table_gets_no_records() -> None:
    block = "| Product Selection Guide |\n|---|\n| Sizes and performance data |"
    assert table_records(block, "Sizes", impervia_place(), BGE_SMALL) is None


def counter_with_max_tokens(max_tokens: int) -> FakeEmbedder:
    """A whitespace counter whose chunk text limit is max_tokens."""
    return FakeEmbedder(window=max_tokens + CONTEXT_PREFIX_BUDGET)


# Modeled on Impervia p2, short enough to count whitespace tokens by eye: the
# first row is 10 tokens, `Vent Awning | Width: 20 in | Height: 17 in`, the
# second 9, `Fixed | Width: 13 in | Height: 11 in`.
SMALL_TABLE = (
    "| Style | Width | Height |\n"
    "|---|---|---|\n"
    "| Vent Awning | 20 in | 17 in |\n"
    "| Fixed | 13 in | 11 in |"
)


def test_oversize_row_splits_into_column_groups_that_repeat_the_label() -> None:
    records = table_records(
        SMALL_TABLE, None, impervia_place(), counter_with_max_tokens(9)
    )
    assert records is not None
    assert [(row.id, row.text) for row in records.rows] == [
        (f"{IMPERVIA}::p2::table_row::0", "Vent Awning | Width: 20 in"),
        (f"{IMPERVIA}::p2::table_row::1", "Vent Awning | Height: 17 in"),
        # The next row moves up by one and fits whole.
        (f"{IMPERVIA}::p2::table_row::2", "Fixed | Width: 13 in | Height: 11 in"),
    ]


def test_split_row_keeps_column_pairs_that_exactly_fill_the_maximum() -> None:
    block = (
        "| Style | Width | Height | Depth |\n"
        "|---|---|---|---|\n"
        "| Vent Awning | 20 in | 17 in | 8 in |"
    )
    records = table_records(block, None, impervia_place(), counter_with_max_tokens(10))
    assert records is not None
    assert [row.text for row in records.rows] == [
        "Vent Awning | Width: 20 in | Height: 17 in",
        "Vent Awning | Depth: 8 in",
    ]


def test_row_that_fits_stays_one_chunk() -> None:
    records = table_records(
        SMALL_TABLE, None, impervia_place(), counter_with_max_tokens(10)
    )
    assert records is not None
    assert [row.text for row in records.rows] == [
        "Vent Awning | Width: 20 in | Height: 17 in",
        "Fixed | Width: 13 in | Height: 11 in",
    ]


@pytest.mark.parametrize("max_tokens", [12, 20, 40])
def test_every_piece_of_the_impervia_table_fits_and_keeps_its_pairs(
    max_tokens: int,
) -> None:
    block = impervia_with_cell_links('37-1/2"<sup data-fn="3:7">8</sup>')
    counter = counter_with_max_tokens(max_tokens)
    records = table_records(block, None, impervia_place(), counter)
    whole = table_records(block, None, impervia_place(), BGE_SMALL)
    assert records is not None
    assert whole is not None
    assert all(counter.count_tokens(row.text) <= max_tokens for row in records.rows)
    assert [row.id for row in records.rows] == [
        f"{IMPERVIA}::p2::table_row::{index}" for index in range(len(records.rows))
    ]
    # Each piece starts with its row label, and the pieces of a row hold the
    # row's pairs in order, each once.
    for row in whole.rows:
        label, _, pairs = row.text.partition(" | ")
        pieces = [
            piece.text for piece in records.rows if piece.text.startswith(f"{label} | ")
        ]
        assert (
            " | ".join(piece.removeprefix(f"{label} | ") for piece in pieces) == pairs
        )
    # Every piece of the vent casement row carries the row's footnote.
    vent_casement = [
        row for row in records.rows if row.text.startswith("Vent Casement |")
    ]
    assert len(vent_casement) > 1
    assert {row.footnote_ids for row in vent_casement} == {
        (f"{IMPERVIA}::p3::footnote::7",)
    }
    assert {row.parent_id for row in records.rows} == {records.parent.id}


@pytest.mark.parametrize(
    "block",
    [
        # One pair with its label is 6 tokens, over a limit of 2, like the
        # 149-token Rolscreen paragraph in one cell of the ProDealer guide p9.
        SMALL_TABLE,
        # A spanning group label has no columns to split on.
        "| Glazing | Type | Product # |\n|---|---|---|\n"
        "| Fixed Dual Pane | Fixed Dual Pane | Fixed Dual Pane |",
    ],
)
def test_row_that_cannot_fit_raises_with_its_page(block: str) -> None:
    with pytest.raises(
        ValueError, match=r"^impervia-spec-sheet-pros\.pdf p2: row .* over 2 tokens$"
    ):
        table_records(block, None, impervia_place(), counter_with_max_tokens(2))


@pytest.mark.parametrize(
    ("block", "lines"),
    [
        # A header without data rows, the Encompass spec sheet p2 colors.
        (
            "| WHITE   | ALMOND 3   | FOSSIL   |\n|---------|------------|----------|",
            ["WHITE | ALMOND 3 | FOSSIL"],
        ),
        # A one-column table of contents, as in the lifestyle casement manual p1.
        (
            "| Product Selection Guide            |\n"
            "|------------------------------------|\n"
            "| Size and Performance Data LS-CM-2  |\n"
            "| Features and Options LS-CM-3       |",
            [
                "Product Selection Guide",
                "Size and Performance Data LS-CM-2",
                "Features and Options LS-CM-3",
            ],
        ),
    ],
)
def test_rejected_table_is_written_as_lines(block: str, lines: list[str]) -> None:
    assert table_lines(block, BGE_SMALL) == lines


@pytest.mark.parametrize(("length", "pieces"), [(20, [20]), (21, [15, 6])])
def test_rejected_table_line_splits_at_spaces_only_over_max(
    length: int, pieces: list[int]
) -> None:
    sizes = " ".join(f"{width}-0/5-0" for width in range(length))
    block = f"| {sizes} |\n|---|"
    lines = table_lines(block, counter_with_max_tokens(20))
    assert [len(line.split()) for line in lines] == pieces
    assert " ".join(lines) == sizes
