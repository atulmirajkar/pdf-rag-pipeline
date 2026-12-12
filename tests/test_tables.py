"""Tests for parsing pipe tables and writing one text per row.

Inputs are Docling's normalized answer-key tables, or modeled on the local-only
extra corpus where named.
"""

import pytest
from snapshots import normalized_snapshot

from catalog_rag.tables import ParsedTable, parse_table, row_text

IMPERVIA = "impervia-spec-sheet-pros.pdf"
DEFENDER = "defender-series-vinyl-windows-spec-sheet.pdf"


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
