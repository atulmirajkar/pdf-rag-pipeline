"""Tests for the shared repairs that converters call from clean and post_process.

Inputs are real lines from the Docling raw snapshots, or modeled on lines from
the local-only extra corpus where named.
"""

import pytest

from catalog_rag.repairs import (
    collapse_dot_leaders,
    demote_colon_headings,
    rejoin_split_compounds,
    remove_back_cover_lines,
    remove_control_characters,
)


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        # Impervia p3: a bell character before each footnote's text.
        (
            "- <sup>2</sup> \x07Impact testing performance based on testing",
            "- <sup>2</sup> Impact testing performance based on testing",
        ),
        ("## \x07Unmatched strength", "## Unmatched strength"),
        # Impervia p1: two bells with a space between leave one space.
        ("- \x07 \x0773x more impact resistant", "- 73x more impact resistant"),
        # Extra-corpus manuals: a bullet glyph written as U+0083.
        ("- \x83 Black vinyl coated 18/18 mesh", "- Black vinyl coated 18/18 mesh"),
        # Inside a word only the character goes, words are not joined.
        ("Tempered\x0c glass\x00", "Tempered glass"),
        # Newlines and tabs are layout, not noise.
        ('| Vent Casement |\n|\t37-1/2" |', '| Vent Casement |\n|\t37-1/2" |'),
        # Symbols, values and spacing elsewhere stay exactly as printed.
        (
            "-40ºF to 180ºF, Fibrex<sup>2, 6, 7</sup>, ENERGY STAR ® certified",
            "-40ºF to 180ºF, Fibrex<sup>2, 6, 7</sup>, ENERGY STAR ® certified",
        ),
    ],
)
def test_remove_control_characters(markdown: str, expected: str) -> None:
    assert remove_control_characters(markdown) == expected


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        # Modeled on the 250 Series single-hung manual's table of contents.
        (
            "| Size and Performance Data" + "." * 120 + "SH-2   |       |",
            "| Size and Performance Data SH-2   |       |",
        ),
        (
            '| 3/4" Dual-Pane Glazing with Structural Reinforcement . . . . . SH-5 |',
            '| 3/4" Dual-Pane Glazing with Structural Reinforcement SH-5 |',
        ),
        ("Contents……………… 4", "Contents 4"),
        # An ellipsis and decimal values are not leaders.
        ("Simply slide to open... 0.20-0.48", "Simply slide to open... 0.20-0.48"),
    ],
)
def test_collapse_dot_leaders(markdown: str, expected: str) -> None:
    assert collapse_dot_leaders(markdown) == expected


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        # Modeled on the extra-corpus spec sheets Docling did not drop it from.
        (
            "Matte Black\n\n3 See back cover for disclosures.\n\n## Patio Door",
            "Matte Black\n\n\n## Patio Door",
        ),
        ('<sup>3,4</sup> See back cover for disclosures.\n1 1/4"', '1 1/4"'),
        (
            "Pella offers energy-efficient options.",
            "Pella offers energy-efficient options.",
        ),
    ],
)
def test_remove_back_cover_lines(markdown: str, expected: str) -> None:
    assert remove_back_cover_lines(markdown) == expected


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        # Defender p2: the cell's line break left a space after the hyphen.
        ('| Double- Hung    | 17.875"      |', '| Double-Hung    | 17.875"      |'),
        # Modeled on extra-corpus lines.
        ("Tempered - Dual- Pane", "Tempered - Dual-Pane"),
        (
            "Sliding & Multi- Slide Patio Door Handle",
            "Sliding & Multi-Slide Patio Door Handle",
        ),
        # Suspended hyphens are real and stay.
        ("dual- or triple-pane glass", "dual- or triple-pane glass"),
        ("Double- and single-hung windows", "Double- and single-hung windows"),
        # A lowercase word before the hyphen is not a split compound.
        (
            "Double doors- Active/ Inactive shown",
            "Double doors- Active/ Inactive shown",
        ),
    ],
)
def test_rejoin_split_compounds(markdown: str, expected: str) -> None:
    assert rejoin_split_compounds(markdown) == expected


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        # Impervia p2: list labels Docling marks as headings.
        ("## Solid-Color:\n\nWhite\n\nBrown", "Solid-Color:\n\nWhite\n\nBrown"),
        ("## Color-Matched Finishes:", "Color-Matched Finishes:"),
        # A footnote marker after the colon, spaced or not, stays as printed:
        # Impervia p2, ProDealer p16, Encompass p1.
        ("## Additional Finish: 16", "Additional Finish: 16"),
        ("## Dual-Color Frame:1", "Dual-Color Frame:1"),
        (
            "## Available in these window & patio door styles 1 :",
            "Available in these window & patio door styles 1 :",
        ),
        ("## Dual-Color Exterior: <sup>3</sup>", "Dual-Color Exterior: <sup>3</sup>"),
        # Note lead-ins in the 250 Series manuals are labels too.
        ("## Egress Notes:", "Egress Notes:"),
        ("### KEY:", "KEY:"),
        # Real section headings stay headings.
        ("## Color & Finishes", "## Color & Finishes"),
        ("## Screens 4", "## Screens 4"),
        # A colon inside the heading is not a label's colon.
        ("## Note: sizes vary", "## Note: sizes vary"),
        # A body line ending in a colon is not a heading.
        (
            "Available in these window styles:",
            "Available in these window styles:",
        ),
        ('| Max. Width: | 37-1/2" |', '| Max. Width: | 37-1/2" |'),
    ],
)
def test_demote_colon_headings(markdown: str, expected: str) -> None:
    assert demote_colon_headings(markdown) == expected
