"""Tests for splitting a page body into sections, units and tables.

Tables are never units: each table row becomes a chunk of its own, so a section
holds its tables apart from its paragraphs and list items.

Inputs are the answer-key pages after Docling's cleanup and footnote linking,
or short strings modeled on the local-only extra corpus where named.
"""

import pytest
from snapshots import linked_body

from catalog_rag.sections import Section, split_sections

IMPERVIA = "impervia-spec-sheet-pros.pdf"
DEFENDER = "defender-series-vinyl-windows-spec-sheet.pdf"


def test_heading_starts_a_section() -> None:
    sections = split_sections(linked_body(DEFENDER, 1))
    assert [section.heading for section in sections] == [
        "Pella ® Defender Series ™",
        "· Simplified storm protection",
        "· Reliable, everyday performance",
        "· Impact and laminated glass",
        "· Intentional frame design",
        "· Precise installation",
        "· Endures harsh conditions",
        "· Noise reduction",
        "· Tested to endure with accelerated enviornmental testing",
        "· ENERGY STAR ® certified",
    ]
    assert sections[0].units == (
        "Vinyl",
        "Designed to weather the storm, engineered to protect what matters most.",
        "Available in these window styles:",
    )


def test_each_paragraph_and_list_item_is_a_unit_with_its_link_tokens() -> None:
    energy_star = split_sections(linked_body(DEFENDER, 1))[-1]
    assert energy_star.units == (
        "Pella offers energy-efficient options that will meet or exceed ENERGY "
        'STAR® guidelines in Florida and beyond.<sup data-fn="1:0">1</sup>',
        "- Backed by one of the strongest limited lifetime warranties",
        # Docling writes this sentence as two text items, so two paragraphs.
        "You can feel confident in your investment. That's why we stand behind all",
        'of our products with a limited lifetime warranty.<sup data-fn="1:1">2</sup>',
    )


def test_table_belongs_to_its_section_and_is_not_a_unit() -> None:
    sections = split_sections(linked_body(IMPERVIA, 2))
    specifications = next(
        section for section in sections if section.heading == "Product Specifications"
    )
    assert len(specifications.tables) == 1
    assert specifications.tables[0].startswith("| Window & Patio Door Styles ")
    assert specifications.tables[0].count("\n") == 13
    assert not any(unit.startswith("|") for s in sections for unit in s.units)


def test_page_that_starts_with_a_table_has_no_section_before_its_heading() -> None:
    first = split_sections(linked_body(DEFENDER, 2))[0]
    assert first.heading is None
    assert first.tables[0].startswith("| Window Styles ")
    assert first.units[0] == 'Window sizes available in 1/8" increments'


def test_heading_without_body_is_kept_as_an_empty_section() -> None:
    # The 250 Series fixed manual's pages open with a title right above a
    # subtitle; the merge of short sections keeps the title's text.
    sections = split_sections(
        "## 250 Series Fixed Frame Windows\n\n"
        "## Glazing Performance - Total Unit\n\n"
        "Values are calculated based on NFRC 100/200."
    )
    assert sections[0] == Section(
        heading="250 Series Fixed Frame Windows", units=(), tables=()
    )
    assert sections[1].heading == "Glazing Performance - Total Unit"


def test_footnotes_are_not_units() -> None:
    units = [unit for s in split_sections(linked_body(IMPERVIA, 3)) for unit in s.units]
    assert "Satin Nickel" in units
    assert not any("ASTM D256" in unit for unit in units)


@pytest.mark.parametrize(
    ("body", "heading", "units"),
    [
        # A short title-like first line is a heading Docling did not mark, as
        # on the 250 Series single-hung manual's Design Data pages.
        ("Design Data\n\nRough opening sizes", "Design Data", ("Rough opening sizes",)),
        ("BIFOLD PATIO DOOR\n\nPanels fold", "BIFOLD PATIO DOOR", ("Panels fold",)),
        # A page number, a sentence and a long line are not titles.
        ("26\n\nFinishes", None, ("26", "Finishes")),
        (
            "Add privacy with blinds-between-the-glass.\n\nWhite",
            None,
            ("Add privacy with blinds-between-the-glass.", "White"),
        ),
        (
            "Pella 250 Series windows and patio doors in vinyl frames\n\nWhite",
            None,
            ("Pella 250 Series windows and patio doors in vinyl frames", "White"),
        ),
    ],
)
def test_short_first_line_is_the_section_heading(
    body: str, heading: str | None, units: tuple[str, ...]
) -> None:
    assert split_sections(body) == (Section(heading=heading, units=units, tables=()),)


def test_short_line_after_the_first_block_stays_a_unit() -> None:
    assert split_sections("## Colors\n\nDesign Data") == (
        Section(heading="Colors", units=("Design Data",), tables=()),
    )


@pytest.mark.parametrize("body", ["", "\n\n\n"])
def test_empty_page_has_no_sections(body: str) -> None:
    assert split_sections(body) == ()
