"""Tests for footnote markers, read from the normalized markdown.

Inputs are lines from Docling's normalized answer-key pages, or modeled on
the local-only extra corpus where named.
"""

from collections.abc import Mapping

import pytest
from snapshots import normalized_snapshot

from catalog_rag.footnotes import (
    FootnoteLink,
    LinkedText,
    find_footnotes,
    find_markers,
    link_footnotes,
    read_footnote_links,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Impervia p1, the Q4 claim.
        ("- 73x more impact resistant<sup>2</sup>", (2,)),
        # Impervia p2, a marker list.
        (
            "Pella's proprietary fiberglass vs. Andersen Fibrex<sup>2, 6, 7</sup>",
            (2, 6, 7),
        ),
        # A list without spaces, modeled on the Reserve contemporary sheet.
        ("Installation Fin<sup>3,4</sup>", (3, 4)),
        # Several markers in order, each number once.
        (
            "InsulShield® Low-E Glass<sup>9</sup>\n\nall 50 states.<sup>10</sup> "
            "Fibrex<sup>2, 9</sup>",
            (9, 10, 2),
        ),
        # A footnote's own leading number is not a marker (Impervia p3, Defender p1).
        ("- <sup>2</sup> Impact testing performance based on testing 10 samples", ()),
        ("<sup>1</sup> Some Pella products may not meet ENERGY STAR® guidelines", ()),
        # A plain trailing digit is a value or a lost marker, never guessed.
        ('| Vent Casement | 17-1/2" | 20" | 37-1/2" 8 |', ()),
        ("## Screens 4", ()),
        # A superscript after a space is an exponent, square feet in a manual.
        ('20" width, and 5.7 ft <sup>2</sup>.', ()),
        # Squared or cubed after a unit is an exponent, modeled on manual lines.
        ("Maximum 40 ft<sup>2</sup>", ()),
        ("glass is limited to 22 Ft<sup>2</sup>", ()),
        ("To convert areas to square meters (m<sup>2</sup>)", ()),
        (
            "an area of 0.37 mm<sup>2</sup>, 1.2 cm<sup>3</sup> or 144 in<sup>2</sup>",
            (),
        ),
        # Any other number after a unit, or a 2 after a word, is still a marker.
        ("Maximum 40 ft<sup>12</sup>", (12,)),
        ("Pella's fiberglass is 73x stronger than aluminum<sup>2</sup>", (2,)),
        # Non-numeric superscripts from the extra corpus are not markers.
        ("wood windows and patio doors.<sup>*</sup>", ()),
        ("energy efficiency.<sup>250 ENC</sup>", ()),
    ],
)
def test_find_markers(text: str, expected: tuple[int, ...]) -> None:
    assert find_markers(text) == expected


def test_impervia_footnotes_are_list_items() -> None:
    found = find_footnotes(normalized_snapshot("impervia-spec-sheet-pros.pdf", 3))

    assert [footnote.number for footnote in found] == list(range(1, 20))
    assert not any(footnote.plain for footnote in found)
    assert found[1].text == (
        "Impact testing performance based on testing 10 samples of each "
        "material using ASTM D256, Method C."
    )


def test_defender_footnotes_are_paragraphs() -> None:
    found = find_footnotes(
        normalized_snapshot("defender-series-vinyl-windows-spec-sheet.pdf", 1)
    )

    assert [footnote.number for footnote in found] == [1, 2, 3, 4, 5]
    assert found[3].text.startswith("Warning: Screen will not stop child")


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        # Docling's Defender p1 shape: a footnote paragraph, then body text.
        (
            "<sup>1</sup> Some Pella products may not meet ENERGY STAR® guidelines"
            "\n\n## Pella ® Defender Series ™",
            [(1, False)],
        ),
        # A marker in the body is not a footnote start.
        ("Andersen Fibrex<sup>2, 6, 7</sup> Pella", []),
        # A plain number may be a footnote, modeled on the Architect traditional
        # sheet, and so may a drawing label; linking decides.
        (
            "- 1 Some Pella products may not meet ENERGY STAR® guidelines in Canada.",
            [(1, True)],
        ),
        ('4 9/16"', [(4, True)]),
        # Uppercase labels, numbered steps and table cells never have the shape.
        ("4 PANEL DOOR OXXO", []),
        ("1. Remove the sash from the frame.", []),
        ('| Vent Casement | 17-1/2" | 37-1/2" 8 |', []),
    ],
)
def test_find_footnotes(markdown: str, expected: list[tuple[int, bool]]) -> None:
    found = find_footnotes(markdown)

    assert [(footnote.number, footnote.plain) for footnote in found] == expected


def test_run_together_footnotes_are_split() -> None:
    # Modeled on the Hurricane Shield insert, two footnotes on one line.
    markdown = (
        "<sup>1</sup> Some Pella products may not meet ENERGY STAR® guidelines in "
        "Canada. Go to energystar.gc.ca. <sup>2</sup> See written limited warranties."
    )

    found = find_footnotes(markdown)

    assert [(f.number, f.text, f.line) for f in found] == [
        (
            1,
            "Some Pella products may not meet ENERGY STAR® guidelines in "
            "Canada. Go to energystar.gc.ca.",
            0,
        ),
        (2, "See written limited warranties.", 0),
    ]


def test_footnotes_record_their_line() -> None:
    markdown = (
        "Claim<sup>1</sup> and Fin<sup>3</sup>\n\n"
        "<sup>1</sup> First note.\n"
        "- <sup>2</sup> Second note.\n"
        "- 3 Plain-numbered note."
    )

    found = find_footnotes(markdown)

    assert [(f.number, f.line) for f in found] == [(1, 2), (2, 3), (3, 4)]


@pytest.mark.parametrize(
    ("source", "page_number"),
    [
        ("impervia-spec-sheet-pros.pdf", 3),
        ("defender-series-vinyl-windows-spec-sheet.pdf", 1),
    ],
)
def test_body_keeps_the_page_lines(source: str, page_number: int) -> None:
    # A marker's line in the body must be its line on the page, so footnote
    # lines are blanked instead of dropped.
    markdown = normalized_snapshot(source, page_number)

    page = link_footnotes({page_number: markdown})[page_number]

    page_lines = markdown.split("\n")
    body_lines = page.body.split("\n")
    footnote_lines = {footnote.line for footnote in page.footnotes}
    assert footnote_lines
    for number, (page_line, body_line) in enumerate(
        zip(page_lines, body_lines, strict=True)
    ):
        if number in footnote_lines:
            assert body_line == ""
        elif "<sup>" not in page_line:
            assert body_line == page_line


@pytest.mark.parametrize(
    ("markdown_by_page", "page_number", "expected"),
    [
        # The footnote below the marker on the same page.
        (
            {1: "Claim<sup>1</sup>\n\n<sup>1</sup> Note."},
            1,
            'Claim<sup data-fn="1:0">1</sup>',
        ),
        # The footnote above the marker, as Docling writes Defender p1.
        (
            {1: "<sup>1</sup> Note.\n\nClaim<sup>1</sup>"},
            1,
            'Claim<sup data-fn="1:0">1</sup>',
        ),
        # Modeled on the 250 Series brochure p5: the footnote above the claim on
        # the same page wins over a footnote 1 on the next page.
        (
            {
                1: "<sup>1</sup> Based on the force required to bend a window frame."
                "\n\n52% stronger than ordinary vinyl.<sup>1</sup>",
                2: "<sup>1</sup> Available on casement and awning windows only.",
            },
            1,
            '52% stronger than ordinary vinyl.<sup data-fn="1:0">1</sup>',
        ),
        # Two pages ahead, as Impervia p1 to p3.
        (
            {1: "Claim<sup>2</sup>", 2: "Text.", 3: "<sup>2</sup> Tested."},
            1,
            'Claim<sup data-fn="3:0">2</sup>',
        ),
        # The nearest following page first.
        (
            {1: "Claim<sup>2</sup>", 2: "<sup>2</sup> A.", 3: "<sup>2</sup> B."},
            1,
            'Claim<sup data-fn="2:0">2</sup>',
        ),
        # Following pages before previous ones.
        (
            {1: "<sup>2</sup> A.", 2: "Claim<sup>2</sup>", 3: "<sup>2</sup> B."},
            2,
            'Claim<sup data-fn="3:0">2</sup>',
        ),
        # Back to an earlier page, as Defender p2 to p1, up to two pages.
        (
            {1: "<sup>3</sup> Annealed glass.", 2: "Types<sup>3</sup>"},
            2,
            'Types<sup data-fn="1:0">3</sup>',
        ),
        (
            {1: "<sup>3</sup> Annealed glass.", 2: "Text.", 3: "Types<sup>3</sup>"},
            3,
            'Types<sup data-fn="1:0">3</sup>',
        ),
        # Three pages away is too far, either way.
        (
            {1: "Claim<sup>2</sup>", 2: "", 3: "", 4: "<sup>2</sup> Far."},
            1,
            "Claim<sup>2</sup>",
        ),
        (
            {1: "<sup>3</sup> Far.", 2: "", 3: "", 4: "Types<sup>3</sup>"},
            4,
            "Types<sup>3</sup>",
        ),
        # Each number links on its own, an unmatched one stays a marker.
        (
            {
                1: "Fibrex<sup>2, 6, 7</sup> Pella",
                2: "<sup>2</sup> A.\n<sup>7</sup> B.",
            },
            1,
            'Fibrex<sup data-fn="2:0">2</sup><sup>6</sup>'
            '<sup data-fn="2:1">7</sup> Pella',
        ),
        # Unmatched markers keep their exact spelling.
        ({1: "Installation Fin<sup>3,4</sup>"}, 1, "Installation Fin<sup>3,4</sup>"),
        # Exponents are not markers, even with a footnote of the same number.
        (
            {1: "Maximum 40 ft<sup>2</sup>\n\n<sup>2</sup> Note."},
            1,
            "Maximum 40 ft<sup>2</sup>",
        ),
        # Modeled on ProDealer p15 and p16: a plain footnote on the marker's page
        # wins over a superscript one on the next page, both forms compete.
        (
            {
                1: "- 4 Impact testing performance based on testing 10 samples.\n\n"
                "100x more impact resistant than Fibrex.<sup>4</sup>",
                2: "<sup>4</sup> Available with Advanced Low-E insulating glass.",
            },
            1,
            '100x more impact resistant than Fibrex.<sup data-fn="1:0">4</sup>',
        ),
    ],
)
def test_link_footnotes(
    markdown_by_page: Mapping[int, str], page_number: int, expected: str
) -> None:
    body = link_footnotes(markdown_by_page)[page_number].body

    assert expected in body.split("\n")


def test_linking_preserves_unmarked_lines_and_indexes_only_kept_footnotes() -> None:
    pages = link_footnotes(
        {
            1: "Area 40 ft<sup>2</sup>\nOrdinary line\nClaim<sup>2, 9</sup>",
            3: "- 1 Unreferenced plain note.\n- 2 Impact testing.",
        }
    )

    assert pages[1].body.splitlines() == [
        "Area 40 ft<sup>2</sup>",
        "Ordinary line",
        'Claim<sup data-fn="3:0">2</sup><sup>9</sup>',
    ]
    assert pages[3].body == "- 1 Unreferenced plain note.\n"
    assert [footnote.number for footnote in pages[3].footnotes] == [2]


def test_two_footnotes_on_one_line_leave_one_blank_line() -> None:
    pages = link_footnotes(
        {
            1: "Claim<sup>2</sup> and frame<sup>1</sup>.\n",
            3: "Specifications\n"
            "<sup>1</sup> Frame details. <sup>2</sup> Impact testing.\n\n"
            "  Read instructions.  \n",
        }
    )

    assert pages[1].body == (
        'Claim<sup data-fn="3:1">2</sup> and frame<sup data-fn="3:0">1</sup>.\n'
    )
    assert pages[3].body == "Specifications\n\n\n  Read instructions.  \n"
    assert [(f.number, f.line) for f in pages[3].footnotes] == [(1, 1), (2, 1)]


def test_plain_footnote_is_kept_only_when_linked() -> None:
    # A drawing label has the plain footnote shape, modeled on the installation
    # manuals; the marker links the nearer real footnote, so the label stays
    # body text and does not take an index.
    pages = link_footnotes(
        {
            1: "Frame depth<sup>4</sup>\n\n- 4 Measured at the head jamb.\n\n"
            '4 9/16"\n\n- 5 Not linked by any marker.'
        }
    )

    assert [(f.number, f.text) for f in pages[1].footnotes] == [
        (4, "Measured at the head jamb.")
    ]
    assert pages[1].body.split("\n") == [
        'Frame depth<sup data-fn="1:0">4</sup>',
        "",
        "",
        "",
        '4 9/16"',
        "",
        "- 5 Not linked by any marker.",
    ]


def test_each_column_links_its_own_series() -> None:
    # Modeled on ProDealer p21: one footnote series per column, the second with
    # plain numbers, and footnote 2 in both.
    page = (
        "InsulShield® Low-E Glass<sup>2</sup>\n\n"
        "<sup>2</sup> Optional high-altitude Low-E insulating glass.\n\n"
        'GrillesBetweenthe-Glass Flat 5/8"<sup>1,2,3</sup>\n\n'
        "1 Appearance of exterior grille color may vary.\n\n"
        "2 Grilles are not available with blinds-between-the-glass.\n\n"
        "3 Available on Encompass by Pella products in West region only.\n"
    )

    lines = link_footnotes({1: page})[1].body.split("\n")

    assert lines[0] == 'InsulShield® Low-E Glass<sup data-fn="1:0">2</sup>'
    assert lines[4] == (
        'GrillesBetweenthe-Glass Flat 5/8"<sup data-fn="1:1">1</sup>'
        '<sup data-fn="1:2">2</sup><sup data-fn="1:3">3</sup>'
    )


def snapshot_bodies(source: str, page_count: int) -> dict[int, str]:
    """An answer-key document's page bodies after linking."""
    pages = link_footnotes(
        {
            number: normalized_snapshot(source, number)
            for number in range(1, page_count + 1)
        }
    )
    return {number: page.body for number, page in pages.items()}


def test_impervia_markers_link_to_page_3() -> None:
    bodies = snapshot_bodies("impervia-spec-sheet-pros.pdf", 3)

    # Footnotes 1 to 19 are on p3 in order, so footnote n has index n - 1.
    assert '- 73x more impact resistant<sup data-fn="3:1">2</sup>' in bodies[1]
    assert (
        'Andersen Fibrex<sup data-fn="3:1">2</sup><sup data-fn="3:5">6</sup>'
        '<sup data-fn="3:6">7</sup> Pella' in bodies[2]
    )
    assert all(not find_markers(body) for body in bodies.values())


def test_defender_markers_link_to_page_1() -> None:
    bodies = snapshot_bodies("defender-series-vinyl-windows-spec-sheet.pdf", 2)

    assert 'and beyond.<sup data-fn="1:0">1</sup>' in bodies[1]
    assert 'Types<sup data-fn="1:2">3</sup>' in bodies[2]
    assert '<sup data-fn="1:4">5</sup>' in bodies[2]
    assert all(not find_markers(body) for body in bodies.values())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            'Fibrex<sup data-fn="3:1">2</sup><sup>6</sup><sup data-fn="3:5">7</sup> '
            "Pella",
            LinkedText(
                text="Fibrex<sup>6</sup> Pella",
                links=(
                    FootnoteLink(number=2, page_number=3, index=1),
                    FootnoteLink(number=7, page_number=3, index=5),
                ),
            ),
        ),
        # Two markers for the same footnote in one chunk give one link.
        (
            'impact resistant<sup data-fn="3:1">2</sup> than Fibrex'
            '<sup data-fn="3:1">2</sup>',
            LinkedText(
                text="impact resistant than Fibrex",
                links=(FootnoteLink(number=2, page_number=3, index=1),),
            ),
        ),
        (
            "Installation Fin<sup>3,4</sup>",
            LinkedText("Installation Fin<sup>3,4</sup>", ()),
        ),
    ],
)
def test_read_footnote_links(text: str, expected: LinkedText) -> None:
    assert read_footnote_links(text) == expected
