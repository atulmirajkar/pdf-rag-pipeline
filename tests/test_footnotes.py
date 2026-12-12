"""Tests for footnote markers, read from the normalized markdown.

Inputs are lines from Docling's normalized answer-key pages, or modeled on
the local-only extra corpus where named.
"""

from collections.abc import Collection
from pathlib import Path

import pytest

from catalog_rag.convert import PageMarkdown
from catalog_rag.docling_converter import DoclingConverter
from catalog_rag.footnotes import (
    Footnote,
    extract_footnotes,
    find_markers,
    remove_markers,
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


@pytest.mark.parametrize(
    ("text", "numbers", "expected"),
    [
        (
            "- 73x more impact resistant<sup>2</sup>",
            {2},
            "- 73x more impact resistant",
        ),
        (
            "durability.<sup>1</sup> Pella Impervia products",
            {1},
            "durability. Pella Impervia products",
        ),
        ("Fibrex<sup>2, 6, 7</sup> Pella", {2, 6, 7}, "Fibrex Pella"),
        # Only the given numbers go, an unresolved one stays where it was.
        ("Fibrex<sup>2, 6, 7</sup> Pella", {2, 7}, "Fibrex<sup>6</sup> Pella"),
        ("Fibrex<sup>2, 6, 7</sup> Pella", set(), "Fibrex<sup>2, 6, 7</sup> Pella"),
        # An untouched marker keeps its exact spelling.
        ("Installation Fin<sup>3,4</sup>", {2}, "Installation Fin<sup>3,4</sup>"),
        # A footnote's leading number and exponents are never removed.
        (
            "- <sup>2</sup> Impact testing, see Fibrex<sup>2</sup>",
            {2},
            "- <sup>2</sup> Impact testing, see Fibrex",
        ),
        ("5.7 ft <sup>2</sup>.", {2}, "5.7 ft <sup>2</sup>."),
        ("Maximum 40 ft<sup>2</sup>", {2}, "Maximum 40 ft<sup>2</sup>"),
    ],
)
def test_remove_markers(text: str, numbers: Collection[int], expected: str) -> None:
    assert remove_markers(text, numbers) == expected


SNAPSHOTS = Path(__file__).parent / "fixtures" / "raw" / "docling"


def normalized_snapshot(source: str, page_number: int) -> str:
    """Docling's raw snapshot of an answer-key page after its cleanup."""
    markdown = (SNAPSHOTS / source / f"p{page_number}.md").read_text(encoding="utf-8")
    page = PageMarkdown(page_number=page_number, markdown=markdown, ocr=False)
    converter = DoclingConverter()
    return converter.post_process(converter.clean(page)).markdown


def test_impervia_footnotes_are_list_items() -> None:
    found = extract_footnotes(normalized_snapshot("impervia-spec-sheet-pros.pdf", 3))

    assert [footnote.number for footnote in found.footnotes] == list(range(1, 20))
    assert found.footnotes[1] == Footnote(
        number=2,
        text="Impact testing performance based on testing 10 samples of each "
        "material using ASTM D256, Method C.",
    )
    assert "<sup>2</sup>" not in found.body
    assert "Blinds-Between-\n\nthe-Glass<sup>19</sup>" in found.body


def test_defender_footnotes_are_paragraphs() -> None:
    found = extract_footnotes(
        normalized_snapshot("defender-series-vinyl-windows-spec-sheet.pdf", 1)
    )

    assert [footnote.number for footnote in found.footnotes] == [1, 2, 3, 4, 5]
    assert found.footnotes[3].text.startswith("Warning: Screen will not stop child")
    assert found.body.lstrip().startswith("## Pella ® Defender Series ™")


@pytest.mark.parametrize(
    ("markdown", "referenced", "numbers", "body"),
    [
        # Docling's Defender p1 shape: footnote paragraphs, then body text.
        (
            "<sup>1</sup> Some Pella products may not meet ENERGY STAR® guidelines"
            "\n\n## Pella ® Defender Series ™",
            (),
            [1],
            "\n## Pella ® Defender Series ™",
        ),
        # A marker in the body is not a footnote start.
        (
            "Andersen Fibrex<sup>2, 6, 7</sup> Pella",
            (),
            [],
            "Andersen Fibrex<sup>2, 6, 7</sup> Pella",
        ),
        # A plain number counts only when a marker in the file refers to it,
        # modeled on the Architect traditional sheet.
        (
            "- 1 Some Pella products may not meet ENERGY STAR® guidelines in Canada.",
            (1,),
            [1],
            "",
        ),
        (
            "- 3 Some Pella products may not meet ENERGY STAR® guidelines in Canada.",
            (1,),
            [],
            "- 3 Some Pella products may not meet ENERGY STAR® guidelines in Canada.",
        ),
        # Drawing labels and numbered steps are not footnotes.
        ("4 PANEL DOOR OXXO", (4,), [], "4 PANEL DOOR OXXO"),
        (
            "1. Remove the sash from the frame.",
            (1,),
            [],
            "1. Remove the sash from the frame.",
        ),
        # A plain value in a table cell is not a footnote.
        (
            '| Vent Casement | 17-1/2" | 37-1/2" 8 |',
            (8,),
            [],
            '| Vent Casement | 17-1/2" | 37-1/2" 8 |',
        ),
    ],
)
def test_extract_footnotes(
    markdown: str, referenced: tuple[int, ...], numbers: list[int], body: str
) -> None:
    found = extract_footnotes(markdown, referenced)

    assert [footnote.number for footnote in found.footnotes] == numbers
    assert found.body == body


def test_run_together_footnotes_are_split() -> None:
    # Modeled on the Hurricane Shield insert, two footnotes on one line.
    markdown = (
        "<sup>1</sup> Some Pella products may not meet ENERGY STAR® guidelines in "
        "Canada. Go to energystar.gc.ca. <sup>2</sup> See written limited warranties."
    )

    found = extract_footnotes(markdown)

    assert found.footnotes == (
        Footnote(
            number=1,
            text="Some Pella products may not meet ENERGY STAR® guidelines in "
            "Canada. Go to energystar.gc.ca.",
        ),
        Footnote(number=2, text="See written limited warranties."),
    )
