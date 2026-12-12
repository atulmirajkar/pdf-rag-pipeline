"""Contract tests: every registered converter's normalized markdown.

Everything after loading reads only the normalized markdown, so these checks
pin down what it relies on, one small function per rule.
Each check returns its problems as readable lines, an empty list means the
rule holds.
They run on the answer-key PDFs for every converter in `CONVERTERS`, and on
small broken pages to show each check catches its rule.

Known gaps are strict expected failures: if a converter starts passing a rule,
the run fails, so the gap is noticed and its mark removed.
"""

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import pytest
from _pytest.mark import ParameterSet

from catalog_rag.convert import PageMarkdown, convert_normalized
from catalog_rag.registry import CONVERTERS

DOCS = Path(__file__).parent.parent / "docs"

# A footnote marker holds a number or a number list, such as `2, 6, 7`.
MARKER_TEXT = re.compile(r"\d+(?:, ?\d+)*")
SUPERSCRIPT = re.compile(r"<sup>(.*?)</sup>")
# A footnote is its own line, optionally a list item, starting with its marker.
FOOTNOTE_START = re.compile(r"^(?:- )?<sup>(\d+)</sup> \S", re.MULTILINE)
TABLE_SEPARATOR = re.compile(r"^\|(?:\s*:?-+:?\s*\|)+$")
FURNITURE = ("©", "See back cover")

# A page location and a text expected there.
Located = tuple[tuple[int, str], ...]


@dataclass(frozen=True, slots=True)
class Expected:
    """What one document's normalized markdown must contain."""

    page_count: int
    footnotes: tuple[int, ...]
    body_markers: Located
    # Markers in tables, headings and captions, which Docling misses.
    table_heading_caption_markers: Located
    table_columns: Located
    picture_text: Located
    values: Located
    ocr_pages: frozenset[int] = frozenset()


ANSWER_KEY = {
    "impervia-spec-sheet-pros.pdf": Expected(
        page_count=3,
        footnotes=tuple(range(1, 20)),
        body_markers=(
            (1, "durability.<sup>1</sup>"),
            (1, "resistant<sup>2</sup>"),
            (2, "Fibrex<sup>2, 6, 7</sup>"),
        ),
        table_heading_caption_markers=(
            (2, '37-1/2"<sup>8</sup>'),
            (2, "Triple Pane<sup>14</sup>"),
        ),
        table_columns=((2, "Max. Width"), (2, "Performance Values - U-Factor")),
        picture_text=((2, "Brown"), (2, "Black")),
        values=((1, "-40ºF"), (2, '71-11/2"')),
    ),
    "defender-series-vinyl-windows-spec-sheet.pdf": Expected(
        page_count=2,
        footnotes=tuple(range(1, 6)),
        body_markers=((1, "warranty.<sup>2</sup>"), (2, "Types<sup>3</sup>")),
        table_heading_caption_markers=((2, "Screens<sup>4</sup>"),),
        table_columns=((2, "Performance Values - FL #"),),
        picture_text=((2, "White interior with Bronze exterior"),),
        values=((2, "17822, 17234, 17791, 18148"), (2, '17.875"')),
    ),
}


def _missing(pages: Sequence[PageMarkdown], located: Located) -> list[str]:
    by_number = {page.page_number: page.markdown for page in pages}
    return [
        f"p{number}: missing {text!r}"
        for number, text in located
        if text not in by_number.get(number, "")
    ]


def marker_form(pages: Sequence[PageMarkdown], expected: Expected) -> list[str]:
    """Each `<sup>` holds only a marker, right after the text it qualifies."""
    problems = []
    for page in pages:
        for match in SUPERSCRIPT.finditer(page.markdown):
            if not MARKER_TEXT.fullmatch(match[1]):
                problems.append(f"p{page.page_number}: not a marker {match[0]!r}")
            line_before = page.markdown[: match.start()].rpartition("\n")[2]
            if line_before not in ("", "- ") and line_before[-1].isspace():
                problems.append(f"p{page.page_number}: space before {match[0]!r}")
    return problems


def body_markers(pages: Sequence[PageMarkdown], expected: Expected) -> list[str]:
    """Markers in body text and list items are superscripts."""
    return _missing(pages, expected.body_markers)


def table_heading_caption_markers(
    pages: Sequence[PageMarkdown], expected: Expected
) -> list[str]:
    """Markers in tables, headings and captions are superscripts."""
    return _missing(pages, expected.table_heading_caption_markers)


def footnote_items(pages: Sequence[PageMarkdown], expected: Expected) -> list[str]:
    """Each footnote is its own line starting with `<sup>n</sup>`."""
    found = [int(n) for page in pages for n in FOOTNOTE_START.findall(page.markdown)]
    if sorted(found) == list(expected.footnotes):
        return []
    return [f"footnotes {sorted(found)}, expected {list(expected.footnotes)}"]


def table_headers(pages: Sequence[PageMarkdown], expected: Expected) -> list[str]:
    """Each table starts with one header row, group headers joined into it."""
    problems = []
    header_cells: dict[int, set[str]] = {}
    for page in pages:
        lines = page.markdown.splitlines()
        for index, line in enumerate(lines):
            starts_table = line.startswith("|") and not (
                index and lines[index - 1].startswith("|")
            )
            if not starts_table:
                continue
            if index + 1 == len(lines) or not TABLE_SEPARATOR.match(lines[index + 1]):
                problems.append(f"p{page.page_number}: no header row {line[:40]!r}")
                continue
            cells = {cell.strip() for cell in line.strip().strip("|").split("|")}
            header_cells.setdefault(page.page_number, set()).update(cells)
    problems += [
        f"p{number}: no header column {column!r}"
        for number, column in expected.table_columns
        if column not in header_cells.get(number, set())
    ]
    return problems


def picture_text(pages: Sequence[PageMarkdown], expected: Expected) -> list[str]:
    """Text printed on images is plain text, not inside HTML comments."""
    problems = [
        f"p{page.page_number}: HTML comment"
        for page in pages
        if "<!--" in page.markdown
    ]
    return problems + _missing(pages, expected.picture_text)


def page_furniture(pages: Sequence[PageMarkdown], expected: Expected) -> list[str]:
    """No copyright or back-cover lines."""
    return [
        f"p{page.page_number}: furniture {text!r}"
        for page in pages
        for text in FURNITURE
        if text in page.markdown
    ]


def source_values(pages: Sequence[PageMarkdown], expected: Expected) -> list[str]:
    """Values, symbols and typos stay exactly as printed."""
    return _missing(pages, expected.values)


def control_characters(pages: Sequence[PageMarkdown], expected: Expected) -> list[str]:
    """No control characters other than newline and tab."""
    return [
        f"p{page.page_number}: control character U+{ord(char):04X}"
        for page in pages
        for char in sorted(set(page.markdown))
        if unicodedata.category(char) == "Cc" and char not in "\n\t"
    ]


def ocr_flags(pages: Sequence[PageMarkdown], expected: Expected) -> list[str]:
    """Every page is present in order, flagged when it was read with OCR."""
    found = [(page.page_number, page.ocr) for page in pages]
    wanted = [
        (number, number in expected.ocr_pages)
        for number in range(1, expected.page_count + 1)
    ]
    return [] if found == wanted else [f"pages {found}, expected {wanted}"]


Check = Callable[[Sequence[PageMarkdown], Expected], list[str]]
CHECKS: tuple[Check, ...] = (
    marker_form,
    body_markers,
    table_heading_caption_markers,
    footnote_items,
    table_headers,
    picture_text,
    page_furniture,
    source_values,
    control_characters,
    ocr_flags,
)

PYMUPDF4LLM_REPAIRS = "pymupdf4llm repairs are built when it becomes a swap target"
KNOWN_GAPS: dict[tuple[str, Check], str] = {
    ("docling", table_heading_caption_markers): (
        "superscript detection skips tables, headings and captions"
    ),
    **{
        ("pymupdf4llm", check): PYMUPDF4LLM_REPAIRS
        for check in (
            marker_form,
            body_markers,
            table_heading_caption_markers,
            footnote_items,
            table_headers,
            picture_text,
            page_furniture,
        )
    },
    ("pymupdf4llm", source_values): (
        "keeps line breaks inside table cells as <br>: '17822, 17234,<br>17791, 18148'"
    ),
}


def contract_cases() -> list[ParameterSet]:
    """One case per registered converter and check, known gaps marked."""
    cases = []
    for name in CONVERTERS:
        for check in CHECKS:
            gap = KNOWN_GAPS.get((name, check))
            marks = [pytest.mark.xfail(reason=gap, strict=True)] if gap else []
            cases.append(
                pytest.param(name, check, marks=marks, id=f"{name}-{check.__name__}")
            )
    return cases


@cache
def normalized(converter_name: str, source: str) -> list[PageMarkdown]:
    """Convert one answer-key PDF once per converter."""
    return convert_normalized(CONVERTERS[converter_name], DOCS / source)


def test_answer_key_lists_every_pdf() -> None:
    assert set(ANSWER_KEY) == {path.name for path in DOCS.glob("*.pdf")}


@pytest.mark.slow
@pytest.mark.parametrize(("converter_name", "check"), contract_cases())
def test_converter_meets_contract(converter_name: str, check: Check) -> None:
    problems = [
        f"{source} {problem}"
        for source, expected in ANSWER_KEY.items()
        for problem in check(normalized(converter_name, source), expected)
    ]
    assert problems == []


# A short page that meets every rule, cut from Docling's Impervia output.
GOOD_PAGE = PageMarkdown(
    page_number=1,
    markdown="""-  73x more impact resistant<sup>2</sup>

| Window Styles | Max. Width | Performance Values - U-Factor |
|---|---|---|
| Vent Casement | 37-1/2"<sup>8</sup> | 0.20-0.48 |

Brown

Tested to extremes from -40ºF to 180ºF.

- <sup>2</sup> Impact testing performance based on testing 10 samples.
- <sup>8</sup> Vent casement with impact glass max width is 35-1/2".""",
    ocr=False,
)
GOOD_EXPECTED = Expected(
    page_count=1,
    footnotes=(2, 8),
    body_markers=((1, "resistant<sup>2</sup>"),),
    table_heading_caption_markers=((1, '37-1/2"<sup>8</sup>'),),
    table_columns=((1, "Performance Values - U-Factor"),),
    picture_text=((1, "Brown"),),
    values=((1, "-40ºF"),),
)


def _edit(old: str, new: str) -> Callable[[PageMarkdown], PageMarkdown]:
    return lambda page: replace(page, markdown=page.markdown.replace(old, new))


@pytest.mark.parametrize("check", CHECKS, ids=lambda check: check.__name__)
def test_good_page_meets_every_rule(check: Check) -> None:
    assert check([GOOD_PAGE], GOOD_EXPECTED) == []


# Each break is a real failure seen in pymupdf4llm or Docling output.
@pytest.mark.parametrize(
    ("check", "break_page"),
    [
        (marker_form, _edit("Brown", "Brown<sup>™</sup>")),
        (marker_form, _edit("resistant<sup>2</sup>", "resistant<sup>**2**</sup>")),
        (marker_form, _edit("resistant<sup>2</sup>", "resistant <sup>2</sup>")),
        (body_markers, _edit("resistant<sup>2</sup>", "resistant 2")),
        (table_heading_caption_markers, _edit('37-1/2"<sup>8</sup>', '37-1/2" 8')),
        (footnote_items, _edit("- <sup>8</sup>", "> 8")),
        (footnote_items, _edit("samples.\n- <sup>8</sup>", "samples. <sup>8</sup>")),
        (table_headers, _edit("Performance Values - U-Factor", "U-Factor")),
        (table_headers, _edit("|---|---|---|\n", "")),
        (picture_text, _edit("Brown", "<!-- Start of picture text -->Brown")),
        (page_furniture, _edit("Brown", "Brown\n\n© 2025 Pella Corporation.")),
        (page_furniture, _edit("Brown", "Brown\n\nSee back cover for disclosures.")),
        (source_values, _edit("-40ºF", "-40°F")),
        (control_characters, _edit("- <sup>8</sup> ", "- <sup>8</sup> \x07")),
        (ocr_flags, lambda page: replace(page, ocr=True)),
        (ocr_flags, lambda page: replace(page, page_number=2)),
    ],
    ids=lambda value: getattr(value, "__name__", ""),
)
def test_broken_page_fails_its_check(
    check: Check, break_page: Callable[[PageMarkdown], PageMarkdown]
) -> None:
    assert check([break_page(GOOD_PAGE)], GOOD_EXPECTED) != []
