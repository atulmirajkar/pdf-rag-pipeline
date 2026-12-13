"""Footnote markers and footnotes, read from the normalized markdown.

Every converter's output follows the same contract, so this works the same for
all of them.

Is a line a footnote? Checked per line of a page, first match wins:

1. It starts with `<sup>n</sup>`, as a paragraph or a list item:
   footnote n, `- <sup>2</sup> Impact testing performance based on testing`.
   If a higher `<sup>m</sup>` follows a sentence end inside it, footnote m
   starts there, because some sheets run two footnotes into one line.
2. It starts with a plain number n followed by a capitalized word or a digit,
   `- 1 Some Pella products may not meet ENERGY STAR guidelines`: footnote n
   only if a marker links to it. Some sheets lose the superscript on the
   footnote's own number, but drawing labels such as `4 9/16"` share the
   shape, and no marker links to them, so they stay body text.
   `4 PANEL DOOR OXXO` and `1. Remove the sash` never have the shape.
3. Anything else is body text.

Is a `<sup>` in the text a marker? Checked in order, first match wins:

1. It holds anything but a number or a number list, such as `<sup>*</sup>`
   or `<sup>250 ENC</sup>`: not a marker.
2. It starts a line or follows a space: not a marker, because it is a
   footnote's own number or a detached exponent, `5.7 ft <sup>2</sup>`.
3. It holds 2 or 3 right after a unit (ft, mm, cm, m, in): an exponent,
   `40 ft<sup>2</sup>`, not a marker.
4. Otherwise it is a marker for each number it holds,
   `73x more impact resistant<sup>2</sup>`, `Fibrex<sup>2, 6, 7</sup>`.

A plain digit after a value, such as `37-1/2" 8`, is never a marker, because it
cannot be told apart from part of the value.

Which footnote does a marker link to? Among the footnotes with its number in
the same file, checked in order, first match wins:

1. The same page, the nearest one below the marker. Some pages hold one series
   per column, ProDealer p21 has two footnotes 2, and each column's markers
   sit above their own series.
2. The same page, the nearest one above the marker, because Docling often
   writes a page's footnotes before its body, as on Defender p1.
3. The next page, then the one after, top of the page first, as Impervia p1's
   `73x more impact resistant<sup>2</sup>` and footnote 2 on p3.
4. The previous page, then the one before, bottom of the page first, as
   Defender p2's `Types<sup>3</sup>` and footnote 3 on p1.
5. Otherwise the marker stays as it is, so a false detection never removes a
   digit from a value.

A linked marker is rewritten into a link token, `<sup data-fn="3:1">2</sup>`:
the marker's number, and the page and index of its footnote, the index being
the footnote's position on its page and so its footnote chunk index.
The token stays a `<sup>` tag, so markdown parsing keeps it inline in its
sentence or table cell until chunking reads it with `read_footnote_links`.
"""

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

# Right after a non-space character: a footnote's own leading `<sup>2</sup>`
# and exponents such as `5.7 ft <sup>2</sup>` are not markers.
_MARKER = re.compile(r"(?<=\S)<sup>(\d+(?:,\s*\d+)*)</sup>")
# A unit just before a superscript 2 or 3, as in the manuals' `40 ft<sup>2</sup>`.
_UNIT_BEFORE = re.compile(r"(?<![A-Za-z])(?:ft|mm|cm|m|in)$", re.IGNORECASE)


def _numbers(marker_text: str) -> list[int]:
    return [int(number) for number in marker_text.split(",")]


def _is_exponent(match: re.Match[str]) -> bool:
    # Squared or cubed after a unit is an area or a volume, removing it would
    # turn `40 ft<sup>2</sup>` into `40 ft`.
    return match[1] in ("2", "3") and bool(
        _UNIT_BEFORE.search(match.string, 0, match.start())
    )


def find_markers(text: str) -> tuple[int, ...]:
    """Return the footnote numbers the text refers to, in order, each once.

    A plain digit after a value, such as `37-1/2" 8`, is never read as a
    marker, because it cannot be told apart from part of the value.
    Neither is a superscript 2 or 3 after a unit, such as `40 ft<sup>2</sup>`.

    Args:
        text: Normalized markdown, such as one chunk's text.

    Returns:
        The referenced footnote numbers.

    Example:
        >>> find_markers("Fibrex<sup>2, 6, 7</sup> Pella Impervia products")
        (2, 6, 7)
    """
    numbers = (
        number
        for match in _MARKER.finditer(text)
        if not _is_exponent(match)
        for number in _numbers(match[1])
    )
    return tuple(dict.fromkeys(numbers))


# A footnote line, a paragraph or a list item, starting with its number.
_SUPERSCRIPT_START = re.compile(r"^(?:- )?<sup>(\d+)</sup>\s+(.*)$")
# The same with a plain number, as Docling writes some sheets and OCR reads
# every outlined one: `- 1 Some Pella products may not meet ENERGY STAR`.
# A capitalized word or a digit follows, so `4 PANEL DOOR OXXO` is no footnote.
_PLAIN_START = re.compile(r"^(?:- )?(\d{1,2}) ((?:[A-Z][a-z]|\d).*)$")
# A second footnote run into the first: after a sentence end, a higher number.
_RUN_ON_START = re.compile(r"(?<=[.!?])\s+<sup>(\d+)</sup>\s+")


@dataclass(frozen=True, slots=True)
class Footnote:
    """One footnote: its number, its text without the number, and its line.

    The line is 0-based on the page, so it can be compared with a marker's line.
    A plain footnote has its number as plain text, `- 1 Some Pella products`,
    instead of `<sup>1</sup>`, and is only a footnote when a marker links to it.
    """

    number: int
    text: str
    line: int
    plain: bool


@dataclass(frozen=True, slots=True)
class PageWithFootnotes:
    """A page split into its footnotes, in page order, and its body.

    The body is the page with its footnote lines left blank, so every body line
    is on the same line as on the page, and linked markers as link tokens.
    """

    footnotes: tuple[Footnote, ...]
    body: str


def find_footnotes(markdown: str) -> tuple[Footnote, ...]:
    r"""Find the lines of a page that may be footnotes, in page order.

    A line starting with `<sup>n</sup>` is footnote n.
    A line starting with a plain number is a plain footnote: `link_footnotes`
    keeps it only if a marker links to it, because drawing labels such as
    `4 9/16"` have the same shape.

    Args:
        markdown: One page's normalized markdown.

    Returns:
        The page's footnotes and plain footnotes, in page order.

    Example:
        >>> find_footnotes("Types<sup>3</sup>\n- <sup>3</sup> Annealed glass.")
        (Footnote(number=3, text='Annealed glass.', line=1, plain=False),)
    """
    footnotes: list[Footnote] = []
    for line_number, line in enumerate(markdown.split("\n")):
        if match := _SUPERSCRIPT_START.match(line):
            footnotes += _split_run_on(int(match[1]), match[2], line_number)
        elif match := _PLAIN_START.match(line):
            text = match[2].strip()
            footnotes.append(Footnote(int(match[1]), text, line_number, plain=True))
    return tuple(footnotes)


def _split_run_on(number: int, text: str, line: int) -> list[Footnote]:
    footnotes = []
    start = 0
    for match in _RUN_ON_START.finditer(text):
        if int(match[1]) <= number:
            continue
        footnote_text = text[start : match.start()].strip()
        footnotes.append(Footnote(number, footnote_text, line, plain=False))
        number, start = int(match[1]), match.end()
    footnotes.append(Footnote(number, text[start:].strip(), line, plain=False))
    return footnotes


# How far a marker looks for its footnote on other pages, ahead and back.
# Every measured link is within 2 pages, a farther footnote with the same
# number is more likely another series than the right one.
PAGE_REACH = 2

_LINK = re.compile(r'<sup data-fn="(\d+):(\d+)">(\d+)</sup>')


@dataclass(frozen=True, slots=True)
class FootnoteLink:
    """A marker's link to a footnote: the marker's number, the footnote's place.

    The index is the footnote's position among its page's footnotes, which is
    also its footnote chunk index.
    """

    number: int
    page_number: int
    index: int


@dataclass(frozen=True, slots=True)
class LinkedText:
    """Text with its link tokens removed, and the links they held, in order."""

    text: str
    links: tuple[FootnoteLink, ...]


# A footnote found on a page: the page number and the footnote.
type _Placed = tuple[int, Footnote]
# A line of a document: the page number and the 0-based line on the page.
type _LinePosition = tuple[int, int]
# The footnote each marker number on one line links to, None when none is found.
type _LineTargets = dict[int, _Placed | None]


def link_footnotes(markdown_by_page: Mapping[int, str]) -> dict[int, PageWithFootnotes]:
    r"""Split a document's pages into footnotes and bodies with linked markers.

    Every marker links to the nearest footnote with its number, `<sup>` and
    plain footnotes alike: on the same page below the marker, then above it,
    then up to two pages ahead, then up to two pages back. A plain footnote no
    marker links to stays body text. A marker that finds none stays as it is.

    Args:
        markdown_by_page: One document's normalized markdown by page number.

    Returns:
        Each page's footnotes and its body with linked markers as link tokens.

    Example:
        >>> pages = link_footnotes({
        ...     1: "- 73x more impact resistant<sup>2</sup>",
        ...     3: "- 1 Fiberglass strength.\n- 2 Impact testing.",
        ... })
        >>> pages[1].body
        '- 73x more impact resistant<sup data-fn="3:0">2</sup>'
        >>> [footnote.text for footnote in pages[3].footnotes]
        ['Impact testing.']
    """
    # Step 1: every page's lines, and the lines that may be footnotes.
    # For Impervia: found[3] holds footnotes 1 to 19.
    lines: dict[int, list[str]] = {
        page: markdown.split("\n") for page, markdown in markdown_by_page.items()
    }
    found: dict[int, tuple[Footnote, ...]] = {
        page: find_footnotes(markdown) for page, markdown in markdown_by_page.items()
    }

    # Step 2: resolve targets across the document before keeping or indexing
    # any candidate footnote.
    targets: dict[_LinePosition, _LineTargets] = _find_targets(lines, found)
    # Step 3: keep every superscript footnote, and a plain one only when a
    # marker links to it, so a drawing label such as `4 9/16"` stays body text.
    # For Impervia all 19 footnotes are superscript and kept. On ProDealer p15
    # the plain `4 Impact testing … ASTM D256` is kept, because
    # `100x more impact resistant than Fibrex.<sup>4</sup>` links to it.
    linked: set[_Placed] = {
        target
        for line_targets in targets.values()
        for target in line_targets.values()
        if target
    }
    # Kept footnotes by page, in the order used to assign chunk indexes.
    kept_footnotes: dict[int, tuple[Footnote, ...]] = {}
    for page, footnotes in found.items():
        page_footnotes: list[Footnote] = []
        for footnote in footnotes:
            if not footnote.plain or (page, footnote) in linked:
                page_footnotes.append(footnote)
        kept_footnotes[page] = tuple(page_footnotes)
    # Step 4: number the kept footnotes per page, the index a link token and
    # the footnote's chunk id use.
    # For Impervia: footnote 2 is the second kept footnote on p3, index 1, so
    # its chunk is `impervia-spec-sheet-pros.pdf::p3::footnote::1`.
    indexes: dict[_Placed, int] = {
        (page, footnote): index
        for page, footnotes in kept_footnotes.items()
        for index, footnote in enumerate(footnotes)
    }
    # Step 5: render the page bodies using the retained footnotes and indexes.
    pages: dict[int, PageWithFootnotes] = {}
    for page, page_lines in lines.items():
        footnotes_on_page = kept_footnotes[page]
        body = _render_page_body(page, page_lines, footnotes_on_page, targets, indexes)
        pages[page] = PageWithFootnotes(footnotes=footnotes_on_page, body=body)
    return pages


def _find_targets(
    lines: Mapping[int, Sequence[str]],
    found: Mapping[int, Sequence[Footnote]],
) -> dict[_LinePosition, _LineTargets]:
    """Resolve markers against the footnotes found on all pages.

    Returns:
        A map keyed by (page number, zero-based line index) of each line
        with reference markers. Its inner keys are the printed marker numbers.
        Each value is (destination page number, Footnote), or None if the
        marker has no match. A number repeated on the same line has one entry.

    Example:
        >>> lines = {
        ...     1: ["Sizes", "Claim<sup>2, 9</sup>"],
        ...     3: ["<sup>2</sup> Impact testing."],
        ... }
        >>> found = {1: (), 3: find_footnotes(lines[3][0])}
        >>> targets = _find_targets(lines, found)
        >>> list(targets)
        [(1, 1)]
        >>> targets[1, 1][2]
        (3, Footnote(number=2, text='Impact testing.', line=0, plain=False))
        >>> targets[1, 1][9] is None
        True
    """
    targets: dict[_LinePosition, _LineTargets] = {}
    for page, page_lines in lines.items():
        footnote_lines = {footnote.line for footnote in found[page]}
        for line_number, line in enumerate(page_lines):
            # A candidate footnote line is never used as a reference.
            if line_number in footnote_lines:
                continue
            numbers = find_markers(line)
            if numbers:
                targets[page, line_number] = {
                    number: _nearest(number, page, line_number, found)
                    for number in numbers
                }
    return targets


def _render_page_body(
    page: int,
    lines: Sequence[str],
    kept_footnotes: Sequence[Footnote],
    targets: Mapping[_LinePosition, _LineTargets],
    indexes: Mapping[_Placed, int],
) -> str:
    r"""Render a page body without changing its line positions.

    Args:
        page: Source page number for looking up its marker lines.
        lines: Original lines with blank lines included.
        kept_footnotes: Footnotes emitted separately from this page.
        targets: Marker targets grouped by source page and line.
        indexes: The zero-based positions of the retained footnotes.

    Returns:
        The page body with retained footnote lines blanked, linked markers
        rewritten and all other lines copied as they were.

    Example:
        >>> note = Footnote(2, "Impact testing.", line=1, plain=False)
        >>> lines = ["Product details", "<sup>2</sup> Impact testing.", ""]
        >>> _render_page_body(3, lines, (note,), {}, {}).split("\n")
        ['Product details', '', '']
    """
    kept_footnote_lines = {footnote.line for footnote in kept_footnotes}
    body: list[str] = []
    for line_number, line in enumerate(lines):
        if line_number in kept_footnote_lines:
            body.append("")
        elif (line_targets := targets.get((page, line_number))) is not None:
            body.append(_link_line(line, line_targets, indexes))
        else:
            body.append(line)
    return "\n".join(body)


def _link_line(
    line: str,
    targets: _LineTargets,
    indexes: Mapping[_Placed, int],
) -> str:
    """Rewrite the markers of one body line into link tokens.

    Args:
        line: One body line, such as `Andersen Fibrex<sup>2, 6, 7</sup> Pella`.
        targets: The footnote each marker number on this line links to, None
            when it links to none, decided once for the whole document.
        indexes: Each kept footnote's position among its page's kept
            footnotes, the index a link token points at.

    Returns:
        The line with every linked number as its own link token. A number
        without a footnote stays a plain `<sup>`, and a marker none of whose
        numbers is linked keeps its exact spelling.

    Example:
        >>> footnote_2 = Footnote(2, "Impact testing.", line=0, plain=False)
        >>> _link_line(
        ...     "Fibrex<sup>2, 6</sup> Pella",
        ...     targets={2: (3, footnote_2), 6: None},
        ...     indexes={(3, footnote_2): 1},
        ... )
        'Fibrex<sup data-fn="3:1">2</sup><sup>6</sup> Pella'
    """

    def link_marker(match: re.Match[str]) -> str:
        # `40 ft<sup>2</sup>` is square feet, not a marker, keep it as it is.
        if _is_exponent(match):
            return match[0]
        # `<sup>2, 6, 7</sup>` holds three markers, 2, 6 and 7.
        numbers: list[int] = _numbers(match[1])
        # None found a footnote: keep the marker exactly as written, so a
        # misread digit is never changed, `Fin<sup>3,4</sup>` stays.
        if not any(targets[number] for number in numbers):
            return match[0]
        # Otherwise one tag per number, a token for each linked number and a
        # plain `<sup>` for each other one.
        return "".join(
            _link_token(number, targets[number], indexes) for number in numbers
        )

    return _MARKER.sub(link_marker, line)


def _nearest(
    number: int,
    page: int,
    line_number: int,
    found: Mapping[int, Sequence[Footnote]],
) -> _Placed | None:
    """Find the footnote a marker links to, the nearest one with its number.

    The search tries these places in order, and the first one holding a
    footnote with the marker's number wins:

    1. The same page, below the marker, nearest first. On ProDealer p21 each
       column's markers sit above that column's own series of footnotes.
    2. The same page, above the marker, nearest first. Docling writes Defender
       p1's footnotes before its body.
    3. The next page, then the one after, top of the page first. Impervia p1's
       `73x more impact resistant<sup>2</sup>` links footnote 2 on p3.
    4. The previous page, then the one before, bottom of the page first.
       Defender p2's `Types<sup>3</sup>` links footnote 3 on p1.

    Args:
        number: The marker's number, 2 for `resistant<sup>2</sup>`.
        page: The page the marker is on.
        line_number: The 0-based line the marker is on, within its page.
        found: Every page's possible footnotes, superscript and plain, from
            `find_footnotes`, by page number.

    Returns:
        The page and the footnote, or None when no page within reach holds a
        footnote with that number.

    Example:
        >>> found = {1: (), 3: find_footnotes("- <sup>2</sup> Impact testing.")}
        >>> _nearest(2, page=1, line_number=8, found=found)
        (3, Footnote(number=2, text='Impact testing.', line=0, plain=False))
    """

    def with_number(on_page: int) -> list[_Placed]:
        # The footnotes of one page that carry the marker's number, top to
        # bottom; a page outside the document has none.
        footnotes: Sequence[Footnote] = found.get(on_page, ())
        return [(on_page, f) for f in footnotes if f.number == number]

    same_page: list[_Placed] = with_number(page)
    below: list[_Placed] = [c for c in same_page if c[1].line > line_number]
    above: list[_Placed] = [c for c in reversed(same_page) if c[1].line < line_number]
    ahead: list[list[_Placed]] = [
        with_number(page + distance) for distance in range(1, PAGE_REACH + 1)
    ]
    back: list[list[_Placed]] = [
        list(reversed(with_number(page - distance)))
        for distance in range(1, PAGE_REACH + 1)
    ]
    for candidates in [below, above, *ahead, *back]:
        if candidates:
            return candidates[0]
    return None


def _link_token(
    number: int, target: _Placed | None, indexes: Mapping[_Placed, int]
) -> str:
    if target is None:
        return f"<sup>{number}</sup>"
    return f'<sup data-fn="{target[0]}:{indexes[target]}">{number}</sup>'


def read_footnote_links(text: str) -> LinkedText:
    """Take the link tokens out of a chunk's text.

    Args:
        text: Text from a body written by `link_footnotes`, such as one chunk.

    Returns:
        The text without link tokens, unlinked markers kept, and each link once.

    Example:
        >>> read_footnote_links('Fibrex<sup data-fn="3:1">2</sup><sup>6</sup>')
        LinkedText(text='Fibrex<sup>6</sup>', links=(FootnoteLink(number=2, \
page_number=3, index=1),))
    """
    links: Iterator[FootnoteLink] = (
        FootnoteLink(
            number=int(match[3]), page_number=int(match[1]), index=int(match[2])
        )
        for match in _LINK.finditer(text)
    )
    return LinkedText(text=_LINK.sub("", text), links=tuple(dict.fromkeys(links)))
