"""Footnote markers and footnotes, read from the normalized markdown.

Every converter's output follows the same contract, so this works the same for
all of them.

Is a line a footnote? Checked per line of a page, first match wins:

1. It starts with `<sup>n</sup>`, as a paragraph or a list item:
   footnote n, `- <sup>2</sup> Impact testing performance based on testing`.
   If a higher `<sup>m</sup>` follows a sentence end inside it, footnote m
   starts there, because some sheets run two footnotes into one line.
2. It starts with a plain number n followed by a capitalized word or a digit,
   and a marker in the same file refers to n: footnote n,
   `- 1 Some Pella products may not meet ENERGY STAR guidelines`.
   Unreferenced, or followed by an uppercase label such as
   `4 PANEL DOOR OXXO` or by `1. Remove the sash`, it is body text.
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
"""

import re
from collections.abc import Collection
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


def remove_markers(text: str, numbers: Collection[int]) -> str:
    """Remove the given footnote numbers from the text's markers.

    Numbers not given stay in place, so a marker whose footnote is not found
    is kept in the text rather than silently dropped.

    Args:
        text: Normalized markdown.
        numbers: The footnote numbers to remove, such as the resolved ones.

    Returns:
        The text without those numbers, a marker left empty is removed whole.

    Example:
        >>> remove_markers("Fibrex<sup>2, 6, 7</sup> Pella", {2, 7})
        'Fibrex<sup>6</sup> Pella'
    """

    def keep_unremoved(match: re.Match[str]) -> str:
        if _is_exponent(match):
            return match[0]
        marked = _numbers(match[1])
        kept = [str(n) for n in marked if n not in numbers]
        if len(kept) == len(marked):
            return match[0]
        return f"<sup>{', '.join(kept)}</sup>" if kept else ""

    return _MARKER.sub(keep_unremoved, text)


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
    """One footnote: its number and its text without the number."""

    number: int
    text: str


@dataclass(frozen=True, slots=True)
class PageWithFootnotes:
    """A page split into its footnotes, in page order, and its body without them."""

    footnotes: tuple[Footnote, ...]
    body: str


def extract_footnotes(
    markdown: str, referenced: Collection[int] = ()
) -> PageWithFootnotes:
    r"""Separate a page's footnotes from its body.

    A line starting with `<sup>n</sup>` is footnote n.
    A line starting with a plain number is footnote n only when a marker in the
    same file refers to n, because some sheets lose the superscript on the
    footnote's own number, while a plain number can also start a label or step.

    Args:
        markdown: One page's normalized markdown.
        referenced: The footnote numbers the file's markers refer to, from
            `find_markers` over all its pages.

    Returns:
        The footnotes in page order and the page without their lines.

    Example:
        >>> page = "Types<sup>3</sup>\n- <sup>3</sup> Annealed glass available."
        >>> extract_footnotes(page).footnotes
        (Footnote(number=3, text='Annealed glass available.'),)
    """
    footnotes: list[Footnote] = []
    body: list[str] = []
    for line in markdown.splitlines(keepends=True):
        text = line.rstrip("\n")
        if match := _SUPERSCRIPT_START.match(text):
            footnotes += _split_run_on(int(match[1]), match[2])
        elif (match := _PLAIN_START.match(text)) and int(match[1]) in referenced:
            footnotes.append(Footnote(number=int(match[1]), text=match[2].strip()))
        else:
            body.append(line)
    return PageWithFootnotes(footnotes=tuple(footnotes), body="".join(body))


def _split_run_on(number: int, text: str) -> list[Footnote]:
    footnotes = []
    start = 0
    for match in _RUN_ON_START.finditer(text):
        if int(match[1]) <= number:
            continue
        footnote_text = text[start : match.start()].strip()
        footnotes.append(Footnote(number=number, text=footnote_text))
        number, start = int(match[1]), match.end()
    footnotes.append(Footnote(number=number, text=text[start:].strip()))
    return footnotes
