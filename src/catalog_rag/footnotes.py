"""Footnote markers and footnotes, read from the normalized markdown.

Every converter's output follows the same contract, so this works the same for
all of them: a marker is a `<sup>` holding a number or a number list right
after the text it qualifies, such as `73x more impact resistant<sup>2</sup>`.
"""

import re
from collections.abc import Collection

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
