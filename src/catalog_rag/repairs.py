"""Shared repairs that converters call from their clean and post_process steps.

Each repair is a small pure function on one page's markdown, so a fix that two
converters need is written once.
"""

import re

# Control characters, the Unicode Cc category, without tab and newline.
_CONTROL = "[\x00-\x08\x0b-\x1f\x7f-\x9f]"
# Controls in place of a bullet, at a line start or after whitespace, go with
# the spaces after them, so `- \x07 \x0773x` keeps a single space.
_CONTROL_AFTER_SPACE = re.compile(rf"(?:^|(?<=\s))(?:{_CONTROL} *)+", re.MULTILINE)
_CONTROL_ANYWHERE = re.compile(_CONTROL)
# Four or more dots, optionally spaced, or two or more ellipsis characters.
_DOT_LEADER = re.compile(r"[ \t]*(?:(?:\.[ \t]?){4,}|…{2,})[ \t]*")
_BACK_COVER_LINE = re.compile(
    r"^.*see back cover for disclosures.*\n?", re.MULTILINE | re.IGNORECASE
)
# A capitalized word, a hyphen, a space and another capitalized word.
_SPLIT_COMPOUND = re.compile(r"\b([A-Z][a-z]+)- (?=[A-Z][a-z])")


def remove_control_characters(markdown: str) -> str:
    r"""Remove control characters other than newline and tab.

    Docling writes bell characters before list items, headings and footnote
    text, such as `- <sup>2</sup> \x07Impact testing` on Impervia page 3, and
    some manuals' bullet glyphs as U+0083.
    They carry no content.

    Args:
        markdown: One page's markdown.

    Returns:
        The markdown without them, everything else unchanged.

    Example:
        >>> remove_control_characters("- \x07 \x0773x more impact resistant")
        '- 73x more impact resistant'
    """
    return _CONTROL_ANYWHERE.sub("", _CONTROL_AFTER_SPACE.sub("", markdown))


def collapse_dot_leaders(markdown: str) -> str:
    """Replace the dot leaders of a table of contents with one space.

    The leaders carry no content and cost a token per few dots, a manual's
    contents line has over a hundred.

    Args:
        markdown: One page's markdown.

    Returns:
        The markdown with each leader run replaced by a space.

    Example:
        >>> collapse_dot_leaders("| Features and Options..........SH-3 |")
        '| Features and Options SH-3 |'
    """
    return _DOT_LEADER.sub(" ", markdown)


def remove_back_cover_lines(markdown: str) -> str:
    """Remove "See back cover for disclosures" lines, page furniture.

    Docling leaves them out on the answer key, but not on every spec sheet.

    Args:
        markdown: One page's markdown.

    Returns:
        The markdown without those lines.
    """
    return _BACK_COVER_LINE.sub("", markdown)


def rejoin_split_compounds(markdown: str) -> str:
    """Rejoin a compound that a line break split after its hyphen.

    A table cell printed as `Double-` above `Hung` comes out as `Double- Hung`.
    Both parts must be capitalized words, so suspended hyphens such as
    `dual- or triple-pane` stay as printed.

    Args:
        markdown: One page's markdown.

    Returns:
        The markdown with those compounds rejoined.

    Example:
        >>> rejoin_split_compounds("| Double- Hung | 17.875 |")
        '| Double-Hung | 17.875 |'
    """
    return _SPLIT_COMPOUND.sub(r"\1-", markdown)
