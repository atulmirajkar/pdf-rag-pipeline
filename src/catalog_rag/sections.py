"""A page body split into sections, each with its units of body text and its tables.

A section runs from one heading to the next, and its heading goes into the
context prefix of every chunk built from it, so a paragraph such as
"The patented Easy-Slide Operator simply slides to open" is embedded under
"Revolutionary hardware".
A unit is one paragraph or one list item: chunking packs consecutive units of a
section into chunks and cuts only between units, or inside a unit too long
alone.
Tables are kept apart, because each of their rows becomes a chunk of its own.
Footnotes are no longer in the body: footnote linking blanked their lines.
"""

from dataclasses import dataclass

from markdown_it import MarkdownIt

# Tables are the only extension needed, every other block is body text.
_MARKDOWN = MarkdownIt("commonmark").enable("table")

# A page's first line of at most this many words, with no sentence end, is a
# heading Docling did not mark: `BIFOLD PATIO DOOR`, `Design Data`.
# Measured over the 56 page starts without a heading: 30 short lines, of which
# about 25 are titles; table rows, sentences and page numbers are not.
TITLE_MAX_WORDS = 8
_SENTENCE_ENDS = (".", "!", "?")


@dataclass(frozen=True, slots=True)
class Section:
    """A heading with the units of body text and the tables under it.

    Attributes:
        heading: The heading text without its `##`, or None for body text
            before a page's first heading, such as the spec table that opens
            Defender p2.
        units: Paragraphs and list items in reading order, link tokens kept.
            Empty for a heading followed directly by another heading, such as
            Defender p2 `## Grilles` before `## Window Hardware`.
        tables: The markdown of each table in the section, in reading order.
    """

    heading: str | None
    units: tuple[str, ...]
    tables: tuple[str, ...]


def split_sections(body: str) -> tuple[Section, ...]:
    r"""Split a page body into sections of units and tables.

    Args:
        body: The page text after footnote linking.

    Returns:
        The sections in reading order; none for an empty page.

    Example:
        >>> sections = split_sections(
        ...     "## Revolutionary hardware\n\n"
        ...     "The patented Easy-Slide Operator simply slides to open.\n\n"
        ...     "- 73x more impact resistant\n- Proven performance"
        ... )
        >>> [section.heading for section in sections]
        ['Revolutionary hardware']
        >>> sections[0].units[1:]
        ('- 73x more impact resistant', '- Proven performance')
    """
    lines: list[str] = body.split("\n")
    sections: list[Section] = []
    heading: str | None = None
    units: list[str] = []
    tables: list[str] = []
    tokens = _MARKDOWN.parse(body)
    for position, token in enumerate(tokens):
        # Only top-level blocks and the items of top-level lists are walked.
        is_item = token.type == "list_item_open" and token.level == 1
        if token.map is None or (token.level != 0 and not is_item):
            continue
        source = "\n".join(lines[token.map[0] : token.map[1]]).strip()
        match token.type:
            case "heading_open":
                # A heading closes the section before it, unless that one is
                # still empty, as before a page's first heading.
                if heading is not None or units or tables:
                    sections.append(Section(heading, tuple(units), tuple(tables)))
                heading = tokens[position + 1].content
                units, tables = [], []
            case "table_open":
                tables.append(source)
            case "bullet_list_open" | "ordered_list_open":
                # Each of its items is a unit of its own.
                continue
            case "paragraph_open" if (
                not sections
                and heading is None
                and not (units or tables)
                and _is_title(source)
            ):
                # The page's first block, a title Docling did not mark.
                heading = source
            case _:
                units.append(source)
    if heading is not None or units or tables:
        sections.append(Section(heading, tuple(units), tuple(tables)))
    return tuple(sections)


def _is_title(text: str) -> bool:
    """Tell whether a page's first paragraph reads as a heading.

    Args:
        text: The paragraph.

    Returns:
        True for a short line without a sentence end that is not a page number.

    Example:
        >>> [_is_title(text) for text in ["Design Data", "26", "Add privacy."]]
        [True, False, False]
    """
    return (
        len(text.split()) <= TITLE_MAX_WORDS
        and not text.endswith(_SENTENCE_ENDS)
        and not text.replace(" ", "").isdigit()
    )
