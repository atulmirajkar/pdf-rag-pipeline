"""Turning cleaned markdown pages into chunks."""

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Literal

from catalog_rag.convert import ID_SEPARATOR
from catalog_rag.sections import Section
from catalog_rag.tokens import ChunkLimits, TokenCounter, chunk_limits

ChunkKind = Literal["body", "table_row", "footnote", "table"]

# File names separate words with hyphens and underscores, sometimes several in a
# row, and the model reads the title better as plain words.
_TITLE_SEPARATORS = re.compile(r"[-_]+")

# Units of a body text stay separate paragraphs, as they were on the page.
_UNIT_SEPARATOR = "\n\n"
# Merged sections keep every heading in the context prefix. Measured over the
# 358 merges of the answer key and the extra corpus: the longest prefix is 57
# tokens, with six headings on the Vista hinged door manual p22.
_HEADING_SEPARATOR = " / "


def chunk_id(source: str, page: int, kind: ChunkKind, index: int) -> str:
    """Build the stable chunk id used as the database primary key.

    Ids are position-based, so the same input gives the same ids on every run,
    which upserts and the links between chunks rely on.

    Args:
        source: Path relative to the docs root, with extension.
        page: 1-based page number.
        kind: Chunk kind.
            "body", "table_row" and "footnote" are embedded and searched.
            "table" is the parent record of one whole table, stored but never
            embedded, fetched at query time when results share its id.
        index: 0-based position among the chunks of this kind on this page.

    Returns:
        An id such as "impervia-spec-sheet-pros.pdf::p2::table_row::2".

    Raises:
        ValueError: If page is below 1, index is negative, or source contains "::".
    """
    if page < 1:
        raise ValueError(f"page must be 1 or more, got {page}")
    if index < 0:
        raise ValueError(f"index must be 0 or more, got {index}")
    if ID_SEPARATOR in source:
        raise ValueError(f"source {source!r} contains {ID_SEPARATOR!r}")
    return ID_SEPARATOR.join([source, f"p{page}", kind, str(index)])


def context_prefix(metadata: Mapping[str, Any]) -> str:
    """Build the context prefix put before a chunk's text when it is embedded.

    A table row such as "Min. Width: 17 1/2"" says nothing about which product
    it belongs to, so the prefix adds the document title, the page and the
    section heading.
    Ingest and the reranker at query time both call this function with the
    chunk's metadata, so the prefix is never stored and both see the same text.
    Its length is not checked here: the longest prefix measured in the corpus
    is 40 tokens, so one over the budget points to a parsing error and fails
    where the embedded text is assembled with the model's token counter.

    Args:
        metadata: Chunk metadata with "source" (path relative to the docs root,
            with extension), "page" (1-based) and an optional "section".
            Other keys are ignored.

    Returns:
        "<title> | page <n> | <section> | ", or "<title> | page <n> | " when the
        section is missing, None or empty.
        The title is the file name without folders or extension, with runs of
        "-" and "_" read as one space and case kept.

    Raises:
        KeyError: If "source" or "page" is missing.
        TypeError: If source is not a string, page not an int, or section
            neither a string nor None.
        ValueError: If page is below 1.

    Example:
        >>> context_prefix(
        ...     {
        ...         "source": "impervia-spec-sheet-pros.pdf",
        ...         "page": 2,
        ...         "section": "Product Specifications",
        ...     }
        ... )
        'impervia spec sheet pros | page 2 | Product Specifications | '
        >>> context_prefix({"source": "dealer-a/spec.pdf", "page": 1})
        'spec | page 1 | '
    """
    source = metadata["source"]
    page = metadata["page"]
    section = metadata.get("section")
    if not isinstance(source, str):
        raise TypeError(f"source must be a string, got {source!r}")
    # bool is a subclass of int, but True as a page number is a bug upstream.
    if not (isinstance(page, int) and not isinstance(page, bool)):
        raise TypeError(f"page must be an int, got {page!r}")
    if page < 1:
        raise ValueError(f"page must be 1 or more, got {page}")
    if section is not None and not isinstance(section, str):
        raise TypeError(f"section must be a string or None, got {section!r}")

    title = _TITLE_SEPARATORS.sub(" ", PurePosixPath(source).stem)
    parts: list[str] = [title, f"page {page}"]
    if section:
        parts.append(section)
    return " | ".join(parts) + " | "


@dataclass(frozen=True, slots=True)
class BodyChunk:
    """One chunk of body text and the section it is embedded under.

    Attributes:
        section: The heading, the headings of merged sections joined by " / ",
            such as "Grilles / Window Hardware", or None for body text before a
            page's first heading.
        text: Units separated by blank lines, link tokens kept.
    """

    section: str | None
    text: str


def body_chunks(
    sections: Iterable[Section], counter: TokenCounter
) -> tuple[BodyChunk, ...]:
    """Pack a page's sections into body chunks of the model's chunk sizes.

    Args:
        sections: The page's sections in reading order.
        counter: The embedding model's token counter.

    Returns:
        The chunks in reading order; a section without units gives none.

    Raises:
        ValueError: If one unit alone is over max_tokens, so it could only be
            cut inside a paragraph.

    Example:
        >>> from dataclasses import dataclass
        >>> @dataclass
        ... class WhitespaceTokenCounter:
        ...     max_input_tokens: int = 510
        ...     def count_tokens(self, text: str) -> int:
        ...         return len(text.split())
        >>> chunks = body_chunks(
        ...     [
        ...         Section("Grilles", (), ()),
        ...         Section("Window Hardware", ("Grilles are color-matched.",), ()),
        ...     ],
        ...     WhitespaceTokenCounter(),
        ... )
        >>> [(chunk.section, chunk.text) for chunk in chunks]
        [('Grilles / Window Hardware', 'Grilles are color-matched.')]
    """
    limits = chunk_limits(counter)

    chunks: list[BodyChunk] = []
    for section in _merge_short_sections(sections, counter, limits):
        heading = _HEADING_SEPARATOR.join(section.headings) or None
        pieces = _split_units(
            section.units, counter, limits.max_tokens, limits.target_tokens
        )
        chunks.extend(BodyChunk(section=heading, text=piece) for piece in pieces)
    return tuple(chunks)


@dataclass(frozen=True, slots=True)
class _MergedSection:
    """Headings and body units kept together for chunking."""

    headings: tuple[str, ...]
    units: tuple[str, ...]


def _merge_short_sections(
    sections: Iterable[Section], counter: TokenCounter, limits: ChunkLimits
) -> list[_MergedSection]:
    """Merge short sections forward when their combined units fit the maximum.

    Returns:
        Merged and unmerged sections in page order. Each keeps its headings and
        units so the caller can build the embedding prefix and split the text.
    """
    merged: list[_MergedSection] = []
    for section in sections:
        headings = (section.heading,) if section.heading else ()
        if merged and _count(merged[-1].units, counter) < limits.min_tokens:
            previous = merged[-1]
            units = previous.units + section.units
            if _count(units, counter) <= limits.max_tokens:
                merged[-1] = _MergedSection(previous.headings + headings, units)
                continue
        merged.append(_MergedSection(headings, section.units))
    return merged


def _count(units: Sequence[str], counter: TokenCounter) -> int:
    return counter.count_tokens(_UNIT_SEPARATOR.join(units))


def _split_units(
    units: Sequence[str], counter: TokenCounter, max_tokens: int, target_tokens: int
) -> list[str]:
    """Cut a section's units into texts, between units, greedily up to the target.

    No sentence is cut and nothing is repeated at a cut: measured over the
    answer key and the extra corpus, no unit is over max_tokens with any of
    the four candidate models, and the 16 sections over bge-small's
    max_tokens are lists of links, drawing labels and warranty fine print.

    Args:
        units: The section's units.
        counter: The embedding model's token counter.
        max_tokens: The most tokens a text may have.
        target_tokens: What the pieces of a cut section aim for.

    Returns:
        One text when the units fit max_tokens, none when there are no units,
        otherwise the pieces in order.

    Raises:
        ValueError: If one unit alone is over max_tokens.

    Example:
        >>> from dataclasses import dataclass
        >>> @dataclass
        ... class WhitespaceTokenCounter:
        ...     max_input_tokens: int = 120
        ...     def count_tokens(self, text: str) -> int:
        ...         return len(text.split())
        >>> units = ["a " * 6, "b " * 6, "c " * 6, "d " * 6]
        >>> pieces = _split_units(units, WhitespaceTokenCounter(), 20, 15)
        >>> [len(piece.split()) for piece in pieces]
        [12, 12]
    """
    # Step 1: a section that fits stays one text, as every answer-key section
    # does with bge-small.
    if not units:
        return []
    if _count(units, counter) <= max_tokens:
        return [_UNIT_SEPARATOR.join(units)]

    def checked_units() -> Iterator[str]:
        for unit in units:
            if counter.count_tokens(unit) > max_tokens:
                raise ValueError(f"unit {unit!r:.80} is over {max_tokens} tokens")
            yield unit

    return group_units(checked_units(), counter, target_tokens, _UNIT_SEPARATOR.join)


def group_units(
    units: Iterable[str],
    counter: TokenCounter,
    target_tokens: int,
    render: Callable[[Sequence[str]], str],
) -> list[str]:
    """Group consecutive units by counting their rendered text.

    Args:
        units: Items to group without cutting or reordering them.
        counter: Tokenizer for each rendered candidate.
        target_tokens: A new group begins if the next unit would exceed this.
        render: Renders a group, for example with blank lines between paragraphs.

    Returns:
        Rendered groups in order, keeping indivisible units whole.
    """
    pieces: list[str] = []
    group: list[str] = []
    for unit in units:
        if group and counter.count_tokens(render([*group, unit])) > target_tokens:
            pieces.append(render(group))
            group = []
        group.append(unit)
    if group:
        pieces.append(render(group))
    return pieces
