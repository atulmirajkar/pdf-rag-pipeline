"""Pipe tables read into headers and rows, and each row written as one fact.

A spec-sheet question names one product style and one attribute, such as the
maximum width of the Impervia vent casement, and a table row is the smallest
unit that holds both.
Each row is written with its column headers, so it reads as a complete fact:
`Vent Casement | Min. Width: 17-1/2" | ... | Performance Values - FL #: 35278`.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from markdown_it import MarkdownIt

logger = logging.getLogger(__name__)

# Tables are the only extension needed, the cells keep their raw markdown.
_MARKDOWN = MarkdownIt("commonmark").enable("table")
_PAIR_SEPARATOR = " | "


@dataclass(frozen=True, slots=True)
class ParsedTable:
    """A pipe table split into its header row and data rows.

    Attributes:
        headers: Column names, group headers already joined by the converter,
            such as "Performance Values - U-Factor".
        rows: Data rows, each with one cell per header, the row label first.
    """

    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


def parse_table(block: str) -> ParsedTable | None:
    r"""Read a markdown pipe table into headers and rows.

    markdown-it-py trims the padding Docling puts around cells, and gives every
    row as many cells as the header, so the rows are always rectangular.

    Args:
        block: The markdown lines of one table.

    Returns:
        The parsed table, or None when the block is not a table of header and
        value pairs and stays body text: no table at all, a single column
        (250 Series fixed manual p7, a list of sizes) or no data rows
        (the Encompass color names `WHITE | ALMOND 3 | FOSSIL`).

    Example:
        >>> parse_table('| Style | Width |\n|---|---|\n| Vent Awning | 20" |')
        ParsedTable(headers=('Style', 'Width'), rows=(('Vent Awning', '20"'),))
    """
    rows: list[list[str]] = []
    in_table = False
    for token in _MARKDOWN.parse(block):
        match token.type:
            case "table_open":
                in_table = True
            case "table_close":
                # Only the first table, a block holds one.
                break
            case "tr_open" if in_table:
                rows.append([])
            case "inline" if in_table:
                rows[-1].append(token.content)

    if not rows:
        logger.warning("Not a pipe table, kept as body text: %.80r", block)
        return None
    headers, *data = rows
    if len(headers) < 2 or not data:
        logger.warning(
            "Table with %d columns and %d rows kept as body text: %.80r",
            len(headers),
            len(data),
            block,
        )
        return None
    return ParsedTable(headers=tuple(headers), rows=tuple(tuple(r) for r in data))


def row_text(headers: Sequence[str], cells: Sequence[str]) -> str:
    """Write one table row as its label followed by header and value pairs.

    The rules, each from a table in the extra corpus:
    1. A row whose filled cells all hold one value is a group label that
       spans the row, and the value is written once
       (`Fixed - Dual-Pane 3mm Glass` in all 16 cells of the 250 Series fixed
       manual p3).
    2. The first cell is the row label and is written without its header.
       An empty label, a vertically merged cell, is left out.
    3. An empty value cell adds nothing (250 Series B2B p2 FRAME / INSTALL).
    4. A value under an empty header is written without one.

    Args:
        headers: Column names of the table.
        cells: The row's cells, one per header.

    Returns:
        The row text, such as `Vent Awning | Min. Width: 20"`.

    Raises:
        ValueError: If cells and headers differ in length.

    Example:
        >>> row_text(
        ...     ["Window Styles", "Min. Width", "FRAME / INSTALL"],
        ...     ["Vent Awning", '20"', ""],
        ... )
        'Vent Awning | Min. Width: 20"'
    """
    if len(cells) != len(headers):
        raise ValueError(f"{len(cells)} cells for {len(headers)} headers")

    # Step 1: a spanning group label, written once.
    filled: list[str] = [cell for cell in cells if cell]
    if len(filled) > 1 and len(set(filled)) == 1:
        return filled[0]

    # Step 2: the row label, unless the cell is empty.
    parts: list[str] = [cells[0]] if cells[0] else []
    for header, cell in zip(headers[1:], cells[1:], strict=True):
        # Step 3: an empty value adds nothing.
        if not cell:
            continue
        # Step 4: a value under an empty header stands alone.
        parts.append(f"{header}: {cell}" if header else cell)
    return _PAIR_SEPARATOR.join(parts)
