"""Pipe tables read into headers and rows, and each row written as one fact.

A spec-sheet question names one product style and one attribute, such as the
maximum width of the Impervia vent casement, and a table row is the smallest
unit that holds both.
Each row is written with its column headers, so it reads as a complete fact:
`Vent Casement | Min. Width: 17-1/2" | ... | Performance Values - FL #: 35278`.
A row cannot answer a question across rows, such as which style is widest, so
each table also keeps a parent record, the whole table under its section
heading, that every row points to and that is fetched when several rows match.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from markdown_it import MarkdownIt

from catalog_rag.chunking import chunk_id
from catalog_rag.footnotes import FootnoteLink, read_footnote_links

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


@dataclass(frozen=True, slots=True)
class TablePlace:
    """Where a table sits, so its records get their page-wide ids.

    Ids count tables and rows per page, so a later table on a page continues
    from the ones before it: the lifestyle casement manual p20 holds four
    tables, and the second one, after the first one's 10 rows, gets table
    index 1 and row ids from `table_row::10`.

    Attributes:
        source: Path relative to the docs root, with extension.
        page_number: 1-based page number.
        table_index: Tables before this one on the page.
        first_row_index: Row chunks before this table on the page.
    """

    source: str
    page_number: int
    table_index: int
    first_row_index: int


@dataclass(frozen=True, slots=True)
class TableRow:
    """One table row, written as one fact and embedded as one chunk.

    Attributes:
        id: Such as "impervia-spec-sheet-pros.pdf::p2::table_row::2".
        text: The row label and its header and value pairs, link tokens removed.
        parent_id: Id of the table's parent record.
        footnote_ids: Chunk ids of the footnotes the row's cells link to, each
            once, in the order first linked.
    """

    id: str
    text: str
    parent_id: str
    footnote_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TableParent:
    """The whole table, stored but never embedded, fetched through its rows.

    Attributes:
        id: Such as "impervia-spec-sheet-pros.pdf::p2::table::0".
        text: The section heading, when there is one, then the table markdown
            with link tokens removed.
    """

    id: str
    text: str


@dataclass(frozen=True, slots=True)
class TableRecords:
    """A table's parent record and its rows."""

    parent: TableParent
    rows: tuple[TableRow, ...]


def table_records(
    block: str, section: str | None, place: TablePlace
) -> TableRecords | None:
    r"""Build the parent record and the row chunks of one table.

    Footnote links come from the link tokens that footnote linking wrote into
    the cells: `37-1/2"<sup data-fn="3:7">8</sup>` in the Impervia vent casement
    row links the 8th footnote on page 3, "Vent casement with impact glass max
    width is 35-1/2"".
    A link token in a header cell is removed and links nothing, because no
    converter marks footnotes in table headers.

    Args:
        block: The markdown lines of one table, with link tokens.
        section: The heading of the section the table is in, or None when the
            page has no heading above the table.
        place: The table's page and the counts of tables and rows before it.

    Returns:
        The records, or None when the block stays body text, as `parse_table`
        decides.

    Example:
        >>> records = table_records(
        ...     '| Style | Max. Width |\n|---|---|\n'
        ...     '| Vent Casement | 37-1/2"<sup data-fn="3:7">8</sup> |',
        ...     "Product Specifications",
        ...     TablePlace("impervia-spec-sheet-pros.pdf", 2, 0, 2),
        ... )
        >>> row = records.rows[0]
        >>> row.id
        'impervia-spec-sheet-pros.pdf::p2::table_row::2'
        >>> row.text
        'Vent Casement | Max. Width: 37-1/2"'
        >>> row.footnote_ids
        ('impervia-spec-sheet-pros.pdf::p3::footnote::7',)
    """
    # Step 1: headers and rows, header links dropped.
    # For Impervia p2: 10 headers and 12 rows.
    table = parse_table(block)
    if table is None:
        return None
    headers: tuple[str, ...] = tuple(
        read_footnote_links(header).text for header in table.headers
    )
    parent_id = chunk_id(place.source, place.page_number, "table", place.table_index)

    # Step 2: one row chunk per data row, ids continuing the page's count, each
    # cell's link tokens turned into footnote ids.
    # For Impervia p2, the first table on its page: table_row::0 to ::11.
    rows: list[TableRow] = []
    for offset, cells in enumerate(table.rows):
        texts: list[str] = []
        # A dict keeps the first-linked order and lists a repeated link once.
        links: dict[FootnoteLink, None] = {}
        for cell in cells:
            linked = read_footnote_links(cell)
            texts.append(linked.text)
            links.update(dict.fromkeys(linked.links))
        index = place.first_row_index + offset
        rows.append(
            TableRow(
                id=chunk_id(place.source, place.page_number, "table_row", index),
                text=row_text(headers, texts),
                parent_id=parent_id,
                footnote_ids=tuple(
                    chunk_id(place.source, link.page_number, "footnote", link.index)
                    for link in links
                ),
            )
        )

    # Step 3: the parent, under its section heading.
    # For Impervia p2: "## Product Specifications", then the table.
    table_text = read_footnote_links(block).text
    parent_text = f"## {section}\n\n{table_text}" if section else table_text
    return TableRecords(
        parent=TableParent(id=parent_id, text=parent_text), rows=tuple(rows)
    )
