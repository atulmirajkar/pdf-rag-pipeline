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
from catalog_rag.tokens import TokenCounter, chunk_limits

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
    label, pairs = _label_and_pairs(headers, cells)
    return _join(label, pairs)


def _label_and_pairs(
    headers: Sequence[str], cells: Sequence[str]
) -> tuple[str, list[str]]:
    """Apply the `row_text` rules, keeping the label apart for a split.

    Args:
        headers: Column names of the table.
        cells: The row's cells, one per header.

    Returns:
        The label, empty when the row has none, and the header and value pairs.

    Raises:
        ValueError: If cells and headers differ in length.

    Example:
        >>> _label_and_pairs(["Style", "Width", "HVHZ"], ["Vent Awning", '20"', ""])
        ('Vent Awning', ['Width: 20"'])
    """
    if len(cells) != len(headers):
        raise ValueError(f"{len(cells)} cells for {len(headers)} headers")

    # Step 1: a spanning group label, written once.
    filled: list[str] = [cell for cell in cells if cell]
    if len(filled) > 1 and len(set(filled)) == 1:
        return filled[0], []

    # Step 2: the row label is the first cell, empty when the cell is.
    pairs: list[str] = []
    for header, cell in zip(headers[1:], cells[1:], strict=True):
        # Step 3: an empty value adds nothing.
        if not cell:
            continue
        # Step 4: a value under an empty header stands alone.
        pairs.append(f"{header}: {cell}" if header else cell)
    return cells[0], pairs


def _join(label: str, pairs: Sequence[str]) -> str:
    """Write a row, or one column group of it, as the label and its pairs.

    Args:
        label: The row label, empty when the row has none.
        pairs: Header and value pairs, such as `Min. Width: 20"`.

    Returns:
        The label and pairs separated by " | ", the label left out when empty,
        so a row with a vertically merged label starts at its first pair.

    Example:
        >>> _join("Vent Awning", ['Min. Width: 20"', 'Min. Height: 17-1/2"'])
        'Vent Awning | Min. Width: 20" | Min. Height: 17-1/2"'
        >>> _join("", ["Type of Glazing: with grilles-between-the-glass"])
        'Type of Glazing: with grilles-between-the-glass'
    """
    return _PAIR_SEPARATOR.join([label, *pairs] if label else pairs)


def _split_row(
    label: str, pairs: Sequence[str], counter: TokenCounter, max_tokens: int
) -> list[str]:
    """Cut a row too long for one chunk into column groups.

    Each group repeats the row label, so every piece is still a fact about one
    product style.
    Groups fill greedily: a pair joins the current group unless the group
    would then be over max_tokens.
    Measured over the 4414 rows of the answer key and the extra corpus: with
    bge-small one row splits (250 Series single-hung manual p9, 691 tokens),
    with the smaller window of all-MiniLM-L6-v2, 986 rows.

    Args:
        label: The row label, empty when the row has none.
        pairs: The row's header and value pairs.
        counter: The embedding model's token counter.
        max_tokens: The most tokens a piece may have.

    Returns:
        The pieces in column order, one when the whole row fits.

    Raises:
        ValueError: If one pair with the label is over max_tokens, such as the
            149-token paragraph in one cell of the ProDealer guide p9 with
            all-MiniLM-L6-v2, or a row without pairs is.

    Example:
        >>> from dataclasses import dataclass
        >>> @dataclass
        ... class WhitespaceTokenCounter:
        ...     max_input_tokens: int = 110
        ...     def count_tokens(self, text: str) -> int:
        ...         return len(text.split())
        >>> counter = WhitespaceTokenCounter()
        >>> _split_row("Vent Awning", ["Width: 20 in", "Height: 17 in"], counter, 9)
        ['Vent Awning | Width: 20 in', 'Vent Awning | Height: 17 in']
    """
    # Step 1: a row that fits stays whole, as every answer-key row does with
    # bge-small. For "Vent Awning | Width: 20 in | Height: 17 in", 10 tokens
    # with a limit of 9, it does not fit, so it is split.
    whole = _join(label, pairs)
    if counter.count_tokens(whole) <= max_tokens:
        return [whole]
    # A spanning group label has no columns to split on.
    if not pairs:
        raise ValueError(f"row {whole!r:.80} is over {max_tokens} tokens")

    # Step 2: walk the pairs in column order, collecting the pairs of the
    # current column group in `group`, and the finished groups, written with
    # their label, in `pieces`. For Vent Awning, limit 9:
    #   "Width: 20 in"  group ["Width: 20 in"], 6 tokens with the label
    #   "Height: 17 in" would make the group 10 tokens, so the group becomes
    #                   piece "Vent Awning | Width: 20 in" and a new group
    #                   ["Height: 17 in"] starts
    pieces: list[str] = []
    group: list[str] = []
    for pair in pairs:
        # A pair that does not fit even alone with the label cannot be placed
        # without cutting inside its cell.
        alone: str = _join(label, [pair])
        if counter.count_tokens(alone) > max_tokens:
            raise ValueError(
                f"row {label!r}: {pair!r:.80} alone is over {max_tokens} tokens"
            )
        # The pair would overflow the group, so the group becomes a piece.
        grown: str = _join(label, [*group, pair])
        if group and counter.count_tokens(grown) > max_tokens:
            pieces.append(_join(label, group))
            group = []
        group.append(pair)

    # Step 3: the last group is a piece too, for Vent Awning
    # "Vent Awning | Height: 17 in".
    pieces.append(_join(label, group))
    return pieces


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
        source: Path relative to the docs root, with extension, so a storage
            sync that keeps a failed file's rows keeps its parents too.
        page: 1-based page number, named as in chunk metadata.
    """

    id: str
    text: str
    source: str
    page: int


@dataclass(frozen=True, slots=True)
class TableRecords:
    """A table's parent record and its rows."""

    parent: TableParent
    rows: tuple[TableRow, ...]


def table_records(
    block: str, section: str | None, place: TablePlace, counter: TokenCounter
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
        counter: The embedding model's token counter; a row over its
            `max_tokens` splits into column groups that take consecutive ids.

    Returns:
        The records, or None when the block stays body text, as `parse_table`
        decides.

    Raises:
        ValueError: If a row cannot be split to fit, naming its page.

    Example:
        >>> from dataclasses import dataclass
        >>> @dataclass
        ... class WhitespaceTokenCounter:
        ...     max_input_tokens: int = 510
        ...     def count_tokens(self, text: str) -> int:
        ...         return len(text.split())
        >>> records = table_records(
        ...     '| Style | Max. Width |\n|---|---|\n'
        ...     '| Vent Casement | 37-1/2"<sup data-fn="3:7">8</sup> |',
        ...     "Product Specifications",
        ...     TablePlace("impervia-spec-sheet-pros.pdf", 2, 0, 2),
        ...     WhitespaceTokenCounter(),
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

    # Step 2: one chunk per data row, or per column group of a row over
    # max_tokens, ids continuing the page's count, each cell's link tokens
    # turned into footnote ids that every piece of the row carries.
    # For Impervia p2, the first table on its page: table_row::0 to ::11.
    max_tokens = chunk_limits(counter).max_tokens
    rows: list[TableRow] = []
    for cells in table.rows:
        texts: list[str] = []
        # A dict keeps the first-linked order and lists a repeated link once.
        links: dict[FootnoteLink, None] = {}
        for cell in cells:
            linked = read_footnote_links(cell)
            texts.append(linked.text)
            links.update(dict.fromkeys(linked.links))
        # Skip blank rows before they consume an ID or become prefix-only chunks.
        if not any(text.strip() for text in texts):
            continue
        footnote_ids: tuple[str, ...] = tuple(
            chunk_id(place.source, link.page_number, "footnote", link.index)
            for link in links
        )
        label, pairs = _label_and_pairs(headers, texts)
        try:
            pieces = _split_row(label, pairs, counter, max_tokens)
        except ValueError as err:
            raise ValueError(f"{place.source} p{place.page_number}: {err}") from err
        for piece in pieces:
            index = place.first_row_index + len(rows)
            rows.append(
                TableRow(
                    id=chunk_id(place.source, place.page_number, "table_row", index),
                    text=piece,
                    parent_id=parent_id,
                    footnote_ids=footnote_ids,
                )
            )

    # Step 3: the parent, under its section heading.
    # For Impervia p2: "## Product Specifications", then the table.
    table_text = read_footnote_links(block).text
    parent_text = f"## {section}\n\n{table_text}" if section else table_text
    return TableRecords(
        parent=TableParent(
            id=parent_id,
            text=parent_text,
            source=place.source,
            page=place.page_number,
        ),
        rows=tuple(rows),
    )


def table_lines(block: str, counter: TokenCounter) -> list[str]:
    r"""Write a block that `parse_table` rejects as lines of body text.

    Such a block has no header and value pairs to build rows from: a header
    without data rows, the Encompass spec sheet p2 colors
    `| WHITE | ALMOND 3 | FOSSIL |`, or one column, a manual's table of
    contents.
    Each line becomes a unit of its section's body text, its cells joined by
    " | " without the padding.

    Args:
        block: The markdown lines of one table.
        counter: The embedding model's token counter.

    Returns:
        The lines, without the separator line, a line over max_tokens cut at
        spaces into pieces up to target_tokens: the 250 Series fixed manual p7
        holds a drawing's size call-outs in one cell of 2116 tokens.

    Example:
        >>> from dataclasses import dataclass
        >>> @dataclass
        ... class WhitespaceTokenCounter:
        ...     max_input_tokens: int = 510
        ...     def count_tokens(self, text: str) -> int:
        ...         return len(text.split())
        >>> block = "| WHITE   | ALMOND 3   |\n|---------|------------|"
        >>> table_lines(block, WhitespaceTokenCounter())
        ['WHITE | ALMOND 3']
    """
    limits = chunk_limits(counter)
    lines: list[str] = []
    for line in block.split("\n"):
        cells: list[str] = [cell.strip() for cell in line.strip().strip("|").split("|")]
        # The separator line holds only dashes and colons.
        if all(not cell.strip("-: ") for cell in cells):
            continue
        text = _PAIR_SEPARATOR.join(cell for cell in cells if cell)
        lines.extend(
            _split_words(text, counter, limits.max_tokens, limits.target_tokens)
        )
    return lines


def _split_words(
    text: str, counter: TokenCounter, max_tokens: int, target_tokens: int
) -> list[str]:
    """Cut a line with no columns or sentences to cut at into pieces at spaces.

    Args:
        text: The line.
        counter: The embedding model's token counter.
        max_tokens: The most tokens the line may have to stay whole.
        target_tokens: What the pieces of a cut line aim for.

    Returns:
        The line when it fits max_tokens, otherwise its words in pieces that
        fill up to target_tokens.

    Example:
        >>> from dataclasses import dataclass
        >>> @dataclass
        ... class WhitespaceTokenCounter:
        ...     max_input_tokens: int = 110
        ...     def count_tokens(self, text: str) -> int:
        ...         return len(text.split())
        >>> _split_words("6-0/6-0 5-0/6-0 4-6/6-0", WhitespaceTokenCounter(), 2, 2)
        ['6-0/6-0 5-0/6-0', '4-6/6-0']
    """
    if counter.count_tokens(text) <= max_tokens:
        return [text]
    pieces: list[str] = []
    group: list[str] = []
    for word in text.split():
        # The word would take the piece over the target, so the piece is done.
        if group and counter.count_tokens(" ".join([*group, word])) > target_tokens:
            pieces.append(" ".join(group))
            group = []
        group.append(word)
    pieces.append(" ".join(group))
    return pieces
