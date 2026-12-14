"""A document's and a page's chunks, ready to embed, and their table parents.

A page gives three kinds of chunks, each counted from 0 in reading order:
body text, table rows and footnotes.
Every chunk carries the same metadata keys, so a query reads them the same
way whatever the kind, and its embedded text is the context prefix followed by
its text, `impervia spec sheet pros | page 2 | Product Specifications | ...`.
"""

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from catalog_rag.chunking import ChunkKind, body_chunks, chunk_id, context_prefix
from catalog_rag.convert import Converter, LoadedDocument, PageMarkdown, load_documents
from catalog_rag.footnotes import (
    Footnote,
    PageWithFootnotes,
    link_footnotes,
    read_footnote_links,
)
from catalog_rag.sections import Section, split_sections
from catalog_rag.tables import (
    TableParent,
    TablePlace,
    TableRow,
    table_lines,
    table_records,
)
from catalog_rag.tokens import CONTEXT_PREFIX_BUDGET, TokenCounter, chunk_limits

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PageChunk:
    """One chunk of a page, before it is embedded.

    Attributes:
        id: Such as "impervia-spec-sheet-pros.pdf::p2::table_row::2".
        text: The text shown in results, link tokens removed.
        embed_text: The context prefix followed by the text, what is embedded.
        metadata: "source", "page", "kind", "section", "footnote_ids",
            "parent_id" (table rows, otherwise None) and "ocr", as stored.
    """

    id: str
    text: str
    embed_text: str
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ChunkRecords:
    """Chunks, body then table rows then footnotes per page, and table parents."""

    chunks: tuple[PageChunk, ...]
    parents: tuple[TableParent, ...]


@dataclass(frozen=True, slots=True)
class CorpusRecords:
    """The chunks and parents of every document that could be chunked.

    Attributes:
        records: Each chunked document's chunks and parents, in document order.
        failed_sources: Documents left out because a chunk could not fit, so a
            storage sync keeps their previous rows and the run can exit 1.
    """

    records: ChunkRecords
    failed_sources: frozenset[str]


def prepare_corpus(
    root: Path, converter: Converter, counter: TokenCounter
) -> CorpusRecords:
    """Load and chunk a docs folder, collecting both kinds of source failures.

    A source can fail in either stage: a PDF that does not convert, or a page
    with a word over the model's token budget.
    The command lines report and keep both alike, so they share this one union.

    Args:
        root: The docs directory, such as docs/.
        converter: The PDF converter to use.
        counter: The selected model's tokenizer and budget.

    Returns:
        Chunk and parent records, with the sources skipped by either stage.

    Raises:
        NotADirectoryError: If root is not a folder.
    """
    loaded = load_documents(root, converter)
    corpus = chunk_documents(loaded.documents, counter)
    return CorpusRecords(corpus.records, loaded.failed_sources | corpus.failed_sources)


def chunk_documents(
    documents: Iterable[LoadedDocument], counter: TokenCounter
) -> CorpusRecords:
    """Chunk every document, leaving out the ones that cannot be chunked.

    One document that cannot be chunked, such as the ProDealer guide p9 whose
    149-token cell does not fit all-MiniLM-L6-v2, does not stop the others,
    as a file that fails to convert does not.

    Args:
        documents: Loaded documents, in source order.
        counter: The embedding model's token counter.

    Returns:
        The chunks and parents, and the sources left out.
    """
    chunks: list[PageChunk] = []
    parents: list[TableParent] = []
    failed: set[str] = set()
    for document in documents:
        try:
            records = chunk_document(document, counter)
        except ValueError as err:
            logger.error("Left out, its chunks cannot be built: %s", err)
            failed.add(document.source)
            continue
        chunks.extend(records.chunks)
        parents.extend(records.parents)
    return CorpusRecords(
        records=ChunkRecords(chunks=tuple(chunks), parents=tuple(parents)),
        failed_sources=frozenset(failed),
    )


def chunk_document(document: LoadedDocument, counter: TokenCounter) -> ChunkRecords:
    """Build a document's chunks and table parents, page by page.

    Footnotes are linked over the whole document before any page is chunked,
    because a claim and its footnote can sit on different pages: Impervia p1
    `73x more impact resistant` links footnote 2 on p3.

    Args:
        document: The loaded document, its pages in order.
        counter: The embedding model's token counter.

    Returns:
        Each page's chunks and parents in page order.

    Raises:
        ValueError: Naming the file and page, if a page cannot be chunked.
    """
    linked = link_footnotes(
        {page.page_number: page.markdown for page in document.pages}
    )
    chunks: list[PageChunk] = []
    parents: list[TableParent] = []
    for page in document.pages:
        records = chunk_page(document.source, page, linked[page.page_number], counter)
        chunks.extend(records.chunks)
        parents.extend(records.parents)
    return ChunkRecords(chunks=tuple(chunks), parents=tuple(parents))


def chunk_page(
    source: str, page: PageMarkdown, linked: PageWithFootnotes, counter: TokenCounter
) -> ChunkRecords:
    """Build a page's chunks and table parents.

    Args:
        source: Path relative to the docs root, with extension.
        page: The page as converted, for its number and OCR flag.
        linked: The page after footnote linking over its whole document.
        counter: The embedding model's token counter.

    Returns:
        The page's chunks and table parents.

    Raises:
        ValueError: Naming the file and page, if a unit, a table row or a
            footnote cannot fit max_tokens, or a context prefix is over its
            budget.
    """
    where = f"{source} p{page.page_number}"

    # Step 1: tables to row chunks and parents, ids continuing the page's
    # count; a block that is no usable table, the Encompass p2 colors
    # `| WHITE | ALMOND 3 | FOSSIL |`, becomes lines of its section's body.
    rows: list[tuple[TableRow, str | None]] = []
    parents: list[TableParent] = []
    sections: list[Section] = []
    for section in split_sections(linked.body):
        lines: list[str] = []
        for block in section.tables:
            place = TablePlace(source, page.page_number, len(parents), len(rows))
            records = table_records(block, section.heading, place, counter)
            # No usable table, such as a header without data rows: it has no
            # rows or parent, so its lines are kept as body text of this
            # section instead of being lost, `WHITE | ALMOND 3 | FOSSIL`.
            if records is None:
                lines.extend(table_lines(block, counter))
                continue
            parents.append(records.parent)
            rows.extend((row, section.heading) for row in records.rows)
        # The section goes on to body chunking with those lines added after its
        # own paragraphs and list items; `replace` copies the frozen section,
        # keeping its heading and tables.
        sections.append(replace(section, units=section.units + tuple(lines)))

    # Step 2: body chunks, their link tokens read into footnote ids. For
    # Impervia p1: `- 73x more impact resistant<sup data-fn="3:1">2</sup>`
    # gives `impervia-spec-sheet-pros.pdf::p3::footnote::1`.
    try:
        bodies = body_chunks(sections, counter)
    except ValueError as err:
        raise ValueError(f"{where}: {err}") from err
    base: dict[str, Any] = {
        "source": source,
        "page": page.page_number,
        "ocr": page.ocr,
    }
    chunks: list[PageChunk] = []
    for index, body in enumerate(bodies):
        linked_text = read_footnote_links(body.text)
        footnote_ids: list[str] = [
            chunk_id(source, link.page_number, "footnote", link.index)
            for link in linked_text.links
        ]
        metadata = _metadata(base, "body", body.section, footnote_ids)
        body_id = chunk_id(source, page.page_number, "body", index)
        chunks.append(_page_chunk(body_id, linked_text.text, metadata, counter))

    # Step 3: table rows already have their own IDs and footnote links.
    for row, heading in rows:
        metadata = _metadata(base, "table_row", heading, row.footnote_ids)
        metadata["parent_id"] = row.parent_id
        chunks.append(_page_chunk(row.id, row.text, metadata, counter))

    # Step 4: footnotes, one chunk each.
    chunks.extend(_footnote_chunks(base, linked.footnotes, counter))
    return ChunkRecords(chunks=tuple(chunks), parents=tuple(parents))


def _footnote_chunks(
    base: dict[str, Any], footnotes: Sequence[Footnote], counter: TokenCounter
) -> list[PageChunk]:
    """Make one chunk per footnote of a page, never split.

    A footnote's index is its position on the page, which is what the link
    tokens in body text and table cells point at, so splitting one would shift
    the ids of the footnotes after it.
    Measured over the answer key and the extra corpus, the longest footnote is
    128 tokens, within every candidate model's max_tokens.

    Args:
        base: The page's metadata: source, page and OCR flag.
        footnotes: The page's footnotes in page order.
        counter: The embedding model's token counter.

    Returns:
        The footnote chunks, such as index 1 on Impervia p3,
        "Footnote 2: Impact testing performance based on testing 10 samples".

    Raises:
        ValueError: Naming the file and page, if a footnote is over max_tokens.
    """
    max_tokens = chunk_limits(counter).max_tokens
    chunks: list[PageChunk] = []
    for index, footnote in enumerate(footnotes):
        text = f"Footnote {footnote.number}: {footnote.text}"
        if counter.count_tokens(text) > max_tokens:
            raise ValueError(
                f"{base['source']} p{base['page']}: footnote {footnote.number} "
                f"is over {max_tokens} tokens"
            )
        metadata = _metadata(base, "footnote", None, [])
        footnote_id = chunk_id(base["source"], base["page"], "footnote", index)
        chunks.append(_page_chunk(footnote_id, text, metadata, counter))
    return chunks


def _metadata(
    base: dict[str, Any],
    kind: ChunkKind,
    section: str | None,
    footnote_ids: Sequence[str],
) -> dict[str, Any]:
    return {
        **base,
        "kind": kind,
        "section": section,
        "footnote_ids": list(footnote_ids),
        "parent_id": None,
    }


def _page_chunk(
    record_id: str, text: str, metadata: dict[str, Any], counter: TokenCounter
) -> PageChunk:
    """Assemble a chunk and its embedding input using its assigned ID.

    Args:
        record_id: The ID already assigned to this chunk.
        text: The chunk text.
        metadata: The chunk metadata, with source, page and kind.
        counter: The embedding model's token counter.

    Returns:
        The chunk.

    Raises:
        ValueError: If the context prefix is over its budget, which points to
            body text read as a heading: the longest measured is 57 tokens.
    """
    source, page_number = metadata["source"], metadata["page"]
    prefix = context_prefix(metadata)
    prefix_tokens = counter.count_tokens(prefix)
    if prefix_tokens > CONTEXT_PREFIX_BUDGET:
        raise ValueError(
            f"{source} p{page_number}: context prefix of {prefix_tokens} tokens is "
            f"over {CONTEXT_PREFIX_BUDGET}: {prefix!r:.80}"
        )
    return PageChunk(
        id=record_id,
        text=text,
        embed_text=prefix + text,
        metadata=metadata,
    )
