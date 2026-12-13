"""Tests for assembling one page's chunks and table parents.

Inputs are the answer-key pages after Docling's cleanup and footnote linking,
or short pages modeled on the local-only extra corpus where named.
"""

from pathlib import Path

import pytest
from fakes import FakeEmbedder
from snapshots import normalized_snapshot

from catalog_rag.chunking import context_prefix
from catalog_rag.convert import LoadedDocument, PageMarkdown
from catalog_rag.footnotes import Footnote, PageWithFootnotes, link_footnotes
from catalog_rag.pages import (
    ChunkRecords,
    chunk_document,
    chunk_documents,
    chunk_page,
)

IMPERVIA = "impervia-spec-sheet-pros.pdf"
DEFENDER = "defender-series-vinyl-windows-spec-sheet.pdf"
PAGE_COUNTS = {IMPERVIA: 3, DEFENDER: 2}
# bge-small's text budget: max_tokens 410, target_tokens 307, min_tokens 40.
BGE_SMALL = FakeEmbedder(window=510)
# max_tokens 20, target_tokens 15, min_tokens 7, counted by eye.
SMALL = FakeEmbedder(window=120)
METADATA_KEYS = {
    "source",
    "page",
    "kind",
    "section",
    "footnote_ids",
    "parent_id",
    "ocr",
}


def answer_key_page(source: str, page_number: int) -> ChunkRecords:
    """Chunk an answer-key page after linking footnotes over its whole PDF."""
    pages = {
        n: normalized_snapshot(source, n) for n in range(1, PAGE_COUNTS[source] + 1)
    }
    linked = link_footnotes(pages)[page_number]
    page = PageMarkdown(page_number=page_number, markdown=pages[page_number], ocr=False)
    return chunk_page(source, page, linked, BGE_SMALL)


def short_page(body: str, counter: FakeEmbedder = BGE_SMALL) -> ChunkRecords:
    """Chunk a one-page document without footnotes."""
    page = PageMarkdown(page_number=1, markdown=body, ocr=False)
    linked = PageWithFootnotes(footnotes=(), body=body)
    return chunk_page("dealer-a/spec.pdf", page, linked, counter)


ALL_PAGES = [(IMPERVIA, 1), (IMPERVIA, 2), (IMPERVIA, 3), (DEFENDER, 1), (DEFENDER, 2)]


def test_table_rows_point_to_their_parent_under_their_section() -> None:
    records = answer_key_page(IMPERVIA, 2)
    rows = [chunk for chunk in records.chunks if chunk.metadata["kind"] == "table_row"]
    assert [row.id for row in rows] == [
        f"{IMPERVIA}::p2::table_row::{index}" for index in range(12)
    ]
    assert [parent.id for parent in records.parents] == [f"{IMPERVIA}::p2::table::0"]
    assert {row.metadata["parent_id"] for row in rows} == {f"{IMPERVIA}::p2::table::0"}
    assert {row.metadata["section"] for row in rows} == {"Product Specifications"}
    assert rows[2].text.startswith('Vent Casement | Min. Width: 17-1/2" | ')


def test_blank_table_row_is_skipped_before_numbering() -> None:
    records = short_page(
        "| Style | Max. Width |\n"
        "|---|---|\n"
        '| Single-Hung | 53.125" |\n'
        "|   |   |\n"
        '| Double-Hung | 53.125" |\n'
        '|   | 111" |\n\n'
        "| Style | Max. Width |\n"
        "|---|---|\n"
        '| Fixed | 68" |'
    )

    assert [chunk.text for chunk in records.chunks] == [
        'Single-Hung | Max. Width: 53.125"',
        'Double-Hung | Max. Width: 53.125"',
        'Max. Width: 111"',
        'Fixed | Max. Width: 68"',
    ]
    assert [chunk.id for chunk in records.chunks] == [
        f"dealer-a/spec.pdf::p1::table_row::{index}" for index in range(4)
    ]
    first, second = records.parents
    assert [chunk.metadata["parent_id"] for chunk in records.chunks] == [
        first.id,
        first.id,
        first.id,
        second.id,
    ]


def test_split_table_row_shares_its_parent_and_advances_the_page_count() -> None:
    records = short_page(
        "| Style | Width | Height |\n"
        "|---|---|---|\n"
        "| Vent Awning | 20 in | 17 in |\n\n"
        "| Style | Width |\n"
        "|---|---|\n"
        "| Fixed | 13 in |",
        FakeEmbedder(window=109),
    )

    first, second = records.parents
    assert [(c.id, c.text, c.metadata["parent_id"]) for c in records.chunks] == [
        ("dealer-a/spec.pdf::p1::table_row::0", "Vent Awning | Width: 20 in", first.id),
        (
            "dealer-a/spec.pdf::p1::table_row::1",
            "Vent Awning | Height: 17 in",
            first.id,
        ),
        ("dealer-a/spec.pdf::p1::table_row::2", "Fixed | Width: 13 in", second.id),
    ]


@pytest.mark.parametrize(("source", "page_number"), ALL_PAGES)
def test_index_counts_per_kind_and_page_from_zero(
    source: str, page_number: int
) -> None:
    records = answer_key_page(source, page_number)
    for kind in ("body", "table_row", "footnote"):
        ids = [c.id for c in records.chunks if c.metadata["kind"] == kind]
        assert ids == [
            f"{source}::p{page_number}::{kind}::{index}" for index in range(len(ids))
        ]


@pytest.mark.parametrize(("source", "page_number"), ALL_PAGES)
def test_every_chunk_has_the_same_metadata(source: str, page_number: int) -> None:
    for chunk in answer_key_page(source, page_number).chunks:
        assert set(chunk.metadata) == METADATA_KEYS
        assert chunk.metadata["source"] == source
        assert chunk.metadata["page"] == page_number
        assert chunk.metadata["ocr"] is False
        assert chunk.text
        assert "data-fn" not in chunk.text


@pytest.mark.parametrize(("source", "page_number"), ALL_PAGES)
def test_embed_text_is_the_prefix_then_the_text_and_fits(
    source: str, page_number: int
) -> None:
    for chunk in answer_key_page(source, page_number).chunks:
        assert chunk.embed_text == context_prefix(chunk.metadata) + chunk.text
        assert BGE_SMALL.count_tokens(chunk.embed_text) <= 510


def test_link_token_becomes_the_body_chunks_footnote_id() -> None:
    chunks = answer_key_page(IMPERVIA, 1).chunks
    claim = next(c for c in chunks if "- 73x more impact resistant\n" in c.text)
    assert claim.metadata["kind"] == "body"
    assert f"{IMPERVIA}::p3::footnote::1" in claim.metadata["footnote_ids"]


def test_footnote_chunk_index_is_its_position_on_the_page() -> None:
    chunks = answer_key_page(IMPERVIA, 3).chunks
    # The page 1 claim's link token `<sup data-fn="3:1">2</sup>` points here.
    footnote = next(c for c in chunks if c.id == f"{IMPERVIA}::p3::footnote::1")
    assert footnote.text.startswith("Footnote 2: Impact testing performance")
    assert footnote.metadata["section"] is None
    assert footnote.metadata["footnote_ids"] == []


def test_oversized_word_in_a_rejected_table_reports_its_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def count(text: str) -> int:
        return 21 if "LongProductCode" in text else SMALL.count_tokens(text)

    counter = FakeEmbedder(window=120)
    monkeypatch.setattr(counter, "count_tokens", count)
    message = r"^dealer-a/spec\.pdf p1: unit 'LongProductCode' is over 20 tokens$"
    with pytest.raises(ValueError, match=message):
        short_page("| LongProductCode |\n|---|", counter)


def test_rejected_table_lines_become_body_text_of_their_section() -> None:
    # The Encompass spec sheet p2 writes color names as a header-only table.
    records = short_page("## Colors\n\n| WHITE | ALMOND 3 | FOSSIL |\n|---|---|---|")
    assert records.parents == ()
    assert [
        (c.metadata["kind"], c.metadata["section"], c.text) for c in records.chunks
    ] == [("body", "Colors", "WHITE | ALMOND 3 | FOSSIL")]


def test_context_prefix_over_the_budget_raises() -> None:
    heading = " ".join(["Heading"] * 101)
    with pytest.raises(ValueError, match=r"^dealer-a/spec\.pdf p1: context prefix"):
        short_page(f"## {heading}\n\nWhite")


def test_footnote_too_long_for_one_chunk_raises() -> None:
    footnote = Footnote(number=8, text=" ".join(["word"] * 25), line=0, plain=False)
    page = PageMarkdown(page_number=3, markdown="", ocr=False)
    linked = PageWithFootnotes(footnotes=(footnote,), body="")
    with pytest.raises(ValueError, match=r"^dealer-a/spec\.pdf p3: footnote 8 "):
        chunk_page("dealer-a/spec.pdf", page, linked, SMALL)


def test_body_unit_over_max_names_the_page() -> None:
    with pytest.raises(ValueError, match=r"^dealer-a/spec\.pdf p1: unit "):
        short_page("## Warranty\n\n" + " ".join(["word"] * 21), SMALL)


def test_same_page_twice_gives_identical_records() -> None:
    assert answer_key_page(IMPERVIA, 2) == answer_key_page(IMPERVIA, 2)


def snapshot_document(source: str) -> LoadedDocument:
    """An answer-key PDF as the loader gives it, from Docling's snapshots."""
    pages = tuple(
        PageMarkdown(page_number=n, markdown=normalized_snapshot(source, n), ocr=False)
        for n in range(1, PAGE_COUNTS[source] + 1)
    )
    return LoadedDocument(source=source, path=Path("docs") / source, pages=pages)


def test_document_chunks_are_its_pages_chunks_in_page_order() -> None:
    records = chunk_document(snapshot_document(IMPERVIA), BGE_SMALL)
    pages = [answer_key_page(IMPERVIA, n) for n in (1, 2, 3)]
    assert records.chunks == tuple(c for page in pages for c in page.chunks)
    assert records.parents == tuple(p for page in pages for p in page.parents)


def test_document_links_footnotes_across_its_pages() -> None:
    # The claim on page 1 and its footnote on page 3 are linked only when the
    # whole document is read before any page is chunked.
    chunks = chunk_document(snapshot_document(IMPERVIA), BGE_SMALL).chunks
    claim = next(c for c in chunks if "- 73x more impact resistant\n" in c.text)
    # The claim's chunk also holds the paragraph before it, which links
    # footnote 1, so footnote 2 is found among its links.
    links: list[str] = claim.metadata["footnote_ids"]
    linked: list[str] = [c.text for c in chunks if c.id in links]
    assert any(text.startswith("Footnote 2: Impact testing") for text in linked)
    assert f"{IMPERVIA}::p3::footnote::1" in claim.metadata["footnote_ids"]


def test_document_without_pages_has_no_chunks() -> None:
    empty = LoadedDocument(source="dealer-a/empty.md", path=Path("empty.md"), pages=())
    assert chunk_document(empty, BGE_SMALL) == ChunkRecords(chunks=(), parents=())


def test_documents_that_cannot_be_chunked_are_reported_and_skipped() -> None:
    # One paragraph over bge-small's 410 tokens of chunk text.
    long_page = PageMarkdown(
        page_number=1, markdown="## Warranty\n\n" + " ".join(["word"] * 411), ocr=False
    )
    bad = LoadedDocument(source="bad.md", path=Path("bad.md"), pages=(long_page,))
    corpus = chunk_documents([bad, snapshot_document(DEFENDER)], BGE_SMALL)
    assert corpus.failed_sources == frozenset({"bad.md"})
    assert {c.metadata["source"] for c in corpus.records.chunks} == {DEFENDER}
