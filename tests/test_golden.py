"""Golden tests: the answer-key questions find their facts in the chunks.

Both answer-key PDFs go through the default converter and the whole chunking
pipeline once per run.
Each test names the question of SAMPLE_QUESTIONS.md it guards, and checks
content only, so it holds on every platform although Docling's layout
decisions differ slightly between arm64 and x86-64.
"""

import re
import unicodedata
from functools import cache
from pathlib import Path

import pytest
from fakes import FakeTokenCounter

from catalog_rag.convert import load_documents
from catalog_rag.pages import ChunkRecords, PageChunk, chunk_document
from catalog_rag.registry import CONVERTERS, DEFAULT_CONVERTER

pytestmark = pytest.mark.slow

DOCS = Path(__file__).parent.parent / "docs"
IMPERVIA = "impervia-spec-sheet-pros.pdf"
DEFENDER = "defender-series-vinyl-windows-spec-sheet.pdf"
# bge-small's text budget, counted in whitespace words.
BGE_SMALL = FakeTokenCounter(max_input_tokens=510)


@cache
def answer_key() -> dict[str, ChunkRecords]:
    """Every answer-key PDF loaded with the default converter and chunked."""
    loaded = load_documents(DOCS, CONVERTERS[DEFAULT_CONVERTER])
    assert loaded.failed_sources == frozenset()
    return {doc.source: chunk_document(doc, BGE_SMALL) for doc in loaded.documents}


def chunks_on(source: str, page: int, kind: str | None = None) -> list[PageChunk]:
    """The chunks of one page, optionally of one kind."""
    return [
        chunk
        for chunk in answer_key()[source].chunks
        if chunk.metadata["page"] == page
        and (kind is None or chunk.metadata["kind"] == kind)
    ]


def row(source: str, page: int, label: str) -> PageChunk:
    """The one table row of a page whose text starts with its label."""
    (found,) = [
        c
        for c in chunks_on(source, page, "table_row")
        if c.text.startswith(f"{label} |")
    ]
    return found


def footnote(source: str, page: int, number: int) -> PageChunk:
    """The footnote chunk of a page with that number."""
    (found,) = [
        c
        for c in chunks_on(source, page, "footnote")
        if c.text.startswith(f"Footnote {number}: ")
    ]
    return found


def test_q2_defender_double_hung_max_width() -> None:
    assert 'Max. Width: 53.125"' in row(DEFENDER, 2, "Double-Hung").text


def test_q3_defender_footnote_on_child_safety() -> None:
    assert "will not stop child or pet" in footnote(DEFENDER, 1, 4).text


def test_q4_impervia_impact_claim_links_its_test_method() -> None:
    method = footnote(IMPERVIA, 3, 2)
    assert "ASTM D256" in method.text
    (claim,) = [
        c for c in chunks_on(IMPERVIA, 1) if "73x more impact resistant" in c.text
    ]
    assert method.id in claim.metadata["footnote_ids"]


def test_q5_impervia_temperature_range() -> None:
    assert any("-40ºF" in c.text and "180ºF" in c.text for c in chunks_on(IMPERVIA, 1))


def test_q6_impervia_operator_and_crank() -> None:
    texts = " ".join(c.text for c in chunks_on(IMPERVIA, 2))
    assert "Easy-Slide Operator" in texts
    assert "fold-away crank" in texts


def test_q7_three_sliding_patio_doors_share_an_fl_number() -> None:
    doors = [
        c
        for c in chunks_on(IMPERVIA, 2, "table_row")
        if c.text.startswith("Sliding Patio Door")
    ]
    assert len(doors) == 3
    assert all("FL #: 39352" in c.text for c in doors)


@pytest.mark.parametrize(
    ("source", "colors"),
    [(DEFENDER, ["White", "Bronze"]), (IMPERVIA, ["White", "Brown", "Black"])],
)
def test_q8_frame_colors_on_page_2(source: str, colors: list[str]) -> None:
    texts = " ".join(c.text for c in chunks_on(source, 2))
    assert all(color in texts for color in colors)


def test_vent_casement_max_width() -> None:
    # Footnote 8 (35-1/2" with impact glass) is not linked yet: Docling does
    # not mark superscripts in table cells, so the 8 stays a plain digit.
    assert 'Max. Width: 37-1/2"' in row(IMPERVIA, 2, "Vent Casement").text


def all_chunks() -> list[PageChunk]:
    return [chunk for records in answer_key().values() for chunk in records.chunks]


def test_no_markup_or_control_characters_in_any_chunk() -> None:
    for chunk in all_chunks():
        assert "<sup" not in chunk.text
        assert "~~" not in chunk.text
        assert not any(
            unicodedata.category(char) == "Cc" and char not in "\n\t"
            for char in chunk.text
        )
        assert not re.search(r"©|\bCopyright\b", chunk.text)


def test_every_embedded_text_fits_the_window() -> None:
    assert all(BGE_SMALL.count_tokens(c.embed_text) <= 510 for c in all_chunks())


def test_ids_are_unique_and_links_resolve() -> None:
    chunks = all_chunks()
    ids = {chunk.id for chunk in chunks}
    parents = {p.id for records in answer_key().values() for p in records.parents}
    assert len(ids) == len(chunks)
    for chunk in chunks:
        assert set(chunk.metadata["footnote_ids"]) <= ids
        assert chunk.metadata["parent_id"] in parents | {None}
