"""Tests for the pymupdf4llm converter."""

import re
from pathlib import Path

import pytest

from catalog_rag.convert import PageMarkdown
from catalog_rag.pymupdf4llm_converter import (
    PyMuPdf4LlmConverter,
    convert_pages_pymupdf4llm,
    page_from_pymupdf4llm,
)
from catalog_rag.registry import CONVERTERS

# The answer-key PDFs: this file is in tests/, so two levels up is the repository
# root, and the path works from any working directory.
DOCS = Path(__file__).parent.parent / "docs"


def without_heading_markers(markdown: str) -> str:
    """Remove the leading `#` marks of every heading line, keeping its text.

    Used to compare a page converted alone with the same page converted with
    its file, where only heading levels differ.
    For example "### **Sleek profiles and more glass**" becomes
    "**Sleek profiles and more glass**".
    """
    return re.sub(r"^#+ ", "", markdown, flags=re.MULTILINE)


def test_pymupdf4llm_page_chunk_is_read_into_a_page() -> None:
    chunk = {
        "metadata": {"page_number": 2, "title": ""},
        "text": "| Style | Min. Width |",
        "toc_items": [],
    }

    page = page_from_pymupdf4llm(chunk, ocr=True)

    assert page == PageMarkdown(
        page_number=2, markdown="| Style | Min. Width |", ocr=True
    )


@pytest.mark.parametrize(
    "chunk",
    [
        {"text": "x"},
        {"metadata": {}, "text": "x"},
        {"metadata": {"page_number": "2"}, "text": "x"},
        {"metadata": {"page_number": True}, "text": "x"},
        {"metadata": {"page_number": 2}, "text": None},
        {"metadata": {"page_number": 2}},
        ["metadata", "text"],
    ],
)
def test_unexpected_pymupdf4llm_page_chunk_raises(chunk: object) -> None:
    with pytest.raises(TypeError, match="pymupdf4llm"):
        page_from_pymupdf4llm(chunk, ocr=False)


def test_pymupdf4llm_is_registered_under_its_name() -> None:
    converter = CONVERTERS["pymupdf4llm"]

    assert isinstance(converter, PyMuPdf4LlmConverter)
    assert converter.name == "pymupdf4llm"


def test_clean_and_post_process_return_the_page_unchanged() -> None:
    # Its repairs are built when it becomes a swap target (design 01 section 5.1).
    page = PageMarkdown(
        page_number=2, markdown='|Vent Casement|37-1/2"<sup>8</sup>|', ocr=False
    )
    converter = PyMuPdf4LlmConverter()

    assert converter.post_process(converter.clean(page)) == page


@pytest.mark.slow
def test_impervia_converts_without_ocr_and_keeps_superscripts() -> None:
    pages = PyMuPdf4LlmConverter().convert(DOCS / "impervia-spec-sheet-pros.pdf")

    assert [page.page_number for page in pages] == [1, 2, 3]
    assert not any(page.ocr for page in pages)
    assert "<sup>8</sup>" in pages[1].markdown


@pytest.mark.slow
@pytest.mark.parametrize("page_numbers", [[2], [1, 3]])
def test_selected_pages_keep_their_1_based_numbers(page_numbers: list[int]) -> None:
    # The OCR retry asks for pages by 1-based number, pymupdf4llm counts from 0.
    pages = convert_pages_pymupdf4llm(
        DOCS / "impervia-spec-sheet-pros.pdf", page_numbers, False
    )

    assert [page.page_number for page in pages] == page_numbers
    # Heading levels come from the font sizes of the pages converted together,
    # so a page converted alone only differs in its heading markers.
    whole = PyMuPdf4LlmConverter().convert(DOCS / "impervia-spec-sheet-pros.pdf")
    assert [without_heading_markers(page.markdown) for page in pages] == [
        without_heading_markers(whole[number - 1].markdown) for number in page_numbers
    ]
