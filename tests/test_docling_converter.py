"""Tests for the Docling converter, the default."""

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pymupdf
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from catalog_rag import docling_converter
from catalog_rag.convert import PageMarkdown
from catalog_rag.docling_converter import DoclingConverter, page_ranges
from catalog_rag.huggingface_download import ModelUnavailableError
from catalog_rag.registry import CONVERTERS, DEFAULT_CONVERTER

# The answer-key PDFs: this file is in tests/, so two levels up is the repository
# root, and the path works from any working directory.
IMPERVIA = Path(__file__).parent.parent / "docs" / "impervia-spec-sheet-pros.pdf"


@pytest.fixture(scope="module")
def docling() -> DoclingConverter:
    """The registered converter, so Docling loads its models once per run."""
    converter = CONVERTERS["docling"]
    assert isinstance(converter, DoclingConverter)
    return converter


@pytest.mark.parametrize(
    ("page_numbers", "expected"),
    [
        ([1, 2, 3, 4, 5], [(1, 5)]),
        ([2], [(2, 2)]),
        ([1, 3], [(1, 1), (3, 3)]),
        ([1, 2, 5, 7, 8], [(1, 2), (5, 5), (7, 8)]),
        ([], []),
    ],
)
def test_page_numbers_become_contiguous_ranges(
    page_numbers: Sequence[int], expected: list[tuple[int, int]]
) -> None:
    # Docling's page_range takes one first-to-last range per call.
    assert page_ranges(page_numbers) == expected


def test_docling_is_registered_as_the_default() -> None:
    assert DEFAULT_CONVERTER == "docling"
    assert isinstance(CONVERTERS[DEFAULT_CONVERTER], DoclingConverter)


def test_clean_removes_noise() -> None:
    # Docling writes bell characters before list items (Impervia p3), dot
    # leaders in tables of contents and back-cover pointers in extra-corpus files.
    page = PageMarkdown(
        page_number=3,
        markdown="- <sup>8</sup> \x07Vent casement\n"
        "| Features and Options" + "." * 40 + "SH-3 |\n"
        "3 See back cover for disclosures.\n",
        ocr=True,
    )

    cleaned = DoclingConverter().clean(page)

    assert cleaned == PageMarkdown(
        page_number=3,
        markdown="- <sup>8</sup> Vent casement\n| Features and Options SH-3 |\n",
        ocr=True,
    )


def test_post_process_rejoins_split_compounds() -> None:
    # Defender p2: a line break inside the cell.
    page = PageMarkdown(page_number=2, markdown="| Double- Hung    |", ocr=False)

    processed = DoclingConverter().post_process(page)

    assert processed == PageMarkdown(
        page_number=2, markdown="| Double-Hung    |", ocr=False
    )


def test_post_process_turns_colon_headings_into_lines() -> None:
    # Impervia p2: the frame color label belongs to the section above it.
    page = PageMarkdown(
        page_number=2,
        markdown="## Color & Finishes\n\nFrame Colors\n\n## Solid-Color:\n\nWhite",
        ocr=False,
    )

    processed = DoclingConverter().post_process(page)

    assert processed.markdown == (
        "## Color & Finishes\n\nFrame Colors\n\nSolid-Color:\n\nWhite"
    )


def test_registry_import_does_not_import_docling() -> None:
    # Importing Docling takes about 2 seconds, so it waits until a conversion.
    code = "import sys, catalog_rag.registry; print('docling' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"


@pytest.mark.slow
def test_impervia_keeps_markers_tables_and_picture_text(
    docling: DoclingConverter,
) -> None:
    pages = docling.convert(IMPERVIA)

    assert [page.page_number for page in pages] == [1, 2, 3]
    assert not any(page.ocr for page in pages)
    assert "73x more impact resistant<sup>2</sup>" in pages[0].markdown
    assert "Performance Values - U-Factor" in pages[1].markdown
    # The solid frame colors are printed on images.
    assert "Brown" in pages[1].markdown
    assert "Black" in pages[1].markdown
    assert "&amp;" not in "".join(page.markdown for page in pages)


@pytest.mark.slow
@pytest.mark.parametrize("page_numbers", [[2], [1, 3]])
def test_selected_pages_keep_their_numbers_and_text(
    docling: DoclingConverter, page_numbers: list[int]
) -> None:
    pages = docling.convert_pages(IMPERVIA, page_numbers, False)

    assert [page.page_number for page in pages] == page_numbers
    whole = docling.convert(IMPERVIA)
    assert [page.markdown for page in pages] == [
        whole[number - 1].markdown for number in page_numbers
    ]


@pytest.mark.slow
def test_page_with_only_an_image_is_empty_so_it_is_retried_with_ocr(
    docling: DoclingConverter, tmp_path: Path
) -> None:
    # Like the outlined 250 Series sheets: no text layer, only drawings and images.
    # An image placeholder would make the page look non-empty and skip the retry.
    path = tmp_path / "image-only.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 64, 64), False)
        image.set_rect(image.irect, (200, 120, 40))
        page.insert_image(pymupdf.Rect(100, 100, 300, 300), pixmap=image)
        document.save(path)

    (page_markdown,) = docling.convert_pages(path, None, False)

    assert page_markdown.markdown.strip() == ""


def test_docling_models_that_cannot_be_downloaded_raise_one_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Unreachable:
        """Stands in for Docling's DocumentConverter with an empty model cache."""

        def convert(self, path: Path, **kwargs: object) -> None:
            raise LocalEntryNotFoundError("Got: ConnectError")

    monkeypatch.setattr(
        docling_converter, "_build_document_converter", lambda ocr: Unreachable()
    )

    with pytest.raises(ModelUnavailableError, match="Docling"):
        DoclingConverter().convert_pages(Path("defender.pdf"), None, ocr=False)
