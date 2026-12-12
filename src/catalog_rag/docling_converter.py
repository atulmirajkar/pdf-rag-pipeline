"""The Docling converter, the default.

Docling reads each half of a two-up spread page in order (Defender p1 and p2,
Impervia p2), where pymupdf4llm interleaves the halves line by line.
It also joins grouped table headers into one cell, such as
`Performance Values - U-Factor`, and keeps each footnote a separate item.

Its settings, each changed from Docling's default for a measured reason:
- `ScriptPositionOptions` finds superscripts.
  It marks text drawn smaller and raised above its line as superscript, which
  is how footnote markers are printed, such as the 2 in
  `73x more impact resistant 2`.
  It skips tables, headings and captions, so markers there stay plain digits,
  such as `37-1/2" 8`.
- `FormattingFallbackMode.HTML` writes formatting that markdown has no syntax
  for, such as superscript, as HTML tags.
  So the marker comes out as `resistant<sup>2</sup>` and can be told apart from
  a value.
  Footnotes are found by this leading `<sup>n</sup>`, not by Docling's
  footnote label, which marks only 2 of the 24 answer-key footnotes.
- Text printed on images is exported, such as the Impervia frame colors
  `Brown` and `Black`, which the default export drops.
- HTML is not escaped, so `&` stays `&` instead of `&amp;`.
- Images get no `<!-- image -->` placeholder.
  It carries no content, and on outlined pages, where the text is drawn as
  shapes, it made the page look non-empty, so the OCR retry never ran.
- OCR is off on the first pass, because on text pages it adds junk characters
  read from window icons and doubles the time.
  Pages that come back empty are converted again with OCR on.

Its cleanup and post-processing repair what a measurement over the answer key
and 24 extra Pella PDFs found:
- Control characters: bell characters before list items, headings and
  footnote text, and some manuals' bullet glyphs written as U+0083.
- Dot leaders in manuals' tables of contents, over a hundred dots per line.
- "See back cover for disclosures" lines on two spec sheets.
- Compounds split by a line break inside a table cell, `Double- Hung`.
"""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from catalog_rag.convert import PageMarkdown, convert_with_ocr_retry
from catalog_rag.repairs import (
    collapse_dot_leaders,
    rejoin_split_compounds,
    remove_back_cover_lines,
    remove_control_characters,
)

# TYPE_CHECKING is False when the program runs and True for mypy, so these
# imports exist only for the type hints and are never executed.
# A top-level import would load Docling, about 2 seconds, whenever anything
# imports this module: the registry, every test run, every pymupdf4llm run.
# Hints that Python would evaluate, such as return types, name them as quoted
# strings, and the real imports happen inside the functions on first use.
if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter
    from docling_core.types.doc.document import DoclingDocument


class DoclingConverter:
    """Converts PDFs with Docling, OCR off with a retry of empty pages."""

    name = "docling"

    def __init__(self) -> None:
        """Start without Docling loaded, it is imported on the first conversion."""
        self._document_converters: dict[bool, DocumentConverter] = {}

    def convert(self, path: Path) -> list[PageMarkdown]:
        """Convert a PDF to Docling's raw markdown, one page per PDF page.

        Args:
            path: The PDF to convert.

        Returns:
            One page per page of the file, in page order, OCR pages flagged.
        """
        return convert_with_ocr_retry(path, self.convert_pages)

    def convert_pages(
        self, path: Path, page_numbers: Sequence[int] | None, ocr: bool
    ) -> list[PageMarkdown]:
        """Convert selected pages of a PDF with Docling, OCR on or off.

        This is the `PageConverter` that `convert` passes to
        `convert_with_ocr_retry`.

        Args:
            path: The PDF to convert.
            page_numbers: 1-based page numbers, or None for every page.
            ocr: Whether to run OCR, the pages are flagged with it.

        Returns:
            The requested pages in page order.
        """
        converter = self._document_converter(ocr)
        # Each Docling conversion returns one DoclingDocument, and its `pages`
        # maps the original 1-based page numbers it holds to their page data.
        # Without page numbers that is one document holding every page.
        # Docling converts one contiguous range per call, so pages [1, 2, 5]
        # give two documents, one with pages 1 and 2 and one with page 5.
        if page_numbers is None:
            documents = [converter.convert(path).document]
        else:
            documents = [
                converter.convert(path, page_range=page_range).document
                for page_range in page_ranges(page_numbers)
            ]
        return [
            PageMarkdown(
                page_number=number, markdown=_page_markdown(document, number), ocr=ocr
            )
            for document in documents
            for number in sorted(document.pages)
        ]

    def clean(self, page: PageMarkdown) -> PageMarkdown:
        """Remove control characters, dot leaders and back-cover lines.

        Args:
            page: A page from `convert`.

        Returns:
            The page with its markdown cleaned.
        """
        markdown = remove_control_characters(page.markdown)
        markdown = remove_back_cover_lines(collapse_dot_leaders(markdown))
        return replace(page, markdown=markdown)

    def post_process(self, page: PageMarkdown) -> PageMarkdown:
        """Rejoin compounds split by a line break, such as `Double- Hung`.

        Args:
            page: A page from `clean`.

        Returns:
            The page with its markdown repaired.
        """
        return replace(page, markdown=rejoin_split_compounds(page.markdown))

    def _document_converter(self, ocr: bool) -> "DocumentConverter":
        # Building a DocumentConverter loads Docling's models, which takes seconds.
        # So one is built per OCR setting on first use and reused afterwards.
        if ocr not in self._document_converters:
            self._document_converters[ocr] = _build_document_converter(ocr)
        return self._document_converters[ocr]


def page_ranges(page_numbers: Sequence[int]) -> list[tuple[int, int]]:
    """Group 1-based page numbers into contiguous first-to-last ranges.

    Docling converts one contiguous `page_range` per call.

    Args:
        page_numbers: Page numbers in ascending order.

    Returns:
        One (first, last) range per run of consecutive numbers.

    Example:
        >>> page_ranges([1, 2, 5, 7, 8])
        [(1, 2), (5, 5), (7, 8)]
    """
    ranges: list[tuple[int, int]] = []
    for number in page_numbers:
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], number)
        else:
            ranges.append((number, number))
    return ranges


def _build_document_converter(ocr: bool) -> "DocumentConverter":
    # Imported here because importing Docling takes about 2 seconds, which
    # every test run and every run with another converter would pay.
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        ScriptPositionOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(
        # Recovers footnote markers as superscripts, off by default.
        script_position_options=ScriptPositionOptions(enabled=True),
        do_ocr=ocr,
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def _page_markdown(document: "DoclingDocument", page_number: int) -> str:
    from docling_core.types.doc.base import FormattingFallbackMode

    return document.export_to_markdown(
        page_no=page_number,
        # Superscripts as <sup>, the footnote markers.
        formatting_fallback_mode=FormattingFallbackMode.HTML,
        # Text printed on images, such as the frame color names.
        traverse_pictures=True,
        escape_html=False,
        # No "<!-- image -->" placeholders: they carry no content, and a page of
        # only images (outlined text) must look empty so it is retried with OCR.
        image_placeholder="",
    )
