"""The pymupdf4llm converter, kept for comparison and as a swap target.

Its cleanup and post-processing return the page unchanged until its repairs
are built (picture text, table headers, footnote splitting, trademark
superscripts, page furniture), see design 01 section 5.1.
"""

from collections.abc import Sequence
from pathlib import Path

import pymupdf4llm

from catalog_rag.convert import PageMarkdown, convert_with_ocr_retry


class PyMuPdf4LlmConverter:
    """Converts PDFs with pymupdf4llm, OCR off with a retry of empty pages."""

    name = "pymupdf4llm"

    def convert(self, path: Path) -> list[PageMarkdown]:
        """Convert a PDF to pymupdf4llm's raw markdown, one page per PDF page.

        Args:
            path: The PDF to convert.

        Returns:
            One page per page of the file, in page order, OCR pages flagged.
        """
        return convert_with_ocr_retry(path, convert_pages_pymupdf4llm)

    def clean(self, page: PageMarkdown) -> PageMarkdown:
        """Return the page unchanged, no cleanup is built yet.

        Args:
            page: A page from `convert`.

        Returns:
            The same page.
        """
        return page

    def post_process(self, page: PageMarkdown) -> PageMarkdown:
        """Return the page unchanged, no structural repair is built yet.

        Args:
            page: A page from `clean`.

        Returns:
            The same page.
        """
        return page


def convert_pages_pymupdf4llm(
    path: Path, page_numbers: Sequence[int] | None, ocr: bool
) -> list[PageMarkdown]:
    """Convert selected pages of a PDF with pymupdf4llm, OCR on or off.

    This is the `PageConverter` that `PyMuPdf4LlmConverter.convert` passes to
    `convert_with_ocr_retry`.

    Args:
        path: The PDF to convert.
        page_numbers: 1-based page numbers, or None for every page.
        ocr: Whether to force OCR, the pages are flagged with it.

    Returns:
        The requested pages in page order.

    Raises:
        TypeError: If pymupdf4llm returns a page in an unexpected shape.
    """
    # pymupdf4llm takes 0-based page indexes and reports 1-based page numbers.
    indexes = None if page_numbers is None else [number - 1 for number in page_numbers]
    page_chunks = pymupdf4llm.to_markdown(
        str(path),
        pages=indexes,
        page_chunks=True,
        use_ocr=ocr,
        force_ocr=ocr,
        show_progress=False,
    )
    return [page_from_pymupdf4llm(chunk, ocr) for chunk in page_chunks]


def page_from_pymupdf4llm(chunk: object, ocr: bool) -> PageMarkdown:
    """Read one pymupdf4llm page chunk into a typed page.

    pymupdf4llm returns untyped dicts, so the fields used here are checked
    instead of trusted.
    A library upgrade that changes their shape fails the file loudly instead
    of producing wrong page numbers or text such as "None".

    Args:
        chunk: One item of `pymupdf4llm.to_markdown(..., page_chunks=True)`,
            such as `{"metadata": {"page_number": 2, ...}, "text": "...", ...}`.
        ocr: Whether the page was converted with OCR.

    Returns:
        The page with its 1-based number and markdown.

    Raises:
        TypeError: If the chunk lacks `metadata.page_number` as an int or
            `text` as a str.
    """
    match chunk:
        case {"metadata": {"page_number": int(page_number)}, "text": str(text)} if (
            not isinstance(page_number, bool)
        ):
            return PageMarkdown(page_number=page_number, markdown=text, ocr=ocr)
        case _:
            raise TypeError(f"unexpected pymupdf4llm page chunk: {chunk!r:.200}")
