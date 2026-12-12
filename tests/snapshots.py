"""Docling's raw snapshots of the answer-key pages, read as later steps see them."""

from pathlib import Path

from catalog_rag.convert import PageMarkdown
from catalog_rag.docling_converter import DoclingConverter
from catalog_rag.footnotes import link_footnotes

SNAPSHOTS = Path(__file__).parent / "fixtures" / "raw" / "docling"


def normalized_snapshot(source: str, page_number: int) -> str:
    """Return Docling's raw snapshot of an answer-key page after its cleanup.

    Args:
        source: The PDF's file name, such as "impervia-spec-sheet-pros.pdf".
        page_number: 1-based page number.

    Returns:
        The page markdown after the converter's clean and post_process steps.
    """
    markdown = (SNAPSHOTS / source / f"p{page_number}.md").read_text(encoding="utf-8")
    page = PageMarkdown(page_number=page_number, markdown=markdown, ocr=False)
    converter = DoclingConverter()
    return converter.post_process(converter.clean(page)).markdown


def linked_body(source: str, page_number: int) -> str:
    """Return an answer-key page's body after footnote linking over its PDF.

    Args:
        source: The PDF's file name, such as "impervia-spec-sheet-pros.pdf".
        page_number: 1-based page number.

    Returns:
        The page text with footnote lines blanked and linked markers written as
        link tokens, as chunking reads it.

    Example:
        Defender p1's ENERGY STAR claim links footnote 1, the first footnote on
        page 1, whose own line is blanked:

        >>> body = linked_body("defender-series-vinyl-windows-spec-sheet.pdf", 1)
        >>> 'in Florida and beyond.<sup data-fn="1:0">1</sup>' in body
        True
        >>> "Some Pella products may not meet ENERGY STAR" in body
        False
    """
    page_numbers: list[int] = sorted(
        int(path.stem[1:]) for path in (SNAPSHOTS / source).glob("p*.md")
    )
    pages: dict[int, str] = {n: normalized_snapshot(source, n) for n in page_numbers}
    return link_footnotes(pages)[page_number].body
