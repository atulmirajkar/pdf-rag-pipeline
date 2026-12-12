"""Docling's raw snapshots of the answer-key pages, read as later steps see them."""

from pathlib import Path

from catalog_rag.convert import PageMarkdown
from catalog_rag.docling_converter import DoclingConverter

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
