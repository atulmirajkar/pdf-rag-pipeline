"""Loading files and converting them to markdown per page."""

import logging
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePath

import pymupdf4llm

logger = logging.getLogger(__name__)

ID_SEPARATOR = "::"
TEXT_SUFFIXES = frozenset({".md", ".txt"})
CONVERTED_SUFFIXES = frozenset({".pdf"})


@dataclass(frozen=True, slots=True)
class PageMarkdown:
    """The markdown of one page, as a converter returns it.

    Attributes:
        page_number: 1-based page number.
        markdown: The page content as markdown.
        ocr: True when the text came from OCR, which is lower quality.
    """

    page_number: int
    markdown: str
    ocr: bool


Converter = Callable[[Path], list[PageMarkdown]]

# Converts the given 1-based pages of a file, or all pages for None, with OCR
# on or off.
PageConverter = Callable[[Path, Sequence[int] | None, bool], list[PageMarkdown]]


@dataclass(frozen=True, slots=True)
class LoadedDocument:
    """One file under the docs root, as markdown pages.

    Attributes:
        source: The file's identity, see `source_of`.
        path: Where the file was read from.
        pages: Its pages in page order.
    """

    source: str
    path: Path
    pages: tuple[PageMarkdown, ...]


@dataclass(frozen=True, slots=True)
class LoadResult:
    """Everything one walk of the docs root produced.

    Attributes:
        documents: Loaded files, sorted by source.
        failed_sources: Sources that could not be loaded, so the storage sync
            keeps their previous rows and the run can exit non-zero.
    """

    documents: tuple[LoadedDocument, ...]
    failed_sources: frozenset[str]


def convert_with_ocr_retry(
    path: Path, convert_pages: PageConverter
) -> list[PageMarkdown]:
    """Convert with OCR off, then convert the pages that came back empty with OCR.

    OCR stays off by default because on pages with a text layer it adds junk to
    table cells and lost footnote markers.
    Only pages without a text layer are worth the 2 to 3 seconds of OCR per page.

    Args:
        path: The PDF to convert.
        convert_pages: Converts selected pages with OCR on or off.

    Returns:
        One page per page of the file, in page order, OCR pages flagged.
    """
    pages = convert_pages(path, None, False)
    empty_page_numbers = [
        page.page_number for page in pages if not page.markdown.strip()
    ]
    if not empty_page_numbers:
        return pages
    retried = {
        page.page_number: page for page in convert_pages(path, empty_page_numbers, True)
    }
    for number in empty_page_numbers:
        if not retried[number].markdown.strip():
            # A blank page is legitimate, but so is a missing Tesseract, which
            # the library reports as an empty page instead of an error.
            logger.warning("%s page %d has no text, even with OCR", path, number)
    return [retried.get(page.page_number, page) for page in pages]


def convert_pages_pymupdf4llm(
    path: Path, page_numbers: Sequence[int] | None, ocr: bool
) -> list[PageMarkdown]:
    """Convert selected pages of a PDF with pymupdf4llm, OCR on or off.

    This is the `PageConverter` that `convert_pymupdf4llm` passes to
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


def convert_pymupdf4llm(path: Path) -> list[PageMarkdown]:
    """Convert a PDF to markdown per page with pymupdf4llm, the default converter.

    Args:
        path: The PDF to convert.

    Returns:
        One page per page of the file, in page order, OCR pages flagged.
    """
    return convert_with_ocr_retry(path, convert_pages_pymupdf4llm)


CONVERTERS: dict[str, Converter] = {"pymupdf4llm": convert_pymupdf4llm}


def source_of(path: PurePath, root: PurePath) -> str:
    """Return a file's identity: its path relative to the docs root.

    The source keeps the extension, so `spec.pdf` and `spec.md` differ.
    It is relative so ids do not depend on where the repository is checked out.
    It uses `/` on every platform and Unicode NFC, because macOS can return
    decomposed file names while Linux keeps the bytes as written.

    Args:
        path: The file path, under `root`.
        root: The docs root given to ingest.

    Returns:
        The normalized source, such as "dealer-a/spec.pdf".

    Raises:
        ValueError: If `path` is not under `root`, or the source contains "::",
            which would make chunk ids ambiguous.
    """
    try:
        relative = path.relative_to(root)
    except ValueError as err:
        raise ValueError(f"{path} is not under the docs root {root}") from err
    source = unicodedata.normalize("NFC", "/".join(relative.parts))
    if ID_SEPARATOR in source:
        raise ValueError(f"source {source!r} contains {ID_SEPARATOR!r}")
    return source


def load_documents(root: Path, converter: Converter) -> LoadResult:
    """Load every supported file under `root`, recursively, sorted by source.

    `.md` and `.txt` files are read as one page, `.pdf` files go through
    `converter`, suffixes match regardless of case, other files are ignored.
    A file that fails is logged and skipped, so one damaged PDF does not stop
    the rest of the catalog from loading.

    Args:
        root: The docs root.
        converter: Turns one PDF into markdown pages.

    Returns:
        The loaded documents and the sources that failed.

    Raises:
        NotADirectoryError: If `root` is not a directory, because an empty
            result would otherwise look like an empty catalog.
    """
    if not root.is_dir():
        raise NotADirectoryError(f"docs root {root} is not a directory")
    paths = sorted(
        (path for path in root.rglob("*") if _is_supported(path)),
        key=lambda path: _relative_name(path, root),
    )
    documents: list[LoadedDocument] = []
    failed: set[str] = set()
    for path in paths:
        document = _load_one(path, root, converter)
        if document is None:
            failed.add(_relative_name(path, root))
        else:
            documents.append(document)
    return LoadResult(documents=tuple(documents), failed_sources=frozenset(failed))


def _relative_name(path: Path, root: Path) -> str:
    # Equals `source_of` for every valid file, and still names a file whose
    # path `source_of` rejects, so it can be sorted and reported as failed.
    return unicodedata.normalize("NFC", path.relative_to(root).as_posix())


def _is_supported(path: Path) -> bool:
    suffix = path.suffix.lower()
    return path.is_file() and suffix in TEXT_SUFFIXES | CONVERTED_SUFFIXES


def _load_one(path: Path, root: Path, converter: Converter) -> LoadedDocument | None:
    # Converters wrap third-party libraries that raise their own exception
    # types on damaged files, so any exception marks this one file as failed.
    # It is logged with its traceback and reported, never swallowed.
    try:
        source = source_of(path, root)
        if path.suffix.lower() in TEXT_SUFFIXES:
            pages = [
                PageMarkdown(page_number=1, markdown=path.read_text("utf-8"), ocr=False)
            ]
        else:
            pages = converter(path)
    except Exception:
        logger.exception("failed to load %s", _relative_name(path, root))
        return None
    return LoadedDocument(source=source, path=path, pages=tuple(pages))
