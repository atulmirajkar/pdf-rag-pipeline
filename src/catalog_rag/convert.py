"""Loading files and converting them to normalized markdown per page.

Each PDF converter implements `Converter`: its raw conversion, its cleanup and
its post-processing, which together give normalized markdown.
- Footnote markers are in `<sup>`, such as `resistant<sup>2</sup>`.
- Each footnote is its own item and starts with its marker.
- Tables are pipe tables with grouped headers joined into one cell.
- Text printed on images is plain text.
- Page furniture, such as copyright lines, is left out.
- Values are kept exactly as printed.
- Pages read with OCR are flagged.
Everything after loading reads only that contract.
"""

import logging
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Protocol

from catalog_rag.huggingface_download import ModelUnavailableError

logger = logging.getLogger(__name__)

ID_SEPARATOR = "::"
TEXT_SUFFIXES = frozenset({".md", ".txt"})
CONVERTED_SUFFIXES = frozenset({".pdf"})

# The repository's docs folder, the docs root every command line reads by
# default; requirements.txt and the Dockerfile install the package in editable
# mode, so src/catalog_rag/../../docs is the checkout's docs/.
DEFAULT_DOCS = Path(__file__).resolve().parents[2] / "docs"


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


class Converter(Protocol):
    """A PDF converter: raw conversion, then its own cleanup and post-processing.

    Implementations differ only inside these steps; `convert_normalized` runs
    them in a fixed order, so a converter is swapped by registering another
    implementation.

    Attributes:
        name: The key the converter is registered under, such as "docling".
    """

    name: str

    def convert(self, path: Path) -> list[PageMarkdown]:
        """Convert a PDF to the library's raw markdown, one page per PDF page."""
        ...

    def clean(self, page: PageMarkdown) -> PageMarkdown:
        """Remove this converter's noise from one page, such as page furniture."""
        ...

    def post_process(self, page: PageMarkdown) -> PageMarkdown:
        """Repair one page's structure to the contract, such as footnote markers."""
        ...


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


def convert_normalized(converter: Converter, path: Path) -> list[PageMarkdown]:
    """Convert a PDF and bring every page to the normalized markdown contract.

    This is the one place the steps run, always in this order, so no converter
    can skip or reorder them; cleanup comes first so structural repairs see
    text without noise.

    Args:
        converter: The converter to use.
        path: The PDF to convert.

    Returns:
        One normalized page per PDF page, in page order.
    """
    return [
        converter.post_process(converter.clean(page))
        for page in converter.convert(path)
    ]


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
        source = _relative_name(path, root)
    except ValueError as err:
        raise ValueError(f"{path} is not under the docs root {root}") from err
    if ID_SEPARATOR in source:
        raise ValueError(f"source {source!r} contains {ID_SEPARATOR!r}")
    return source


def load_documents(root: Path, converter: Converter) -> LoadResult:
    """Load every supported file under `root`, recursively, sorted by source.

    `.md` and `.txt` files are read as one page as they are, `.pdf` files go
    through `convert_normalized` with `converter`, suffixes match regardless of
    case, other files are ignored.
    A file that fails is logged and skipped, so one damaged PDF does not stop
    the rest of the catalog from loading.
    Each file is announced at INFO as it starts, such as
    "converting 3/24 pella-250-series-single-hung-adm.pdf", because that
    49-page manual converts for a minute or two with nothing else printed.

    Args:
        root: The docs root.
        converter: Turns one PDF into normalized markdown pages.

    Returns:
        The loaded documents and the sources that failed.

    Raises:
        NotADirectoryError: If `root` is not a directory, because an empty
            result would otherwise look like an empty catalog.
        ModelUnavailableError: If the converter's models cannot be downloaded,
            which would fail every file alike.
    """
    if not root.is_dir():
        raise NotADirectoryError(f"docs root {root} is not a directory")
    paths = sorted(
        (path for path in root.rglob("*") if _is_supported(path)),
        key=lambda path: _relative_name(path, root),
    )
    documents: list[LoadedDocument] = []
    failed: set[str] = set()
    for number, path in enumerate(paths, start=1):
        verb = "reading" if path.suffix.lower() in TEXT_SUFFIXES else "converting"
        name = _relative_name(path, root)
        logger.info("%s %d/%d %s", verb, number, len(paths), name)
        document = _load_one(path, root, converter)
        if document is None:
            failed.add(_relative_name(path, root))
        else:
            documents.append(document)
    return LoadResult(documents=tuple(documents), failed_sources=frozenset(failed))


def _relative_name(path: PurePath, root: PurePath) -> str:
    # `source_of` adds the id separator check on top of this name, so a file
    # it rejects, such as "spec::bad.md", is still named, sorted and reported.
    return unicodedata.normalize("NFC", "/".join(path.relative_to(root).parts))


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
            pages = convert_normalized(converter, path)
    except ModelUnavailableError:
        # A model that cannot be downloaded fails every file alike, so it
        # stops the run instead of being reported against this file.
        raise
    except Exception:
        logger.exception("failed to load %s", _relative_name(path, root))
        return None
    return LoadedDocument(source=source, path=path, pages=tuple(pages))
