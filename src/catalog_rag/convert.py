"""Loading files and converting them to markdown per page."""

import logging
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePath

logger = logging.getLogger(__name__)

ID_SEPARATOR = "::"
TEXT_SUFFIXES = frozenset({".md", ".txt"})
CONVERTED_SUFFIXES = frozenset({".pdf"})


@dataclass(frozen=True, slots=True)
class PageMarkdown:
    """The markdown of one page, as a converter returns it.

    Attributes:
        page: 1-based page number.
        markdown: The page content as markdown.
        ocr: True when the text came from OCR, which is lower quality.
    """

    page: int
    markdown: str
    ocr: bool


Converter = Callable[[Path], list[PageMarkdown]]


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
            pages = [PageMarkdown(page=1, markdown=path.read_text("utf-8"), ocr=False)]
        else:
            pages = converter(path)
    except Exception:
        logger.exception("failed to load %s", _relative_name(path, root))
        return None
    return LoadedDocument(source=source, path=path, pages=tuple(pages))
