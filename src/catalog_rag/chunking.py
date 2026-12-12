"""Turning cleaned markdown pages into chunks."""

import re
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any, Literal

from catalog_rag.convert import ID_SEPARATOR

ChunkKind = Literal["body", "table_row", "footnote", "table"]

# File names separate words with hyphens and underscores, sometimes several in a
# row, and the model reads the title better as plain words.
_TITLE_SEPARATORS = re.compile(r"[-_]+")


def chunk_id(source: str, page: int, kind: ChunkKind, index: int) -> str:
    """Build the stable chunk id used as the database primary key.

    Ids are position-based, so the same input gives the same ids on every run,
    which upserts and the links between chunks rely on.

    Args:
        source: Path relative to the docs root, with extension.
        page: 1-based page number.
        kind: Chunk kind.
            "body", "table_row" and "footnote" are embedded and searched.
            "table" is the parent record of one whole table, stored but never
            embedded, fetched at query time when results share its id.
        index: 0-based position among the chunks of this kind on this page.

    Returns:
        An id such as "impervia-spec-sheet-pros.pdf::p2::table_row::2".

    Raises:
        ValueError: If page is below 1, index is negative, or source contains "::".
    """
    if page < 1:
        raise ValueError(f"page must be 1 or more, got {page}")
    if index < 0:
        raise ValueError(f"index must be 0 or more, got {index}")
    if ID_SEPARATOR in source:
        raise ValueError(f"source {source!r} contains {ID_SEPARATOR!r}")
    return ID_SEPARATOR.join([source, f"p{page}", kind, str(index)])


def context_prefix(metadata: Mapping[str, Any]) -> str:
    """Build the context prefix put before a chunk's text when it is embedded.

    A table row such as "Min. Width: 17 1/2"" says nothing about which product
    it belongs to, so the prefix adds the document title, the page and the
    section heading.
    Ingest and the reranker at query time both call this function with the
    chunk's metadata, so the prefix is never stored and both see the same text.
    Its length is not checked here: the longest prefix measured in the corpus
    is 40 tokens, so one over the budget points to a parsing error and fails
    where the embedded text is assembled with the model's token counter.

    Args:
        metadata: Chunk metadata with "source" (path relative to the docs root,
            with extension), "page" (1-based) and an optional "section".
            Other keys are ignored.

    Returns:
        "<title> | page <n> | <section> | ", or "<title> | page <n> | " when the
        section is missing, None or empty.
        The title is the file name without folders or extension, with runs of
        "-" and "_" read as one space and case kept.

    Raises:
        KeyError: If "source" or "page" is missing.
        TypeError: If source is not a string, page not an int, or section
            neither a string nor None.
        ValueError: If page is below 1.

    Example:
        >>> context_prefix(
        ...     {
        ...         "source": "impervia-spec-sheet-pros.pdf",
        ...         "page": 2,
        ...         "section": "Product Specifications",
        ...     }
        ... )
        'impervia spec sheet pros | page 2 | Product Specifications | '
        >>> context_prefix({"source": "dealer-a/spec.pdf", "page": 1})
        'spec | page 1 | '
    """
    source = metadata["source"]
    page = metadata["page"]
    section = metadata.get("section")
    if not isinstance(source, str):
        raise TypeError(f"source must be a string, got {source!r}")
    # bool is a subclass of int, but True as a page number is a bug upstream.
    if not (isinstance(page, int) and not isinstance(page, bool)):
        raise TypeError(f"page must be an int, got {page!r}")
    if page < 1:
        raise ValueError(f"page must be 1 or more, got {page}")
    if section is not None and not isinstance(section, str):
        raise TypeError(f"section must be a string or None, got {section!r}")

    title = _TITLE_SEPARATORS.sub(" ", PurePosixPath(source).stem)
    parts: list[str] = [title, f"page {page}"]
    if section:
        parts.append(section)
    return " | ".join(parts) + " | "
