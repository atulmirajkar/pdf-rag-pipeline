"""Turning cleaned markdown pages into chunks."""

from typing import Literal

from catalog_rag.convert import ID_SEPARATOR

ChunkKind = Literal["body", "table_row", "footnote", "table"]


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
