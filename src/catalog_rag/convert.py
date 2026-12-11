"""Loading files and converting them to markdown per page."""

import unicodedata
from pathlib import PurePath

ID_SEPARATOR = "::"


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
