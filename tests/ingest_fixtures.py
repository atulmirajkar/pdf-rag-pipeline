"""Small catalog documents shared by the ingest and query tests."""

from pathlib import Path

COLORS = (
    b"## Colors\n\nWhite\n\n| Style | Width |\n|---|---|\n| Vent Awning | 20 in |\n"
)
WARRANTY = (
    b"## Warranty\n\nBacked by one of the strongest limited lifetime warranties.\n"
)


def write_docs(root: Path, files: dict[str, bytes]) -> Path:
    """Write source files under the test docs directory and return it."""
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return root
