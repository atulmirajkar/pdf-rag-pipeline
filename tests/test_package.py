"""Checks that tests run against the installed package, not the working tree."""

from pathlib import Path

import catalog_rag


def test_package_is_imported_from_src_layout() -> None:
    # A copy of the package outside src/ would shadow the installed one.
    # That would hide packaging mistakes until a clean install.
    package_dir = Path(catalog_rag.__file__).resolve().parent
    assert package_dir.parent.name == "src"
