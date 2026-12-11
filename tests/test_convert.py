"""Tests for source identity in the loading step."""

import unicodedata
from pathlib import PurePosixPath, PureWindowsPath

import pytest

from catalog_rag.convert import source_of


@pytest.mark.parametrize(
    ("path", "root", "expected"),
    [
        (
            PurePosixPath("docs/impervia-spec-sheet-pros.pdf"),
            PurePosixPath("docs"),
            "impervia-spec-sheet-pros.pdf",
        ),
        (
            PurePosixPath("docs/dealer-a/spec.pdf"),
            PurePosixPath("docs"),
            "dealer-a/spec.pdf",
        ),
        (
            PurePosixPath("docs/dealer-a/spec.md"),
            PurePosixPath("docs"),
            "dealer-a/spec.md",
        ),
        (
            PurePosixPath("./docs/dealer-b/spec.pdf"),
            PurePosixPath("./docs"),
            "dealer-b/spec.pdf",
        ),
        (
            PurePosixPath("/repo/docs/Dealer-A/Spec.PDF"),
            PurePosixPath("/repo/docs"),
            "Dealer-A/Spec.PDF",
        ),
        (
            PureWindowsPath(r"C:\repo\docs\dealer-a\spec.pdf"),
            PureWindowsPath(r"C:\repo\docs"),
            "dealer-a/spec.pdf",
        ),
    ],
)
def test_source_is_relative_slash_separated_path_with_extension(
    path: PurePosixPath | PureWindowsPath,
    root: PurePosixPath | PureWindowsPath,
    expected: str,
) -> None:
    assert source_of(path, root) == expected


def test_source_is_nfc_normalized() -> None:
    # macOS can return decomposed names, which must not produce a second id.
    decomposed = unicodedata.normalize("NFD", "café.pdf")
    source = source_of(PurePosixPath("docs") / decomposed, PurePosixPath("docs"))
    assert source == unicodedata.normalize("NFC", "café.pdf")


def test_source_with_double_colon_is_rejected() -> None:
    with pytest.raises(ValueError, match="::"):
        source_of(PurePosixPath("docs/a::b.pdf"), PurePosixPath("docs"))


def test_path_outside_root_is_rejected() -> None:
    with pytest.raises(ValueError, match="not under"):
        source_of(PurePosixPath("other/spec.pdf"), PurePosixPath("docs"))
