"""Tests for source identity and the converter steps in the loading step."""

import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

from catalog_rag.convert import PageMarkdown, convert_normalized, source_of
from catalog_rag.registry import CONVERTERS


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


@dataclass
class RecordingConverter:
    """Records the order its steps run in and tags the text each step touched."""

    name: str = "recording"
    steps: list[str] = field(default_factory=list)

    def convert(self, path: Path) -> list[PageMarkdown]:
        """Return two raw pages."""
        self.steps.append("convert")
        return [
            PageMarkdown(page_number=number, markdown=f"raw {number}", ocr=False)
            for number in (1, 2)
        ]

    def clean(self, page: PageMarkdown) -> PageMarkdown:
        """Tag the page as cleaned."""
        self.steps.append(f"clean {page.page_number}")
        return replace(page, markdown=page.markdown + " cleaned")

    def post_process(self, page: PageMarkdown) -> PageMarkdown:
        """Tag the page as post-processed."""
        self.steps.append(f"post_process {page.page_number}")
        return replace(page, markdown=page.markdown + " post-processed")


def test_steps_run_convert_then_clean_then_post_process_on_every_page() -> None:
    converter = RecordingConverter()

    pages = convert_normalized(converter, Path("spec.pdf"))

    assert [page.markdown for page in pages] == [
        "raw 1 cleaned post-processed",
        "raw 2 cleaned post-processed",
    ]
    assert converter.steps == [
        "convert",
        "clean 1",
        "post_process 1",
        "clean 2",
        "post_process 2",
    ]


@pytest.mark.parametrize("key", sorted(CONVERTERS))
def test_every_converter_is_registered_under_its_own_name(key: str) -> None:
    assert CONVERTERS[key].name == key
