"""Tests for walking the docs root and loading each file as markdown pages."""

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest

from catalog_rag.convert import PageMarkdown, load_documents
from catalog_rag.huggingface_download import ModelUnavailableError


@dataclass
class FakeConverter:
    """Records the paths it converts and returns two pages per file."""

    failing: frozenset[str] = frozenset()
    calls: list[str] = field(default_factory=list)

    name: str = "fake"

    def convert(self, path: Path) -> list[PageMarkdown]:
        """Convert `path`, raising for names listed in `failing`."""
        self.calls.append(path.name)
        if path.name in self.failing:
            raise RuntimeError(f"cannot open {path.name}")
        return [
            PageMarkdown(page_number=1, markdown=f"# {path.stem}", ocr=False),
            PageMarkdown(page_number=2, markdown="", ocr=True),
        ]

    def clean(self, page: PageMarkdown) -> PageMarkdown:
        """Mark the page as cleaned, so tests can see the step ran."""
        return replace(page, markdown=page.markdown + " [cleaned]")

    def post_process(self, page: PageMarkdown) -> PageMarkdown:
        """Mark the page as post-processed, so tests can see the step ran."""
        return replace(page, markdown=page.markdown + " [post-processed]")


def write(root: Path, relative: str, content: bytes = b"text") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def test_walk_is_recursive_and_sorted_by_source(tmp_path: Path) -> None:
    for relative in ["b.md", "dealer-b/spec.pdf", "dealer-a/spec.pdf", "a.txt"]:
        write(tmp_path, relative)

    result = load_documents(tmp_path, FakeConverter())

    assert [document.source for document in result.documents] == [
        "a.txt",
        "b.md",
        "dealer-a/spec.pdf",
        "dealer-b/spec.pdf",
    ]
    assert result.failed_sources == frozenset()


@pytest.mark.parametrize("name", ["notes.md", "notes.txt", "NOTES.MD"])
def test_text_files_are_read_as_one_page_without_conversion(
    tmp_path: Path, name: str
) -> None:
    write(tmp_path, name, b"## Colors\nWhite, Almond\n")
    converter = FakeConverter()

    (document,) = load_documents(tmp_path, converter).documents

    assert document.pages == (
        PageMarkdown(page_number=1, markdown="## Colors\nWhite, Almond\n", ocr=False),
    )
    assert converter.calls == []


@pytest.mark.parametrize("name", ["spec.pdf", "Spec.PDF"])
def test_pdf_pages_come_from_the_converter(tmp_path: Path, name: str) -> None:
    write(tmp_path, name)
    converter = FakeConverter()

    (document,) = load_documents(tmp_path, converter).documents

    assert document.source == name
    assert document.path == tmp_path / name
    assert [page.page_number for page in document.pages] == [1, 2]
    stem = Path(name).stem
    assert document.pages[0].markdown == f"# {stem} [cleaned] [post-processed]"
    assert converter.calls == [name]


@pytest.mark.parametrize("name", ["spec.docx", ".DS_Store", "photo.png", "README"])
def test_unsupported_files_are_ignored(tmp_path: Path, name: str) -> None:
    write(tmp_path, name)
    converter = FakeConverter()

    result = load_documents(tmp_path, converter)

    assert result.documents == ()
    assert result.failed_sources == frozenset()
    assert converter.calls == []


def test_failing_file_is_logged_and_the_rest_load(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    for relative in ["a.pdf", "dealer-a/broken.pdf", "z.md"]:
        write(tmp_path, relative)

    with caplog.at_level(logging.ERROR):
        result = load_documents(tmp_path, FakeConverter(frozenset({"broken.pdf"})))

    assert [document.source for document in result.documents] == ["a.pdf", "z.md"]
    assert result.failed_sources == frozenset({"dealer-a/broken.pdf"})
    assert "dealer-a/broken.pdf" in caplog.text


def test_path_with_id_separator_counts_as_failed(tmp_path: Path) -> None:
    write(tmp_path, "a::b.pdf")
    write(tmp_path, "ok.md")
    converter = FakeConverter()

    result = load_documents(tmp_path, converter)

    assert [document.source for document in result.documents] == ["ok.md"]
    assert result.failed_sources == frozenset({"a::b.pdf"})
    assert converter.calls == []


def test_loaded_and_failed_sources_use_the_same_normalized_relative_name(
    tmp_path: Path,
) -> None:
    write(tmp_path, "Cafe\u0301/spec.md")
    write(tmp_path, "Cafe\u0301/spec::bad.md")

    result = load_documents(tmp_path, FakeConverter())

    assert [document.source for document in result.documents] == ["Café/spec.md"]
    assert result.failed_sources == frozenset({"Café/spec::bad.md"})


def test_text_file_that_is_not_utf8_counts_as_failed(tmp_path: Path) -> None:
    write(tmp_path, "latin1.txt", "-40\xbaF".encode("latin-1"))

    result = load_documents(tmp_path, FakeConverter())

    assert result.documents == ()
    assert result.failed_sources == frozenset({"latin1.txt"})


def test_missing_root_raises(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        load_documents(tmp_path / "missing", FakeConverter())


def test_a_model_that_cannot_be_downloaded_stops_the_load_instead_of_failing_files(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Docling's models are fetched on the first PDF: every PDF would fail for
    # the same reason, which is not the file's fault.
    class Unavailable(FakeConverter):
        def convert(self, path: Path) -> list[PageMarkdown]:
            raise ModelUnavailableError("could not download Docling's models")

    write(tmp_path, "defender.pdf")
    write(tmp_path, "impervia.pdf")

    with pytest.raises(ModelUnavailableError):
        load_documents(tmp_path, Unavailable())
    assert "failed to load" not in caplog.text


def test_each_file_is_announced_before_it_loads(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # A 49-page manual converts for a minute or two, so the line names the
    # file while it runs, numbered against the whole folder.
    for relative in ["dealer-a/spec.pdf", "notes.md", "broken.pdf"]:
        write(tmp_path, relative)

    with caplog.at_level(logging.INFO, logger="catalog_rag.convert"):
        load_documents(tmp_path, FakeConverter(frozenset({"broken.pdf"})))

    announced = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert announced == [
        "converting 1/3 broken.pdf",
        "converting 2/3 dealer-a/spec.pdf",
        "reading 3/3 notes.md",
    ]
