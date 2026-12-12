"""Snapshot tests for each converter's raw markdown of every answer-key page.

The fixtures in `tests/fixtures/raw/<converter>/<source>/p<n>.md` hold exactly
what each registered converter's `convert` returns for each page, before its
`clean` and `post_process`.
They serve two purposes.

Real test inputs.
Unit tests for cleanup, tables and footnotes copy short real lines from these
files instead of inventing strings, and run in milliseconds without a PDF.
For example, Docling's `impervia-spec-sheet-pros.pdf/p1.md` holds
`73x more impact resistant<sup>2</sup>` with its footnote marker, and its
Impervia page 2 table holds `37-1/2" 8`, a marker Docling does not recover.
pymupdf4llm's Defender page 2 header holds the split cells
`Perf|ormance Va|lues`.

A converter change detector.
Everything downstream depends on the exact converter text.
If an upgrade of Docling, pymupdf4llm or onnxruntime moves a `<sup>` marker or
splits a cell differently, the test fails here with a diff of the changed lines,
instead of a later golden test failing with no hint whether the converter or
the cleanup caused it.

How to use them:
- Day to day nothing, they run with `uv run pytest`.
  Docling's run only with `--docling-snapshots`: its layout models give slightly
  different output on x86-64 than on arm64, where the snapshots are written,
  such as a heading read as plain text, so they are compared on purpose, on
  the machine that writes them.
- When this test fails after an upgrade, read the diff.
  If the change is acceptable, rewrite the fixtures with
  `uv run pytest tests/test_raw_snapshots.py --docling-snapshots --force-regen`
  and commit them with the upgrade, otherwise stay on the pinned version.
- When writing a test that needs converter output, copy the lines from the
  folder of the converter it serves.
"""

from functools import cache
from pathlib import Path

import pymupdf
import pytest
from _pytest.mark import ParameterSet
from pytest_regressions.file_regression import FileRegressionFixture

from catalog_rag.registry import CONVERTERS

DOCS = Path(__file__).parent.parent / "docs"
FIXTURES = Path(__file__).parent / "fixtures" / "raw"


def answer_key_pages() -> list[tuple[str, int]]:
    """List (source, page number) for every page of every PDF in docs/.

    Page counts come from pymupdf directly, which takes milliseconds, so the
    list is known when pytest collects the tests, before any conversion runs.
    """
    pages = []
    for path in sorted(DOCS.glob("*.pdf")):
        with pymupdf.open(path) as document:
            pages += [(path.name, number) for number in range(1, len(document) + 1)]
    return pages


def snapshot_path(converter_name: str, source: str, page_number: int) -> Path:
    """Return where a page's snapshot lives, such as `raw/docling/<source>/p2.md`."""
    return FIXTURES / converter_name / source / f"p{page_number}.md"


@cache
def converted(converter_name: str, source: str) -> dict[int, str]:
    """Convert one answer-key PDF once per converter, markdown by page number."""
    pages = CONVERTERS[converter_name].convert(DOCS / source)
    return {page.page_number: page.markdown for page in pages}


@pytest.mark.slow
def converter_cases() -> list[ParameterSet]:
    """One case per registered converter, Docling's only on request."""
    return [
        pytest.param(name, marks=[pytest.mark.docling_snapshot])
        if name == "docling"
        else pytest.param(name)
        for name in CONVERTERS
    ]


@pytest.mark.parametrize("converter_name", converter_cases())
@pytest.mark.parametrize(("source", "page_number"), answer_key_pages())
def test_raw_markdown_matches_snapshot(
    converter_name: str,
    source: str,
    page_number: int,
    file_regression: FileRegressionFixture,
) -> None:
    # Fixed encoding and newline keep the fixture bytes the same on every OS.
    file_regression.check(
        converted(converter_name, source)[page_number],
        fullpath=snapshot_path(converter_name, source, page_number),
        encoding="utf-8",
        newline="\n",
    )


def test_every_snapshot_belongs_to_an_answer_key_page() -> None:
    # A removed or renamed PDF must not leave a stale fixture behind.
    expected = {
        snapshot_path(name, *page) for name in CONVERTERS for page in answer_key_pages()
    }
    assert set(FIXTURES.rglob("*.md")) == expected
