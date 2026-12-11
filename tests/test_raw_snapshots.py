"""Snapshot tests for the converter's raw markdown of every answer-key page.

The fixtures in `tests/fixtures/raw/<source>/p<n>.md` hold exactly what the
converter returns for each page, before any cleanup.
They serve two purposes.

Real test inputs.
Unit tests for cleanup, tables and footnotes copy short real lines from these
files instead of inventing strings, and run in milliseconds without a PDF.
For example, `impervia-spec-sheet-pros.pdf/p2.md` holds the row
`|Vent Casement|17-1/2"|20"|37-1/2"<sup>8</sup>|79-1/2"|...` with its
footnote marker, and the Defender page 2 header holds the split cells
`Perf|ormance Va|lues`.

A converter change detector.
Everything downstream depends on the exact converter text.
If an upgrade of pymupdf4llm or onnxruntime moves a `<sup>` marker or splits
a cell differently, the test fails here with a diff of the changed lines,
instead of a later golden test failing with no hint whether the converter or
the cleanup caused it.

How to use them:
- Day to day nothing, they run with `uv run pytest`.
- When this test fails after an upgrade, read the diff.
  If the change is acceptable, rewrite the fixtures with
  `uv run pytest tests/test_raw_snapshots.py --force-regen` and commit them
  with the upgrade, otherwise stay on the pinned version.
- When writing a test that needs converter output, copy the lines from here.
"""

from functools import cache
from pathlib import Path

import pymupdf
import pytest
from pytest_regressions.file_regression import FileRegressionFixture

from catalog_rag.pymupdf4llm_converter import PyMuPdf4LlmConverter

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


def snapshot_path(source: str, page_number: int) -> Path:
    """Return where a page's snapshot lives, such as `raw/<source>/p2.md`."""
    return FIXTURES / source / f"p{page_number}.md"


@cache
def converted(source: str) -> dict[int, str]:
    """Convert one answer-key PDF once and return its markdown by page number."""
    pages = PyMuPdf4LlmConverter().convert(DOCS / source)
    return {page.page_number: page.markdown for page in pages}


@pytest.mark.slow
@pytest.mark.parametrize(("source", "page_number"), answer_key_pages())
def test_raw_markdown_matches_snapshot(
    source: str, page_number: int, file_regression: FileRegressionFixture
) -> None:
    # Fixed encoding and newline keep the fixture bytes the same on every OS.
    file_regression.check(
        converted(source)[page_number],
        fullpath=snapshot_path(source, page_number),
        encoding="utf-8",
        newline="\n",
    )


def test_every_snapshot_belongs_to_an_answer_key_page() -> None:
    # A removed or renamed PDF must not leave a stale fixture behind.
    expected = {snapshot_path(*page) for page in answer_key_pages()}
    assert set(FIXTURES.rglob("*.md")) == expected
