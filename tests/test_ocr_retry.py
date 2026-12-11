"""Tests for the OCR retry of empty pages, shared by every PDF converter."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from catalog_rag.convert import PageMarkdown, convert_with_ocr_retry


@dataclass
class FakePageConverter:
    """Returns fixed text per page, with OCR text for pages that have none.

    Attributes:
        text_layer: Page number to the text returned with OCR off.
            Its keys are the pages of the fake file.
        ocr_text: Page number to the text returned with OCR on.
            A page missing here comes back empty, like a page OCR cannot read.
        calls: One entry per call, in call order, so tests can assert which
            pages were converted and how.
            Each entry is (page numbers, ocr): page numbers is None when the
            whole file was requested, otherwise the requested pages.
            For example [(None, False), ((1, 3), True)] means the whole file
            with OCR off, then pages 1 and 3 with OCR on.
    """

    text_layer: dict[int, str]
    ocr_text: dict[int, str] = field(default_factory=dict)
    calls: list[tuple[tuple[int, ...] | None, bool]] = field(default_factory=list)

    def __call__(
        self, path: Path, page_numbers: Sequence[int] | None, ocr: bool
    ) -> list[PageMarkdown]:
        """Convert the requested pages, or all of them when `page_numbers` is None."""
        requested = None if page_numbers is None else tuple(page_numbers)
        self.calls.append((requested, ocr))
        source = self.ocr_text if ocr else self.text_layer
        numbers = sorted(self.text_layer) if requested is None else requested
        return [
            PageMarkdown(page_number=number, markdown=source.get(number, ""), ocr=ocr)
            for number in numbers
        ]


def test_text_pages_are_not_retried() -> None:
    fake = FakePageConverter({1: "# Impervia", 2: "| Style | Min. Width |"})

    pages = convert_with_ocr_retry(Path("impervia.pdf"), fake)

    assert pages == [
        PageMarkdown(page_number=1, markdown="# Impervia", ocr=False),
        PageMarkdown(page_number=2, markdown="| Style | Min. Width |", ocr=False),
    ]
    assert fake.calls == [(None, False)]


@pytest.mark.parametrize("empty", ["", " \n", "\n\n\t"])
def test_empty_pages_are_retried_together_with_ocr_and_flagged(empty: str) -> None:
    fake = FakePageConverter(
        text_layer={1: empty, 2: "Patio Door Product Specifications", 3: empty},
        ocr_text={1: "250 Series", 3: "Performance Values"},
    )

    pages = convert_with_ocr_retry(Path("250-series.pdf"), fake)

    assert pages == [
        PageMarkdown(page_number=1, markdown="250 Series", ocr=True),
        PageMarkdown(
            page_number=2, markdown="Patio Door Product Specifications", ocr=False
        ),
        PageMarkdown(page_number=3, markdown="Performance Values", ocr=True),
    ]
    assert fake.calls == [(None, False), ((1, 3), True)]


def test_page_still_empty_after_ocr_is_kept_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Without Tesseract the library returns an empty page instead of raising.
    fake = FakePageConverter(text_layer={1: "Cover", 2: ""})

    with caplog.at_level(logging.WARNING):
        pages = convert_with_ocr_retry(Path("250-series.pdf"), fake)

    assert pages[1] == PageMarkdown(page_number=2, markdown="", ocr=True)
    assert "250-series.pdf" in caplog.text
    assert "page 2" in caplog.text
