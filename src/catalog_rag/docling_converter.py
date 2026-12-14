"""The Docling converter, the default.

Docling reads each half of a two-up spread page in order (Defender p1 and p2,
Impervia p2), where pymupdf4llm interleaves the halves line by line.
It also joins grouped table headers into one cell, such as
`Performance Values - U-Factor`, and keeps each footnote a separate item.

Its settings, each changed from Docling's default for a measured reason:
- `ScriptPositionOptions` finds superscripts.
  It marks text drawn smaller and raised above its line as superscript, which
  is how footnote markers are printed, such as the 2 in
  `73x more impact resistant 2`.
  It skips tables, headings and captions, so markers there stay plain digits,
  such as `37-1/2" 8`.
- `FormattingFallbackMode.HTML` writes formatting that markdown has no syntax
  for, such as superscript, as HTML tags.
  So the marker comes out as `resistant<sup>2</sup>` and can be told apart from
  a value.
  Footnotes are found by this leading `<sup>n</sup>`, not by Docling's
  footnote label, which marks only 2 of the 24 answer-key footnotes.
- Text printed on images is exported, such as the Impervia frame colors
  `Brown` and `Black`, which the default export drops.
- HTML is not escaped, so `&` stays `&` instead of `&amp;`.
- Images get no `<!-- image -->` placeholder.
  It carries no content, and on outlined pages, where the text is drawn as
  shapes, it made the page look non-empty, so the OCR retry never ran.
- OCR is off on the first pass, because on text pages it adds junk characters
  read from window icons and doubles the time.
  Pages that come back empty are converted again with OCR on.

Its cleanup and post-processing repair what a measurement over the answer key
and 24 extra Pella PDFs found:
- Control characters: bell characters before list items, headings and
  footnote text, and some manuals' bullet glyphs written as U+0083.
- Dot leaders in manuals' tables of contents, over a hundred dots per line.
- "See back cover for disclosures" lines on two spec sheets.
- Compounds split by a line break inside a table cell, `Double- Hung`.
- List labels marked as headings, such as `## Solid-Color:` above the
  Impervia frame colors, written as plain lines.

Before the export, a section header that Docling reads one band early in a
label-band layout moves after the items beside the label above it, so on
Impervia p2 the frame colors come before `## Window Hardware` (see
`docling_reading_order`).
"""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from huggingface_hub.errors import LocalEntryNotFoundError

from catalog_rag.convert import PageMarkdown, convert_with_ocr_retry
from catalog_rag.docling_reading_order import Box, label_band_order
from catalog_rag.huggingface_download import DOCLING_MODELS, model_unavailable
from catalog_rag.repairs import (
    collapse_dot_leaders,
    demote_colon_headings,
    rejoin_split_compounds,
    remove_back_cover_lines,
    remove_control_characters,
)

# TYPE_CHECKING is False when the program runs and True for mypy, so these
# imports exist only for the type hints and are never executed.
# A top-level import would load Docling, about 2 seconds, whenever anything
# imports this module: the registry, every test run, every pymupdf4llm run.
# Hints that Python would evaluate, such as return types, name them as quoted
# strings, and the real imports happen inside the functions on first use.
if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter
    from docling_core.types.doc.document import DoclingDocument


class DoclingConverter:
    """Converts PDFs with Docling, OCR off with a retry of empty pages."""

    name = "docling"

    def __init__(self) -> None:
        """Start without Docling loaded, it is imported on the first conversion."""
        self._document_converters: dict[bool, DocumentConverter] = {}

    def convert(self, path: Path) -> list[PageMarkdown]:
        """Convert a PDF to Docling's raw markdown, one page per PDF page.

        Args:
            path: The PDF to convert.

        Returns:
            One page per page of the file, in page order, OCR pages flagged.
        """
        return convert_with_ocr_retry(path, self.convert_pages)

    def convert_pages(
        self, path: Path, page_numbers: Sequence[int] | None, ocr: bool
    ) -> list[PageMarkdown]:
        """Convert selected pages of a PDF with Docling, OCR on or off.

        This is the `PageConverter` that `convert` passes to
        `convert_with_ocr_retry`.

        Args:
            path: The PDF to convert.
            page_numbers: 1-based page numbers, or None for every page.
            ocr: Whether to run OCR, the pages are flagged with it.

        Returns:
            The requested pages in page order.

        Raises:
            ModelUnavailableError: If Docling's models are not in the local
                cache and cannot be downloaded.
        """
        try:
            documents = self._documents(path, page_numbers, ocr)
        except LocalEntryNotFoundError as err:
            # Docling fetches its models on the first conversion, so with an
            # empty cache and no network every PDF would fail alike.
            unavailable = model_unavailable(DOCLING_MODELS, err)
            if unavailable is None:
                raise
            raise unavailable from err
        for document in documents:
            _reorder_label_bands(document)
        return [
            PageMarkdown(
                page_number=number, markdown=_page_markdown(document, number), ocr=ocr
            )
            for document in documents
            for number in sorted(document.pages)
        ]

    def _documents(
        self, path: Path, page_numbers: Sequence[int] | None, ocr: bool
    ) -> list["DoclingDocument"]:
        """Run Docling on the requested pages, one document per page range."""
        converter = self._document_converter(ocr)
        # Each Docling conversion returns one DoclingDocument, and its `pages`
        # maps the original 1-based page numbers it holds to their page data.
        # Without page numbers that is one document holding every page.
        # Docling converts one contiguous range per call, so pages [1, 2, 5]
        # give two documents, one with pages 1 and 2 and one with page 5.
        if page_numbers is None:
            documents = [converter.convert(path).document]
        else:
            documents = [
                converter.convert(path, page_range=page_range).document
                for page_range in page_ranges(page_numbers)
            ]
        return documents

    def clean(self, page: PageMarkdown) -> PageMarkdown:
        """Remove control characters, dot leaders and back-cover lines.

        Args:
            page: A page from `convert`.

        Returns:
            The page with its markdown cleaned.
        """
        markdown = remove_control_characters(page.markdown)
        markdown = remove_back_cover_lines(collapse_dot_leaders(markdown))
        return replace(page, markdown=markdown)

    def post_process(self, page: PageMarkdown) -> PageMarkdown:
        """Repair compounds and the headings Docling gives list labels.

        Rejoins compounds split by a line break, such as `Double- Hung`, and
        writes a heading that ends in a colon, such as `## Solid-Color:`, as a
        plain line of the section above it.

        Args:
            page: A page from `clean`.

        Returns:
            The page with its markdown repaired.
        """
        markdown = rejoin_split_compounds(page.markdown)
        return replace(page, markdown=demote_colon_headings(markdown))

    def _document_converter(self, ocr: bool) -> "DocumentConverter":
        # Building a DocumentConverter loads Docling's models, which takes seconds.
        # So one is built per OCR setting on first use and reused afterwards.
        if ocr not in self._document_converters:
            self._document_converters[ocr] = _build_document_converter(ocr)
        return self._document_converters[ocr]


def page_ranges(page_numbers: Sequence[int]) -> list[tuple[int, int]]:
    """Group 1-based page numbers into contiguous first-to-last ranges.

    Docling converts one contiguous `page_range` per call.

    Args:
        page_numbers: Page numbers in ascending order.

    Returns:
        One (first, last) range per run of consecutive numbers.

    Example:
        >>> page_ranges([1, 2, 5, 7, 8])
        [(1, 2), (5, 5), (7, 8)]
    """
    ranges: list[tuple[int, int]] = []
    for number in page_numbers:
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], number)
        else:
            ranges.append((number, number))
    return ranges


def _build_document_converter(ocr: bool) -> "DocumentConverter":
    # Imported here because importing Docling takes about 2 seconds, which
    # every test run and every run with another converter would pay.
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        ScriptPositionOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(
        # Recovers footnote markers as superscripts, off by default.
        script_position_options=ScriptPositionOptions(enabled=True),
        do_ocr=ocr,
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


# A top-level item's position in `document.body.children` and its box on one
# page, such as (57, Box(True, 648, 743, 228, 237)) for Impervia p2's
# `## Window Hardware`.
type _PlacedItem = tuple[int, Box]


def _reorder_label_bands(document: "DoclingDocument") -> None:
    """Move each section header Docling reads one band early, in place.

    What Docling hands over: a `DoclingDocument` keeps its items in lists by
    kind (`texts`, `pictures`, `tables`, `groups` for lists), each with a
    label such as `section_header`, its text, and a box per page it sits on.
    The reading order is a separate list, `document.body.children`, of
    references to the top-level items, such as `#/texts/55`.
    `export_to_markdown` walks that list from start to end, so the order of
    the list is the order of the markdown, and changing it is the whole fix.

    The problem, Impervia p2: the right half prints a narrow label column
    beside the content each label describes.
    Docling's list holds, at positions 55 to 62:

        55  Color & Finishes       x 648-730   y 37-46
        56  Frame Colors           x 648-672   y 60-76
        57  ## Window Hardware     x 648-743   y 228-237   read too early
        58  powder-coat text       x 749-1153  y 63-80
        59  Solid-Color picture    x 747-1042  y 92-148
        60  ## Dual-Color:         x 749-782   y 159-164
        61  dual-color picture     x 747-983   y 167-220
        62  Casement & Awning ...  x 648-1163  y 251-291

    The items at 58 to 61 sit beside `Frame Colors`, above `Window Hardware`,
    yet come after it, so the frame colors land under `## Window Hardware`.
    After the move, 57 to 61 hold the powder-coat text, the Solid-Color
    picture, `Dual-Color:`, the dual-color picture and `Window Hardware`.

    Sorting a page by y instead would interleave the two halves of a two-up
    spread, such as Defender p2's `Screens 4` (x 603) and `Window Hardware`
    (x 27) both at y 390, which Docling reads correctly; so only the headers
    `label_band_order` finds are moved and every other item keeps its place.

    Args:
        document: A converted document, changed in place.
    """
    children = document.body.children
    for page_number in sorted(document.pages):
        # Step 1: the page's top-level items with their boxes, in Docling's
        # order.
        # Impervia p2: the 50 items at positions 26 to 75, the right half's
        # listed above.
        placed: list[_PlacedItem] = _page_boxes(document, page_number)
        # Step 2: the corrected order, as indexes into `placed`.
        # Impervia p2: the items at positions 55 to 62 come out as 55, 56, 58,
        # 59, 60, 61, 57, 62, Window Hardware after the dual-color picture.
        order: list[int] = label_band_order([box for _slot, box in placed])
        # Step 3: write the references back into the positions this page's
        # items already held, in the new order.
        # Nothing is added or removed and other pages' positions are not
        # touched, so a page converted alone reads the same as within its file.
        refs = [children[slot] for slot, _box in placed]
        for (slot, _box), index in zip(placed, order, strict=True):
            children[slot] = refs[index]


def _page_boxes(document: "DoclingDocument", page_number: int) -> list[_PlacedItem]:
    """Find a page's top-level items and the one box each covers.

    The box is the union of the item's own box and those of everything inside
    it on the page, because the export writes an item with its parts and a
    move must carry them together.
    Impervia p2's `Solid-Color:` picture (`#/pictures/15`) has no text of its
    own; the label and the six color names printed on it are its children, so
    its box spans them all, x 747-1042, y 92-148.
    A list is a group without a box of its own, so its box is its items'.

    Docling measures y up from the bottom of the page; the box is turned to
    measure down from the top, so a smaller top is higher on the page and
    reads first, as `label_band_order` expects.

    Args:
        document: A converted document.
        page_number: 1-based page number.

    Returns:
        Each item's position in `document.body.children` with its box in
        points from the page's top left, in reading order; items without a box
        on the page, such as those of other pages, are left out.
    """
    from docling_core.types.doc.items.node import DocItem
    from docling_core.types.doc.labels import DocItemLabel

    height = document.pages[page_number].size.height
    placed: list[_PlacedItem] = []
    for slot, ref in enumerate(document.body.children):
        node = ref.resolve(document)
        # Step 1: collect the boxes of the item and its parts on this page.
        # `iterate_items` from the item walks into groups and pictures, so
        # the Solid-Color picture yields itself and its seven text parts.
        edges: list[tuple[float, float, float, float]] = []
        parts = document.iterate_items(
            root=node, with_groups=True, traverse_pictures=True, page_no=page_number
        )
        for part, _level in parts:
            # A group has no box; its items, which are `DocItem`s, do.
            if not isinstance(part, DocItem):
                continue
            for prov in part.prov:
                if prov.page_no == page_number:
                    box = prov.bbox.to_top_left_origin(page_height=height)
                    edges.append((box.l, box.r, box.t, box.b))
        # Step 2: an item with nothing on this page belongs to another page.
        if not edges:
            continue
        # Step 3: one box around all its parts; only Docling's section headers
        # may move, so the label is kept.
        heading = (
            isinstance(node, DocItem) and node.label == DocItemLabel.SECTION_HEADER
        )
        placed.append(
            (
                slot,
                Box(
                    heading=heading,
                    left=min(edge[0] for edge in edges),
                    right=max(edge[1] for edge in edges),
                    top=min(edge[2] for edge in edges),
                    bottom=max(edge[3] for edge in edges),
                ),
            )
        )
    return placed


def _page_markdown(document: "DoclingDocument", page_number: int) -> str:
    from docling_core.types.doc.base import FormattingFallbackMode

    return document.export_to_markdown(
        page_no=page_number,
        # Superscripts as <sup>, the footnote markers.
        formatting_fallback_mode=FormattingFallbackMode.HTML,
        # Text printed on images, such as the frame color names.
        traverse_pictures=True,
        escape_html=False,
        # No "<!-- image -->" placeholders: they carry no content, and a page of
        # only images (outlined text) must look empty so it is retried with OCR.
        image_placeholder="",
    )
