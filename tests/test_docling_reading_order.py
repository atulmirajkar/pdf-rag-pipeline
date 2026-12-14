"""Tests for moving section headers that Docling reads one band early."""

from pathlib import Path

import pytest

from catalog_rag.docling_converter import DoclingConverter
from catalog_rag.docling_reading_order import Box, label_band_order

DOCS = Path(__file__).parent.parent / "docs"


def heading(left: float, right: float, top: float, bottom: float) -> Box:
    return Box(heading=True, left=left, right=right, top=top, bottom=bottom)


def item(left: float, right: float, top: float, bottom: float) -> Box:
    return Box(heading=False, left=left, right=right, top=top, bottom=bottom)


def test_impervia_window_hardware_moves_after_the_frame_colors() -> None:
    # Impervia p2, right half, in Docling's order: a label column at x 648-743
    # beside the content at x 749 and beyond.
    boxes = [
        heading(648, 730, 37, 46),  # 0 Color & Finishes
        item(648, 672, 60, 76),  # 1 Frame Colors
        heading(648, 743, 228, 237),  # 2 Window Hardware, read too early
        item(749, 1153, 63, 80),  # 3 powder-coat finish text
        item(747, 1042, 92, 148),  # 4 Solid-Color picture
        heading(749, 782, 159, 164),  # 5 Dual-Color:
        item(747, 983, 167, 220),  # 6 dual-color picture
        item(648, 1163, 251, 291),  # 7 Casement & Awning ...
    ]

    assert label_band_order(boxes) == [0, 1, 3, 4, 5, 6, 2, 7]


def test_impervia_product_specifications_moves_after_the_stat_boxes() -> None:
    boxes = [
        item(58, 116, 101, 142),  # 0 Won't dent. 73x
        item(38, 136, 140, 148),  # 1 more impact-resistant
        heading(36, 152, 159, 168),  # 2 Product Specifications
        item(175, 243, 101, 148),  # 3 Won't bend. 7.8x stronger
        item(281, 367, 101, 148),  # 4 Won't break. 19x
        item(35, 576, 175, 403),  # 5 the specification table
    ]

    assert label_band_order(boxes) == [0, 1, 3, 4, 2, 5]


def test_defender_moves_each_early_header_in_turn() -> None:
    # Defender p2: Window Hardware is read before the grilles content, and
    # Colors before the hardware content.
    boxes = [
        heading(27, 59, 253, 263),  # 0 Grilles
        heading(27, 122, 390, 400),  # 1 Window Hardware
        item(132, 362, 276, 283),  # 2 Grilles are color-matched ...
        item(132, 410, 295, 371),  # 3 grille pictures
        item(30, 86, 415, 440),  # 4 Sliding, Single-Hung & Double-Hung
        heading(27, 61, 528, 537),  # 5 Colors
        item(129, 533, 415, 432),  # 6 Automatically locking hardware ...
        item(431, 519, 497, 502),  # 7 White Bronze
        item(27, 509, 554, 571),  # 8 Frame Colors Create a signature look ...
    ]

    assert label_band_order(boxes) == [0, 2, 3, 1, 4, 6, 7, 5, 8]


@pytest.mark.parametrize(
    "boxes",
    [
        pytest.param(
            [
                heading(261, 355, 36, 58),
                item(261, 351, 65, 132),
                heading(376, 426, 36, 58),
                item(376, 451, 65, 122),
            ],
            id="ProDealer p7 feature boxes, a paragraph is never moved",
        ),
        pytest.param(
            [
                item(36, 290, 600, 700),
                heading(36, 200, 710, 720),
                item(310, 570, 50, 300),
            ],
            id="two-column article, the right column starts above the left's end",
        ),
        pytest.param(
            [
                item(36, 100, 345, 351),
                heading(36, 78, 352, 361),
                item(137, 521, 348, 365),
            ],
            id="Impervia p3 Blinds-Between- the-Glass, the side text runs past it",
        ),
        pytest.param(
            [
                item(27, 80, 331, 346),
                heading(27, 59, 439, 449),
                item(27, 481, 465, 481),
            ],
            id="250 Series brochure p7 Grilles, read after its own column",
        ),
        pytest.param([], id="empty page"),
    ],
)
def test_reading_order_is_kept(boxes: list[Box]) -> None:
    assert label_band_order(boxes) == list(range(len(boxes)))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("source", "header", "after"),
    [
        ("impervia-spec-sheet-pros.pdf", "## Window Hardware", "Gray Exterior"),
        ("impervia-spec-sheet-pros.pdf", "## Grilles", "Oil-Rubbed Bronze"),
        ("defender-series-vinyl-windows-spec-sheet.pdf", "## Colors", "Bronze"),
    ],
)
def test_docling_exports_the_header_after_its_side_items(
    source: str, header: str, after: str
) -> None:
    (page,) = DoclingConverter().convert_pages(DOCS / source, [2], False)

    assert page.markdown.index(header) > page.markdown.index(after)
