"""Reading order for label-band layouts, which Docling reads one band early.

Many spec sheets print a narrow label column beside a wide content column, one
band per label.
On Impervia p2 the labels `Frame Colors` and `Window Hardware` sit at x 648-743
and the content each describes sits level with it at x 749 and beyond.
Docling reads the next label before the content of the one above it, so the
frame color lists land under `## Window Hardware`.
Measured over the 331 pages of the answer key and the extra corpus, the move
below fixes 44 section headers on 33 pages and moves none wrongly.
"""

from collections.abc import Sequence
from dataclasses import dataclass

# Points of overlap a box edge may have with its neighbour and still count as
# above or beside it: Docling's boxes of adjacent lines touch or overlap by
# a fraction of a point.
EDGE_TOLERANCE = 1.0


@dataclass(frozen=True, slots=True)
class Box:
    """One item of a page as Docling reads it, in points from the top left.

    Attributes:
        heading: Whether Docling labels the item a section header; only those
            move, because paragraphs in rows of feature boxes, such as
            ProDealer p7, share the shape and are read correctly.
        left: Left edge.
        right: Right edge.
        top: Top edge, smaller is higher on the page.
        bottom: Bottom edge.
    """

    heading: bool
    left: float
    right: float
    top: float
    bottom: float


def label_band_order(boxes: Sequence[Box]) -> list[int]:
    """Return the reading order with each early-read section header moved.

    A header is read too early when it comes right after the item above it in
    its own column and the next item sits in a side column beside that item.
    It then moves after the run of side items that end above it.
    Moves apply one at a time, each on the order the last one left, and each
    header moves at most once.

    Args:
        boxes: A page's items in Docling's reading order.

    Returns:
        The indexes of `boxes` in the corrected reading order.

    Example:
        >>> frame_colors = Box(False, 648, 672, 60, 76)
        >>> window_hardware = Box(True, 648, 743, 228, 237)
        >>> powder_coat = Box(False, 749, 1153, 63, 80)
        >>> casement = Box(False, 648, 1163, 251, 291)
        >>> label_band_order([frame_colors, window_hardware, powder_coat, casement])
        [0, 2, 1, 3]
    """
    order: list[int] = list(range(len(boxes)))
    moved: set[int] = set()
    while (move := _next_move(boxes, order, moved)) is not None:
        position, run_length = move
        header = order.pop(position)
        order.insert(position + run_length, header)
        moved.add(header)
    return order


def _next_move(
    boxes: Sequence[Box], order: Sequence[int], moved: set[int]
) -> tuple[int, int] | None:
    """Find the first header in `order` that was read one band early.

    Args:
        boxes: The page's items.
        order: The current reading order, indexes into `boxes`.
        moved: Headers already moved, never moved again.

    Returns:
        The header's position in `order` and the length of the side run it
        moves after, or None when no header is read early.

    Example:
        Impervia p2: `Window Hardware` (position 1) is followed by the
        powder-coat text, which sits beside `Frame Colors` and ends above it.

        >>> boxes = [
        ...     Box(False, 648, 672, 60, 76),
        ...     Box(True, 648, 743, 228, 237),
        ...     Box(False, 749, 1153, 63, 80),
        ... ]
        >>> _next_move(boxes, [0, 1, 2], set())
        (1, 1)
    """
    for position in range(1, len(order) - 1):
        header = boxes[order[position]]
        if not header.heading or order[position] in moved:
            continue
        # Step 1: the item read before it is above it in its own column.
        # Impervia p2: `Frame Colors` (y 60-76) above `Window Hardware` (y 228).
        above = boxes[order[position - 1]]
        if not _overlap(above, header) or header.top < above.bottom - EDGE_TOLERANCE:
            continue
        # Step 2: the item read after it is in a side column, beside the item
        # above, not wholly above it as the top of a two-column article's
        # right column would be.
        # Impervia p2: the powder-coat text (y 63-80) beside `Frame Colors`.
        beside = boxes[order[position + 1]]
        if _overlap(header, beside) or beside.bottom <= above.top:
            continue
        # Step 3: the side run is every following side item that ends above
        # the header; the header moves after it.
        # Impervia p2: the powder-coat text through the dual-color picture,
        # which ends at y 220, above `Window Hardware` at y 228.
        run_length = 0
        for later in order[position + 1 :]:
            ahead = boxes[later]
            if _overlap(ahead, header) or ahead.bottom > header.top + EDGE_TOLERANCE:
                break
            run_length += 1
        if run_length:
            return position, run_length
    return None


def _overlap(first: Box, second: Box) -> bool:
    """Tell whether two boxes share some horizontal extent, one column.

    Args:
        first: One box.
        second: The other box.

    Returns:
        True when their left-to-right ranges overlap.

    Example:
        >>> label = Box(True, 648, 743, 228, 237)
        >>> content = Box(False, 749, 1153, 63, 80)
        >>> _overlap(label, content)
        False
    """
    return min(first.right, second.right) > max(first.left, second.left)
