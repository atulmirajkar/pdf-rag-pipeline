"""Chunks and table parents from the answer key, as ingest hands them to a store.

Vectors are 3-value unit vectors, so each expected score can be read off a
test: against QUESTION the vent casement row scores 1.0, footnote 8 scores 0.6
and the Double-Hung row 0.0.
"""

from dataclasses import dataclass, field
from typing import Any

from catalog_rag.store import StoreModel

# Real model identities, with the 3-value test vectors as their dimension.
BGE_SMALL = StoreModel("bge-small@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", 3)
E5_SMALL = StoreModel("e5-small@ffb93f3bd4047442299a41ebb6fa998a38507c52", 3)

VENT_CASEMENT_ID = "impervia-spec-sheet-pros.pdf::p2::table_row::2"
VENT_CASEMENT = (
    'Vent Casement | Min. Width: 17-1/2" | Min. Height: 20" | '
    'Max. Width: 37-1/2" | Max. Height: 79-1/2"'
)
FOOTNOTE_8_ID = "impervia-spec-sheet-pros.pdf::p3::footnote::7"
FOOTNOTE_8 = 'Vent casement with impact glass max width is 35-1/2".'
DOUBLE_HUNG_ID = "defender-series-vinyl-windows-spec-sheet.pdf::p2::table_row::1"
DOUBLE_HUNG = 'Double-Hung | Min. Width: 17.875"'


@dataclass(slots=True)
class Row:
    """A chunk as ingest hands it over, shaped like the provided Chunk."""

    id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


def rows() -> list[Row]:
    return [
        Row(DOUBLE_HUNG_ID, DOUBLE_HUNG, [0.0, 0.0, 1.0], {"page": 2}),
        Row(FOOTNOTE_8_ID, FOOTNOTE_8, [0.6, 0.8, 0.0], {"page": 3}),
        Row(VENT_CASEMENT_ID, VENT_CASEMENT, [1.0, 0.0, 0.0], {"page": 2}),
    ]


QUESTION = [1.0, 0.0, 0.0]


PARENT_ID = "impervia-spec-sheet-pros.pdf::p2::table::0"
PARENT_TEXT = "## Product Specifications\n\n| Style | Min. Width | ..."


@dataclass(frozen=True, slots=True)
class Table:
    """A table parent as chunking hands it over, frozen like its records."""

    id: str
    text: str
    source: str
    page: int


def table() -> Table:
    return Table(PARENT_ID, PARENT_TEXT, "impervia-spec-sheet-pros.pdf", 2)
