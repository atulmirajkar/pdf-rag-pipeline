"""Integration test: the in-memory and Postgres stores answer alike.

Query logic is unit tested on MemoryStore and runs on PgStore, so the two
must return the same chunks with the same scores for the same vectors.
"""

import numpy as np
import pytest
from store_records import BGE_SMALL, Row

from catalog_rag.pg_store import PgStore
from catalog_rag.store import MemoryStore, StoreModel, StoreTables

pytestmark = pytest.mark.integration

_DIMENSION = 16
_CHUNKS = 60
_QUESTIONS = 10
MODEL = StoreModel(BGE_SMALL.identity, _DIMENSION)

# The identifier search of a question such as "Which sizes does FL 12604
# cover?" passes its identifiers; each code below is held by 6 of the 60 rows.
CONTAINS = [None, ["FL 12603"], ["fl 12601", "FL 12608"], ["no such code"]]


def unit_vectors(rng: np.random.Generator, count: int) -> list[list[float]]:
    vectors = rng.normal(size=(count, _DIMENSION))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return [[float(value) for value in vector] for vector in vectors]


def seeded_chunks() -> list[Row]:
    vectors = unit_vectors(np.random.default_rng(7), _CHUNKS)
    return [
        Row(
            f"parity.pdf::p{index // 10 + 1}::body::{index % 10}",
            f"Row {index}, FL {12600 + index % 10}",
            vector,
            {"source": "parity.pdf", "page": index // 10 + 1},
        )
        for index, vector in enumerate(vectors)
    ]


@pytest.mark.parametrize("contains", CONTAINS)
def test_both_stores_return_the_same_chunks_and_scores(
    pg_url: str, pg_tables: StoreTables, contains: list[str] | None
) -> None:
    chunks = seeded_chunks()
    memory = MemoryStore(chunks, [], MODEL)
    postgres = PgStore(pg_url, pg_tables.chunks)
    postgres.sync(chunks, [], MODEL)

    questions = unit_vectors(np.random.default_rng(11), _QUESTIONS)
    with postgres.read():
        for question in questions:
            expected = memory.search(question, k=5, contains=contains)
            actual = postgres.search(question, k=5, contains=contains)

            assert [r.id for r in actual] == [r.id for r in expected]
            assert [r.score for r in actual] == pytest.approx(
                [r.score for r in expected], abs=1e-5
            )
            assert [r.metadata for r in actual] == [r.metadata for r in expected]
