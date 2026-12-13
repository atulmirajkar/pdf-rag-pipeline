"""Integration test: a query keeps its own ingest while another one commits."""

from collections.abc import Sequence

import pytest
from fakes import FakeEmbedder, FakeReranker
from test_search_run_query import CLAIM_ID, FOOTNOTE_2_ID, chunk

from catalog_rag.embedded import embed_chunks
from catalog_rag.pages import PageChunk
from catalog_rag.pg_store import PgStore
from catalog_rag.search import QueryOptions, run_query
from catalog_rag.store import StoredRecord, StoreModel, StoreTables

pytestmark = pytest.mark.integration

EMBEDDER = FakeEmbedder(window=510)
MODEL = StoreModel(EMBEDDER.identity, EMBEDDER.dimension)


def ingest_version(version: str) -> list[PageChunk]:
    """The Impervia claim and its footnote 2, both tagged with one version."""
    return [
        chunk(
            CLAIM_ID,
            f"73x more impact resistant than Andersen Fibrex, version {version}",
            "body",
            None,
            ([FOOTNOTE_2_ID], None),
        ),
        chunk(
            FOOTNOTE_2_ID,
            f"Footnote 2: Impact testing using ASTM D256, Method C, version {version}",
            "footnote",
            None,
        ),
    ]


class CommitsDuringExpansion(PgStore):
    """A store whose footnote fetch first lets another ingest commit.

    The query has already searched and reranked when it fetches footnotes,
    so this is the moment a re-ingest could hand a result a footnote from
    another ingest, if the query's reads were not one snapshot.
    """

    def __init__(self, url: str, table: str) -> None:
        """Name the store and the writer that commits version B."""
        super().__init__(url, table)
        self._writer = PgStore(url, table)
        self.committed = False

    def get(self, ids: Sequence[str]) -> list[StoredRecord]:
        """Commit version B on another connection, then fetch."""
        if not self.committed:
            self._writer.sync(embed_chunks(ingest_version("B"), EMBEDDER), [], MODEL)
            self.committed = True
        return super().get(ids)


def test_a_result_and_its_footnote_come_from_the_same_ingest(
    pg_url: str, pg_tables: StoreTables
) -> None:
    PgStore(pg_url, pg_tables.chunks).sync(
        embed_chunks(ingest_version("A"), EMBEDDER), [], MODEL
    )
    store = CommitsDuringExpansion(pg_url, pg_tables.chunks)

    response = run_query(
        "73x more impact resistant fibrex",
        store,
        EMBEDDER,
        FakeReranker(),
        QueryOptions(k=1),
    )

    assert store.committed
    (claim,) = response.results
    (footnote,) = claim.expansions
    assert claim.text.endswith("version A")
    assert footnote.text.endswith("version A")
    # The commit landed: a later query sees version B.
    after = run_query(
        "73x more impact resistant fibrex",
        PgStore(pg_url, pg_tables.chunks),
        EMBEDDER,
        FakeReranker(),
        QueryOptions(k=1),
    )
    assert after.results[0].expansions[0].text.endswith("version B")
