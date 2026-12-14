"""End-to-end tests: the golden set on docs/ with the real models and Postgres.

`docs/` is converted, chunked and embedded once per run by `ingest.py` into a
throwaway store; every question of eval/golden_set.json then runs once
through `run_query` with bge-small and ms-marco-MiniLM, as `query.py` runs it.
A fact counts when a result from its source and page, or one of the footnotes
and tables shown under it, holds every term: a matching source and page alone
can be a neighbouring paragraph.
"""

import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass

import pytest

import ingest
import query
from catalog_rag import store_opening
from catalog_rag.embeddings import Embedder, embedder_for_identity
from catalog_rag.evaluation import Rate, score_question, summarize
from catalog_rag.golden import DEFAULT_GOLDEN_SET, load_golden_set, result_rank
from catalog_rag.pg_store import PgStore, connect, drop_store
from catalog_rag.rerank import CrossEncoderReranker
from catalog_rag.search import QueryResponse, run_query
from catalog_rag.store import store_tables
from catalog_rag.store_opening import open_store

pytestmark = pytest.mark.e2e

DEFENDER = "defender-series-vinyl-windows-spec-sheet.pdf"
IMPERVIA = "impervia-spec-sheet-pros.pdf"
K = 5


# The golden set, read once; ids such as "Q4" name the questions below.
GOLDEN = load_golden_set(DEFAULT_GOLDEN_SET)
BY_ID = {question.id: question for question in GOLDEN}


@dataclass(frozen=True, slots=True)
class Pipeline:
    """The ingested store and the models a query runs with."""

    table: str
    store: PgStore
    embedder: Embedder
    reranker: CrossEncoderReranker

    def ask(self, question: str) -> QueryResponse:
        """Answer as `query.py` does."""
        return run_query(question, self.store, self.embedder, self.reranker)


@pytest.fixture(scope="module")
def pipeline(pg_url: str) -> Iterator[Pipeline]:
    """Ingest docs/ into a throwaway store once, and drop it afterwards."""
    tables = store_tables(f"e2e_{uuid.uuid4().hex[:8]}")
    try:
        assert ingest.main(["--table", tables.chunks]) == 0
        store = PgStore(pg_url, tables.chunks)
        identity = store.embedding_model()
        assert identity is not None
        yield Pipeline(
            tables.chunks,
            store,
            embedder_for_identity(identity),
            CrossEncoderReranker(),
        )
    finally:
        with connect(pg_url) as conn:
            drop_store(conn, tables)


@pytest.fixture(scope="module")
def answers(pipeline: Pipeline) -> dict[str, QueryResponse]:
    """Ask every golden question once, for the tests below to share."""
    return {question.id: pipeline.ask(question.text) for question in GOLDEN}


@pytest.mark.parametrize("qid", [q.id for q in GOLDEN if q.answerable])
def test_an_answerable_question_is_answered_with_its_facts(
    answers: dict[str, QueryResponse], qid: str
) -> None:
    response = answers[qid]

    assert response.answered
    missing = [f for f in BY_ID[qid].facts if result_rank(response, f) is None]
    assert missing == []


@pytest.mark.parametrize("qid", [q.id for q in GOLDEN if not q.answerable])
def test_a_negative_is_refused_unless_recorded_as_a_known_failure(
    answers: dict[str, QueryResponse], qid: str
) -> None:
    response = answers[qid]

    # A known failure is asserted as recorded, so a fix of N5 or N6 fails
    # here and its label is updated with it.
    if BY_ID[qid].known_failure is not None:
        assert response.answered, f"{qid} is now refused, update its label"
        return
    assert (response.answered, response.results) == (False, ())


def test_mrr_over_every_fact_is_at_least_0_9(
    answers: dict[str, QueryResponse],
) -> None:
    outcomes = [score_question(q, answers[q.id], [], 0.0) for q in GOLDEN]
    overall = summarize(outcomes, K)[-1]

    # 0.955 measured on docs/: Q6's Easy-Slide and Q8's Impervia colors rank 2nd.
    assert overall.facts_in_top_k == Rate(22, 22)
    assert overall.mrr is not None
    assert overall.mrr >= 0.9


def test_q8_cites_both_documents(pipeline: Pipeline) -> None:
    response = pipeline.ask(BY_ID["Q8"].text)

    assert {r.source for r in response.results} == {DEFENDER, IMPERVIA}


def test_q4_cites_the_impact_test_under_the_73x_claim(pipeline: Pipeline) -> None:
    response = pipeline.ask(BY_ID["Q4"].text)

    claim = next(r for r in response.results if "73x" in r.text)
    footnotes = [e for e in claim.expansions if e.kind == "footnote"]
    assert any("ASTM D256" in e.text and e.page == 3 for e in footnotes)


def test_an_fl_number_question_ranks_its_row_first_and_is_answered(
    pipeline: Pipeline,
) -> None:
    response = pipeline.ask(BY_ID["X2"].text)

    assert (response.answered, response.reason) == (True, "identifier")
    assert response.results[0].id == f"{DEFENDER}::p2::table_row::2"


# The answer key, an identifier question and the price question.
PARITY_QUESTIONS = [
    BY_ID[qid].text for qid in (*(f"Q{n}" for n in range(1, 9)), "X2", "N1")
]


def test_the_memory_store_answers_like_postgres(pipeline: Pipeline) -> None:
    # The same docs/ ingested in this process, as query.py --store memory does.
    memory, embedder = open_store("memory", None, None, None)
    assert embedder.identity == pipeline.embedder.identity

    for question in PARITY_QUESTIONS:
        in_postgres = pipeline.ask(question)
        in_memory = run_query(question, memory, embedder, pipeline.reranker)
        assert (in_memory.answered, in_memory.reason) == (
            in_postgres.answered,
            in_postgres.reason,
        )
        assert [r.id for r in in_memory.results] == [r.id for r in in_postgres.results]
        for m, p in zip(in_memory.results, in_postgres.results, strict=True):
            assert m.vector_score == pytest.approx(p.vector_score, abs=1e-5)
            assert m.rerank_score == pytest.approx(p.rerank_score, abs=1e-5)


def test_a_store_of_another_model_is_refused(
    pipeline: Pipeline, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [
        BY_ID["N1"].text,
        "--table",
        pipeline.table,
        "--embedding-model",
        "e5-small",
    ]

    assert query.main(argv) == 1
    err = capsys.readouterr().err
    assert f"holds {pipeline.embedder.identity}" in err
    assert "e5-small@" in err


def test_an_e5_store_is_queried_with_e5_without_a_flag(
    pg_url: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tables = store_tables(f"e2e_e5_{uuid.uuid4().hex[:8]}")
    asked: list[str] = []

    def recording(identity: str) -> Embedder:
        asked.append(identity)
        return embedder_for_identity(identity)

    monkeypatch.setattr(store_opening, "embedder_for_identity", recording)
    try:
        argv = ["--table", tables.chunks, "--embedding-model", "e5-small"]
        assert ingest.main(argv) == 0
        capsys.readouterr()

        question = BY_ID["Q2"].text
        assert query.main([question, "--table", tables.chunks, "--json"]) == 0
        data = json.loads(capsys.readouterr().out)
    finally:
        with connect(pg_url) as conn:
            drop_store(conn, tables)

    assert [identity.split("@")[0] for identity in asked] == ["e5-small"]
    assert data["answered"] is True
    assert data["results"][0]["id"] == f"{DEFENDER}::p2::table_row::1"
