"""End-to-end tests: the answer key on docs/ with the real models and Postgres.

`docs/` is converted, chunked and embedded once per run by `ingest.py` into a
throwaway store; every question then runs through `run_query` with
bge-small and ms-marco-MiniLM, as `query.py` runs it.
A fact counts when a result from the expected source and page, or one of the
footnotes and tables shown under it, holds the expected text: a matching
source and page alone can be a neighbouring paragraph.
"""

import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass

import pytest

import ingest
import query
from catalog_rag.embeddings import Embedder, embedder_for_identity
from catalog_rag.pg_store import PgStore, connect, drop_store
from catalog_rag.rerank import CrossEncoderReranker
from catalog_rag.search import (
    Expansion,
    QueryResponse,
    Result,
    candidates,
    question_identifiers,
    run_query,
)
from catalog_rag.store import store_tables

pytestmark = pytest.mark.e2e

DEFENDER = "defender-series-vinyl-windows-spec-sheet.pdf"
IMPERVIA = "impervia-spec-sheet-pros.pdf"
K = 5


@dataclass(frozen=True, slots=True)
class Fact:
    """Text the answer needs, and where it must be cited."""

    source: str
    page: int
    text: str


# SAMPLE_QUESTIONS.md, one fact per expected source and page.
ANSWER_KEY: dict[str, tuple[str, tuple[Fact, ...]]] = {
    "Q1": (
        "How many insulating air chambers can a Defender Series frame have?",
        (Fact(DEFENDER, 1, "18"),),
    ),
    "Q2": (
        "What is the maximum width of a Defender Series double-hung window?",
        (Fact(DEFENDER, 2, "53.125"),),
    ),
    "Q3": (
        "What warning applies to window screens on the Defender Series?",
        (Fact(DEFENDER, 1, "will not stop"),),
    ),
    "Q4": (
        "How much more impact-resistant is Impervia fiberglass than Andersen "
        "Fibrex, and how was it tested?",
        (Fact(IMPERVIA, 1, "73x"), Fact(IMPERVIA, 3, "ASTM D256")),
    ),
    "Q5": (
        "What temperature range is Impervia fiberglass tested to?",
        (Fact(IMPERVIA, 1, "-40"),),
    ),
    "Q6": (
        "Which Impervia windows use the Easy-Slide Operator, and what is the "
        "alternative?",
        (Fact(IMPERVIA, 1, "Easy-Slide"), Fact(IMPERVIA, 2, "fold-away")),
    ),
    "Q7": (
        "What is the FL approval number for the Impervia sliding patio door?",
        (Fact(IMPERVIA, 2, "39352"),),
    ),
    "Q8": (
        "Compare the solid frame colors offered by Defender Series and Impervia.",
        (Fact(DEFENDER, 2, "Bronze"),),
    ),
}
# "Brown" alone also matches Impervia's hardware finishes on the same page,
# so the fact is a phrase only the frame color list holds.
Q8_IMPERVIA_COLORS = Fact(IMPERVIA, 2, "Brown Exterior")
NEGATIVE = "What does a Defender Series window cost per square foot?"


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

    def dense_ids(self, question: str) -> list[str]:
        """The candidate pool by cosine, before reranking."""
        vector = self.embedder.embed_query(question)
        with self.store.read():
            pool = candidates(self.store, vector, question_identifiers(question))
        return [candidate.id for candidate in pool]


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


def holds(item: Result | Expansion, fact: Fact) -> bool:
    return (
        item.source == fact.source
        and item.page == fact.page
        and fact.text.lower() in item.text.lower()
    )


def fact_rank(response: QueryResponse, fact: Fact) -> int | None:
    """Rank of the first result that holds the fact itself or under it."""
    for result in response.results:
        if holds(result, fact) or any(holds(e, fact) for e in result.expansions):
            return result.rank
    return None


@pytest.mark.parametrize("qid", sorted(ANSWER_KEY))
def test_the_answer_key_question_is_answered_with_its_facts(
    pipeline: Pipeline, qid: str
) -> None:
    question, facts = ANSWER_KEY[qid]

    response = pipeline.ask(question)

    assert response.answered
    missing = [fact for fact in facts if fact_rank(response, fact) is None]
    assert missing == []


@pytest.mark.xfail(
    strict=True,
    reason="Docling reads the Color & Finishes and Window Hardware columns of "
    "Impervia page 2 interleaved, so the frame color list is merged with the "
    "Easy-Slide paragraph and ranks 25th dense, outside the candidate pool",
)
def test_q8_names_the_impervia_colors(pipeline: Pipeline) -> None:
    response = pipeline.ask(ANSWER_KEY["Q8"][0])

    assert fact_rank(response, Q8_IMPERVIA_COLORS) is not None


def test_q8_cites_both_documents(pipeline: Pipeline) -> None:
    response = pipeline.ask(ANSWER_KEY["Q8"][0])

    assert {r.source for r in response.results} == {DEFENDER, IMPERVIA}


def test_q4_cites_the_impact_test_under_the_73x_claim(pipeline: Pipeline) -> None:
    response = pipeline.ask(ANSWER_KEY["Q4"][0])

    claim = next(r for r in response.results if "73x" in r.text)
    footnotes = [e for e in claim.expansions if e.kind == "footnote"]
    assert any("ASTM D256" in e.text and e.page == 3 for e in footnotes)


def test_the_price_question_is_refused(pipeline: Pipeline) -> None:
    response = pipeline.ask(NEGATIVE)

    assert (response.answered, response.results) == (False, ())


def test_an_fl_number_question_ranks_its_row_first_and_is_answered(
    pipeline: Pipeline,
) -> None:
    response = pipeline.ask("Which product is FL 17355?")

    assert (response.answered, response.reason) == (True, "identifier")
    assert response.results[0].id == f"{DEFENDER}::p2::table_row::2"


def test_harness_reports_hit_rate_and_mrr(pipeline: Pipeline) -> None:
    # rank: of the result showing the fact; dense: of that result in the pool
    # before reranking; rerank: its score.
    lines = [f"{'Q':3} {'fact':14} {'rank':>4} {'dense':>5} {'rerank':>7} answered"]
    reciprocal: list[float] = []
    for qid, (question, facts) in sorted(ANSWER_KEY.items()):
        response = pipeline.ask(question)
        dense = pipeline.dense_ids(question)
        for fact in facts:
            rank = fact_rank(response, fact)
            reciprocal.append(1 / rank if rank else 0.0)
            shown = response.results[rank - 1] if rank else None
            lines.append(
                f"{qid:3} {fact.text:14} {rank or '-':>4} "
                f"{dense.index(shown.id) + 1 if shown else '-':>5} "
                f"{shown.rerank_score if shown else float('nan'):7.2f} "
                f"{response.answered}"
            )
    mrr = sum(reciprocal) / len(reciprocal)
    hits = sum(r > 0 for r in reciprocal)
    lines.append(f"facts in the top {K}: {hits}/{len(reciprocal)}, MRR {mrr:.2f}")
    print("\n" + "\n".join(lines))

    # Without the Q8 Impervia fact, an expected failure above, every fact is
    # found: MRR 0.95, measured.
    assert hits == len(reciprocal)
    assert mrr >= 0.9


# Answer-key questions, an identifier question and the negative case.
PARITY_QUESTIONS = [
    *(question for question, _ in ANSWER_KEY.values()),
    "Which product is FL 17355?",
    NEGATIVE,
]


def test_the_memory_store_answers_like_postgres(pipeline: Pipeline) -> None:
    # The same docs/ ingested in this process, as query.py --store memory does.
    memory, embedder = query._memory_store(query.DEFAULT_DOCS, None)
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
    argv = [NEGATIVE, "--table", pipeline.table, "--embedding-model", "e5-small"]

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

    monkeypatch.setattr(query, "embedder_for_identity", recording)
    try:
        argv = ["--table", tables.chunks, "--embedding-model", "e5-small"]
        assert ingest.main(argv) == 0
        capsys.readouterr()

        question = ANSWER_KEY["Q2"][0]
        assert query.main([question, "--table", tables.chunks, "--json"]) == 0
        data = json.loads(capsys.readouterr().out)
    finally:
        with connect(pg_url) as conn:
            drop_store(conn, tables)

    assert [identity.split("@")[0] for identity in asked] == ["e5-small"]
    assert data["answered"] is True
    assert data["results"][0]["id"] == f"{DEFENDER}::p2::table_row::1"
