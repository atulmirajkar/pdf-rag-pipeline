"""Tests for the query command line on the Postgres store, with fake models."""

import pytest
from fakes import FakeEmbedder, FakeReranker
from store_records import table
from test_search_run_query import CHUNKS, VENT_CASEMENT_ID

import query
from catalog_rag.embedded import embed_chunks
from catalog_rag.embeddings import Embedder
from catalog_rag.pg_store import PgStore
from catalog_rag.store import StoreModel, StoreTables

# Same dimension, different identity, like bge-small and e5-small.
EMBEDDERS = {
    "bge-small": FakeEmbedder(window=510),
    "e5-small": FakeEmbedder(window=509),
}
STORE_MODEL = EMBEDDERS["bge-small"]


@pytest.fixture
def identities(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Inject the fake models, recording the identities asked for."""
    asked: list[str] = []

    def for_identity(identity: str) -> Embedder:
        asked.append(identity)
        return STORE_MODEL

    monkeypatch.setattr(query, "embedder_for_identity", for_identity)
    monkeypatch.setattr(query, "get_embedder", EMBEDDERS.__getitem__)
    monkeypatch.setattr(query, "CrossEncoderReranker", FakeReranker)
    return asked


@pytest.fixture
def filled(pg_url: str, pg_tables: StoreTables) -> str:
    """A throwaway store holding the Impervia chunks, embedded by the fake."""
    PgStore(pg_url, pg_tables.chunks).sync(
        embed_chunks(CHUNKS, STORE_MODEL),
        [table()],
        StoreModel(STORE_MODEL.identity, STORE_MODEL.dimension),
    )
    return pg_tables.chunks


def ask(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, list[str], str]:
    code = query.main(list(argv))
    out, err = capsys.readouterr()
    return code, out.splitlines(), err


@pytest.mark.integration
def test_an_answer_prints_results_embedded_with_the_store_model(
    filled: str, identities: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = ask(capsys, "vent casement max width", "--table", filled)

    assert code == 0
    assert identities == [STORE_MODEL.identity]
    assert out[0].startswith("1  5.00  ")
    assert out[0].endswith(f"  p2  table_row  {VENT_CASEMENT_ID}")
    assert out[1] == '   Vent Casement | Min. Width: 17-1/2" | Max. Width: 37-1/2"'


@pytest.mark.integration
def test_k_limits_the_results(
    filled: str, identities: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = ask(capsys, "vent casement max width", "--table", filled, "-k", "1")

    assert [line[:3] for line in out if line[:1].isdigit()] == ["1  "]


@pytest.mark.integration
def test_a_refused_question_exits_0_with_its_threshold(
    filled: str, identities: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ("vent casement max width", "--table", filled, "--min-score", "100")

    code, out, _ = ask(capsys, *argv)

    assert code == 0
    assert out == ["No relevant results (best match scored 5.00, threshold 100.0)."]


@pytest.mark.integration
def test_another_embedding_model_than_the_store_is_refused(
    filled: str, identities: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ("vent casement", "--table", filled, "--embedding-model", "e5-small")

    code, out, err = ask(capsys, *argv)

    assert (code, out) == (1, [])
    assert f"table {filled} holds {STORE_MODEL.identity}" in err
    assert "Traceback" not in err


@pytest.mark.integration
def test_the_store_model_named_again_is_accepted(
    filled: str, identities: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ("vent casement", "--table", filled, "--embedding-model", "bge-small")

    assert ask(capsys, *argv)[0] == 0


@pytest.mark.integration
def test_an_empty_store_names_the_ingest_command(
    pg_tables: StoreTables, identities: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = ask(capsys, "vent casement", "--table", pg_tables.chunks)

    assert code == 1
    assert f"store {pg_tables.chunks} is empty" in err


def test_unreachable_postgres_is_one_line_and_exits_1(
    identities: list[str],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Port 1 refuses at once, so no Postgres is needed to reach this message.
    monkeypatch.setattr(query, "DATABASE_URL", "postgresql://postgres@localhost:1/x")

    code, out, err = ask(capsys, "vent casement")

    assert (code, out) == (1, [])
    assert "docker compose up -d --wait" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("argv", [["  "], ["vent casement", "-k", "0"]])
def test_an_empty_question_or_k_below_1_is_a_usage_error(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        query.main(argv)
    assert exit_info.value.code == 2
