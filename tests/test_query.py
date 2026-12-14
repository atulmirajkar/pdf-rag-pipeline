"""Tests for the query command line on both stores, with fake models."""

import json
import shlex
from pathlib import Path

import pytest
from fakes import FakeEmbedder, FakeReranker
from ingest_fixtures import COLORS, WARRANTY, write_docs
from store_records import table
from test_search_run_query import CHUNKS, VENT_CASEMENT_ID

import ingest
import query
from catalog_rag import store_opening
from catalog_rag.embedded import embed_chunks
from catalog_rag.embeddings import Embedder
from catalog_rag.pg_store import PgStore
from catalog_rag.rerank import DEFAULT_RERANKER
from catalog_rag.search import CANDIDATE_POOL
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

    monkeypatch.setattr(store_opening, "embedder_for_identity", for_identity)
    monkeypatch.setattr(store_opening, "get_embedder", EMBEDDERS.__getitem__)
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
    first = out.index("") + 1
    assert out[first].startswith("#1  rerank 5.00  cosine ")
    assert out[first].endswith(f"  p2  table_row  {VENT_CASEMENT_ID}")
    assert (
        out[first + 1] == '   Vent Casement | Min. Width: 17-1/2" | Max. Width: 37-1/2"'
    )


@pytest.mark.integration
def test_k_limits_the_results(
    filled: str, identities: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = ask(capsys, "vent casement max width", "--table", filled, "-k", "1")

    assert out[0] == "1 result, best first"
    assert [line[:4] for line in out if line.startswith("#")] == ["#1  "]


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


@pytest.mark.parametrize(
    ("identity", "named", "model", "rebuild"),
    [
        (None, "e5-small", "e5-small", False),
        ("e5-small@old", None, "e5-small", True),
        ("e5-small@old", "minilm", "minilm", True),
        ("retired@old", None, "bge-small", True),
    ],
)
def test_store_advice_parses_as_an_ingest_command_for_this_table(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    identity: str | None,
    named: str | None,
    model: str,
    rebuild: bool,
) -> None:
    monkeypatch.setattr(PgStore, "embedding_model", lambda self: identity)
    argv = ["vent casement", "--table", "dealer_store"]
    if named is not None:
        argv += ["--embedding-model", named]
    code, out, err = ask(capsys, *argv)

    assert (code, out) == (1, [])
    assert "Traceback" not in err
    advice = shlex.split(err.split("python ingest.py ")[1])
    command = ingest._parser().parse_args(advice)
    assert (command.table, command.embedding_model) == ("dealer_store", model)
    assert command.rebuild is rebuild


def test_unreachable_postgres_is_one_line_and_exits_1(
    identities: list[str],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Port 1 refuses at once, so no Postgres is needed to reach this message.
    monkeypatch.setattr(
        store_opening, "DATABASE_URL", "postgresql://postgres@localhost:1/x"
    )

    code, out, err = ask(capsys, "vent casement")

    assert (code, out) == (1, [])
    assert "docker compose up -d --wait" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("argv", [["  "], ["vent casement", "-k", "0"]])
def test_an_empty_question_or_k_below_1_is_a_usage_error(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        query.main(argv)
    assert exit_info.value.code == 2


@pytest.mark.integration
def test_json_prints_the_whole_response(
    filled: str, identities: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    code = query.main(["vent casement max width", "--table", filled, "--json"])
    data = json.loads(capsys.readouterr().out)

    assert code == 0
    assert (data["answered"], data["reason"]) == (True, "score")
    assert data["results"][0]["id"] == VENT_CASEMENT_ID
    assert data["results"][0]["expansions"][0]["text"] == table().text


@pytest.mark.integration
def test_json_of_a_refused_question_has_no_results(
    filled: str, identities: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["vent casement", "--table", filled, "--json", "--min-score", "100"]

    assert query.main(argv) == 0
    data = json.loads(capsys.readouterr().out)
    assert (data["answered"], data["results"]) == (False, [])


@pytest.mark.integration
def test_the_memory_store_answers_like_postgres_on_the_same_docs(
    pg_tables: StoreTables,
    identities: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs = write_docs(tmp_path, {"dealer-a/spec.md": COLORS, "warranty.md": WARRANTY})
    monkeypatch.setattr(ingest, "get_embedder", EMBEDDERS.__getitem__)
    assert ingest.main(["--docs", str(docs), "--table", pg_tables.chunks]) == 0
    capsys.readouterr()

    query.main(["vent awning width", "--table", pg_tables.chunks, "--json"])
    postgres = json.loads(capsys.readouterr().out)
    query.main(
        ["vent awning width", "--store", "memory", "--docs", str(docs), "--json"]
    )
    memory = json.loads(capsys.readouterr().out)

    assert postgres["answered"] is True
    assert [r["id"] for r in memory["results"]] == [
        r["id"] for r in postgres["results"]
    ]
    for in_memory, in_postgres in zip(
        memory["results"], postgres["results"], strict=True
    ):
        assert in_memory["vector_score"] == pytest.approx(
            in_postgres["vector_score"], abs=1e-5
        )
        assert in_memory["rerank_score"] == in_postgres["rerank_score"]


@pytest.mark.parametrize(
    "argv",
    [
        ["vent", "--store", "memory", "--table", "chunks_e5_small"],
        ["vent", "--docs", "docs"],
        ["vent", "--store", "memory", "--docs", "missing-folder"],
    ],
)
def test_flags_of_the_other_store_are_usage_errors(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        query.main(argv)
    assert exit_info.value.code == 2


def help_text(capsys: pytest.CaptureFixture[str]) -> str:
    """The --help output with argparse's line wrapping undone."""
    with pytest.raises(SystemExit) as exit_info:
        query.main(["--help"])
    assert exit_info.value.code == 0
    return " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize(
    "default",
    [
        "results shown, 5 by default",
        "the reranker's answer threshold, 3.5 by default",
        "the store's chunk table, chunks by default",
        "by default the model the Postgres store was built with, "
        "and bge-small for --store memory",
        "postgres by default",
        "the docs folder for --store memory, docs/ by default",
    ],
)
def test_help_states_each_default(
    default: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert default in help_text(capsys)


@pytest.mark.parametrize(
    "shown",
    [
        'python query.py "Which product is FL 17355?" -k 3',
        # The output is explained, so a reader knows what the two scores are.
        "#1 rerank ",
        "rerank: relevance scored by the cross-encoder",
        "cosine: similarity of the question and chunk embeddings",
    ],
)
def test_help_shows_examples_and_explains_the_output(
    shown: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert shown in help_text(capsys)


def test_help_numbers_follow_the_constants(capsys: pytest.CaptureFixture[str]) -> None:
    # The module docstring is static text, so a changed threshold or pool
    # size would leave --help explaining the old one.
    shown = help_text(capsys)

    assert f"the best scores {DEFAULT_RERANKER.min_score} or more" in shown
    assert f"shortlisted the {CANDIDATE_POOL} nearest chunks" in shown
