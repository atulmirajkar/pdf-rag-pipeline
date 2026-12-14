"""Tests for the evaluation command line, on a memory store with fake models."""

import json
from pathlib import Path

import pytest
from fakes import FakeEmbedder, FakeReranker
from store_records import table
from test_search_run_query import CHUNKS

import evaluate
from catalog_rag.embedded import embed_chunks
from catalog_rag.embeddings import Embedder
from catalog_rag.rerank import Reranker
from catalog_rag.search import QueryOptions, QueryResponse, run_query
from catalog_rag.store import MemoryStore, Store, StoreMismatchError, StoreModel

DEFENDER = "defender-series-vinyl-windows-spec-sheet.pdf"
IMPERVIA = "impervia-spec-sheet-pros.pdf"
EMBEDDER = FakeEmbedder()

# Questions the fake reranker answers or refuses on the fixture chunks, none
# with a code such as 73x, which the gate would answer at any threshold; Q2's
# Defender row is not in the fixture store, so Q2 is the incorrect question.
GOLDEN: list[dict[str, object]] = [
    {
        "id": "P9",
        "category": "table",
        "question": "vent casement max width",
        "facts": [{"source": IMPERVIA, "pages": [2], "terms": ["Vent Casement"]}],
    },
    {
        "id": "Q4",
        "category": "footnote",
        "question": "impact resistant than Andersen Fibrex",
        "facts": [{"source": IMPERVIA, "pages": [3], "terms": ["ASTM D256"]}],
    },
    {
        "id": "Q2",
        "category": "table",
        "question": "vent casement max width of a Defender double-hung",
        "facts": [{"source": DEFENDER, "pages": [2], "terms": ["53.125"]}],
    },
    {
        "id": "N10",
        "category": "out-of-scope",
        "question": "What is the capital of France?",
        "facts": [],
    },
]


@pytest.fixture
def golden(tmp_path: Path) -> Path:
    path = tmp_path / "golden_set.json"
    path.write_text(json.dumps({"questions": GOLDEN}))
    return path


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, ...]]:
    """Serve the fixture chunks from memory, recording how the store was named."""
    calls: list[tuple[object, ...]] = []

    def fake_open(*args: object) -> tuple[Store, Embedder]:
        calls.append(args)
        store = MemoryStore(
            embed_chunks(CHUNKS, EMBEDDER),
            [table()],
            StoreModel(EMBEDDER.identity, EMBEDDER.dimension),
        )
        return store, EMBEDDER

    monkeypatch.setattr(evaluate, "open_store", fake_open)
    monkeypatch.setattr(evaluate, "CrossEncoderReranker", FakeReranker)
    return calls


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, list[str], str]:
    code = evaluate.main(list(argv))
    out, err = capsys.readouterr()
    return code, out.splitlines(), err


@pytest.mark.usefixtures("opened")
def test_the_report_has_every_category_and_the_incorrect_question(
    golden: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, lines, _ = run(capsys, "--golden", str(golden))

    assert code == 0
    assert lines[0].startswith("store postgres table chunks, embedding fake-")
    labels = [line.split()[0] for line in lines[2:7]]
    assert labels == ["category", "table", "footnote", "out-of-scope", "overall"]
    assert "incorrect questions:" in lines
    assert any(line.startswith("  Q2 ") for line in lines)
    assert "    53.125: not in the top 5, dense not in the pool" in lines


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], ("postgres", None, None, None)),
        (["--table", "chunks_e5_small"], ("postgres", "chunks_e5_small", None, None)),
        (
            ["--store", "memory", "--docs", "docs", "--embedding-model", "e5-small"],
            ("memory", None, Path("docs"), "e5-small"),
        ),
    ],
)
def test_the_store_flags_reach_the_store(
    golden: Path,
    opened: list[tuple[object, ...]],
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    expected: tuple[object, ...],
) -> None:
    run(capsys, "--golden", str(golden), *argv)

    assert opened == [expected]


@pytest.mark.usefixtures("opened")
def test_k_and_min_score_reach_every_query(
    golden: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, lines, _ = run(capsys, "--golden", str(golden), "-k", "3", "--min-score", "100")

    assert lines[0].endswith("min_score 100.0, k 3")
    # Nothing reaches 100, so every answerable question is refused.
    overall = next(line for line in lines if line.startswith("overall"))
    assert overall.split()[-2:] == ["0/3", "1/1"]


@pytest.mark.usefixtures("opened")
def test_the_first_question_is_a_warm_up_and_not_timed(
    golden: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []
    real = run_query

    def counting(
        question: str,
        store: Store,
        embedder: Embedder,
        reranker: Reranker,
        options: QueryOptions | None = None,
    ) -> QueryResponse:
        asked.append(question)
        return real(question, store, embedder, reranker, options)

    monkeypatch.setattr(evaluate, "run_query", counting)
    _, lines, _ = run(capsys, "--golden", str(golden))

    texts = [str(question["question"]) for question in GOLDEN]
    assert asked == [texts[0], *texts]
    assert lines[-1].endswith("4 questions after one warm-up")


@pytest.mark.parametrize(
    "argv",
    [
        ["--store", "memory", "--table", "chunks_e5_small"],
        ["--docs", "docs"],
        ["-k", "0"],
        ["--golden", "missing.json"],
    ],
)
@pytest.mark.usefixtures("opened")
def test_a_bad_flag_is_a_usage_error(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        evaluate.main(argv)
    assert exit_info.value.code == 2


def test_a_store_that_cannot_be_searched_exits_1(
    golden: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def empty(*args: object) -> tuple[Store, Embedder]:
        raise StoreMismatchError("table chunks is empty, run: python ingest.py")

    monkeypatch.setattr(evaluate, "open_store", empty)
    monkeypatch.setattr(evaluate, "CrossEncoderReranker", FakeReranker)

    code, lines, err = run(capsys, "--golden", str(golden))

    assert (code, lines) == (1, [])
    assert "run: python ingest.py" in err
