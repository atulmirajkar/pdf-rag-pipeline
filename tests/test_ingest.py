"""Tests for the ingest command line that need no database.

Small docs folders hold markdown files modeled on the answer key, so these run
without converting a PDF; one slow test runs on `docs/`.
"""

import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeEmbedder
from ingest_fixtures import COLORS, WARRANTY, write_docs

import ingest
from catalog_rag.store import StoreModel, mismatch_message, store_tables

DOCS = Path(__file__).parent.parent / "docs"


@dataclass(frozen=True, slots=True)
class WordCounter:
    """A token counter with no embedding methods, so nothing can be embedded."""

    max_input_tokens: int = 510

    def count_tokens(self, text: str) -> int:
        """Count whitespace-separated words."""
        return len(text.split())


@pytest.fixture(autouse=True)
def counter_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingest, "get_embedder", lambda name: WordCounter())


def run(
    capsys: pytest.CaptureFixture[str], argv: list[str]
) -> tuple[int, list[dict[str, Any]], str]:
    """Run the command, returning its exit code, JSON lines and stderr."""
    code = ingest.main(argv)
    out, err = capsys.readouterr()
    return code, [json.loads(line) for line in out.splitlines()], err


def test_dump_prints_every_chunk_and_parent_as_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = write_docs(tmp_path, {"dealer-a/spec.md": COLORS})
    code, records, _ = run(capsys, ["--docs", str(docs), "--dump-chunks"])
    assert code == 0
    assert [(r["record"], r["id"]) for r in records] == [
        ("chunk", "dealer-a/spec.md::p1::body::0"),
        ("chunk", "dealer-a/spec.md::p1::table_row::0"),
        ("parent", "dealer-a/spec.md::p1::table::0"),
    ]
    row = records[1]
    assert row["text"] == "Vent Awning | Width: 20 in"
    assert row["embed_text"] == "spec | page 1 | Colors | Vent Awning | Width: 20 in"
    assert row["metadata"]["parent_id"] == "dealer-a/spec.md::p1::table::0"
    assert records[2]["source"] == "dealer-a/spec.md"
    assert records[2]["page"] == 1


def test_counts_per_source_page_and_kind_go_to_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = write_docs(tmp_path, {"dealer-a/spec.md": COLORS, "warranty.md": WARRANTY})
    _, _, err = run(capsys, ["--docs", str(docs), "--dump-chunks"])
    assert err.splitlines()[-4:] == [
        "source            page  body  table_row  footnote  table",
        "dealer-a/spec.md     1     1          1         0      1",
        "warranty.md          1     1          0         0      0",
        "total                      2          1         0      1",
    ]


def test_two_runs_print_identical_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = write_docs(tmp_path, {"dealer-a/spec.md": COLORS, "warranty.md": WARRANTY})
    first = run(capsys, ["--docs", str(docs), "--dump-chunks"])
    assert run(capsys, ["--docs", str(docs), "--dump-chunks"]) == first


@pytest.mark.parametrize(
    "bad",
    [
        # Not UTF-8, so the loader cannot read it.
        b"## Colors\n\nWhite \xff\n",
        # One paragraph over max_tokens, so the file cannot be chunked.
        b"## Warranty\n\n" + b" ".join([b"word"] * 411) + b"\n",
    ],
)
def test_failed_file_is_skipped_and_the_run_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad: bytes
) -> None:
    docs = write_docs(tmp_path, {"bad.md": bad, "warranty.md": WARRANTY})
    code, records, err = run(capsys, ["--docs", str(docs), "--dump-chunks"])
    assert code == 1
    assert {r["metadata"]["source"] for r in records} == {"warranty.md"}
    assert "failed: bad.md" in err


def test_dump_reports_both_kinds_of_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = write_docs(
        tmp_path,
        {
            "unreadable.md": b"broken \xff",
            "oversized.md": b"word " * 411,
            "warranty.md": WARRANTY,
        },
    )
    code, records, err = run(capsys, ["--docs", str(docs), "--dump-chunks"])

    assert code == 1
    assert [r["id"] for r in records] == ["warranty.md::p1::body::0"]
    assert [line for line in err.splitlines() if line.startswith("failed:")] == [
        "failed: oversized.md",
        "failed: unreadable.md",
    ]


@pytest.mark.parametrize("write_flag", [["--table", "chunks_e5_small"], ["--rebuild"]])
def test_dump_with_a_write_flag_is_a_usage_error(
    tmp_path: Path, write_flag: list[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        ingest.main(["--docs", str(tmp_path), "--dump-chunks", *write_flag])
    assert exit_info.value.code == 2


def test_unreachable_postgres_is_one_line_and_exits_1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ingest, "get_embedder", lambda name: FakeEmbedder(window=510))
    # Port 1 refuses at once, so no Postgres is needed to reach this message.
    monkeypatch.setattr(
        ingest, "DATABASE_URL", "postgresql://postgres@localhost:1/screen"
    )
    docs = write_docs(tmp_path, {"warranty.md": WARRANTY})

    assert ingest.main(["--docs", str(docs)]) == 1

    out, err = capsys.readouterr()
    assert out == ""
    assert "docker compose up -d --wait" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("table", ["chunks", "chunks_e5_small"])
def test_mismatch_advice_parses_and_targets_the_wanted_model(table: str) -> None:
    message = mismatch_message(
        table, StoreModel("bge-small@old", 384), StoreModel("e5-small@current", 384)
    )
    rebuild, separate = (
        ingest._parser().parse_args(shlex.split(line.split("python ingest.py ")[1]))
        for line in message.splitlines()[1:]
    )

    assert rebuild.rebuild and rebuild.embedding_model == "e5-small"
    assert (rebuild.table or "chunks") == table
    assert not separate.rebuild and separate.embedding_model == "e5-small"
    assert store_tables(separate.table).chunks != table


def test_missing_docs_folder_is_a_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        ingest.main(["--docs", str(tmp_path / "missing"), "--dump-chunks"])
    assert exit_info.value.code == 2


@pytest.mark.slow
def test_dump_on_the_answer_key(capsys: pytest.CaptureFixture[str]) -> None:
    code, records, err = run(capsys, ["--docs", str(DOCS), "--dump-chunks"])
    assert code == 0
    sources = {r["metadata"]["source"] for r in records if r["record"] == "chunk"}
    assert sources == {
        "defender-series-vinyl-windows-spec-sheet.pdf",
        "impervia-spec-sheet-pros.pdf",
    }
    assert not any(r["metadata"]["ocr"] for r in records if r["record"] == "chunk")
    # Impervia p2: 6 body chunks, the 12 rows of its table and the table.
    assert ["impervia-spec-sheet-pros.pdf", "2", "6", "12", "0", "1"] in [
        line.split() for line in err.splitlines()
    ]


def help_text(capsys: pytest.CaptureFixture[str]) -> str:
    """The --help output with argparse's line wrapping undone."""
    with pytest.raises(SystemExit) as exit_info:
        ingest.main(["--help"])
    assert exit_info.value.code == 0
    return " ".join(capsys.readouterr().out.split())


@pytest.mark.parametrize(
    "default",
    [
        "--docs DOCS the folder to ingest, docs/ by default",
        "the model that sizes and embeds the chunks, bge-small by default",
        "the store's chunk table, chunks by default",
    ],
)
def test_help_states_each_default(
    default: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert default in help_text(capsys)


def test_help_does_not_offer_a_converter_choice(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Docling is the only converter a run needs; pymupdf4llm stays registered
    # for the comparison harness, so --help does not offer it as a switch.
    assert "converter" not in help_text(capsys)


def test_converter_flag_still_parses_with_docling_as_default() -> None:
    parser = ingest._parser()

    assert parser.parse_args([]).converter == "docling"
    assert parser.parse_args(["--converter", "docling"]).converter == "docling"


def test_help_shows_the_example_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert "python ingest.py --rebuild --embedding-model e5-small" in help_text(capsys)
