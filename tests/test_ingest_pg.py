"""Integration tests for the ingest command line writing the Postgres store."""

from pathlib import Path

import pytest
from fakes import FakeEmbedder
from ingest_fixtures import COLORS, WARRANTY, write_docs
from psycopg import sql

import ingest
from catalog_rag.pg_store import connect
from catalog_rag.store import StoreTables

pytestmark = pytest.mark.integration

# Same dimension, different identity, like bge-small and e5-small.
EMBEDDERS = {
    "bge-small": FakeEmbedder(window=510),
    "e5-small": FakeEmbedder(window=509),
}


@pytest.fixture(autouse=True)
def fake_embedders(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingest, "get_embedder", EMBEDDERS.__getitem__)


def stored(url: str, table_name: str) -> list[tuple[str, str, str]]:
    """Return each row's id, model and vector, ordered by id."""
    with connect(url) as conn:
        fetched = conn.execute(
            sql.SQL(
                "SELECT id, metadata->>'embedding_model', embedding::text"
                " FROM {} ORDER BY id"
            ).format(sql.Identifier(table_name))
        ).fetchall()
    return [(str(a), str(b), str(c)) for a, b, c in fetched]


def ingest_into(
    capsys: pytest.CaptureFixture[str], tables: StoreTables, docs: Path, *extra: str
) -> tuple[int, str]:
    """Run a write ingest, returning its exit code and stderr."""
    code = ingest.main(["--docs", str(docs), "--table", tables.chunks, *extra])
    out, err = capsys.readouterr()
    assert out == ""
    return code, err


def test_a_run_fills_the_table_and_summarizes(
    pg_url: str,
    pg_tables: StoreTables,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    docs = write_docs(tmp_path, {"dealer-a/spec.md": COLORS})

    code, err = ingest_into(capsys, pg_tables, docs)

    assert code == 0
    rows = stored(pg_url, pg_tables.chunks)
    assert [row[:2] for row in rows] == [
        ("dealer-a/spec.md::p1::body::0", EMBEDDERS["bge-small"].identity),
        ("dealer-a/spec.md::p1::table_row::0", EMBEDDERS["bge-small"].identity),
    ]
    assert err.splitlines()[-1] == (
        f"store {pg_tables.chunks}: wrote 2 chunks and 1 parent, "
        f"deleted 0 chunks and 0 parents, model fake-8d-510t@0 vector(8)"
    )


def test_a_rerun_gives_the_same_rows_and_deletes_removed_files(
    pg_url: str,
    pg_tables: StoreTables,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    docs = write_docs(tmp_path, {"dealer-a/spec.md": COLORS, "warranty.md": WARRANTY})
    ingest_into(capsys, pg_tables, docs)
    first = stored(pg_url, pg_tables.chunks)

    assert ingest_into(capsys, pg_tables, docs)[0] == 0
    assert stored(pg_url, pg_tables.chunks) == first

    (docs / "dealer-a/spec.md").unlink()
    _, err = ingest_into(capsys, pg_tables, docs)
    assert "wrote 1 chunk and 0 parents, deleted 2 chunks and 1 parent" in err


def test_a_failed_source_keeps_its_rows_and_exits_1(
    pg_url: str,
    pg_tables: StoreTables,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    docs = write_docs(tmp_path, {"dealer-a/spec.md": COLORS, "warranty.md": WARRANTY})
    ingest_into(capsys, pg_tables, docs)
    first = stored(pg_url, pg_tables.chunks)
    # Not UTF-8 any more, so the loader cannot read it.
    (docs / "dealer-a/spec.md").write_bytes(b"## Colors\n\nWhite \xff\n")

    code, err = ingest_into(capsys, pg_tables, docs)

    assert code == 1
    assert "failed: dealer-a/spec.md" in err
    assert stored(pg_url, pg_tables.chunks) == first


def test_another_model_is_refused_unless_rebuilt(
    pg_url: str,
    pg_tables: StoreTables,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    docs = write_docs(tmp_path, {"warranty.md": WARRANTY})
    ingest_into(capsys, pg_tables, docs)
    first = stored(pg_url, pg_tables.chunks)

    code, err = ingest_into(capsys, pg_tables, docs, "--embedding-model", "e5-small")
    assert code == 1
    assert "Rebuild it with: python ingest.py --rebuild" in err
    assert "Traceback" not in err
    assert stored(pg_url, pg_tables.chunks) == first

    rebuilt = ("--embedding-model", "e5-small", "--rebuild")
    assert ingest_into(capsys, pg_tables, docs, *rebuilt)[0] == 0
    assert {row[1] for row in stored(pg_url, pg_tables.chunks)} == {
        EMBEDDERS["e5-small"].identity
    }
