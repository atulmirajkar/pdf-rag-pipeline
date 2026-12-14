"""Integration tests for the skeleton's Postgres functions on the checked store."""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fakes import FakeEmbedder
from ingest_fixtures import COLORS, write_docs
from store_records import BGE_SMALL, E5_SMALL, rows, table

import screen
from catalog_rag.pg_store import PgStore
from catalog_rag.store import StoreMismatchError

pytestmark = pytest.mark.integration


def chunks(model: str = BGE_SMALL.identity) -> list[screen.Chunk]:
    """The answer-key rows as ingest leaves them, each naming its model."""
    return [
        screen.Chunk(
            row.id,
            row.text,
            row.embedding,
            row.metadata | {"embedding_model": model},
        )
        for row in rows()
    ]


def test_pg_save_twice_gives_no_duplicates(pg_database: str) -> None:
    screen.pg_save(chunks(), pg_database)
    screen.pg_save(chunks(), pg_database)

    assert [chunk.id for chunk in screen.pg_load(pg_database)] == sorted(
        chunk.id for chunk in chunks()
    )


def test_pg_load_reads_back_what_pg_save_wrote(pg_database: str) -> None:
    screen.pg_save(chunks(), pg_database)

    loaded = {chunk.id: chunk for chunk in screen.pg_load(pg_database)}

    for chunk in chunks():
        assert loaded[chunk.id].text == chunk.text
        assert loaded[chunk.id].metadata == chunk.metadata
        assert loaded[chunk.id].embedding == pytest.approx(chunk.embedding)


def test_a_smaller_pg_save_removes_the_stale_rows(pg_database: str) -> None:
    screen.pg_save(chunks(), pg_database)

    screen.pg_save(chunks()[1:], pg_database)

    assert [chunk.id for chunk in screen.pg_load(pg_database)] == sorted(
        chunk.id for chunk in chunks()[1:]
    )


def test_pg_save_writes_parents_and_keeps_failed_sources(pg_database: str) -> None:
    source = "impervia-spec-sheet-pros.pdf"
    impervia = [
        screen.Chunk(c.id, c.text, c.embedding, c.metadata | {"source": source})
        for c in chunks()
        if c.id.startswith(source)
    ]
    screen.pg_save(impervia, pg_database, parents=[table()])

    # The Impervia sheet fails to convert in the next run, which gives nothing.
    other = [c for c in chunks() if not c.id.startswith(source)]
    screen.pg_save(other, pg_database, failed_sources=frozenset({source}))

    assert [c.id for c in screen.pg_load(pg_database)] == sorted(
        c.id for c in impervia + other
    )
    assert PgStore(pg_database).get_parent(table().id) is not None


def test_pg_save_refuses_chunks_of_two_models(pg_database: str) -> None:
    mixed = chunks()[:2] + chunks(E5_SMALL.identity)[2:]

    with pytest.raises(StoreMismatchError, match="was embedded with e5-small"):
        screen.pg_save(mixed, pg_database)

    assert screen.pg_load(pg_database) == []


def test_pg_save_refuses_a_chunk_that_names_no_model(pg_database: str) -> None:
    unnamed = [screen.Chunk(c.id, c.text, c.embedding, {}) for c in chunks()]

    with pytest.raises(ValueError, match="names no embedding model"):
        screen.pg_save(unnamed, pg_database)


def test_pg_save_of_no_chunks_writes_nothing(pg_database: str) -> None:
    screen.pg_save([], pg_database)

    assert screen.pg_load(pg_database) == []


@pytest.fixture
def fresh_process(
    monkeypatch: pytest.MonkeyPatch, pg_database: str
) -> Iterator[FakeEmbedder]:
    """A fake default embedder, an empty in-memory store and its own database."""
    fake = FakeEmbedder(window=510, dimension=8)
    monkeypatch.setattr(screen, "get_embedder", lambda: fake)
    monkeypatch.setattr(screen, "DATABASE_URL", pg_database)
    yield fake


def run_main(monkeypatch: pytest.MonkeyPatch, docs: Path) -> None:
    # Each run starts like a new process, with nothing in memory.
    monkeypatch.setattr(screen, "STORE", [])
    monkeypatch.setattr(screen, "PARENTS", {})
    monkeypatch.setattr(screen, "FAILED_SOURCES", set())
    monkeypatch.setattr(
        sys, "argv", ["screen.py", "--docs", str(docs), "--store", "postgres"]
    )
    screen.main()


def test_main_keeps_a_failed_files_rows_in_postgres(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fresh_process: FakeEmbedder,
    pg_database: str,
) -> None:
    spec = tmp_path / "dealer-a" / "spec.md"
    spec.parent.mkdir()
    spec.write_bytes(
        b"## Colors\n\nWhite\n\n| Style | Width |\n|---|---|\n| Vent Awning | 20 in |\n"
    )
    run_main(monkeypatch, tmp_path)
    first = screen.pg_load(pg_database)
    assert [c.id for c in first] == [
        "dealer-a/spec.md::p1::body::0",
        "dealer-a/spec.md::p1::table_row::0",
    ]

    # The spec sheet can no longer be read as UTF-8.
    spec.write_bytes(b"## Colors\n\nWhite \xff\n")
    run_main(monkeypatch, tmp_path)

    assert screen.pg_load(pg_database) == first
    assert PgStore(pg_database).get_parent("dealer-a/spec.md::p1::table::0")


@pytest.fixture
def main_on(
    pg_database: str, monkeypatch: pytest.MonkeyPatch
) -> Iterator[FakeEmbedder]:
    """Point `screen.main` at the test's database, with a fake embedder."""
    fake = FakeEmbedder(window=510)
    monkeypatch.setattr(screen, "get_embedder", lambda: fake)
    monkeypatch.setattr(screen, "DATABASE_URL", pg_database)
    monkeypatch.setattr(screen, "STORE", [])
    monkeypatch.setattr(screen, "PARENTS", {})
    monkeypatch.setattr(screen, "FAILED_SOURCES", set())
    yield fake


def test_main_prints_what_the_postgres_write_did(
    tmp_path: Path, main_on: FakeEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = write_docs(tmp_path, {"dealer-a/spec.md": COLORS})

    assert screen.main(["--docs", str(docs), "--store", "postgres"]) == 0

    out = capsys.readouterr().out
    assert (
        f"store chunks: wrote {len(screen.STORE)} chunks and 1 parent, "
        "deleted 0 chunks and 0 parents"
    ) in out


def test_main_says_nothing_was_written_when_no_chunk_was_built(
    tmp_path: Path,
    main_on: FakeEmbedder,
    capsys: pytest.CaptureFixture[str],
    pg_database: str,
) -> None:
    docs = write_docs(tmp_path, {"spec.md": b"## Colors\n\nWhite \xff\n"})

    assert screen.main(["--docs", str(docs), "--store", "postgres"]) == 1

    out = capsys.readouterr().out
    assert "Nothing written to Postgres: no chunks were built." in out
    assert "Saved" not in out
    assert screen.pg_load(pg_database) == []
