"""Tests for the functions of the provided skeleton that delegate to the package."""

import math
from collections.abc import Iterator
from pathlib import Path

import pytest
from fakes import FakeEmbedder
from ingest_fixtures import COLORS, WARRANTY, write_docs

import screen

# The first columns of two rows of the Defender size table.
ROWS = ['| Double- Hung | 17.875" | 28.75" |', '| Sliding | 26.5" | 18" |']


def test_embed_texts_returns_the_default_embedders_document_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = FakeEmbedder()
    monkeypatch.setattr(screen, "get_embedder", lambda: embedder)

    assert screen.embed_texts(ROWS) == embedder.embed_documents(ROWS)


@pytest.mark.slow
def test_embed_texts_with_the_real_default_model() -> None:
    vectors = screen.embed_texts(ROWS)

    assert [len(vector) for vector in vectors] == [384, 384]
    assert all(math.isclose(math.hypot(*v), 1.0, abs_tol=1e-5) for v in vectors)


DOCS = Path(__file__).parent.parent / "docs"


@pytest.fixture(autouse=True)
def empty_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test from an empty store, whatever ran before it."""
    monkeypatch.setattr(screen, "STORE", [])
    monkeypatch.setattr(screen, "PARENTS", {})
    monkeypatch.setattr(screen, "FAILED_SOURCES", set())


@pytest.fixture
def embedder(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeEmbedder]:
    """A fake default embedder with bge-small's window."""
    fake = FakeEmbedder(window=510)
    monkeypatch.setattr(screen, "get_embedder", lambda: fake)
    yield fake


def test_load_documents_walks_the_folder_in_source_order(tmp_path: Path) -> None:
    docs = write_docs(
        tmp_path,
        {"warranty.md": WARRANTY, "dealer-a/spec.md": COLORS, "notes.csv": b"x"},
    )
    documents = screen.load_documents(docs)
    assert [d.path for d in documents] == [
        docs / "dealer-a/spec.md",
        docs / "warranty.md",
    ]
    assert documents[1].text == WARRANTY.decode()


def test_chunk_text_reads_form_feeds_as_page_breaks(embedder: FakeEmbedder) -> None:
    chunks = screen.chunk_text(
        "## Colors\n\nWhite\f## Glass\n\nLow-E", "dealer-a/spec.pdf"
    )
    assert [(c["id"], c["page"], c["section"], c["text"]) for c in chunks] == [
        ("dealer-a/spec.pdf::p1::body::0", 1, "Colors", "White"),
        ("dealer-a/spec.pdf::p2::body::0", 2, "Glass", "Low-E"),
    ]
    assert chunks[0]["embed_text"] == "spec | page 1 | Colors | White"
    assert chunks[0]["ocr"] is False


def test_chunk_text_of_an_empty_text_is_empty(embedder: FakeEmbedder) -> None:
    assert screen.chunk_text("", "empty.md") == []


def test_ingest_fills_the_store_with_embedded_chunks(
    tmp_path: Path, embedder: FakeEmbedder
) -> None:
    screen.ingest(write_docs(tmp_path, {"dealer-a/spec.md": COLORS}))
    assert [chunk.id for chunk in screen.STORE] == [
        "dealer-a/spec.md::p1::body::0",
        "dealer-a/spec.md::p1::table_row::0",
    ]
    row = screen.STORE[1]
    # The chunk's text is shown; its embed_text, with the context prefix, is
    # what the vector is made from.
    assert row.text == "Vent Awning | Width: 20 in"
    assert (
        row.embedding
        == embedder.embed_documents(
            ["spec | page 1 | Colors | Vent Awning | Width: 20 in"]
        )[0]
    )
    assert row.metadata["embedding_model"] == embedder.identity
    assert row.metadata["parent_id"] == "dealer-a/spec.md::p1::table::0"
    assert list(screen.PARENTS) == ["dealer-a/spec.md::p1::table::0"]


def test_ingest_twice_gives_no_duplicates(
    tmp_path: Path, embedder: FakeEmbedder
) -> None:
    docs = write_docs(tmp_path, {"dealer-a/spec.md": COLORS, "warranty.md": WARRANTY})
    screen.ingest(docs)
    first = list(screen.STORE)
    screen.ingest(docs)
    assert first == screen.STORE


def test_ingest_drops_removed_files_and_keeps_failed_ones(
    tmp_path: Path, embedder: FakeEmbedder
) -> None:
    docs = write_docs(tmp_path, {"dealer-a/spec.md": COLORS, "warranty.md": WARRANTY})
    screen.ingest(docs)
    kept = [c for c in screen.STORE if c.metadata["source"] == "dealer-a/spec.md"]
    # The spec sheet can no longer be read, the warranty file is gone: the
    # spec sheet's previous chunks and parent stay, the warranty's go.
    (docs / "dealer-a/spec.md").write_bytes(b"## Colors\n\nWhite \xff\n")
    (docs / "warranty.md").unlink()
    screen.ingest(docs)
    assert kept == screen.STORE
    assert list(screen.PARENTS) == ["dealer-a/spec.md::p1::table::0"]


@pytest.mark.slow
def test_ingest_on_the_answer_key(embedder: FakeEmbedder) -> None:
    screen.ingest(DOCS)
    sources = {chunk.metadata["source"] for chunk in screen.STORE}
    assert sources == {
        "defender-series-vinyl-windows-spec-sheet.pdf",
        "impervia-spec-sheet-pros.pdf",
    }
    assert all(len(chunk.embedding) == 8 for chunk in screen.STORE)
    assert len(screen.PARENTS) == 2


# Not UTF-8, so the loader leaves the file out, as it would a damaged PDF.
UNREADABLE = b"## Colors\n\nWhite \xff\n"


def test_main_exits_0_when_every_file_is_ingested(
    tmp_path: Path, embedder: FakeEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = write_docs(tmp_path, {"dealer-a/spec.md": COLORS})

    assert screen.main(["--docs", str(docs)]) == 0
    assert "failed:" not in capsys.readouterr().err


def test_main_exits_1_and_names_each_failed_file(
    tmp_path: Path, embedder: FakeEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = write_docs(
        tmp_path, {"dealer-a/spec.md": UNREADABLE, "warranty.md": WARRANTY}
    )

    assert screen.main(["--docs", str(docs)]) == 1
    captured = capsys.readouterr()
    # The readable file is still ingested and displayed.
    assert "warranty.md::p1::body::0" in captured.out
    assert "failed: dealer-a/spec.md" in captured.err.splitlines()


def test_a_failed_file_with_no_previous_chunks_is_not_reported_as_kept(
    tmp_path: Path, embedder: FakeEmbedder, caplog: pytest.LogCaptureFixture
) -> None:
    screen.ingest(write_docs(tmp_path, {"spec.md": UNREADABLE}))

    assert {"spec.md"} == screen.FAILED_SOURCES
    assert "Kept" not in caplog.text


def test_a_failed_file_reports_how_many_previous_chunks_it_kept(
    tmp_path: Path, embedder: FakeEmbedder, caplog: pytest.LogCaptureFixture
) -> None:
    docs = write_docs(tmp_path, {"dealer-a/spec.md": COLORS})
    screen.ingest(docs)
    previous = len(screen.STORE)
    (docs / "dealer-a/spec.md").write_bytes(UNREADABLE)

    screen.ingest(docs)

    assert f"Kept {previous} previous chunks of dealer-a/spec.md" in caplog.text
