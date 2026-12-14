"""Tests for opening the store a command line names, with its embedder."""

from pathlib import Path

import pytest
from fakes import FakeEmbedder
from ingest_fixtures import COLORS, WARRANTY, write_docs

from catalog_rag import store_opening
from catalog_rag.pg_store import StoreUnavailableError
from catalog_rag.store_opening import DEFAULT_DOCS, open_store

EMBEDDERS = {
    "bge-small": FakeEmbedder(window=510),
    "e5-small": FakeEmbedder(window=509),
}


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_opening, "get_embedder", EMBEDDERS.__getitem__)


def test_the_default_docs_are_the_repository_docs() -> None:
    assert (DEFAULT_DOCS / "impervia-spec-sheet-pros.pdf").is_file()


@pytest.mark.usefixtures("fake_models")
def test_a_memory_store_holds_the_docs_embedded_with_the_named_model(
    tmp_path: Path,
) -> None:
    docs = write_docs(tmp_path, {"dealer-a/spec.md": COLORS, "warranty.md": WARRANTY})

    store, embedder = open_store("memory", None, docs, "e5-small")

    assert embedder is EMBEDDERS["e5-small"]
    with store.read():
        assert store.embedding_model() == embedder.identity
        assert store.search(embedder.embed_query("frame colors"), 1)


@pytest.mark.usefixtures("fake_models")
def test_a_memory_store_of_a_missing_folder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        open_store("memory", None, tmp_path / "missing", None)


def test_unreachable_postgres_raises_its_one_line_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Port 1 refuses at once, so no Postgres is needed to reach this error.
    monkeypatch.setattr(
        store_opening, "DATABASE_URL", "postgresql://postgres@localhost:1/x"
    )

    with pytest.raises(StoreUnavailableError, match="docker compose up"):
        open_store("postgres", None, None, None)
