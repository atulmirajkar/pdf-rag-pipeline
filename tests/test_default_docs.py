"""Tests that every command line reads the same default docs folder."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import compare_embeddings
import pytest
from fakes import FakeEmbedder, FakeReranker

import evaluate
import ingest
import query
import screen
from catalog_rag import convert, store_opening


class DocsReadError(Exception):
    """Raised by the patched corpus step, with the folder a command line read."""


def read_docs(docs: Path, *args: object) -> None:
    """Stop a command line at its corpus step, reporting the folder it got."""
    raise DocsReadError(docs)


def test_the_default_docs_are_the_repository_docs() -> None:
    assert (convert.DEFAULT_DOCS / "impervia-spec-sheet-pros.pdf").is_file()


# Each command line, the module and function of its corpus step, and the
# arguments that reach that step without --docs; query.py and evaluate.py
# build their memory store through store_opening.
COMMANDS: list[tuple[ModuleType, ModuleType, str, Callable[[], list[str]]]] = [
    (ingest, ingest, "prepare_corpus", list),
    (screen, screen, "prepare_corpus", list),
    (query, store_opening, "prepare_corpus", lambda: ["--store", "memory", "q?"]),
    (evaluate, store_opening, "prepare_corpus", lambda: ["--store", "memory"]),
    (compare_embeddings, compare_embeddings, "load_documents", list),
]


@pytest.mark.parametrize(
    ("command", "corpus_module", "corpus_step", "argv"),
    COMMANDS,
    ids=["ingest", "screen", "query", "evaluate", "compare_embeddings"],
)
def test_each_command_line_reads_the_repository_docs_by_default(
    command: ModuleType,
    corpus_module: ModuleType,
    corpus_step: str,
    argv: Callable[[], list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(corpus_module, corpus_step, read_docs)
    monkeypatch.setattr(store_opening, "get_embedder", lambda name: FakeEmbedder())
    monkeypatch.setattr(query, "CrossEncoderReranker", FakeReranker)
    monkeypatch.setattr(evaluate, "CrossEncoderReranker", FakeReranker)

    with pytest.raises(DocsReadError) as read:
        command.main(argv())

    assert read.value.args[0] == convert.DEFAULT_DOCS
