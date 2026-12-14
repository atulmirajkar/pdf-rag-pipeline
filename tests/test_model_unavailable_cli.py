"""Tests that each command line reports a model it cannot download in one line."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
from fakes import FakeReranker
from ingest_fixtures import COLORS, write_docs

import evaluate
import ingest
import query
import screen
from catalog_rag import store_opening
from catalog_rag.huggingface_download import ModelUnavailableError

MESSAGE = (
    "could not download Docling's PDF models from Hugging Face: "
    "[Errno 61] Connection refused. The first run downloads about 650 MB of "
    "models, later runs read them from the local cache."
)


def unavailable(*args: object) -> None:
    """Fail as Docling does on the first PDF with an empty cache and no network."""
    raise ModelUnavailableError(MESSAGE)


# Each command line, the module whose corpus step it calls, and the arguments
# that reach that step; query.py and evaluate.py build their memory store
# through store_opening.
COMMANDS: list[tuple[ModuleType, ModuleType, Callable[[Path], list[str]]]] = [
    (ingest, ingest, lambda docs: ["--docs", str(docs)]),
    (
        query,
        store_opening,
        lambda docs: ["--store", "memory", "--docs", str(docs), "colors?"],
    ),
    (screen, screen, lambda docs: ["--docs", str(docs)]),
    (evaluate, store_opening, lambda docs: ["--store", "memory", "--docs", str(docs)]),
]


@pytest.mark.parametrize(
    ("command", "corpus_module", "argv"),
    COMMANDS,
    ids=["ingest", "query", "screen", "evaluate"],
)
def test_a_model_that_cannot_be_downloaded_is_one_line_and_exit_1(
    command: ModuleType,
    corpus_module: ModuleType,
    argv: Callable[[Path], list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(corpus_module, "prepare_corpus", unavailable)
    monkeypatch.setattr(query, "CrossEncoderReranker", FakeReranker)
    monkeypatch.setattr(evaluate, "CrossEncoderReranker", FakeReranker)
    docs = write_docs(tmp_path, {"spec.md": COLORS})

    assert command.main(argv(docs)) == 1

    assert capsys.readouterr().err == MESSAGE + "\n"
