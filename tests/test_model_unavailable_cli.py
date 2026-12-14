"""Tests that each command line reports a model it cannot download in one line."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
from fakes import FakeReranker
from ingest_fixtures import COLORS, write_docs

import ingest
import query
import screen
from catalog_rag.huggingface_download import ModelUnavailableError

MESSAGE = (
    "could not download Docling's PDF models from Hugging Face: "
    "[Errno 61] Connection refused. The first run downloads about 650 MB of "
    "models, later runs read them from the local cache."
)


def unavailable(*args: object) -> None:
    """Fail as Docling does on the first PDF with an empty cache and no network."""
    raise ModelUnavailableError(MESSAGE)


# Each command line with the arguments that reach the corpus step.
COMMANDS: list[tuple[ModuleType, Callable[[Path], list[str]]]] = [
    (ingest, lambda docs: ["--docs", str(docs)]),
    (query, lambda docs: ["--store", "memory", "--docs", str(docs), "colors?"]),
    (screen, lambda docs: ["--docs", str(docs)]),
]


@pytest.mark.parametrize(
    ("command", "argv"), COMMANDS, ids=["ingest", "query", "screen"]
)
def test_a_model_that_cannot_be_downloaded_is_one_line_and_exit_1(
    command: ModuleType,
    argv: Callable[[Path], list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(command, "prepare_corpus", unavailable)
    monkeypatch.setattr(query, "CrossEncoderReranker", FakeReranker)
    docs = write_docs(tmp_path, {"spec.md": COLORS})

    assert command.main(argv(docs)) == 1

    assert capsys.readouterr().err == MESSAGE + "\n"
