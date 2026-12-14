"""Tests for the logging the command lines set up."""

import subprocess
import sys

# A fresh process, because pytest installs its own handlers on the root logger
# and logging.basicConfig does nothing once the root logger has a handler.
SCRIPT = """
import logging
from catalog_rag.cli_logging import configure_logging
configure_logging()
logging.getLogger("huggingface_hub.utils._http").warning("Retrying in 1s [Retry 1/5].")
logging.getLogger("catalog_rag.convert").error("failed to load broken.pdf")
"""


def test_each_warning_prints_once_on_stderr() -> None:
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        capture_output=True,
        text=True,
        check=True,
    )

    lines = done.stderr.splitlines()
    assert [line for line in lines if "Retrying in 1s" in line] == [
        "Retrying in 1s [Retry 1/5]."
    ]
    assert "ERROR failed to load broken.pdf" in lines
