"""Shared pytest options."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the option that runs the Docling snapshot comparisons."""
    parser.addoption(
        "--docling-snapshots",
        action="store_true",
        help="compare Docling's raw markdown with its snapshots byte for byte",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip the Docling snapshot comparisons unless they are asked for.

    Docling's layout models give slightly different results on x86-64 than on
    arm64, where the snapshots are written: on 2 of 5 answer-key pages a
    heading becomes plain text or picture labels group differently, with the
    same words.
    So the byte comparison runs on purpose, when upgrading Docling on the
    machine that writes the snapshots, not in every run.
    """
    if config.getoption("--docling-snapshots"):
        return
    skip = pytest.mark.skip(reason="Docling snapshots run with --docling-snapshots")
    for item in items:
        if "docling_snapshot" in item.keywords:
            item.add_marker(skip)
