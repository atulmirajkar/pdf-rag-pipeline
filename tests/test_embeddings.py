"""Tests for the embedding model specs."""

import re

import pytest

from catalog_rag.embeddings import DEFAULT_EMBEDDING_MODEL, MODELS, spec_for


def test_default_model_is_bge_small() -> None:
    assert DEFAULT_EMBEDDING_MODEL == "bge-small"
    assert DEFAULT_EMBEDDING_MODEL in MODELS


@pytest.mark.parametrize(
    ("name", "model_id", "query_prefix", "document_prefix"),
    [
        (
            "bge-small",
            "BAAI/bge-small-en-v1.5",
            "Represent this sentence for searching relevant passages: ",
            "",
        ),
        ("e5-small", "intfloat/e5-small-v2", "query: ", "passage: "),
        ("gte-small", "thenlper/gte-small", "", ""),
        ("minilm", "sentence-transformers/all-MiniLM-L6-v2", "", ""),
    ],
)
def test_spec_holds_model_id_and_prefixes(
    name: str, model_id: str, query_prefix: str, document_prefix: str
) -> None:
    spec = spec_for(name)

    assert spec.model_id == model_id
    assert spec.query_prefix == query_prefix
    assert spec.document_prefix == document_prefix


@pytest.mark.parametrize("name", sorted(MODELS))
def test_registry_key_is_the_spec_name(name: str) -> None:
    assert MODELS[name].name == name


@pytest.mark.parametrize("name", sorted(MODELS))
def test_revision_is_a_full_commit_hash(name: str) -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", MODELS[name].revision)


def test_unknown_name_lists_valid_names_in_order() -> None:
    with pytest.raises(ValueError, match="unknown embedding model 'bge-large'") as err:
        spec_for("bge-large")

    assert "bge-small, e5-small, gte-small, minilm" in str(err.value)
