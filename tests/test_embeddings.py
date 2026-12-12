"""Tests for the embedding model specs."""

import re

import pytest

from catalog_rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    MODELS,
    embedder_for_identity,
    get_embedder,
    spec_for,
)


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


def test_identity_is_name_and_full_pinned_revision() -> None:
    assert (
        get_embedder("bge-small").identity
        == "bge-small@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    )


def test_default_embedder_is_bge_small() -> None:
    assert get_embedder().identity.startswith("bge-small@")


@pytest.mark.parametrize("name", sorted(MODELS))
def test_same_name_gives_the_same_instance(name: str) -> None:
    # One instance per model means the weights load at most once per process.
    assert get_embedder(name) is get_embedder(name)


def test_default_and_its_name_share_one_instance() -> None:
    assert get_embedder() is get_embedder(DEFAULT_EMBEDDING_MODEL)


def test_unknown_embedder_name_lists_valid_names() -> None:
    with pytest.raises(ValueError, match="bge-small, e5-small, gte-small, minilm"):
        get_embedder("bge-large")


@pytest.mark.parametrize("name", sorted(MODELS))
def test_stored_identity_gives_back_its_embedder(name: str) -> None:
    identity = get_embedder(name).identity

    assert embedder_for_identity(identity) is get_embedder(name)


@pytest.mark.parametrize(
    "identity",
    [
        # An older bge-small commit: same name, different model files.
        "bge-small@0000000000000000000000000000000000000000",
        # A model this code no longer knows.
        "bge-large@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        # Not an identity at all.
        "bge-small",
    ],
)
def test_identity_this_code_cannot_reproduce_says_to_rebuild(identity: str) -> None:
    with pytest.raises(ValueError, match="rebuild the store") as err:
        embedder_for_identity(identity)

    assert identity in str(err.value)
