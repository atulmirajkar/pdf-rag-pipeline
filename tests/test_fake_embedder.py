"""Tests for the fake embedder that stands in for a real model in unit tests."""

import math

import pytest
from fakes import FakeEmbedder

from catalog_rag.embeddings import Embedder, InputTooLongError

# The first five columns of two rows of the Docling raw snapshots, so the fake
# sees real chunk text: Impervia page 2 and Defender page 2.
VENT_CASEMENT_ROW = '| Vent Casement | 17-1/2" | 20" | 37-1/2" 8 | 79-1/2" |'
DOUBLE_HUNG_ROW = '| Double- Hung | 17.875" | 28.75" | 53.125" | 76" |'


def test_fake_satisfies_the_protocol() -> None:
    # The annotated assignment is the static check, mypy rejects it if a member
    # is missing or has the wrong type.
    embedder: Embedder = FakeEmbedder()

    assert isinstance(embedder, Embedder)


def test_same_text_gives_the_same_vector() -> None:
    first = FakeEmbedder().embed_query(VENT_CASEMENT_ROW)
    second = FakeEmbedder().embed_query(VENT_CASEMENT_ROW)

    assert first == second


def test_different_texts_give_different_vectors() -> None:
    vectors = FakeEmbedder().embed_documents([VENT_CASEMENT_ROW, DOUBLE_HUNG_ROW])

    assert vectors[0] != vectors[1]


@pytest.mark.parametrize("dimension", [1, 8, 384])
def test_vectors_have_the_dimension_and_unit_norm(dimension: int) -> None:
    embedder = FakeEmbedder(dimension=dimension)

    vectors = embedder.embed_documents([VENT_CASEMENT_ROW, DOUBLE_HUNG_ROW])

    assert embedder.dimension == dimension
    for vector in vectors:
        assert len(vector) == dimension
        assert math.isclose(math.hypot(*vector), 1.0, abs_tol=1e-9)


def test_document_order_follows_input_order() -> None:
    embedder = FakeEmbedder()
    texts = [DOUBLE_HUNG_ROW, VENT_CASEMENT_ROW, "Sliding"]

    vectors = embedder.embed_documents(texts)

    assert vectors == [embedder.embed_query(text) for text in texts]


def test_empty_input_gives_no_vectors() -> None:
    assert FakeEmbedder().embed_documents([]) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [("", 0), ("Vent Casement", 2), (VENT_CASEMENT_ROW, 13)],
)
def test_tokens_are_whitespace_separated_words(text: str, expected: int) -> None:
    assert FakeEmbedder().count_tokens(text) == expected


def test_input_at_the_limit_is_embedded() -> None:
    embedder = FakeEmbedder(window=4)

    vectors = embedder.embed_documents(["one two three four"])

    assert embedder.max_input_tokens == 4
    assert len(vectors) == 1


def test_input_over_the_limit_names_index_count_and_limit() -> None:
    embedder = FakeEmbedder(window=4)
    texts = ["fits", "one two three four five"]

    with pytest.raises(InputTooLongError) as err:
        embedder.embed_documents(texts)

    assert (err.value.index, err.value.token_count, err.value.limit) == (1, 5, 4)
    assert str(err.value) == "input 1 has 5 tokens, over the limit of 4"


def test_question_over_the_limit_raises() -> None:
    with pytest.raises(InputTooLongError):
        FakeEmbedder(window=2).embed_query("maximum width of a window")
