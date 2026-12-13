"""Tests for the reranker spec and the fake reranker the pipeline tests use."""

import dataclasses

import pytest
from fakes import FakeReranker

from catalog_rag.rerank import DEFAULT_RERANKER, Reranker, RerankerSpec

Q2 = "What is the maximum width of a Defender Series double-hung window?"
# Defender page 2 opens with its size table, before any heading, so the
# context prefix has no section.
DOUBLE_HUNG = (
    "defender series vinyl windows spec sheet | page 2 | "
    'Double-Hung | Max. Width: 53.125"'
)
SLIDING = (
    'defender series vinyl windows spec sheet | page 2 | Sliding | Max. Width: 111"'
)


def test_the_default_reranker_is_the_pinned_ms_marco_minilm() -> None:
    assert DEFAULT_RERANKER.name == "ms-marco-minilm"
    assert DEFAULT_RERANKER.model_id == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert len(DEFAULT_RERANKER.revision) == 40
    int(DEFAULT_RERANKER.revision, 16)
    assert DEFAULT_RERANKER.min_score == 2.5


def test_a_spec_cannot_be_changed() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_RERANKER.min_score = 0.0  # type: ignore[misc]


def test_the_fake_ranks_the_passage_with_more_question_words_first() -> None:
    double_hung, sliding = FakeReranker().score(Q2, [DOUBLE_HUNG, SLIDING])

    assert double_hung > sliding


@pytest.mark.parametrize(
    ("passage", "expected"),
    [
        # Every question word, in any case and with punctuation around it.
        ("Window, DOUBLE-HUNG: width.", 5.0),
        # Half of the four question words.
        ("double hung", 0.0),
        ("Bronze", -5.0),
        ("", -5.0),
    ],
)
def test_the_fake_scores_the_share_of_question_words_on_a_logit_scale(
    passage: str, expected: float
) -> None:
    assert FakeReranker().score("double-hung window width", [passage]) == [expected]


def test_scores_keep_the_passage_order() -> None:
    passages = ["Bronze", "double hung", "double-hung window width"]

    scores = FakeReranker().score("double-hung window width", passages)

    assert scores == [-5.0, 0.0, 5.0]


def test_the_fake_counts_pair_tokens_against_its_window() -> None:
    fake = FakeReranker(window=16)

    assert fake.count_pair_tokens("double-hung window", 'Max. Width: 53.125"') == 5
    assert fake.max_pair_tokens == 16


def test_the_fake_is_a_reranker_with_its_own_spec() -> None:
    # mypy checks this assignment, so the fake keeps up with the protocol.
    reranker: Reranker = FakeReranker()

    assert isinstance(reranker.spec, RerankerSpec)
    assert reranker.spec.name == "fake"
    assert reranker.spec.min_score == DEFAULT_RERANKER.min_score
