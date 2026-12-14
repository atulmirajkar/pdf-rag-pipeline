"""Tests for the cross-encoder reranker, with a fake model and one real one."""

import re
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from types import ModuleType, SimpleNamespace
from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from catalog_rag.huggingface_download import ModelUnavailableError
from catalog_rag.rerank import (
    DEFAULT_RERANKER,
    CrossEncoderReranker,
    Reranker,
    RerankerSpec,
    load_cross_encoder,
)

Q2 = "What is the maximum width of a Defender Series double-hung window?"
N1 = "What does a Defender Series window cost per square foot?"
# Defender page 2 opens with its size table, before any heading, so the
# context prefix has no section.
DOUBLE_HUNG = (
    "defender series vinyl windows spec sheet | page 2 | "
    'Double-Hung | Max. Width: 53.125"'
)
SLIDING = (
    'defender series vinyl windows spec sheet | page 2 | Sliding | Max. Width: 111"'
)


@dataclass(slots=True)
class PredictCall:
    """One call to the fake model's predict."""

    pairs: list[tuple[str, str]]
    batch_size: int
    show_progress_bar: bool
    convert_to_numpy: bool


@dataclass(frozen=True, slots=True)
class FakeTokenizer:
    """Whitespace tokens, 3 special tokens around a pair as in BERT."""

    def tokenize(self, text: str) -> list[str]:
        """Split on whitespace."""
        return text.split()

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        """[CLS] q [SEP] p [SEP] for a pair, [CLS] t [SEP] for one text."""
        return 3 if pair else 2


@dataclass(slots=True)
class FakeModel:
    """Stands in for a loaded cross-encoder; a pair scores its passage length."""

    max_seq_length: int | None = 512
    tokenizer: FakeTokenizer = field(default_factory=FakeTokenizer)
    predict_calls: list[PredictCall] = field(default_factory=list)

    def predict(
        self,
        inputs: Sequence[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: Literal[True],
    ) -> npt.NDArray[np.float32]:
        """Record the call and score each pair by its passage length."""
        self.predict_calls.append(
            PredictCall(list(inputs), batch_size, show_progress_bar, convert_to_numpy)
        )
        return np.array([len(passage) for _, passage in inputs], dtype=np.float32)


@dataclass(slots=True)
class RecordingLoader:
    """Counts loads and remembers what each load was asked for."""

    model: FakeModel = field(default_factory=FakeModel)
    calls: list[RerankerSpec] = field(default_factory=list)

    def __call__(self, spec: RerankerSpec) -> FakeModel:
        """Record the request and hand back the fake model."""
        self.calls.append(spec)
        return self.model


def test_satisfies_the_protocol_without_loading() -> None:
    loader = RecordingLoader()

    # mypy rejects this assignment if a member is missing or has the wrong type.
    reranker: Reranker = CrossEncoderReranker(load_model=loader)

    assert reranker.spec == DEFAULT_RERANKER
    assert loader.calls == []


def test_the_model_loads_once_on_first_score() -> None:
    loader = RecordingLoader()
    reranker = CrossEncoderReranker(load_model=loader)

    reranker.score(Q2, [DOUBLE_HUNG])
    reranker.score(Q2, [SLIDING])

    assert loader.calls == [DEFAULT_RERANKER]


def test_no_passages_give_no_scores_without_loading() -> None:
    loader = RecordingLoader()

    assert CrossEncoderReranker(load_model=loader).score(Q2, []) == []
    assert loader.calls == []


def test_one_score_per_passage_in_order() -> None:
    loader = RecordingLoader()
    reranker = CrossEncoderReranker(load_model=loader)

    scores = reranker.score(Q2, [DOUBLE_HUNG, SLIDING, "Bronze"])

    assert scores == [len(DOUBLE_HUNG), len(SLIDING), len("Bronze")]
    assert all(type(score) is float for score in scores)
    assert loader.model.predict_calls == [
        PredictCall([(Q2, DOUBLE_HUNG), (Q2, SLIDING), (Q2, "Bronze")], 32, False, True)
    ]


def test_the_pair_window_is_read_from_the_model() -> None:
    reranker = CrossEncoderReranker(load_model=RecordingLoader(FakeModel(300)))

    assert reranker.max_pair_tokens == 300


def test_a_model_without_a_window_raises() -> None:
    reranker = CrossEncoderReranker(load_model=RecordingLoader(FakeModel(None)))

    with pytest.raises(RuntimeError, match=re.escape(DEFAULT_RERANKER.model_id)):
        _ = reranker.max_pair_tokens


def test_pair_tokens_include_the_three_special_tokens() -> None:
    reranker = CrossEncoderReranker(load_model=RecordingLoader())

    assert reranker.count_pair_tokens("double-hung window", "Max. Width: 53.125") == (
        2 + 3 + 3
    )


def test_loader_uses_cpu_pinned_revision_float32_and_raw_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: dict[str, object] = {}

    def fake_cross_encoder(model_id: str, **kwargs: object) -> str:
        received.update(model_id=model_id, **kwargs)
        return "model"

    class FakeIdentity:
        """Stands in for torch.nn.Identity."""

    fake_library = ModuleType("sentence_transformers")
    fake_library.CrossEncoder = fake_cross_encoder  # type: ignore[attr-defined]
    fake_torch = ModuleType("torch")
    fake_torch.nn = SimpleNamespace(Identity=FakeIdentity)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_library)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    load_cross_encoder(DEFAULT_RERANKER)

    activation = received.pop("activation_fn")
    assert isinstance(activation, FakeIdentity)
    assert received == {
        "model_id": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "revision": DEFAULT_RERANKER.revision,
        "device": "cpu",
        "trust_remote_code": False,
        "model_kwargs": {"dtype": "float32"},
        "local_files_only": True,
    }


@pytest.fixture(scope="module")
def real_reranker() -> Iterator[CrossEncoderReranker]:
    yield CrossEncoderReranker()


@pytest.mark.slow
def test_real_q2_ranks_the_double_hung_row_above_sliding(
    real_reranker: CrossEncoderReranker,
) -> None:
    double_hung, sliding = real_reranker.score(Q2, [DOUBLE_HUNG, SLIDING])

    assert double_hung > sliding
    assert double_hung >= DEFAULT_RERANKER.min_score


@pytest.mark.slow
def test_real_n1_scores_below_the_threshold(
    real_reranker: CrossEncoderReranker,
) -> None:
    scores = real_reranker.score(N1, [DOUBLE_HUNG, SLIDING])

    assert max(scores) < DEFAULT_RERANKER.min_score


@pytest.mark.slow
def test_real_pair_count_matches_the_model_input(
    real_reranker: CrossEncoderReranker,
) -> None:
    # 39 is the length of the tokenizer's own pair encoding, measured.
    assert real_reranker.count_pair_tokens(Q2, DOUBLE_HUNG) == 39
    assert real_reranker.max_pair_tokens == 512


def test_a_failed_download_raises_one_line_naming_the_reranker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def rate_limited(model_id: str, **kwargs: object) -> str:
        raise OSError("We couldn't connect") from LocalEntryNotFoundError(
            "429 Too Many Requests"
        )

    fake_library = ModuleType("sentence_transformers")
    fake_library.CrossEncoder = rate_limited  # type: ignore[attr-defined]
    fake_torch = ModuleType("torch")
    fake_torch.nn = SimpleNamespace(Identity=object)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_library)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with pytest.raises(ModelUnavailableError, match=r"ms-marco-MiniLM-L-6-v2"):
        load_cross_encoder(DEFAULT_RERANKER)
