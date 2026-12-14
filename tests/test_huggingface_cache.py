"""Tests for loading a pinned model from the local cache before the Hub."""

import pytest

from catalog_rag.huggingface_cache import load_cached_first


class RecordingLoader:
    """Records each local_files_only value and fails on the ones it is told to."""

    def __init__(self, failures: dict[bool, Exception]) -> None:
        """Fail with failures[local_files_only] when there is one."""
        self.calls: list[bool] = []
        self._failures = failures

    def __call__(self, local_files_only: bool) -> str:
        """Stand in for a model load, naming where the model came from."""
        self.calls.append(local_files_only)
        failure = self._failures.get(local_files_only)
        if failure is not None:
            raise failure
        return "cached model" if local_files_only else "downloaded model"


def test_a_cached_model_loads_without_asking_the_hub() -> None:
    loader = RecordingLoader(failures={})

    assert load_cached_first(loader) == "cached model"
    assert loader.calls == [True]


def test_a_model_missing_from_the_cache_is_downloaded() -> None:
    loader = RecordingLoader(failures={True: OSError("not in the local cache")})

    assert load_cached_first(loader) == "downloaded model"
    assert loader.calls == [True, False]


def test_a_failed_download_keeps_its_own_error() -> None:
    offline = OSError("We couldn't connect to 'https://huggingface.co'")
    loader = RecordingLoader(
        failures={True: OSError("not in the local cache"), False: offline}
    )

    with pytest.raises(OSError) as caught:
        load_cached_first(loader)

    assert caught.value is offline


@pytest.mark.parametrize(
    "error", [ValueError("bad config"), RuntimeError("bad weights")]
)
def test_an_error_other_than_a_cache_miss_is_not_retried(error: Exception) -> None:
    loader = RecordingLoader(failures={True: error})

    with pytest.raises(type(error)):
        load_cached_first(loader)

    assert loader.calls == [True]
