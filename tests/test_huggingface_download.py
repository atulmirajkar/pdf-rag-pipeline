"""Tests for turning a failed Hugging Face download into one line."""

import itertools

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from catalog_rag.huggingface_download import ModelUnavailableError, model_unavailable

BGE_SMALL_ID = "BAAI/bge-small-en-v1.5"


def chain(*errors: BaseException) -> BaseException:
    """Link errors as `raise errors[0] from errors[1] from ...` would."""
    for outer, inner in itertools.pairwise(errors):
        outer.__cause__ = inner
    return errors[0]


# The root causes measured with an empty model cache, as the library raised them.
OFFLINE = LocalEntryNotFoundError(
    "Cannot find the requested files in the disk cache and outgoing traffic has "
    "been disabled. To enable hf.co look-ups and downloads online, set "
    "'local_files_only' to False."
)
REFUSED = ConnectionRefusedError(61, "Connection refused")
RATE_LIMITED = RuntimeError(
    "Client error '429 Too Many Requests' for url "
    "'https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7/config.json'"
    "\nFor more information check: https://httpstatuses.com/429"
)


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        # sentence-transformers, offline: OSError from the library's error.
        (
            chain(OSError("We couldn't connect"), OFFLINE),
            "Cannot find the requested files in the disk cache and outgoing "
            "traffic has been disabled",
        ),
        # Docling, unreachable: the library's error is the one raised.
        (
            chain(LocalEntryNotFoundError("Got: ConnectError"), REFUSED),
            "[Errno 61] Connection refused",
        ),
        # sentence-transformers, rate limited: only the first line is kept.
        (
            chain(OSError("x"), LocalEntryNotFoundError("y"), RATE_LIMITED),
            "Client error '429 Too Many Requests' for url "
            "'https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7/"
            "config.json'",
        ),
    ],
)
def test_a_failed_download_names_the_model_and_the_root_reason(
    error: BaseException, reason: str
) -> None:
    unavailable = model_unavailable(BGE_SMALL_ID, error)

    assert isinstance(unavailable, ModelUnavailableError)
    assert str(unavailable) == (
        f"could not download {BGE_SMALL_ID} from Hugging Face: {reason}. "
        "The first run downloads about 650 MB of models, "
        "later runs read them from the local cache."
    )


def test_an_error_that_is_not_a_download_is_left_alone() -> None:
    # A damaged weights file in the cache fails without any download.
    damaged = chain(OSError("Unable to load weights"), ValueError("bad header"))

    assert model_unavailable(BGE_SMALL_ID, damaged) is None


def test_an_error_raised_while_handling_a_cache_miss_is_left_alone() -> None:
    # The Hub attempt runs inside the cache miss's except block, so a damaged
    # download carries the miss as its implicit context, not as its cause.
    damaged = OSError("Unable to load weights")
    damaged.__context__ = OSError("not cached")
    damaged.__context__.__cause__ = LocalEntryNotFoundError("Cannot find the files")

    assert model_unavailable(BGE_SMALL_ID, damaged) is None
