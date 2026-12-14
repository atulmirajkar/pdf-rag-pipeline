"""Turn a failed model download from Hugging Face into one line that names the fix.

Every model the pipeline uses is downloaded from Hugging Face on the first run
and read from the local cache afterwards: Docling's PDF models, the embedder
and the reranker, about 650 MB.
When the cache is empty and the download fails, the libraries raise long
exception chains that hold `huggingface_hub`'s `LocalEntryNotFoundError`:
Docling raises it directly, sentence-transformers raises an `OSError` caused
by it.
Offline, unreachable, rate limited (429) and server errors (500) all look
alike; only the chain's root cause tells them apart, such as
"[Errno 61] Connection refused".
`huggingface_hub` already retries each file of the embedder and the reranker
5 times, waiting 1, 2, 4, 8 and 8 seconds, so bge-small takes about 70
seconds to give up when Hugging Face cannot be reached; Docling gives up in
about 3; nothing here retries again.
"""

from huggingface_hub.errors import LocalEntryNotFoundError

# Docling's layout and table models come from several repositories, such as
# docling-project/docling-layout-heron, so the message names them together.
DOCLING_MODELS = "Docling's PDF models"


class ModelUnavailableError(RuntimeError):
    """A model is neither in the local cache nor downloadable from Hugging Face."""


def model_unavailable(model: str, error: BaseException) -> ModelUnavailableError | None:
    """Describe a failed model download in one line, if that is what failed.

    Args:
        model: The model, such as "BAAI/bge-small-en-v1.5" or DOCLING_MODELS.
        error: What the library raised while loading it.

    Returns:
        The error to raise instead, or None when no download failed, such as
        for damaged weights in the cache, which must surface as they are.

    Example:
        >>> refused = ConnectionRefusedError(61, "Connection refused")
        >>> error = OSError("We couldn't connect")
        >>> error.__cause__ = LocalEntryNotFoundError("Got: ConnectError")
        >>> error.__cause__.__cause__ = refused
        >>> print(model_unavailable("BAAI/bge-small-en-v1.5", error))
        ... # doctest: +NORMALIZE_WHITESPACE
        could not download BAAI/bge-small-en-v1.5 from Hugging Face:
        [Errno 61] Connection refused. The first run downloads about 650 MB of
        models, later runs read them from the local cache.
    """
    chain = _chain(error)
    if not any(isinstance(link, LocalEntryNotFoundError) for link in chain):
        return None
    return ModelUnavailableError(
        f"could not download {model} from Hugging Face: {_reason(chain[-1])}. "
        "The first run downloads about 650 MB of models, "
        "later runs read them from the local cache."
    )


def _chain(error: BaseException) -> list[BaseException]:
    """List an exception and its explicit causes, from the raised one to the root.

    Only `raise ... from` links are followed, which both libraries use for a
    failed download.
    An implicit `__context__` link is not: the Hub attempt of
    `load_cached_first` runs while the cache miss is being handled, so any
    error it raises, such as damaged weights, carries the cache miss's
    `LocalEntryNotFoundError` as its context without being a download failure.

    Args:
        error: The raised exception.

    Returns:
        The exception, then each cause in turn.

    Example:
        >>> outer = OSError("We couldn't connect")
        >>> outer.__cause__ = LocalEntryNotFoundError("Got: ConnectError")
        >>> [type(link).__name__ for link in _chain(outer)]
        ['OSError', 'LocalEntryNotFoundError']
    """
    chain = [error]
    current = error.__cause__
    # A chain can loop back on itself when a handler re-raises an earlier
    # exception, so each exception is listed once.
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__
    return chain


def _reason(root: BaseException) -> str:
    """Shorten a root cause to its first sentence, or its type if it has no text.

    Args:
        root: The last exception of the chain.

    Returns:
        Such as "[Errno 61] Connection refused", or "Cannot find the requested
        files in the disk cache and outgoing traffic has been disabled" from
        the offline message, whose advice on `local_files_only` does not apply.

    Example:
        >>> _reason(LocalEntryNotFoundError("Offline. To enable, set X."))
        'Offline'
    """
    text = str(root).strip()
    if not text:
        return type(root).__name__
    return text.splitlines()[0].split(". ")[0].rstrip(".")
