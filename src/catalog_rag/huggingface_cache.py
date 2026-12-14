"""Load a pinned Hugging Face model from the local cache before asking the Hub.

Loading a model by repository id makes sentence-transformers ask the Hub about
its files on every load, even when the pinned revision is already cached.
For one query.py call that is 38 requests for bge-small and the MiniLM
reranker: file listings of the revision, a search for chat templates, and
probes for optional files such as bge-small's 2_Normalize/config.json.
They download nothing, add about 3 seconds (7.5 s against 4.4 s), and without
an HF_TOKEN print "You are sending unauthenticated requests to the HF Hub".
A cached snapshot of a pinned commit cannot change, so the checks find nothing.
"""

import logging
from collections.abc import Callable

logger = logging.getLogger(__name__)


def load_cached_first[T](load: Callable[[bool], T]) -> T:
    """Load from the local cache, and from the Hub only if the cache misses.

    The first run on a machine downloads, as before; every later run reads
    the cache without a network request.
    sentence-transformers raises a plain OSError when local_files_only is set
    and a file is missing, such as on a fresh clone before the first ingest,
    so only an OSError falls back to the Hub.
    Any other error, such as a corrupt config, is raised as it is.

    Args:
        load: Loads the model, passing its argument on as the library's
            local_files_only.

    Returns:
        The loaded model.

    Raises:
        OSError: If the model is not cached and the download fails, with the
            download's error, such as no connection to huggingface.co.

    Example:
        >>> load_cached_first(lambda local_files_only: f"cache {local_files_only}")
        'cache True'
    """
    try:
        return load(True)
    except OSError as err:
        logger.info("model not in the local cache, downloading it: %s", err)
        return load(False)
