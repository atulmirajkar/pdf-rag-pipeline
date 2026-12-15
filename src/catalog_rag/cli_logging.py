"""The logging every command line sets up: warnings, errors and progress on stderr."""

import logging

from huggingface_hub.utils import logging as hub_logging


def configure_logging() -> None:
    """Print warnings and errors on stderr with their level, each line once.

    `huggingface_hub` logs through a stderr handler of its own and also passes
    each record up to the root logger, so with a root handler every hub
    warning printed twice: "You are sending unauthenticated requests to the
    HF Hub" on every run, and each "Retrying in 1s [Retry 1/5]." of a failing
    download.
    Its records now stop at its own handler, as `transformers` does by default.
    The package's own INFO lines also print, such as "converting 3/24
    pella-250-series-single-hung-adm.pdf", so a long ingest shows its progress,
    while libraries such as Docling stay at warnings.
    """
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("catalog_rag").setLevel(logging.INFO)
    hub_logging.disable_propagation()
