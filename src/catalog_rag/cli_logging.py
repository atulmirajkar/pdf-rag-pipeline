"""The logging every command line sets up: warnings and errors on stderr, once each."""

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
    """
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    hub_logging.disable_propagation()
