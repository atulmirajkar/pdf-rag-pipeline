"""Stand-ins for models, so unit tests run without downloading anything."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FakeTokenCounter:
    """A token counter with whitespace tokens and a chosen text budget.

    It has the two members chunking reads from an embedding model, so chunk
    limits are tested without a tokenizer.
    """

    max_input_tokens: int

    def count_tokens(self, text: str) -> int:
        """Count whitespace-separated words."""
        return len(text.split())
