"""Chunk size limits, read from the embedding model instead of hardcoded.

Every embedded text is a context prefix plus the chunk text,
`impervia spec sheet pros | page 2 | Product Specifications | <text>`, and
it must fit the model's window, or the model silently drops its end.
The model gives the text budget, its window minus its own special tokens and
document prefix, and the chunk text gets that budget minus room for the
context prefix.
"""

from dataclasses import dataclass
from typing import Protocol

# Room kept for the context prefix in every embedded text. The longest prefix
# measured over the 1219 section headings of the answer key and the extra
# corpus is 40 tokens (ProDealer p27, a heading holding a phone number and a
# web address), the median 17; the budget leaves room for longer headings.
CONTEXT_PREFIX_BUDGET = 100
# Sections shorter than this merge with the next one, so a lone heading or a
# one-line paragraph does not become a chunk of its own.
MIN_TOKENS = 40
# Share of the maximum that the pieces of a cut section aim for, so a long list
# such as the 19 links under `Supporting documents for this product:` becomes
# chunks of a usual size rather than pieces filled to the limit.
TARGET_SHARE = 0.75


class TokenCounter(Protocol):
    """What chunking needs from an embedding model: its budget and its counts."""

    @property
    def max_input_tokens(self) -> int:
        """The most tokens a text may have, as counted by `count_tokens`."""
        ...

    def count_tokens(self, text: str) -> int:
        """Count the text's tokens with the model's tokenizer."""
        ...


@dataclass(frozen=True, slots=True)
class ChunkLimits:
    """Chunk sizes in tokens of the chunk text, the context prefix excluded.

    Attributes:
        max_tokens: No chunk text is longer; longer sections and rows split.
        target_tokens: What a split aims for.
        min_tokens: Sections shorter than this merge with the next one.
    """

    max_tokens: int
    target_tokens: int
    min_tokens: int


def chunk_limits(counter: TokenCounter) -> ChunkLimits:
    """Derive the chunk limits from an embedding model's text budget.

    The minimum is capped at half the target, so two merged short sections
    still fit the target on a small window.

    Args:
        counter: The embedding model, or anything with its two members.

    Returns:
        The limits for chunk text.

    Raises:
        ValueError: If the model's budget leaves no room for text after the
            context prefix budget.

    Example:
        >>> from dataclasses import dataclass
        >>> @dataclass
        ... class Bge:
        ...     max_input_tokens: int = 510
        ...     def count_tokens(self, text: str) -> int:
        ...         return len(text.split())
        >>> chunk_limits(Bge())
        ChunkLimits(max_tokens=410, target_tokens=307, min_tokens=40)
    """
    max_tokens = counter.max_input_tokens - CONTEXT_PREFIX_BUDGET
    if max_tokens < 1:
        raise ValueError(
            f"a text budget of {counter.max_input_tokens} tokens leaves no room "
            f"for chunk text after the {CONTEXT_PREFIX_BUDGET}-token context "
            "prefix budget"
        )
    target_tokens = max(1, int(max_tokens * TARGET_SHARE))
    min_tokens = min(MIN_TOKENS, target_tokens // 2)
    return ChunkLimits(max_tokens, target_tokens, min_tokens)
