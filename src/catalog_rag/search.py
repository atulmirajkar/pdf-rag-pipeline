"""The query pipeline: candidates, rerank, gate and expansion for one question.

Dense search finds rows by meaning, but it cannot find an exact code: on the
extra corpus it ranked the rows for "FL 12604" 228th and for "FL 17355"
3180th.
So a question's identifiers, such as 12604, 0.15-0.47 or D256, also fetch the
rows that contain them.
"""

import re

# A token with a digit in it: FL numbers, sizes, ratings and test codes, such
# as 12604, 37-1/2, 0.15-0.47 or D256. "#" and quote marks are not part of it,
# so "FL#12604" gives 12604 and '37-1/2"' gives 37-1/2.
_IDENTIFIER_TOKEN = re.compile(r"[a-z0-9][a-z0-9./-]*\d[a-z0-9./-]*", re.IGNORECASE)

# Shorter identifiers, such as "a1", match too much of the catalog.
_MIN_IDENTIFIER_LENGTH = 3


def question_identifiers(question: str) -> list[str]:
    """Return the identifiers a question asks about, in question order.

    An identifier is a token that contains a digit and keeps at least 3
    characters after trimming ".", "-" and "/" at its ends, so the sentence's
    own full stop is not part of it.
    A natural-language question usually has none: none of the answer key's
    8 questions does, so for them only dense search runs.

    Args:
        question: The question as asked.

    Returns:
        Each identifier once, case kept.

    Example:
        >>> question_identifiers("Which window has FL number 12604?")
        ['12604']
        >>> question_identifiers("What has a U-Factor of 0.15-0.47?")
        ['0.15-0.47']
        >>> question_identifiers("Is option a1 available?")
        []
    """
    found: list[str] = []
    for token in _IDENTIFIER_TOKEN.findall(question):
        identifier = token.strip(".-/")
        if len(identifier) >= _MIN_IDENTIFIER_LENGTH and identifier not in found:
            found.append(identifier)
    return found


def holds_identifier(text: str, identifier: str) -> bool:
    """Tell whether a text contains an identifier as a whole value.

    The match must end where the kind of character changes: no digit may sit
    next to an end of the identifier that is a digit, and no letter next to an
    end that is a letter, case ignored.
    So 12604 is found in "FL 12604," and in the V250 overview's glued
    "fl26533" style, but not in "126045", and D256 is found in "ASTM D256"
    but not in "ASTMD256".
    0.15 is found in "U-Factor: 0.15-0.47", the low end of the asked range.

    Args:
        text: A chunk's display text.
        identifier: One of `question_identifiers`.

    Returns:
        True if any occurrence sits on such a boundary.

    Raises:
        ValueError: If the identifier is empty, which every text would hold.

    Example:
        >>> holds_identifier("Sliding Patio Door | FL Approval: FL 12604,", "12604")
        True
        >>> holds_identifier("FL 126045", "12604")
        False
    """
    if not identifier:
        raise ValueError("empty identifier, it would match every text")
    lower = identifier.lower()
    before = r"(?<![0-9])" if lower[0].isdigit() else r"(?<![a-z])"
    after = r"(?![0-9])" if lower[-1].isdigit() else r"(?![a-z])"
    return re.search(before + re.escape(lower) + after, text.lower()) is not None
