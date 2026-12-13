"""Tests for finding identifiers in a question and in a chunk's text."""

import pytest

from catalog_rag.search import holds_identifier, question_identifiers


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Which window has FL number 12604?", ["12604"]),
        ("Which product is FL 17355?", ["17355"]),
        ("What has a U-Factor of 0.15-0.47?", ["0.15-0.47"]),
        ('Is the Impervia vent casement still 37-1/2" with impact glass?', ["37-1/2"]),
        ("What is tested with ASTM D256?", ["D256"]),
        # "#" is not part of a token, so the number stands alone.
        ("Which product has FL#12604?", ["12604"]),
        # A trailing "." is trimmed, as are "-" and "/".
        ("Which window is FL 12604.", ["12604"]),
        ("Sizes 53.125- and 26.5/", ["53.125", "26.5"]),
        # Too short after trimming, or one digit only.
        ("Is option a1 available in 3x the size?", []),
        # A glued form stays one identifier.
        ("What does FL12604 approve?", ["FL12604"]),
        # Asked twice, searched once, in question order.
        ("Is 17355 the same as 12604 or 17355?", ["17355", "12604"]),
        ("What is the FL approval number for the Impervia sliding patio door?", []),
        ("", []),
    ],
)
def test_question_identifiers(question: str, expected: list[str]) -> None:
    assert question_identifiers(question) == expected


@pytest.mark.parametrize(
    ("text", "identifier", "expected"),
    [
        ("Sliding Patio Door | FL Approval: FL 12604, FL 17793", "12604", True),
        # The V250 overview glues FL numbers: "fpas#: vent = fl26533".
        ("fpas#: vent = fl26533; fixed = fl 26535", "26533", True),
        # A longer number is another number.
        ("FL 126045", "12604", False),
        ("FL 912604", "12604", False),
        ("Izod impact strength using ASTM D256, Method C.", "d256", True),
        ("ASTMD256", "D256", False),
        ("D2567", "D256", False),
        # The asked value is the low end of the range.
        ("Performance Values - U-Factor: 0.15-0.47", "0.15", True),
        ('Vent Casement | Max. Width: 37-1/2"', "37-1/2", True),
        ('Vent Casement | Max. Width: 137-1/2"', "37-1/2", False),
        ("Double- Hung | Max. Width: 53.125", "53.125", True),
        ("Max. Width: 53.1250", "53.125", False),
        ("", "12604", False),
    ],
)
def test_holds_identifier_on_a_change_of_kind(
    text: str, identifier: str, expected: bool
) -> None:
    assert holds_identifier(text, identifier) is expected


def test_holds_identifier_finds_a_later_match_after_a_rejected_one() -> None:
    assert holds_identifier("FL 126045 replaces FL 12604", "12604") is True


def test_an_empty_identifier_is_refused() -> None:
    # Every text would hold it, so the lane would return the whole store.
    with pytest.raises(ValueError, match="empty identifier"):
        holds_identifier("FL 12604", "")
