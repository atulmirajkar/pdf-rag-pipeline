"""Tests for the result rank: which printed result shows a fact."""

import pytest

from catalog_rag.golden import Fact, FoundAt, result_rank
from catalog_rag.search import Expansion, QueryResponse, Result

DEFENDER = "defender-series-vinyl-windows-spec-sheet.pdf"
IMPERVIA = "impervia-spec-sheet-pros.pdf"

# Q4 on docs/: the 73x claim ranks first, and footnote 2, which it links, is
# printed under it; result 2 links the same footnote and prints it again.
FOOTNOTE_2 = Expansion(
    f"{IMPERVIA}::p3::footnote::1",
    IMPERVIA,
    3,
    "footnote",
    "Footnote 2: Impact testing performance based on testing 10 samples of each"
    " material using ASTM D256, Method C.",
)
CLAIM = (
    "Pella's fiberglass is 73x more impact-resistant than Andersen's Fibrex windows."
)
OVERVIEW = "Pella Impervia windows are made with Pella's proprietary fiberglass."
# Two rows of the Impervia table on page 2, and the table itself.
VENT_AWNING = (
    'Vent Awning | Min. Width: 20" | Min. Height: 17-1/2" | Max. Width: 59-1/2"'
)
VENT_CASEMENT = (
    'Vent Casement | Min. Width: 17-1/2" | Min. Height: 20" | Max. Width: 37-1/2"'
)
TABLE = Expansion(
    f"{IMPERVIA}::p2::table::0",
    IMPERVIA,
    2,
    "table",
    "## Product Specifications\n| Window & Patio Door Styles | Min. Width | ...",
)


def result(rank: int, chunk_id: str, text: str, *expansions: Expansion) -> Result:
    page = int(chunk_id.split("::p")[1].split("::")[0])
    return Result(
        rank, chunk_id, IMPERVIA, page, "body", None, text, 5.0, 0.8, expansions
    )


def answered(*results: Result) -> QueryResponse:
    return QueryResponse("question", True, "score", 7.59, results)


Q4 = answered(
    result(1, f"{IMPERVIA}::p1::body::1", CLAIM, FOOTNOTE_2),
    result(2, f"{IMPERVIA}::p2::body::0", OVERVIEW, FOOTNOTE_2),
)
P1 = answered(
    result(1, f"{IMPERVIA}::p2::table_row::2", VENT_CASEMENT),
    result(2, f"{IMPERVIA}::p2::table_row::0", VENT_AWNING, TABLE),
)
AWNING_HEIGHT = Fact(IMPERVIA, (2,), ("Vent Awning", 'Min. Height: 17-1/2"'))


@pytest.mark.parametrize(
    ("response", "fact", "found"),
    [
        # In the result's own text.
        pytest.param(Q4, Fact(IMPERVIA, (1,), ("73x",)), FoundAt(1, None), id="text"),
        # In the footnote printed under result 1; result 2 repeats it.
        pytest.param(
            Q4,
            Fact(IMPERVIA, (3,), ("ASTM D256",)),
            FoundAt(1, FOOTNOTE_2.id),
            id="footnote",
        ),
        # In the table printed under result 2, not in its row.
        pytest.param(
            P1,
            Fact(IMPERVIA, (2,), ("Product Specifications",)),
            FoundAt(2, TABLE.id),
            id="table",
        ),
        # Every term in one chunk: the Vent Casement row at rank 1 holds
        # 17-1/2 but not the awning label.
        pytest.param(P1, AWNING_HEIGHT, FoundAt(2, None), id="all-terms"),
        pytest.param(
            Q4,
            Fact(IMPERVIA, (3,), ("astm d256",)),
            FoundAt(1, FOOTNOTE_2.id),
            id="case",
        ),
        # A fact stated on p1 and p2: only the p2 overview at rank 2 says
        # "proprietary", and p2 is one of its pages.
        pytest.param(
            Q4, Fact(IMPERVIA, (1, 2), ("proprietary",)), FoundAt(2, None), id="pages"
        ),
    ],
)
def test_the_first_result_showing_the_fact(
    response: QueryResponse, fact: Fact, found: FoundAt
) -> None:
    assert result_rank(response, fact) == found


@pytest.mark.parametrize(
    ("response", "fact"),
    [
        # The right words at the wrong page or in the wrong file.
        pytest.param(Q4, Fact(IMPERVIA, (1,), ("ASTM D256",)), id="other-page"),
        pytest.param(Q4, Fact(DEFENDER, (3,), ("ASTM D256",)), id="other-source"),
        # Terms split over two chunks do not make a fact.
        pytest.param(
            P1, Fact(IMPERVIA, (2,), ("Vent Casement", "Vent Awning")), id="split"
        ),
    ],
)
def test_a_fact_not_shown_has_no_rank(response: QueryResponse, fact: Fact) -> None:
    assert result_rank(response, fact) is None


def test_a_refused_question_shows_no_fact() -> None:
    refused = QueryResponse("price?", False, "below threshold", -0.65, ())

    assert result_rank(refused, Fact(IMPERVIA, (1,), ("73x",))) is None
