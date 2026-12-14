"""Tests for printing a query response as text."""

import json
from dataclasses import replace

from catalog_rag.output import TABLE_LINES, response_json, text_lines
from catalog_rag.search import Expansion, QueryResponse, Result

IMPERVIA = "impervia-spec-sheet-pros.pdf"
Q4 = "How much more impact-resistant is Impervia fiberglass than Andersen Fibrex?"
FOOTNOTE_2 = Expansion(
    f"{IMPERVIA}::p3::footnote::1",
    IMPERVIA,
    3,
    "footnote",
    "Footnote 2: Impact testing performance based on testing 10 samples of each "
    "material using ASTM D256, Method C.",
)
CLAIM = Result(
    rank=1,
    id=f"{IMPERVIA}::p1::body::1",
    source=IMPERVIA,
    page=1,
    kind="body",
    section=None,
    text="73x more impact resistant\nthan Andersen Fibrex",
    rerank_score=7.5912,
    vector_score=0.80871,
    expansions=(FOOTNOTE_2,),
)


def answered(*results: Result) -> QueryResponse:
    return QueryResponse(Q4, True, "score", 7.5912, results)


def table(rows: int) -> Expansion:
    lines = ["## Product Specifications", "", "| Style | Min. Width |", "|---|---|"]
    lines += [f'| Style {n} | {n}" |' for n in range(rows)]
    return Expansion(
        f"{IMPERVIA}::p2::table::0", IMPERVIA, 2, "table", "\n".join(lines)
    )


def results_part(lines: list[str]) -> list[str]:
    """Drop the legend and the blank line after it."""
    return lines[lines.index("") + 1 :]


def test_the_legend_names_the_count_and_explains_both_scores() -> None:
    second = replace(CLAIM, rank=2, expansions=())

    assert text_lines(answered(CLAIM, second), 3.5)[:5] == [
        "2 results, best first",
        "  rerank: relevance scored by the cross-encoder, which orders the "
        "results (answer threshold 3.5)",
        "  cosine: similarity of the question and chunk embeddings, which "
        "shortlisted them",
        "  indented under each result: its text, then the footnotes and table "
        "attached to it",
        "",
    ]


def test_the_legend_counts_a_single_result_in_the_singular() -> None:
    assert text_lines(answered(CLAIM), 3.5)[0] == "1 result, best first"


def test_a_result_shows_labelled_rank_scores_citation_and_indented_text() -> None:
    assert results_part(text_lines(answered(CLAIM), 3.5))[:3] == [
        f"#1  rerank 7.59  cosine 0.809  {IMPERVIA}  p1  body  {IMPERVIA}::p1::body::1",
        "   73x more impact resistant",
        "   than Andersen Fibrex",
    ]


def test_an_expansion_shows_its_own_citation_one_step_further_in() -> None:
    assert results_part(text_lines(answered(CLAIM), 3.5))[3:5] == [
        f"   footnote  {IMPERVIA}  p3  {IMPERVIA}::p3::footnote::1",
        "     Footnote 2: Impact testing performance based on testing 10 samples "
        "of each material using ASTM D256, Method C.",
    ]


def test_results_are_separated_by_a_blank_line() -> None:
    second = replace(CLAIM, rank=2, expansions=())

    lines = results_part(text_lines(answered(CLAIM, second), 3.5))

    assert lines[5] == ""
    assert lines[6].startswith("#2  rerank 7.59  cosine 0.809  ")


def test_a_table_up_to_the_limit_prints_whole() -> None:
    # The Impervia table is 16 lines: heading, blank line, header, separator
    # and 12 rows.
    result = replace(CLAIM, expansions=(table(12),))

    lines = text_lines(answered(result), 3.5)

    assert lines[-1] == '     | Style 11 | 11" |'
    assert not any("more lines" in line for line in lines)


def test_a_longer_table_is_cut_with_a_pointer_to_json() -> None:
    result = replace(CLAIM, expansions=(table(56),))

    lines = text_lines(answered(result), 3.5)

    shown = lines[
        lines.index(f"   table  {IMPERVIA}  p2  {IMPERVIA}::p2::table::0") + 1 :
    ]
    assert len(shown) == TABLE_LINES + 1
    assert shown[-1] == "     ... 40 more lines, see --json"


def test_a_refused_question_says_so_with_its_best_score_and_threshold() -> None:
    refused = QueryResponse(
        "What does a Defender Series window cost per square foot?",
        False,
        "below threshold",
        -0.6512,
        (),
    )

    assert text_lines(refused, 3.5) == [
        "No relevant results (best match scored -0.65, threshold 3.5)."
    ]


def from_json(text: str) -> QueryResponse:
    """Rebuild a response from its JSON, as a consumer of --json would."""
    data = json.loads(text)
    results = tuple(
        Result(
            **{
                **result,
                "expansions": tuple(Expansion(**e) for e in result["expansions"]),
            }
        )
        for result in data["results"]
    )
    return QueryResponse(**{**data, "results": results})


def test_json_reads_back_into_the_same_response() -> None:
    response = answered(replace(CLAIM, expansions=(FOOTNOTE_2, table(56))))

    assert from_json(response_json(response)) == response


def test_json_keeps_a_long_table_whole() -> None:
    response = answered(replace(CLAIM, expansions=(table(56),)))

    data = json.loads(response_json(response))

    assert len(data["results"][0]["expansions"][0]["text"].splitlines()) == 60


def test_a_refused_question_is_json_with_no_results() -> None:
    refused = QueryResponse("price?", False, "below threshold", -0.6512, ())

    assert json.loads(response_json(refused)) == {
        "question": "price?",
        "answered": False,
        "reason": "below threshold",
        "best_score": -0.6512,
        "results": [],
    }
