"""Print a query response as text for a salesperson, or as JSON for programs.

`--json` carries the same response whole; the text form is for reading, so
a long table is cut.
"""

import json
from collections.abc import Iterable
from dataclasses import asdict

from catalog_rag.search import Expansion, QueryResponse, Result

# Lines of a table shown under a result: the answer-key tables, 7 lines for
# Defender and 16 for Impervia, print whole, while half the tables of the
# extra corpus are longer, up to 60 lines.
TABLE_LINES = 20

_TEXT_INDENT = "   "
_EXPANSION_TEXT_INDENT = "     "


def text_lines(response: QueryResponse, threshold: float) -> list[str]:
    """Lay out a response as the lines `query.py` prints.

    Each result is a header line, rank, rerank score, cosine, source, page,
    kind and id, then its text indented, then each expansion with its own
    citation and its text indented one step further.
    Results are separated by a blank line.

    Args:
        response: From `run_query`.
        threshold: The gate threshold the response was decided with, shown
            when the question is refused.

    Returns:
        The lines, without line breaks.

    Example:
        >>> from catalog_rag.search import QueryResponse
        >>> text_lines(QueryResponse("price?", False, "below threshold", -0.65, ()), 3.5)
        ['No relevant results (best match scored -0.65, threshold 3.5).']
    """  # noqa: E501
    if not response.answered:
        return [
            f"No relevant results (best match scored {response.best_score:.2f}, "
            f"threshold {threshold})."
        ]
    lines: list[str] = []
    for result in response.results:
        if lines:
            lines.append("")
        lines.extend(_result_lines(result))
    return lines


def _result_lines(result: Result) -> list[str]:
    lines = [
        f"{result.rank}  {result.rerank_score:.2f}  {result.vector_score:.3f}  "
        f"{result.source}  p{result.page}  {result.kind}  {result.id}"
    ]
    lines.extend(_indented(result.text.splitlines(), _TEXT_INDENT))
    for expansion in result.expansions:
        lines.extend(_expansion_lines(expansion))
    return lines


def _expansion_lines(expansion: Expansion) -> list[str]:
    header = (
        f"{_TEXT_INDENT}{expansion.kind}  {expansion.source}  "
        f"p{expansion.page}  {expansion.id}"
    )
    text = expansion.text.splitlines()
    # A table can run to 60 lines on the extra corpus; --json has it whole.
    if expansion.kind == "table" and len(text) > TABLE_LINES:
        hidden = len(text) - TABLE_LINES
        text = [*text[:TABLE_LINES], f"... {hidden} more lines, see --json"]
    return [header, *_indented(text, _EXPANSION_TEXT_INDENT)]


def _indented(lines: Iterable[str], indent: str) -> list[str]:
    return [f"{indent}{line}" if line else "" for line in lines]


def response_json(response: QueryResponse) -> str:
    """Serialize a response whole, for `query.py --json` and its consumers.

    Every field of the response is kept, tables uncut, so a program, such as
    a phase 2 answer step, reads the same results and citations the text
    shows; non-ASCII stays as is, such as the registered-trademark signs in
    Impervia's footnote 3.

    Args:
        response: From `run_query`.

    Returns:
        The response as indented JSON, tuples written as lists.

    Example:
        >>> from catalog_rag.search import QueryResponse
        >>> print(response_json(QueryResponse("price?", False, "below threshold", -0.65, ())))
        {
          "question": "price?",
          "answered": false,
          "reason": "below threshold",
          "best_score": -0.65,
          "results": []
        }
    """  # noqa: E501
    return json.dumps(asdict(response), indent=2, ensure_ascii=False)
