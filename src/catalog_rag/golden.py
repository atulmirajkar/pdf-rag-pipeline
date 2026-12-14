"""The golden set: evaluation questions labelled with the facts they need.

A fact is a source, the pages that state it and the words that must appear
together, not a
chunk id: ids such as "impervia-spec-sheet-pros.pdf::p2::table_row::2" are
positions that a chunking change renumbers, while Impervia page 3 holding
"ASTM D256" stays true.
The module loads the labelled questions and finds a fact in the printed
results of a query.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeGuard, get_args

from catalog_rag.search import QueryResponse

# What a question exercises, one per question so the per-category rows of a
# report add up to the total.
type Category = Literal[
    # The answer is one table row with its header labels, such as Q7's
    # FL number 39352 in the Impervia Sliding Patio Door rows.
    "table",
    # The answer is in running text under a heading, such as Q1's 18
    # insulating air chambers on Defender page 1.
    "body",
    # The answer is in a footnote, found by itself or printed under the claim
    # that links it, such as Q4's ASTM D256 in Impervia footnote 2.
    "footnote",
    # The answer needs both spec sheets, such as Q8 comparing Defender's and
    # Impervia's frame colors.
    "multi-document",
    # The question names an exact code or value, found by the identifier
    # search rather than by meaning, such as X2 "Which product is FL 17355?".
    "identifier",
    # A negative: it names a real product but asks for something the PDFs do
    # not hold, such as N6 the weight of an Impervia sliding patio door; the
    # retrieved chunks are on topic, so the gate can wrongly answer it.
    "missing-attribute",
    # A negative with nothing to do with the catalog, such as N10 "What is
    # the capital of France?"; it scores low and is refused easily.
    "out-of-scope",
]
CATEGORIES: tuple[str, ...] = get_args(Category.__value__)
NEGATIVE_CATEGORIES = frozenset({"missing-attribute", "out-of-scope"})

# The repository's golden set, read by evaluate.py and the end-to-end test;
# the package is installed in editable mode, so this resolves to the checkout.
DEFAULT_GOLDEN_SET = Path(__file__).resolve().parents[2] / "eval" / "golden_set.json"

_QUESTION_KEYS = frozenset(
    {"id", "category", "question", "facts", "known_failure", "note"}
)
_FACT_KEYS = frozenset({"source", "pages", "terms"})


@dataclass(frozen=True, slots=True)
class Fact:
    """Words an answer must show, at the source and pages that state them.

    Attributes:
        source: The file, relative to the docs root, such as
            "impervia-spec-sheet-pros.pdf".
        pages: The 1-based pages that state the fact, usually one; Impervia
            says "73x more impact-resistant" on page 1 and again on page 2,
            so Q4's 73x fact accepts both.
        terms: Strings that must all be in one chunk, ignoring case; P1 needs
            "Vent Awning" and 'Min. Height: 17-1/2"', because 17-1/2 alone is
            in five Impervia rows.
    """

    source: str
    pages: tuple[int, ...]
    terms: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GoldenQuestion:
    """One evaluation question and what a correct outcome is.

    Attributes:
        id: Such as "Q4"; Q, P and X are answerable, N are negatives.
        text: The question as a salesperson asks it.
        category: What it exercises, such as "footnote".
        facts: Every fact the top results must show, empty for a negative.
        known_failure: Why a measured wrong outcome is accepted, such as N5
            financing answered at 6.17; None for most questions.
        note: Why a label was chosen, for the reader of the file.
    """

    id: str
    text: str
    category: Category
    facts: tuple[Fact, ...]
    known_failure: str | None
    note: str | None

    @property
    def answerable(self) -> bool:
        """Whether the documents hold the answer, so the gate should answer."""
        return bool(self.facts)


@dataclass(frozen=True, slots=True)
class FoundAt:
    """Where a fact shows in the printed results.

    Attributes:
        rank: The number of the result that shows it, printed as "#1" by
            query.py; the rank after reranking and expansion.
        shown_in: None when the result's own text holds the fact, otherwise
            the id of the footnote or table printed under that result, such
            as "impervia-spec-sheet-pros.pdf::p3::footnote::1" for Q4's
            ASTM D256 under its 73x claim.
    """

    rank: int
    shown_in: str | None


def holds(source: str, page: int, text: str, fact: Fact) -> bool:
    """Whether a chunk at a source and page holds every term of a fact.

    The source and page must match too, because the words can be right in
    the wrong place: "Brown" is both an Impervia frame color and a hardware
    finish on page 2, and the Canada ENERGY STAR sentence is in both PDFs.

    Args:
        source: The chunk's file, such as "impervia-spec-sheet-pros.pdf".
        page: The chunk's 1-based page.
        text: The chunk's text, as printed.
        fact: The fact to look for.

    Returns:
        True when the source matches, the page is one of the fact's pages,
        and every term is in the text,
        ignoring case.

    Example:
        >>> fact = Fact("impervia.pdf", (3,), ("ASTM D256",))
        >>> holds("impervia.pdf", 3, "... using astm d256, Method C.", fact)
        True
        >>> holds("impervia.pdf", 1, "... using ASTM D256, Method C.", fact)
        False
    """
    lowered = text.lower()
    return (
        source == fact.source
        and page in fact.pages
        and all(term.lower() in lowered for term in fact.terms)
    )


def result_rank(response: QueryResponse, fact: Fact) -> FoundAt | None:
    """Find the first printed result that shows a fact, in it or under it.

    A footnote or table has no rank of its own in the output, it is printed
    under the result that links it, so a fact found there takes that
    result's rank.
    For Q4, footnote 2 ("... using ASTM D256, Method C.") would be 8th by
    cosine alone, but the 73x claim ranks first and prints it, so ASTM D256
    is at rank 1.

    Args:
        response: From run_query; a refused question has no results.
        fact: The fact to look for.

    Returns:
        The rank and where in the result the fact is, or None when no
        printed result shows it.
    """
    for result in response.results:
        # The result's own text, such as the 73x claim.
        if holds(result.source, result.page, result.text, fact):
            return FoundAt(result.rank, None)
        # A footnote or table printed under it, such as footnote 2.
        for expansion in result.expansions:
            if holds(expansion.source, expansion.page, expansion.text, fact):
                return FoundAt(result.rank, expansion.id)
    return None


def load_golden_set(path: Path) -> tuple[GoldenQuestion, ...]:
    """Read and check the golden set, in file order.

    Args:
        path: A JSON file with a "questions" list, such as eval/golden_set.json.

    Returns:
        The questions in file order, which is the report's order.

    Raises:
        ValueError: If the file has no questions list, an entry is not an
            object, or a question has a repeated id, an unknown key or
            category, an empty text, a fact with a bad source, pages or terms,
            or facts that disagree with its category; the message names the
            question.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not (isinstance(raw, dict) and isinstance(raw.get("questions"), list)):
        raise ValueError(f"{path}: expected an object with a 'questions' list")
    questions: list[GoldenQuestion] = []
    seen: set[str] = set()
    for item in raw["questions"]:
        if not isinstance(item, dict):
            raise ValueError(f"{path}: each question must be an object, got {item!r}")
        question = _question(item)
        if question.id in seen:
            raise ValueError(f"{question.id}: id repeated in {path}")
        seen.add(question.id)
        questions.append(question)
    return tuple(questions)


def _question(raw: Mapping[str, object]) -> GoldenQuestion:
    """Build one question, checking it on its own.

    Step 1: only known keys, so a misspelt "known_falure" is not ignored.
    Step 2: a known category and a non-empty text.
    Step 3: facts match the category: N5 financing, a "missing-attribute"
    negative, has none; Q8, "multi-document", has two.

    Args:
        raw: One entry of the file's "questions" list.

    Returns:
        The question.

    Raises:
        ValueError: If the id is missing, naming the entry; otherwise naming
            the question id and what is wrong, such as a known_failure that
            is not text.
    """
    qid = raw.get("id")
    if not (isinstance(qid, str) and qid):
        raise ValueError(f"a question needs an id, got {qid!r} in {dict(raw)}")
    # Step 1: unknown keys.
    unknown = sorted(set(raw) - _QUESTION_KEYS)
    if unknown:
        raise ValueError(f"{qid}: unknown keys {unknown}")
    # Step 2: category and text.
    category = raw.get("category")
    if not _is_category(category):
        raise ValueError(f"{qid}: unknown category {category!r}, one of {CATEGORIES}")
    text = raw.get("question", "")
    if not (isinstance(text, str) and text.strip()):
        raise ValueError(f"{qid}: the question is empty")
    # Step 3: facts against the category.
    raw_facts = raw.get("facts", [])
    if not (
        isinstance(raw_facts, list) and all(isinstance(f, dict) for f in raw_facts)
    ):
        raise ValueError(f"{qid}: facts must be a list of objects, got {raw_facts!r}")
    facts = tuple(_fact(qid, fact) for fact in raw_facts)
    negative = category in NEGATIVE_CATEGORIES
    if negative and facts:
        raise ValueError(f"{qid}: a negative ({category}) has facts")
    if not negative and not facts:
        raise ValueError(f"{qid}: an answerable question has no facts")
    known_failure = _optional_text(qid, raw, "known_failure")
    return GoldenQuestion(
        qid, text, category, facts, known_failure, _optional_text(qid, raw, "note")
    )


def _is_category(value: object) -> TypeGuard[Category]:
    """Whether a value read from the file is one of the category names."""
    return value in CATEGORIES


def _optional_text(qid: str, raw: Mapping[str, object], key: str) -> str | None:
    """Read an optional free-text field, such as N5's known_failure.

    Args:
        qid: The question's id, for the message.
        raw: The question as read from the file.
        key: "known_failure" or "note".

    Returns:
        The text, or None when the key is absent.

    Raises:
        ValueError: If the value is not a string.
    """
    value = raw.get(key)
    if not (value is None or isinstance(value, str)):
        raise ValueError(f"{qid}: {key} must be text, got {value!r}")
    return value


def _fact(qid: str, raw: Mapping[str, object]) -> Fact:
    """Build one fact of a question.

    Args:
        qid: The question's id, for the messages.
        raw: Such as {"source": "impervia-spec-sheet-pros.pdf", "pages": [3],
            "terms": ["ASTM D256"]}.

    Returns:
        The fact, terms as a tuple.

    Raises:
        ValueError: If a key is unknown, the source is empty, the pages are
            not a non-empty list of distinct integers of 1 or more, or the
            terms are missing or hold an empty string.

    Example:
        >>> raw = {"source": "impervia.pdf", "pages": [1, 2], "terms": ["73x"]}
        >>> _fact("Q4", raw)
        Fact(source='impervia.pdf', pages=(1, 2), terms=('73x',))
    """
    unknown = sorted(set(raw) - _FACT_KEYS)
    if unknown:
        raise ValueError(f"{qid}: unknown fact keys {unknown}")
    source = raw.get("source")
    if not (isinstance(source, str) and source):
        raise ValueError(f"{qid}: a fact needs its source file, got {source!r}")
    pages = raw.get("pages")
    if not (
        isinstance(pages, list)
        and pages
        and all(_is_page(page) for page in pages)
        and len(set(pages)) == len(pages)
    ):
        raise ValueError(
            f"{qid}: pages must be a list of distinct page numbers, got {pages!r}"
        )
    terms = raw.get("terms")
    if not (
        isinstance(terms, list)
        and terms
        and all(isinstance(term, str) and term for term in terms)
    ):
        raise ValueError(
            f"{qid}: terms must be a non-empty list of words, got {terms!r}"
        )
    return Fact(source, tuple(pages), tuple(terms))


def _is_page(value: object) -> TypeGuard[int]:
    """Whether a value is a 1-based page number.

    bool is an int in Python, and a page of True would read as page 1.
    """
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1
