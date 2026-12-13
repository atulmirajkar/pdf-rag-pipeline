"""The query pipeline: candidates, rerank, gate and expansion for one question.

Dense search finds rows by meaning, but it cannot find an exact code: on the
extra corpus it ranked the rows for "FL 12604" 228th and for "FL 17355"
3180th.
So a question's identifiers, such as 12604, 0.15-0.47 or D256, also fetch the
rows that contain them.
"""

import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from catalog_rag.chunking import context_prefix
from catalog_rag.embeddings import Embedder
from catalog_rag.rerank import Reranker
from catalog_rag.store import SearchResult, Store, StoredRecord

logger = logging.getLogger(__name__)

# 20 nearest rows per search: room for larger corpora while reranking stays
# under a second on a CPU (0.2 s for 20 candidates on docs/, 0.6 s with the
# extra corpus).
CANDIDATE_POOL = 20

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


def candidates(
    store: Store,
    vector: Sequence[float],
    identifiers: Sequence[str],
    k: int = CANDIDATE_POOL,
) -> list[SearchResult]:
    """Gather the rows the reranker will order: dense top k plus the lane.

    Step 1: the k rows nearest to the question vector, whatever they say.
    Step 2: when the question has identifiers, up to k more rows whose text
    contains one of them, nearest first; for X1, the two Impervia sliding
    window rows with "FL #: 12604".
    The store matches a substring, so a lane row is kept only if
    `holds_identifier` finds a whole value, dropping "FL #: 126045" for
    12604; the k applies before that check, as the store's LIMIT does.
    Step 3: one entry per id, so a row found by both searches is reranked
    once.

    Args:
        store: The store to search, inside its `read()` block.
        vector: The question's vector, from the store's model.
        identifiers: From `question_identifiers`, empty for most questions.
        k: Rows per search.

    Returns:
        Each row once with its cosine, highest first, equal scores by id,
        the same order a store search gives.
    """
    # Step 1: dense search, for every question.
    pool: dict[str, SearchResult] = {
        result.id: result for result in store.search(vector, k)
    }
    # Step 2: identifier lane, only when the question names a code or value.
    if identifiers:
        for result in store.search(vector, k, contains=identifiers):
            whole = any(holds_identifier(result.text, i) for i in identifiers)
            # Step 3: a row the dense search found already keeps its entry.
            if whole and result.id not in pool:
                pool[result.id] = result
    return sorted(pool.values(), key=lambda result: (-result.score, result.id))


@dataclass(frozen=True, slots=True)
class Reranked:
    """A candidate with the reranker's score.

    Attributes:
        candidate: The row as the store returned it, with its cosine.
        rerank_score: The cross-encoder's raw logit, such as 8.78 for Q2
            against the Defender Double-Hung row.
    """

    candidate: SearchResult
    rerank_score: float


def passage(metadata: Mapping[str, Any], text: str) -> str:
    """Rebuild the text a chunk was embedded with, for the reranker to read.

    A table row such as 'Vent Casement | Min. Width: 17-1/2" | ...' does not
    say which product it belongs to; the context prefix does, so the reranker
    reads it as ingest embedded it.
    Measured, reranking the bare text dropped MRR from 0.96 to 0.83 on the
    answer key.
    The prefix comes from the stored metadata with the function ingest used,
    so nothing extra is stored; it equals ingest's embed_text for all 5,370
    chunks of the answer key and the extra corpus.
    An embedder's own document prefix, such as e5's "passage: ", is not part
    of it, being an instruction for that embedder only.

    Args:
        metadata: The chunk's stored metadata, with "source", "page" and
            "section".
        text: The chunk's display text.

    Returns:
        The context prefix followed by the text.

    Example:
        >>> passage(
        ...     {"source": "impervia-spec-sheet-pros.pdf", "page": 2,
        ...      "section": "Product Specifications"},
        ...     'Vent Casement | Max. Width: 37-1/2"',
        ... )
        'impervia spec sheet pros | page 2 | Product Specifications | Vent Casement | Max. Width: 37-1/2"'
    """  # noqa: E501
    return context_prefix(metadata) + text


def rerank(
    question: str, pool: Sequence[SearchResult], reranker: Reranker
) -> list[Reranked]:
    """Score every candidate against the question and order them.

    A pair longer than the reranker's window would be cut silently by the
    library, so it is counted first and logged with the chunk id; it is still
    scored, because only that candidate's score suffers.
    Measured on the real chunks, the longest pair is 455 of 512 tokens, so the
    warning guards against longer questions and future documents.

    Args:
        question: The question as asked.
        pool: From `candidates`.
        reranker: The cross-encoder, or a fake in tests.

    Returns:
        One entry per candidate, highest rerank score first, equal scores by
        id; empty for an empty pool.
    """
    passages = [passage(c.metadata, c.text) for c in pool]
    window = reranker.max_pair_tokens if pool else 0
    for candidate, text in zip(pool, passages, strict=True):
        tokens = reranker.count_pair_tokens(question, text)
        if tokens > window:
            logger.warning(
                "chunk %s and the question are %d tokens, over the reranker's "
                "window of %d, so its score reads a cut passage",
                candidate.id,
                tokens,
                window,
            )
    scores = reranker.score(question, passages)
    reranked = [
        Reranked(candidate, score)
        for candidate, score in zip(pool, scores, strict=True)
    ]
    return sorted(reranked, key=lambda r: (-r.rerank_score, r.candidate.id))


# Why a question was answered or refused, for the output and the tests.
type GateReason = Literal["score", "identifier", "below threshold"]


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Whether a question is answered, and why.

    Attributes:
        answered: False prints "No relevant results" instead of results.
        reason: "score" when the best rerank score reaches the threshold,
            "identifier" when it does not but a question identifier is in a
            top result, "below threshold" otherwise.
        best_score: The best rerank score, such as 0.65 for X2 "Which product
            is FL 17355?", answered by its identifier.
    """

    answered: bool
    reason: GateReason
    best_score: float


def gate(
    reranked: Sequence[Reranked],
    identifiers: Sequence[str],
    min_score: float,
    k: int,
) -> GateDecision:
    """Decide whether the documents answer the question.

    Step 1: the best rerank score against the threshold, 3.5 for
    ms-marco-MiniLM, which refuses N1 "What does a Defender Series window cost
    per square foot?" at -0.65 and answers Q7 at 4.44.
    Step 2: below it, a question identifier as a whole value in the text of
    one of the top k still answers: a bare number gives the reranker little
    to judge, so X2 "Which product is FL 17355?" scores 0.65 although the
    Defender Sliding row with FL 17355 ranks first.
    Only the best score counts; lower results are still shown, since they
    often carry the supporting footnote.

    Args:
        reranked: From `rerank`, best first.
        identifiers: From `question_identifiers`.
        min_score: The threshold, the reranker spec's unless overridden.
        k: How many results are shown, the ones an identifier must be in.

    Returns:
        The decision with its reason and the best score.

    Raises:
        ValueError: If there are no candidates; an empty store raises its own
            message before the gate is reached.
    """
    if not reranked:
        raise ValueError("no candidates to gate, the store returned none")
    best = reranked[0].rerank_score
    # Step 1: the reranker judges the best candidate relevant.
    if best >= min_score:
        return GateDecision(True, "score", best)
    # Step 2: an exact code or value from the question is in a shown result.
    for result in reranked[:k]:
        if any(holds_identifier(result.candidate.text, i) for i in identifiers):
            return GateDecision(True, "identifier", best)
    return GateDecision(False, "below threshold", best)


# What an expansion holds: a footnote chunk, or a whole table.
type ExpansionKind = Literal["footnote", "table"]


@dataclass(frozen=True, slots=True)
class Expansion:
    """A footnote or a table shown under the result that needs it.

    Attributes:
        id: Such as "impervia-spec-sheet-pros.pdf::p3::footnote::1".
        source: The file it comes from, cited with page.
        page: Its own page, often not the result's: the Impervia 73x claim
            on page 1 rests on footnote 2 on page 3.
        kind: "footnote" or "table".
        text: The footnote's text, or the whole table as markdown.
    """

    id: str
    source: str
    page: int
    kind: ExpansionKind
    text: str


def expand(results: Sequence[Reranked], store: Store) -> list[tuple[Expansion, ...]]:
    """Fetch the footnotes and tables the shown results need.

    Step 1: one fetch for the footnotes every result links; for Q4 the 73x
    claim brings footnote 2, "... using ASTM D256, Method C".
    Step 2: one fetch per table that two or more results are rows of; one
    row alone stands for itself, its header labels are in its text.
    Step 3: each result gets its footnotes in its own link order, and the
    table if it is the table's first row among the results.
    A footnote linked by two results is attached under each, so each result
    is complete on its own, and a footnote that is itself a result is not
    repeated.
    Expansions take no result slot and are not reranked.
    An id the store does not return, possible only if the store changed
    under its links, is logged with the results that linked it and skipped.

    Args:
        results: The shown results, best first, from `rerank` and `gate`.
        store: The store, inside the same `read()` block as the search, so
            the links and their targets come from one ingest.

    Returns:
        One tuple of expansions per result, in result order, empty when it
        needs none.
    """
    shown: set[str] = {r.candidate.id for r in results}
    # Step 1: each result's own links once, in link order, since a body chunk
    # lists a footnote once per marker; then every link once for one store
    # call, since Q4's claim and comparison both link footnote 2.
    links: list[list[str]] = [
        list(dict.fromkeys(r.candidate.metadata["footnote_ids"])) for r in results
    ]
    merged_links: list[str] = list(
        dict.fromkeys(footnote_id for ids in links for footnote_id in ids)
    )
    fetched = store.get(merged_links) if merged_links else []
    footnotes: dict[str, Expansion] = {
        record.id: _expansion(record, "footnote") for record in fetched
    }
    for footnote_id in merged_links:
        if footnote_id not in footnotes:
            linking = [
                r.candidate.id
                for r, ids in zip(results, links, strict=True)
                if footnote_id in ids
            ]
            logger.warning(
                "footnote %s linked by %s is not in the store, skipped",
                footnote_id,
                ", ".join(linking),
            )

    # Step 2: each table with two or more rows among the results, keyed to
    # its first row, which is the result it is shown under.
    rows_per_table = Counter(r.candidate.metadata["parent_id"] for r in results)
    first_rows: dict[str, str] = {}
    for r in results:
        parent_id = r.candidate.metadata["parent_id"]
        if parent_id is not None and rows_per_table[parent_id] >= 2:
            first_rows.setdefault(parent_id, r.candidate.id)
    tables: dict[str, Expansion] = {}
    for parent_id, first_row in first_rows.items():
        parent = store.get_parent(parent_id)
        if parent is None:
            logger.warning(
                "table %s of %s is not in the store, skipped", parent_id, first_row
            )
            continue
        tables[first_row] = _expansion(parent, "table")

    # Step 3: each result's own footnotes, then the table it is the first
    # row of; a footnote shown as a result keeps its own rank instead.
    expanded: list[tuple[Expansion, ...]] = []
    for r, ids in zip(results, links, strict=True):
        under = [footnotes[i] for i in ids if i in footnotes and i not in shown]
        if r.candidate.id in tables:
            under.append(tables[r.candidate.id])
        expanded.append(tuple(under))
    return expanded


def _expansion(record: StoredRecord, kind: ExpansionKind) -> Expansion:
    return Expansion(
        record.id, record.metadata["source"], record.metadata["page"], kind, record.text
    )


# Results shown for a question, the top k of the reranked pool.
DEFAULT_K = 5


@dataclass(frozen=True, slots=True)
class QueryOptions:
    """How many results to show, and an optional threshold override.

    Attributes:
        k: Results shown, and the ones a question identifier must be in.
        min_score: Overrides the reranker spec's threshold for experiments,
            None to use the spec's 3.5.
    """

    k: int = DEFAULT_K
    min_score: float | None = None


@dataclass(frozen=True, slots=True)
class Result:
    """One shown result, with its citation and what it needs below it.

    Attributes:
        rank: 1 for the best.
        id: Such as "impervia-spec-sheet-pros.pdf::p2::table_row::2".
        source: The file it comes from, such as "impervia-spec-sheet-pros.pdf".
        page: Its 1-based page; with source, the citation.
        kind: "body", "table_row" or "footnote".
        section: The heading it sits under, None when it has none.
        text: The display text, without the context prefix.
        rerank_score: The cross-encoder's raw logit.
        vector_score: The cosine with the question, also for rows only the
            identifier lane found.
        expansions: Footnotes and a table shown under it.
    """

    rank: int
    id: str
    source: str
    page: int
    kind: str
    section: str | None
    text: str
    rerank_score: float
    vector_score: float
    expansions: tuple[Expansion, ...]


@dataclass(frozen=True, slots=True)
class QueryResponse:
    """The answer to one question: results, or a refusal with its reason.

    Attributes:
        question: The question as asked.
        answered: False when the documents do not answer it.
        reason: Why, from the gate: "score", "identifier" or "below
            threshold".
        best_score: The best rerank score, such as -0.65 for N1, the price
            per square foot, which is refused.
        results: The top k, empty when not answered.
    """

    question: str
    answered: bool
    reason: GateReason
    best_score: float
    results: tuple[Result, ...]


def run_query(
    question: str,
    store: Store,
    embedder: Embedder,
    reranker: Reranker,
    options: QueryOptions | None = None,
) -> QueryResponse:
    """Answer one question from the store, the one entry point for queries.

    Step 1: the question's identifiers and its vector, before the store is
    read, so the snapshot stays short.
    Step 2: inside one snapshot, the candidate pool, rerank, gate and, for
    an answered question, the expansions of the top k; a re-ingest running
    meanwhile cannot hand a result a footnote from another ingest.
    Step 3: the top k as results with their citations; identical text from
    two sources stays two results, each with its own source and page.

    Args:
        question: The question as asked, such as Q4 "How much more
            impact-resistant is Impervia fiberglass than Andersen Fibrex, and
            how was it tested?".
        store: The store to read, embedded with the embedder's model.
        embedder: The model the store was built with.
        reranker: The cross-encoder, or a fake in tests.
        options: k and a threshold override, the defaults when None.

    Returns:
        The results, or a refusal with the best score and its reason.

    Raises:
        ValueError: If the question is empty or k is below 1.
        StoreMismatchError: If the store is empty or holds another
            dimension, with the message naming the fix.
    """
    chosen = options or QueryOptions()
    if not question.strip():
        raise ValueError("the question is empty")
    if chosen.k < 1:
        raise ValueError(f"k must be 1 or more, got {chosen.k}")
    min_score = (
        reranker.spec.min_score if chosen.min_score is None else chosen.min_score
    )

    # Step 1: no store reads yet.
    identifiers = question_identifiers(question)
    vector = embedder.embed_query(question)

    # Step 2: every read of this question in one snapshot.
    with store.read():
        pool = candidates(store, vector, identifiers)
        reranked = rerank(question, pool, reranker)
        decision = gate(reranked, identifiers, min_score, chosen.k)
        shown = reranked[: chosen.k] if decision.answered else []
        expansions = expand(shown, store)

    # Step 3: results in rank order, each with its expansions.
    results = tuple(
        _result(rank, r, under)
        for rank, (r, under) in enumerate(zip(shown, expansions, strict=True), 1)
    )
    return QueryResponse(
        question, decision.answered, decision.reason, decision.best_score, results
    )


def _result(rank: int, reranked: Reranked, under: tuple[Expansion, ...]) -> Result:
    candidate = reranked.candidate
    metadata = candidate.metadata
    return Result(
        rank=rank,
        id=candidate.id,
        source=metadata["source"],
        page=metadata["page"],
        kind=metadata["kind"],
        section=metadata["section"],
        text=candidate.text,
        rerank_score=reranked.rerank_score,
        vector_score=candidate.score,
        expansions=under,
    )
