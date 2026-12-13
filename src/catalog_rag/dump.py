"""Chunks and parents written out for reading and comparing, before any embedding.

Each record is one JSON line, so two runs can be compared byte for byte and a
page's chunks read by hand; a count table per source, page and kind shows the
shape of a run at a glance.
"""

import json
from collections import Counter
from collections.abc import Iterator

from catalog_rag.pages import ChunkRecords

# Columns of the count table: chunk kinds, then the table parents.
_KINDS = ("body", "table_row", "footnote", "table")
# A file and a page of the run.
type _Place = tuple[str, int]


def json_lines(records: ChunkRecords) -> Iterator[str]:
    """Write every chunk, then every table parent, as one JSON line each.

    Args:
        records: The run's chunks and parents.

    Yields:
        A line per record, without a newline: chunks with "id", "text",
        "embed_text" and "metadata", parents with "id", "text", "source" and
        "page", each tagged with "record".

    Example:
        >>> from catalog_rag.tables import TableParent
        >>> parent = TableParent("spec.md::p1::table::0", "| Style |", "spec.md", 1)
        >>> next(json_lines(ChunkRecords(chunks=(), parents=(parent,))))
        '{"record": "parent", "id": "spec.md::p1::table::0", "text": "| Style |", \
"source": "spec.md", "page": 1}'
    """
    for chunk in records.chunks:
        yield json.dumps(
            {
                "record": "chunk",
                "id": chunk.id,
                "text": chunk.text,
                "embed_text": chunk.embed_text,
                "metadata": chunk.metadata,
            },
            ensure_ascii=False,
        )
    for parent in records.parents:
        yield json.dumps(
            {
                "record": "parent",
                "id": parent.id,
                "text": parent.text,
                "source": parent.source,
                "page": parent.page,
            },
            ensure_ascii=False,
        )


def count_table(records: ChunkRecords) -> list[str]:
    """Count the chunks of each kind and the table parents per file and page.

    Args:
        records: The run's chunks and parents.

    Returns:
        A header line, one line per file and page in order, and a total line,
        columns aligned.
    """
    counts: dict[_Place, Counter[str]] = {}
    for chunk in records.chunks:
        place: _Place = (chunk.metadata["source"], chunk.metadata["page"])
        counts.setdefault(place, Counter())[chunk.metadata["kind"]] += 1
    for parent in records.parents:
        counts.setdefault((parent.source, parent.page), Counter())["table"] += 1

    width = max([len("source"), len("total")] + [len(s) for s, _ in counts])
    total: Counter[str] = Counter()
    lines: list[str] = [f"{'source':<{width}}  page  " + "  ".join(_KINDS)]
    for (source, page), kinds in sorted(counts.items()):
        total.update(kinds)
        lines.append(f"{source:<{width}}  {page:>4}  " + _cells(kinds))
    lines.append(f"{'total':<{width}}  {'':>4}  " + _cells(total))
    return lines


def _cells(kinds: Counter[str]) -> str:
    return "  ".join(f"{kinds[kind]:>{len(kind)}}" for kind in _KINDS)
