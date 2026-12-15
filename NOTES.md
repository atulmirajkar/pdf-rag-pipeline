# Notes

## Running it

```
python3.12 -m venv .venv             # Python 3.12 or newer, tested on 3.12 and 3.14
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
docker compose up -d --wait
python ingest.py                     # convert, chunk, embed and write docs/ into Postgres
python query.py "What is the FL approval number for the Impervia sliding patio door?"
pytest                               # all tests; the Postgres ones skip when the database is down
```

The first run downloads about 650 MB of models from Hugging Face (Docling's layout models, the embedder and the reranker), after which ingest and queries run offline on CPU from the local cache.
Running `ingest.py` again writes the same 66 chunks and deletes nothing.
`python screen.py` still works and fills the provided skeleton from the same package.
`README.md` also shows how to run the same commands in Docker, with no local Python setup.

### Other useful commands

```
python ingest.py --help              # the options with their defaults, and example commands
python ingest.py --dump-chunks       # every chunk and table as JSON lines, embedding and writing nothing
python query.py --help               # the same, and what each part of a result means
python query.py --json "..."         # the whole response, with scores and attached footnotes and tables
python query.py --store memory "..." # no database: ingests docs/ in the process, about 18 s per call
pytest -m e2e                        # the golden set and store checks, end to end on the real models and Postgres
```

`--dump-chunks` prints the chunks on stdout and a count per source, page and kind on stderr, so `python ingest.py --dump-chunks > chunks.jsonl` keeps the chunks and shows the counts.

### Reading a query result

An answer starts with a legend, then the results, best first (the table under the first result is cut here):

```
$ python query.py "What is the maximum width of a Defender Series double-hung window?" -k 2
2 results, best first
  rerank: relevance scored by the cross-encoder, which orders the results (answer threshold 3.5)
  cosine: similarity of the question and chunk embeddings, which shortlisted them
  indented under each result: its text, then the footnotes and table attached to it

#1  rerank 8.17  cosine 0.850  defender-series-vinyl-windows-spec-sheet.pdf  p2  table_row  defender-series-vinyl-windows-spec-sheet.pdf::p2::table_row::1
   Double-Hung | Min. Width: 17.875" | Min. Height: 28.75" | Max. Width: 53.125" | Max. Height: 76" | ...
   table  defender-series-vinyl-windows-spec-sheet.pdf  p2  defender-series-vinyl-windows-spec-sheet.pdf::p2::table::0
     | Window Styles   | Min. Width   | Min. Height   | Max. Width   | ...

#2  rerank 6.83  cosine 0.821  defender-series-vinyl-windows-spec-sheet.pdf  p2  table_row  defender-series-vinyl-windows-spec-sheet.pdf::p2::table_row::0
   Single-Hung | Min. Width: 17.875" | Min. Height: 24.75" | Max. Width: 53.125" | Max. Height: 76" | ...
```

The rerank score is the cross-encoder's raw output with no fixed range, so only its order and the 3.5 threshold mean anything.
The cosine shows how the chunk got into the pool the reranker reads: the 20 nearest chunks, plus up to 20 rows that contain an identifier from the question.

## Pipeline

```mermaid
flowchart LR
    PDF --> Docling["Docling: markdown per page,<br/>OCR retry for pages without text"]
    Docling --> Repairs["reading-order and<br/>marker repairs"]
    Repairs --> Footnotes["link footnote markers<br/>to footnotes"]
    Footnotes --> Chunks["chunks: sections, table rows,<br/>footnotes, table parents"]
    Chunks --> Embed["bge-small-en-v1.5"]
    Embed --> PG[("Postgres + pgvector")]
    Q[question] --> Pool["dense top 20<br/>+ up to 20 identifier rows"]
    PG --> Pool
    Pool --> Rerank["cross-encoder rerank"]
    Rerank --> Gate{"best score >= 3.5<br/>or identifier in top k"}
    Gate -- no --> None["No relevant results"]
    Gate -- yes --> Top["top k + their footnotes<br/>+ a table two results share"]
```

The numbers are the defaults: `-k` is 5, and `--min-score` overrides the 3.5 threshold.

## Results

Answer key on Postgres, from a clean clone:

| Question                          | Expected                      | Rank of the expected chunk                        |
| --------------------------------- | ----------------------------- | ------------------------------------------------- |
| Q1 air chambers                   | Defender p1                   | 1                                                 |
| Q2 double-hung width              | Defender p2, table row        | 1                                                 |
| Q3 screen warning                 | Defender p1, footnote 4       | 1                                                 |
| Q4 73x and its test               | Impervia p1 and p3 footnote 2 | 1, with footnote 2 attached under results 1 and 2 |
| Q5 temperature range              | Impervia p1                   | 1                                                 |
| Q6 Easy-Slide and fold-away crank | Impervia p1 and p2            | 2 and 1                                           |
| Q7 sliding patio door FL number   | Impervia p2, table row        | 1, with the two- and three-panel rows at 2 and 3  |
| Q8 frame colors                   | both documents, p2            | Defender 1, Impervia 2                            |
| Negative: price per square foot   | nothing                       | "No relevant results" (best score -0.65)          |

Q8 is scored on retrieving both color sections.
Reading the colors themselves is left to an answer step, because the extracted lists do not match the answer key exactly.

The pipeline was also tested on 24 more public Pella PDFs, kept locally and not in the repository: manuals, scanned sheets and near-duplicate editions, 331 pages with the two above.
With them ingested as well (5338 chunks), every answer-key fact is still in the top 5, with MRR 0.76 by fact.

### Evaluation on `docs/`

`python evaluate.py` runs the 30 questions of `eval/golden_set.json` through the same search as `query.py` and prints this report (about 14 s on Postgres):

```
category            questions   in top 5       at 1        MRR  dense MRR   answered    refused
body                        6        7/7        7/7      1.000      1.000        6/6          -
table                       4        4/4        4/4      1.000      1.000        4/4          -
footnote                    5        6/6        6/6      1.000      0.722        5/5          -
multi-document              1        2/2        1/2      0.750      0.667        1/1          -
identifier                  3        3/3        3/3      1.000      0.667        3/3          -
missing-attribute           7          -          -          -          -          -        5/7
out-of-scope                4          -          -          -          -          -        4/4
overall                    30      22/22      21/22      0.977      0.848      19/19       9/11
```

The questions are the answer key plus probe questions by category: 19 answerable ones with 22 facts, and 11 the documents cannot answer.
They were written while building the pipeline, so they catch regressions but do not estimate accuracy on unseen questions.

A fact counts when a printed result, or a footnote or table printed under it, holds it.
So a hit shows that the evidence was retrieved.

"MRR" is the mean of 1 / rank over the facts, a fact missing from the top 5 counting 0, and a footnote or table takes the rank of the result it is printed under.
"dense MRR" is the same measure on the candidate pool in cosine order, before the reranker and with nothing attached.

The report lists the incorrect questions, none on `docs/`, and apart from them the known failures, recorded with their reason.
Latency is p50 268 ms, p95 294 ms per question on Postgres once the models are loaded.

## Chunking

**Docling converts, not pymupdf4llm.**
Both were run on all 331 pages of the 26 PDFs.
pymupdf4llm interleaves the two halves of two-up pages (Defender p1 and p2, Impervia p2), so a paragraph ends up under the wrong heading.
Docling reads each half in order, keeps grouped table headers and separates footnotes.
Docling still reads a section header one band early on label-band layouts (44 headers on 33 pages), which put Impervia's frame colors under "Window Hardware" and lost Q8.
A small repair moves such a header after the side content that ends above it, and turns colon headings such as `Solid-Color:` back into lines of their section.

**One chunk per table row, every value labeled with its column.**
Spec tables are the answer to most numeric questions (Q2, Q7), and a fixed-size window cuts a row away from its header.
A row reads `Double-Hung | Min. Width: 17.875" | ... | Max. Width: 53.125" | ... | Performance Values - FL #: 17822, 17234, 17791, 18148`, so the grouped header `Performance Values` stays on its cells.
Each table is also stored whole, not embedded, as a parent that a query attaches when two results come from the same table.
A row longer than the model's window splits into column groups that repeat the row label.

**Footnotes are their own chunks, linked to the claims that cite them.**
The answers to Q3 and Q4 sit in small print, often on another page: Impervia's `73x more impact resistant` claim is on p1 and its test method, `ASTM D256, Method C`, is footnote 2 on p3.
Each marker is removed from the text, so `37-1/2"8` embeds as `37-1/2"`, and is linked to the nearest footnote with its number: on the same page first, then up to two pages away.
The claim's chunk keeps the footnote ids, and a query attaches the footnote under the claim.

**Sections, not fixed windows, for body text.**
Body text is split at headings, short sections merge with the next one, and long ones are cut only between paragraphs and list items, with no overlap.
No paragraph or list item in the 331 pages is over the window, so there is no sentence splitting to get wrong.

**The embedded text carries a context prefix, the stored text does not.**
`impervia spec sheet pros | page 2 | Product Specifications | Sliding Patio Door (One Panel) | ...` tells the embedder which product a bare row belongs to, while results show the clean row.

**Limits come from the model.**
The chunk budget is the model's window minus its special tokens and document prefix, counted with its own tokenizer.
Switching to all-MiniLM-L6-v2, which has half of bge-small's window, splits `docs/` into more, smaller chunks.
Text over the window raises instead of being silently truncated.

**Ids are stable**: `<source>::p<page>::<kind>::<index>`, such as `impervia-spec-sheet-pros.pdf::p2::table_row::9`.
`source` is the path under `docs/`, so two `spec.pdf` files in different folders cannot overwrite each other.
The index counts from 0 within a page and kind, so Defender's footnote 4 is `defender-series-vinyl-windows-spec-sheet.pdf::p1::footnote::3`.

## Storage

**Two tables per store: the chunks, and the whole tables they come from.**
Postgres 16 with pgvector holds a store in `chunks` and `chunks_parents`.
`--table chunks_e5_small` names another store, so a second embedding model gets tables of its own.

| Table            | Column      | Type               | What it holds                                                                           |
| ---------------- | ----------- | ------------------ | --------------------------------------------------------------------------------------- |
| `chunks`         | `id`        | `text` primary key | the stable id, such as `defender-series-vinyl-windows-spec-sheet.pdf::p2::table_row::1` |
|                  | `text`      | `text`             | the display text, without the context prefix                                            |
|                  | `metadata`  | `jsonb`            | citation, kind and links, below                                                         |
|                  | `embedding` | `vector(384)`      | the vector of the prefixed text, sized by the model, never hardcoded                    |
| `chunks_parents` | `id`        | `text` primary key | such as `defender-series-vinyl-windows-spec-sheet.pdf::p2::table::0`                    |
|                  | `text`      | `text`             | the whole table as markdown, 1580 characters for Defender's, not embedded               |
|                  | `metadata`  | `jsonb`            | `source` and `page`                                                                     |

**Metadata carries the citation and the links a query follows.**
The row of Impervia p1 that holds the `73x more impact resistant` claim is stored as:

```json
{
    "source": "impervia-spec-sheet-pros.pdf",
    "page": 1,
    "kind": "body",
    "section": "Revolutionary hardware",
    "parent_id": null,
    "footnote_ids": [
        "impervia-spec-sheet-pros.pdf::p3::footnote::1",
        "impervia-spec-sheet-pros.pdf::p3::footnote::2"
    ],
    "ocr": false,
    "embedding_model": "bge-small@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
}
```

| Key               | Meaning                                                                           | On `docs/`                                   |
| ----------------- | --------------------------------------------------------------------------------- | -------------------------------------------- |
| `source`, `page`  | the citation: the path under `docs/` and the 1-based page                         | every row                                    |
| `kind`            | `body`, `table_row` or `footnote`                                                 | 25, 17 and 24 rows                           |
| `section`         | the heading the chunk sits under, `null` for rows and footnotes                   | `Revolutionary hardware`                     |
| `parent_id`       | a table row's whole table in `chunks_parents`, attached when two results share it | `...::p2::table::0`                          |
| `footnote_ids`    | the footnote chunks a claim cites, attached under it                              | footnote 2, `ASTM D256`, under the 73x claim |
| `ocr`             | the page had no text layer and was OCR'd                                          | `false` on both PDFs                         |
| `embedding_model` | the model name and pinned revision that made the vector                           | `bge-small@5c38ec7...`                       |

Metadata stays in one `jsonb` column rather than a column per key, because the provided `Chunk` already carries it as a dict and a filter on `source` scans a few thousand rows in milliseconds.
A key that later needs an index can become a generated column without changing the writers.

**Exact cosine search, no vector index.**
Measured with an earlier chunker that made 6609 chunks of the same 26 PDFs, where the current one makes 5338, an exact search took 10 ms, and the default HNSW index dropped Q5's answer from the top 5 in 3 of 5 builds.

**One transaction per ingest, under an advisory lock.**
It upserts on `id` and deletes the ids this run no longer produced, because upserting alone left stale rows after re-chunking.
A file that fails to convert keeps its previous rows.

**The model is checked on every write and query.**
Mixing two models' vectors gives meaningless scores, and bge-small and e5-small both produce 384 values, so the dimension alone cannot catch it.
A mismatch stops the command with an error that suggests `--rebuild`.

**A query reads one snapshot.**
Its reads run in one read-only transaction, so a concurrent ingest cannot point a result at another chunk's footnote.

**An in-memory store implements the same `Store` protocol**, so the query logic is tested without a database and `--store memory` gives the same ranking as Postgres.

## Retrieval

**Dense search plus an identifier lane.**
Questions with a number such as `FL 39352` or `12604` failed dense search: on the larger corpus it ranked the FL-number rows between 228 and 3180.
Any word of 3 or more characters in the question that contains a digit pulls in up to 20 rows that hold it as a whole value.
So `1260` does not match `12604`, but `FL 26533` still matches `fl26533`, which one manual prints without a space.
Postgres full-text search was measured too and ranked the same rows 33 to 107, because its parser splits values such as `37-1/2`.

**A cross-encoder reranks the pool** (`cross-encoder/ms-marco-MiniLM-L-6-v2`, Apache-2.0, pinned revision).
On the 22 facts of the evaluation set, reranking raised MRR from 0.85 to 0.93, and attaching footnotes to their claims took it to 0.98.
On the larger corpus, the reranker found 8 of 8 answer-key questions where dense search alone found 7.

**A gate on the rerank score refuses most unanswerable questions.**
Cosine scores cannot: with bge-small the price question scored 0.747 while a correct answer scored 0.728.
The rerank score separates them better: on the 16 answerable questions without an identifier and the 11 unanswerable ones of the evaluation set, AUC 0.96 against 0.88 for cosine.
The threshold 3.5 sits halfway between the strongest refused negative (2.48) and the weakest correct answer (4.44) of those questions.
Two negatives still pass it, financing (6.17) and a door's weight (3.94), because the chunks they find are on topic.
The evaluation report lists them as known failures.
A question whose identifier appears in the results shown (the top 5 by default) is answered anyway, because exact lookups score low but rank first.

**Embedder: `BAAI/bge-small-en-v1.5`**, 384 dimensions, CPU, pinned revision.
Four small models were compared.
On the answer key, all four rank the first fact of every question in their top 3, and bge-small ranks it first for all 8.
The answer key cannot separate them, so the default stays the cheapest strong one.
Chunks are embedded 32 at a time, sorted by length first, so a short heading is not padded to the length of a long table row.

## Tradeoffs and known limits

- **Scanned pages:** pages without a text layer are OCR'd and flagged `ocr: true`, but 13 % of numeric cells in OCR'd tables come out visibly broken, against 0 % on text pages.
  Answers from those tables need a caveat, a better OCR engine, or a value check.
- **Footnote markers inside some tables are lost by Docling**, so one row of a casement table in the larger corpus does not link its footnote 8.
- **Each command reloads its libraries and models**, which takes most of a query's time, while the search itself takes about 270 ms.
  A long-running service would remove that.
- **The evaluation set is small**: 30 questions with 22 facts on `docs/`, enough to find misses by category but not to tell two models a few points apart.
  The gate threshold and the embedder choice should be recalibrated on a larger set of real sales questions, including table questions on scanned sheets and more negatives.
- **Lexical search is limited to identifiers.**
  General keyword search (BM25) was left out because all of its measured gain came from identifier questions, which the lane already handles.
- **Converter output depends on the platform**: Docling's raw markdown differs on Linux x86-64 for 2 of 5 pages, so its byte-level snapshot tests are opt-in, and the golden tests check content instead.

## What I would improve next

1. A FastAPI service that loads the models once at startup, so a query costs only the search (about 270 ms), with request validation, rate limiting and structured errors.
   `/query` answers directly, and `/ingest` starts a job and returns its id.
2. An answer step on Azure OpenAI through LangChain that cites the returned source and page, and refuses when the gate refuses.
3. Azure OpenAI embeddings behind the existing `Embedder` protocol, with batching, retries with backoff on its rate limits, and a dimension check.
4. Ingest at scale: skip unchanged files by content hash, then per-file jobs on parallel workers, each file committed on its own.
5. Search at scale: an HNSW index tuned on the evaluation set once the corpus outgrows exact search, and filters by product line.
6. CI and deployment on Azure.
