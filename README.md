# AI Backend Developer Screen

A small take-home / pairing exercise for backend AI engineer candidates.

## The solution

`ingest.py` converts the PDFs in `docs/`, chunks them by section, table row and footnote, embeds the chunks with a local model and stores them in Postgres with pgvector.
`query.py` finds candidate chunks by vector similarity and exact identifier match, reranks them with a local cross-encoder, and prints the best ones with source and page, or refuses when none is relevant.
Every question in `SAMPLE_QUESTIONS.md` finds its expected source and page, and the unanswerable one is refused.
`NOTES.md` has the evaluation, the design choices and the known limits.

## Running the solution

```
python3.12 -m venv .venv             # Python 3.12 or newer, tested on 3.12 and 3.14
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # installs the package from src/ as well
docker compose up -d --wait          # Postgres with pgvector
python ingest.py                     # convert, chunk, embed and write docs/ to Postgres (a second run changes nothing)
python query.py "What is the maximum width of a Defender Series double-hung window?"
python evaluate.py                   # hit rate, MRR, refusals and latency on the 30 questions of eval/golden_set.json
pytest                               # all tests
```

The first run downloads the models from Hugging Face, and later runs use the local cache.

`ingest.py` writes to Postgres, and `query.py` and `evaluate.py` read from it by default.
With `--store memory` they need no database, because they ingest `docs/` in the same process on every call:

```
python query.py --store memory "What is the FL approval number for the Impervia sliding patio door?"
python evaluate.py --store memory
python screen.py                     # the provided skeleton, in memory by default; --store postgres also writes the database
```

`pytest` skips the Postgres tests when the database is down.
Its other skipped and expected-failure tests are opt-in snapshots and known converter gaps.

Other useful commands, such as `--help`, `--dump-chunks` and `--json`, and how to read a query result are in `NOTES.md`.

Or run the Python side in Docker too, with no local Python setup (a 2 GB image with CPU-only torch, built on the first run):

```
docker compose run --rm app python ingest.py
docker compose run --rm app python query.py "What is the maximum width of a Defender Series double-hung window?"
docker compose run --rm app python evaluate.py
docker compose run --rm app python screen.py --store postgres
docker compose run --rm app pytest
```

`run` starts the database first, the models stay in a Docker volume between runs, and `docs/` is mounted from this folder.
A query is slower this way, because every `run` starts a new container that imports the libraries and loads the models again.

`NOTES.md` explains the chunking and retrieval choices, the measured results, the tradeoffs and what comes next.
The rest of this file is the original task description.

## Layout

```
screen.py            # starter skeleton + provided helpers (Chunk, display_store, pg_save/pg_load)
docs/                # documents to ingest (add or swap in your own)
SAMPLE_QUESTIONS.md  # questions with expected sources/pages, to sanity-check your work
docker-compose.yml   # Postgres + pgvector, ready to run
requirements.txt     # candidate adds dependencies here
```

## The task

Candidate builds:

1. `ingest.py`: parse, chunk, embed and store the documents. Use a local
   model to embed.
2. `query.py`: take a question, embed it, run a similarity search and print
   the top-k chunks with source and page.
3. A short `NOTES.md` covering chunking rationale, tradeoffs and what they'd
   improve.

**Storage is the candidate's choice:** keep the vectors in memory, or store
them in pgvector (see below). Everything else is the same either way.

If you keep vectors in memory, they don't survive between processes, so
`query.py` must load or ingest the documents itself (or share code with
`ingest.py`) rather than expect `ingest.py`'s results to still be around.

`screen.py` is an optional starting point: its `TODO(candidate)` functions
(`load_documents`, `chunk_text`, `embed_texts`, `ingest`) outline the same
pipeline, and `display_store` prints the stored chunks with their embedding
summary and metadata. Use it, adapt it, or replace it.

Use `SAMPLE_QUESTIONS.md` to check that `query.py` returns the expected
source and page for each question.

## Database (optional: pgvector storage)

Postgres 16 with pgvector is provided so you don't spend time on setup:

```
docker compose up -d --wait
```

Connection string: `postgresql://postgres:postgres@localhost:5432/screen`
(the `vector` extension is already enabled). Reset with `docker compose down -v`.

Storage is the candidate's choice. By default everything stays in memory
(`python screen.py`). To also persist to pgvector and display the rows read
back from the database:

```
pip install -r requirements.txt
python screen.py --store postgres     # override the URL with DATABASE_URL
```

`pg_save` / `pg_load` in `screen.py` are provided; `ingest` still fills `STORE`.
