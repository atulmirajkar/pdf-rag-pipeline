# AI Backend Developer Screen

A small take-home / pairing exercise for backend AI engineer candidates.

## Running the solution

```
python3.12 -m venv .venv             # Python 3.12 or newer, tested on 3.12 and 3.14
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # installs the package from src/ as well
docker compose up -d --wait          # Postgres with pgvector
python ingest.py                     # convert, chunk, embed and store docs/ (a second run changes nothing)
python query.py "What is the maximum width of a Defender Series double-hung window?"
python query.py --store memory "..." # without the database: ingests docs/ in the process
python evaluate.py                   # hit rate, MRR, refusals and latency on the 30 questions of eval/golden_set.json
pytest                               # all tests; the Postgres ones skip when the database is down
```

The first run downloads about 650 MB of models and takes about a minute; later queries take about 4 s on CPU.
Other useful commands, such as `--help`, `--dump-chunks` and `--json`, and how to read a query result are in `NOTES.md`.

Or run the Python side in Docker too, with no local Python setup (a 2 GB image with CPU-only torch, built on the first run):

```
docker compose run --rm app python ingest.py
docker compose run --rm app python query.py "What is the maximum width of a Defender Series double-hung window?"
docker compose run --rm app python screen.py --store postgres
docker compose run --rm app pytest
```

`run` starts the database first, the models stay in a Docker volume between runs, and `docs/` is mounted from this folder.
Each query takes about 6 s this way, against about 4 s natively, because every `run` starts a new container that imports the libraries and loads the models again.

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
