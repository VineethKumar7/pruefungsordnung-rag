# pruefungsordnung-rag

A German RAG (retrieval-augmented generation) assistant for the **public** exam regulations
(Prüfungsordnungen, Modulhandbücher) of Universität Koblenz. Students ask questions in German
("Wie oft darf ich eine Prüfung wiederholen?") and get an answer with **§ and page citations**.

[![CI](https://github.com/VineethKumar7/pruefungsordnung-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/VineethKumar7/pruefungsordnung-rag/actions/workflows/ci.yml)

Status: early. Stage 1 (PDF parsing), stage 2 (chunking), stage 3 (local embeddings into a
pgvector HNSW index, with an ingestion CLI) and stage 4 (`POST /ask`: top-k retrieval, prompt
template, German answer with § citations via any OpenAI-compatible LLM), stage 5 (hybrid search
with a reranker, hit@5 0.62 -> 0.96 on 24 golden questions) and stage 6 (React chat UI with
clickable citations and a preview of the cited PDF page) work and are tested.
FastAPI (health/readiness/ask), Postgres + pgvector via docker-compose, CI and a pinned source
list of 8 public PDFs are in place. Next: grow the golden set to 50 questions and evaluate the
generated answers.

![Chat on the left, the cited PDF page on the right](docs/ui.png)

## Architecture

Two paths share one Postgres database: **ingestion** is a CLI that runs when documents change,
**answering** runs for every question.

**1. Ingestion:** from public PDFs to one searchable table

```mermaid
flowchart LR
    %% Started by hand: python -m po_rag.sources, then python -m po_rag.ingest.
    csv["sources.csv<br/>URL + SHA-256"] -->|"sources.py"| pdf[("PDFs")]
    %% parsing/ finds the page and § numbers that every citation uses later.
    pdf -->|"parsing/"| seg["Text per §<br/>and page"]
    seg -->|"chunking/"| chunk["One chunk<br/>per §"]
    %% embedding/ runs a local model; ingest.py writes one transaction per document.
    chunk -->|"embedding/"| vec["Vectors<br/>e5-small"]
    %% One table holds text, metadata, vectors and full-text data.
    vec -->|"ingest.py"| db[("Postgres<br/>+ pgvector")]
```

**2. Answering:** one question, from the browser and back

```mermaid
sequenceDiagram
    %% One participant per process, except the retriever, which runs inside the API process.
    participant UI as React UI
    participant API as FastAPI<br/>app.py, answer.py
    participant R as Retriever<br/>retrieval.py, rerank.py
    participant DB as Postgres<br/>+ pgvector
    participant LLM as LLM server<br/>default: Ollama

    UI->>API: POST /ask (question)
    API->>R: retrieve(question, k=5)
    R->>R: embed the question
    R->>DB: BM25 top 50, vector top 50
    DB-->>R: chunks with § and page
    R->>R: merge (RRF), rerank the best 20
    R-->>API: best 5 chunks
    %% With no chunks there is nothing to ground an answer on, so the LLM is skipped.
    alt no chunks found
        API-->>UI: fixed "not found" answer
    else chunks found
        API->>LLM: prompt with sources [1] to [5]
        LLM-->>API: German text with [n]
        API->>API: check [n], add § and page
        API-->>UI: answer parts + sources
    end
    %% Separate request, only when the reader wants to check a source.
    UI->>API: click on a citation: GET page image
    API-->>UI: PDF page as PNG
```

If the embedding model or the database is unavailable, `/ask` returns 503; if the LLM call fails,
502.

Three boundaries explain most of the code:

- **The LLM writes sentences, the server writes citations.** The model only returns source
  numbers like `[2]`. The § and page come from the parser metadata stored with the chunk, and
  numbers that do not exist are dropped. This proves that a cited § is real, not that the
  sentence about it is correct. That is why the UI shows the original page.
- **Ingestion and answering only meet in the database.** New or changed PDFs need no API restart,
  but both sides must use the same embedding model (`PO_RAG_EMBEDDING_MODEL`).
- **Models and database are behind small interfaces** (`Embedder`, `Reranker`, `Retriever`,
  `ChatModel`). Unit tests use fakes, so they need no GPU, API key or database.

The embedding model and the reranker run inside the API process. The LLM runs in its own server.
In Docker, the API image has no embedding model yet (see [TODO](#todo)), so for now the API runs
on the host to answer questions.

## Design decisions

The choices that shape the whole system. Details that belong to one stage are explained in that
stage's section below.

| Decision | Alternatives | Why | What it costs |
|---|---|---|---|
| **Postgres + pgvector** for everything | Qdrant, Weaviate, FAISS; Elasticsearch for BM25 | Text, metadata, vectors and keyword index live in one row, so one transaction updates a document. One service to run and back up | Fewer vector features than a dedicated store; BM25 had to be written in SQL |
| **One chunk per §** | Fixed-size windows | Every chunk has one clear citation, and a § is the unit students and examiners refer to | Uneven chunk sizes; relies on heuristics that find the § headings. Retrieval quality against fixed-size chunks is not measured yet |
| **Local embedding model** (`multilingual-e5-small`) | Hosted embedding API, larger e5 or bge-m3 | No key, no cost per call, runs on a CPU, and text to embed never leaves the machine | Torch makes the install large; a bigger model may be more accurate (not measured yet) |
| **Hybrid search + reranker** | Vector search only | hit@5 rises from 0.62 to 0.96 on 24 questions ([results](#results-before--after)) | About 1.8 s instead of 27 ms per retrieval on a laptop CPU |
| **OpenAI-compatible LLM client**, local by default | Provider-specific SDKs, LangChain or LlamaIndex | Ollama, OpenAI and Azure differ only in three env variables; the app needs one call, so a framework would mostly add code to understand | Provider-specific features are not used; a 7B local model writes weaker answers than large hosted ones may |
| **Citations added by the server** | Let the LLM write "§ 20, S. 14" | § and page numbers cannot be invented | The prompt needs numbered sources, and the reply has to be parsed |
| **Synchronous endpoints** | `async` everywhere, streaming | psycopg, the models and the LLM client are used in blocking mode; FastAPI runs such endpoints in a thread pool, so the code stays simple | The user waits for the full answer, and each open request holds a thread |
| **No chat memory** | Rewrite follow-up questions using the history | Each answer can be checked and evaluated on its own | "And for the Master?" does not work as a follow-up |

### What would change with 100x more documents

Today the index holds 423 § chunks from 8 PDFs. 100x would be about 42,000 chunks from 800 PDFs.
These are estimates from the current design, not load tests.

| Part | At 100x | What I would do |
|---|---|---|
| Vector search | Fine: 42,000 x 384 floats is about 65 MB of raw vectors | Keep pgvector, measure recall and tune `ef_search` |
| BM25 in SQL | First likely bottleneck: any matching word counts, so a common word pulls in a large share of all chunks for scoring | Precompute corpus statistics, or use a BM25 extension or search engine |
| Answer quality | The hardest part: hundreds of regulations contain a nearly identical "Wiederholung von Prüfungen" § | Store programme, degree and version as filters and ask the user for their programme |
| Ingestion | 85 s for 970 chunks (both strategies) on a CPU becomes about 2.4 hours for a first full run; later runs only embed changed chunks | Embed on a GPU, process documents in a job queue |
| Reranker and LLM | Unchanged per question: they always see 20 and 5 chunks | Nothing for more documents |

More **users** are a different problem from more documents. Then the reranker and the LLM become the
limit first: move them to their own GPU service, add a connection pool, stream answers, cache
repeated questions and add rate limits.

### What I would revisit first

- **Refusing** depends on the prompt: the LLM is told to say when the sources do not contain the
  answer. There is no check on the retrieval score yet, so a weak match still reaches the LLM.
- **Answer quality is not measured.** The evaluation covers retrieval only.
- **The default mode was chosen on the same 24 questions it is reported on.** A held-out set is
  needed before trusting the exact numbers.

## Quickstart

```bash
uv venv --python 3.11 && uv pip install -e ".[dev]"   # or: python -m venv .venv && pip install -e ".[dev]"
cp .env.example .env                                   # dev-only credentials, never real secrets
docker compose up -d --build                           # Postgres 16 + pgvector, then the API
curl localhost:8000/health                             # liveness: {"status":"ok","version":"0.1.0"}
curl localhost:8000/ready                              # readiness: 200 with pgvector version, or 503
```

This starts the UI on <http://localhost:8000>, but the image has no embedding model yet, so
questions return an error there (see TODO). To ask questions, run the API on the host as shown in
[Stage 6](#stage-6-react-ui).

Without Docker for the API: `docker compose up -d db` and then
`uvicorn --factory po_rag.api.app:create_app --reload`. OpenAPI docs are at `/docs`.

`/health` never touches the database (a restart loop must not depend on Postgres); `/ready`
checks the connection and that the `vector` extension exists (created by
`db/init/001_extensions.sql` on the first start of an empty volume).

## Project layout

```
src/po_rag/
  api/app.py      FastAPI app factory: /health, /ready, POST /ask, page images, serves the UI
  answer.py       stage 4: retrieve -> prompt -> LLM -> [n] markers split into text and § citation parts
  documents.py    stage 6: source titles, links and PDF page -> PNG for the preview
  llm.py          the one LLM client (OpenAI SDK, configurable base_url/model) + ChatModel protocol
  prompts/        answer_de.txt: system + user prompt template (German, cite as [n])
  config.py       settings from PO_RAG_* environment variables
  db.py           Postgres + pgvector readiness check (psycopg 3)
  sources.py      source list loader + idempotent, hash-checked PDF downloader
  parsing/        stage 1: PDF -> pages, § headings, metadata
  chunking/       stage 2: fixed-size vs. by-§ chunks
  embedding/      stage 3: local multilingual embedder (e5) + hashing stand-in for tests
  vector_store.py chunks table, HNSW + full-text index, idempotent upserts, cosine and BM25 search
  retrieval.py    stage 5: reciprocal rank fusion, hybrid retriever, choice of retrieval mode
  rerank.py       stage 5: local cross-encoder reranker
  eval.py         CLI: hit@k, MRR and latency per retrieval mode (python -m po_rag.eval)
  eval_analysis.py  pandas tables over saved runs, used by the notebook
  ingest.py       CLI: PDF -> parse -> chunk -> embed -> pgvector (python -m po_rag.ingest)
ui/               stage 6: React + TypeScript UI (Vite), tests next to the code
db/init/          SQL run by the Postgres image on first start
data/sources.csv  public PDF URLs with pinned SHA-256
data/golden/      golden questions with the expected document + § (JSONL)
eval/             committed evaluation results
notebooks/        eval_analysis.ipynb: error analysis of the evaluation runs
tests/            pytest (integration tests need PO_RAG_TEST_DATABASE_URL)
```

## CI

GitHub Actions (`.github/workflows/ci.yml`) runs `ruff check`, `ruff format --check`,
`mypy src tests` and `pytest` on Python 3.11, with a `pgvector/pgvector:pg16` service container so
the integration test (`-m integration`) runs against a real database. Locally it is skipped unless
`PO_RAG_TEST_DATABASE_URL` is set. A second job lints, tests and builds the UI on Node 22.

## Stage 1: PDF parsing with page and § metadata

`po_rag.parsing.parse_pdf(path)` returns a `ParsedDocument`:

- `pages`: one `ParsedPage` per PDF page: cleaned text, the §§ with text on that page
  (including a § that continues from the previous page), active headings (Teil/Abschnitt/Anlage),
  and a `needs_ocr` flag for pages without a text layer.
- `segments`: `Segment`s in reading order; each is the text of one § on one page, with
  `doc_id`, `page_number`, `section_number` ("3", "3a"), `section_title` and `heading`.
  This is the input for chunking: every chunk can cite "§ 3, S. 4" exactly.

How it works (`src/po_rag/parsing/pdf_parser.py`, rules in `patterns.py`):

1. Extract lines with font size, bold flag and position (`page.get_text("dict")`).
2. Remove page numbers and running headers/footers: lines in the top/bottom 8 % of the page
   that are bare page numbers or repeat (digits ignored) on at least half of the pages.
3. Estimate the body font size (size covering the most characters).
4. Walk all lines with a small state machine:
   - `§ n Titel` starts a section if it is bold/larger, or short, capitalised and not a sentence;
     references like `§ 4 Abs. 2 …` never do. A bare `§ 2` takes its title from the next line.
   - After `Inhaltsverzeichnis`, § lines are TOC entries until an entry repeats (body starts).
   - `Teil/Abschnitt/Kapitel n` sets the heading; `Anlage/Anhang` ends the §§.
5. Join lines into paragraphs, repairing hyphenated words (`Prü-` + `fung`) but keeping
   elliptical compounds (`Bachelor- und Masterstudiengänge`). Text is NFC-normalised.

### Usage

```bash
uv venv && uv pip install -e ".[dev]"        # or: python -m venv .venv && pip install -e ".[dev]"
python -m po_rag.parsing data/raw/*.pdf --out data/parsed   # one JSONL per PDF, one Segment per line
```

```python
from po_rag.parsing import parse_pdf

doc = parse_pdf("data/raw/po_informatik_bsc.pdf")
print(doc.title, doc.section_numbers())
for seg in doc.segments[:3]:
    print(seg.page_number, seg.section_number, seg.section_title, seg.text[:80])
```

### Tests

```bash
ruff check . && ruff format --check . && mypy src tests && pytest -q
```

The tests generate **two synthetic regulation PDFs** in `tests/conftest.py` (no binaries in git,
fully known content) that cover two layouts:

| Fixture | Covers |
|---|---|
| Bachelor PO (3 pages) | bold headings, table of contents, running header, "Seite n von m", bare `§ 2` + title line, § crossing a page break, `§ 3a`, wrapped `§ 4 Abs. 2` reference, hyphenation, annex |
| Master PO (3 pages) | headings by font size only (no bold), `Abschnitt II`, "- n -" footer, empty page (`needs_ocr`) with § continuing after it |

Put real public PDFs into `data/raw/` (gitignored) and `test_real_pdfs_smoke` also runs on them.

## Stage 2: chunking (fixed-size vs. by § section)

`po_rag.chunking` turns the parser's `Segment`s into `Chunk`s, the units that get embedded and
retrieved. Every chunk keeps `page_numbers`, `section_numbers`, `section_title` and `heading`,
plus a deterministic `chunk_id` (`<doc_id>:<strategy>:<index>`) for idempotent upserts later.
`chunk.citation()` gives `"§ 2, S. 1-2"`.

| Strategy | Function | Rule |
|---|---|---|
| fixed | `fixed_size_chunks(segments, size=200, overlap=40)` | sliding window of `size` words over the whole document, ignores §§ |
| section | `section_chunks(segments, max_tokens=300, overlap=40)` | one chunk per § (also across page breaks); only a § longer than `max_tokens` is split, with overlap, never across a § border. Text outside §§ (title page, each Anlage) is its own group |

Design notes:

- A "token" here is a **word** (`\S+` plus its trailing whitespace), so joining tokens gives back
  the original text including paragraph breaks. German subword tokenizers produce roughly
  1.3-2x more tokens than words; the defaults leave room under a 512-token embedding model.
- Both strategies share one tokenizer and one sliding-window function (`_windows`), so they
  differ only in how words are grouped. The window stops as soon as it reaches the end, so
  there is never a tail chunk that is only overlap. `overlap >= size` raises `ValueError`
  (it would otherwise loop forever).

### Stats

```bash
python -m po_rag.chunking data/raw/*.pdf --size 40 --overlap 8 [--out data/chunks]
```

prints this table (and with `--out` writes `<doc>.<strategy>.jsonl`). Numbers below are on the
two **synthetic fixture PDFs** from the tests (150 words, 10 section groups), because no real PDFs are
downloaded yet; with a 200-word window the fixtures are too small to compare, so a 40-word
window is shown:

| strategy | chunks | min | median | mean | max | multi-§ | multi-page | duplication |
|---|---|---|---|---|---|---|---|---|
| fixed (40/8) | 6 | 10 | 40 | 30.3 | 40 | 50% | 67% | 1.21 |
| section (max 40/8) | 10 | 4 | 11 | 15 | 36 | 0% | 20% | 1.00 |
| fixed (20/4) | 10 | 10 | 20 | 18.2 | 20 | 60% | 30% | 1.21 |
| section (max 20/4) | 12 | 4 | 11 | 13.2 | 20 | 0% | 17% | 1.05 |

How to read it: **multi-§** = share of chunks that mix two or more §§ (bad for citations and
for retrieval precision); **duplication** = indexed words / source words (overlap cost in
embeddings and storage). Fixed chunks have even lengths but half of them mix §§; section
chunks never mix §§ and only duplicate text when a long § must be split, but their length
varies (4-36 words). Section chunking is the default for this project; fixed-size stays as the
baseline for the retrieval eval (day 12+), which decides with recall numbers, not intuition.

## Stage 3: embeddings + pgvector (HNSW)

```bash
uv pip install --index-url https://download.pytorch.org/whl/cpu torch   # optional: CPU-only torch
uv pip install -e ".[embed]"                                             # sentence-transformers
docker compose up -d db
python -m po_rag.ingest data/raw/*.pdf                  # section chunks, e5-small, into pgvector
python -m po_rag.ingest --query "Wie oft darf ich eine Prüfung wiederholen?" -k 3
python -m po_rag.ingest data/raw/*.pdf --embedder hashing   # no model download (dry run)
```

Output on the 8 public PDFs (CPU, laptop):

```
po_fb4_lesefassung_2024 [section]: 114 chunks, 114 embedded, 0 unchanged, 0 deleted
...
8/8 PDF(s) ingested with intfloat/multilingual-e5-small (dim 384) in 85.0s   # both strategies, 970 chunks
8/8 PDF(s) ingested ... in 1.3s                                             # re-run: 0 embedded

0.878  po_fb4_lesefassung_2024: § 20, S. 14  § 20 Bestehen, Nicht-Bestehen, Wiederholung der ...
0.878  po_fb4_original: § 20, S. 13  § 20 Bestehen, Nicht-Bestehen, Wiederholung der ...
0.876  po_applied_physics_msc: § 18, S. 14-15  § 18 Wiederholung von Prüfungen und Abschlussarbeit ...
```

Design decisions:

- **Model: `intfloat/multilingual-e5-small`** (384 dims, 512 tokens), local via
  sentence-transformers: German is in its training data, it runs on CPU, no API key, and
  regulation text never leaves the machine. Set `PO_RAG_EMBEDDING_MODEL` or `--model` for
  `-base`/`-large` or `BAAI/bge-m3` (1024 dims). E5 needs `query: ` / `passage: ` prefixes;
  `profile_for()` adds them per model.
- **Normalised vectors + cosine distance.** Vectors have length 1, so cosine similarity equals
  the dot product; the index uses `vector_cosine_ops` and search orders by `<=>`.
- **HNSW index** (`m=16, ef_construction=64`, pgvector defaults written out). Chosen over IVFFlat
  because it needs no training step on existing data (IVFFlat builds its lists from the rows
  present at index time, bad for an index that starts empty) and has better recall/latency;
  the cost is slower builds and more memory, irrelevant at ~1k chunks. At this size an exact
  scan would also be fast; the index is there so the design scales and to learn its knobs.
- **Filtered search:** `search()` filters by chunking strategy. HNSW filters *after* the graph
  search, so a filter can return fewer than k rows; `hnsw.iterative_scan = relaxed_order`
  (pgvector >= 0.8) keeps scanning, and results are re-sorted in Python.
- **Schema from Python, not `db/init`:** the column type `vector(384)` depends on the model.
  `ensure_schema()` refuses to write a different dimension into an existing table; switching
  models needs `--reset` (all vectors must be recomputed anyway).
- **Idempotent ingestion:** `chunk_id` is deterministic, rows are upserted (`ON CONFLICT`),
  chunks that disappeared are deleted, and a `content_hash = sha256(model + embedded text)`
  skips chunks whose vector is still valid. One transaction per document, so a crash never
  leaves half a document.
- **Context header:** the embedded text is `"<heading> - § n Titel\n<chunk>"`, so the second
  half of a split § still carries its topic; the stored `text` stays the original chunk.
- **Tests without a model:** `HashingEmbedder` (hashed words + character trigrams, unit length)
  implements the same `Embedder` protocol, so unit tests and CI never download torch or the
  model. The integration tests (`tests/test_vector_store_integration.py`) run against the
  pgvector service in CI and **drop the `chunks` table**: point `PO_RAG_TEST_DATABASE_URL` at a
  throwaway database.

## Stage 4: `POST /ask` (retrieve -> prompt -> answer with § citations)

```bash
ollama pull qwen2.5:7b-instruct                 # default LLM: local, no API key
uvicorn --factory po_rag.api.app:create_app      # needs the [embed] extra and an ingested index
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "Wie oft darf ich eine Prüfung wiederholen?", "k": 5}'
```

Response (shortened; real run on the 8 PDFs, qwen2.5:7b-instruct on an RTX 3060 laptop GPU,
~4 s per question once the models are loaded; the first request also loads them):

```json
{
  "answer": "Du darfst eine Prüfung höchstens zweimal wiederholen. [...] [po_fb4_lesefassung_2024: § 20, S. 14][po_fb4_original: § 20, S. 13] ...",
  "parts": [{"text": "Du darfst [...] wiederholen. ", "source": null},
            {"text": "[po_fb4_lesefassung_2024: § 20, S. 14]", "source": 1}, ...],
  "sources": [{"number": 1, "citation": "po_fb4_lesefassung_2024: § 20, S. 14", "score": 0.8782,
               "doc_title": "Gemeinsame Prüfungsordnung ...", "pdf_url": "https://www.uni-koblenz.de/...",
               "cited": true, "doc_id": "...", "section_numbers": ["20"], "page_numbers": [14], "text": "..."}],
  "model": "qwen2.5:7b-instruct"
}
```

How it works (`src/po_rag/answer.py`):

1. **Retrieve:** the best k `section` chunks from hybrid search + reranker (stage 5; the example
   above is from before stage 5, with vector search only). k comes from the request or `PO_RAG_TOP_K` (5).
2. **Prompt:** `src/po_rag/prompts/answer_de.txt` holds the system and user messages
   (`=== system ===` / `=== user ===`, `$context` / `$question`). Context = numbered sources
   `[n] doc: § x, S. y (Titel)` + chunk text. The prompt says: German only, only these
   sources, cite every claim as `[n]`, fixed sentence if the sources do not answer it.
3. **Cite:** the model writes only `[n]`; the server replaces it with `[doc: § x, S. y]` from
   the parser metadata. So § and page numbers can not be hallucinated, and invented source
   numbers (`[7]` with 5 sources) are dropped. `sources[].cited` shows which chunks were used.
4. **Abstain:** no hits -> fixed German answer without an LLM call. If the model abstains but
   still appends citations (seen with qwen2.5:7b), the citations are removed.

Errors: 422 invalid input (question 3-1000 chars, k 1-20), 503 if the embedder or database is
unavailable, 502 if the LLM call fails. Error texts never contain keys.

Tests (`tests/test_answer.py`, `tests/test_llm.py`, `tests/test_api.py`) use a fake retriever,
a fake LLM and a **mocked OpenAI SDK client** (`unittest.mock.MagicMock` in place of
`OpenAI()`), so CI needs no model, database or API key.

### Switching LLM provider

All LLM calls go through `po_rag.llm.LLMClient`, which uses the official `openai` SDK with a
configurable `base_url` and `model`. Any OpenAI-compatible API works; switching is only env
vars (in `.env`, which is gitignored, never in the repo):

```bash
# Local (default): Ollama. Same pattern for vLLM (:8000/v1) or llama.cpp server (:8080/v1).
PO_RAG_LLM_BASE_URL=http://localhost:11434/v1
PO_RAG_LLM_MODEL=qwen2.5:7b-instruct
PO_RAG_LLM_API_KEY=                      # empty: a placeholder key is sent, local servers ignore it

# OpenAI
PO_RAG_LLM_BASE_URL=https://api.openai.com/v1
PO_RAG_LLM_MODEL=gpt-4o-mini
PO_RAG_LLM_API_KEY=sk-...

# Azure OpenAI (v1 API: plain OpenAI client, no api-version parameter needed)
PO_RAG_LLM_BASE_URL=https://<your-resource>.openai.azure.com/openai/v1/
PO_RAG_LLM_MODEL=<your-deployment-name>  # Azure routes by deployment name, not model name
PO_RAG_LLM_API_KEY=<azure-key>

# Optional for all providers
PO_RAG_LLM_TIMEOUT_S=60                  # per request; the SDK retries 429/5xx twice
PO_RAG_LLM_TEMPERATURE=0                 # empty = not sent (some reasoning models reject it)
```

Design choices: one small class instead of a framework (LangChain etc.), because the app needs
exactly one call (`chat.completions.create`) and every line should be explainable; the rest of
the code depends on the `ChatModel` protocol, so tests and future providers plug in without
touching `answer.py`. The default is local because the regulations and questions then never
leave the machine and nobody needs a paid key to run the project. In docker-compose the API
container reaches the host's Ollama via `host.docker.internal` (Ollama must then listen on more
than 127.0.0.1, e.g. `OLLAMA_HOST=0.0.0.0`; firewall it).

## Stage 5: hybrid search + reranker

```
question ─┬─► BM25 top-50 (Postgres full-text) ─┐
          └─► vector top-50 (e5 + HNSW) ────────┴─► RRF merge ─► cross-encoder on the best 20 ─► top-k
```

| `PO_RAG_RETRIEVAL_MODE` | What runs |
|---|---|
| `bm25` | keyword search only, no model needed |
| `vector` | stage 3 search only (the behaviour before this stage) |
| `hybrid` | both searches merged with reciprocal rank fusion |
| `hybrid_rerank` (default) | `hybrid`, then a cross-encoder re-scores the best 20 |

**Upgrading an existing index:** run `python -m po_rag.ingest data/raw/*.pdf` once. It adds the
full-text column in place without re-embedding; until then `/ask` returns 503.

### Results: before / after

```bash
python -m po_rag.eval --repeats 3 --out eval/retrieval_2026-12-22.json
```

24 questions from `data/golden/questions.jsonl`, 423 section chunks from the 8 public PDFs, top 10
retrieved. A question is a hit if a chunk has an expected document **and** §.

| Mode | hit@1 | hit@3 | hit@5 | MRR@10 | p50 ms | p95 ms | better / worse vs. vector |
|---|---|---|---|---|---|---|---|
| bm25 | 0.21 | 0.50 | 0.50 | 0.37 | 17 | 23 | 7 / 14 |
| **vector (before)** | 0.33 | 0.58 | 0.62 | 0.48 | 27 | 30 | - |
| hybrid | **0.50** | 0.67 | 0.75 | 0.60 | 39 | 45 | 10 / 5 |
| **hybrid_rerank (after)** | 0.38 | **0.83** | **0.96** | **0.61** | 1763 | 1941 | 12 / 4 |

Latency is retrieval only (query embedding, new database connection, searches, reranker) on a
laptop **CPU**, 3 runs per question, models already loaded. Ranks per question are in the JSON.

How to read it:

- **The right § reaches the prompt more often:** hit@5 goes from 15 to 23 of 24 questions. That
  is the number that matters most here, because `/ask` puts the top 5 chunks into the prompt.
- **BM25 alone is the weakest mode but still helps the merge.** It finds exact terms the
  embedding blurs, and fails when the question uses other words than the regulation.
- **The reranker is not better everywhere.** Plain `hybrid` has the better hit@1 (12 vs. 9
  questions), and the reranker takes about 45x as long. It is the default because the LLM reads all
  5 chunks and needs seconds itself; use `hybrid` when latency or a 470 MB model matters more.
- **Treat this as a direction, not a precise score.** With 24 questions, one question is worth 4
  points. The default mode was chosen on these same questions, so its numbers are optimistic. The
  constants (k1, b, RRF k, 50, 20) are standard or up-front values and were not tuned on this set.
- **No LLM was involved:** this measures retrieval, not whether the final answers are correct.

### Error analysis (notebook)

[`notebooks/eval_analysis.ipynb`](notebooks/eval_analysis.ipynb) reads the saved run with pandas and
shows the errors per question, hits by question type, latency and the before/after plot. It needs no
database or model. The table is written by the notebook, and a test fails if it is out of date.

<!-- eval-summary:start -->
| Question type | n | hit@5 before (`vector`) | hit@5 after (`hybrid_rerank`) | rank better / worse |
|---|---|---|---|---|
| thesis | 9 | 5 of 9 | 9 of 9 | 5 / 1 |
| exam_format | 3 | 1 of 3 | 3 of 3 | 2 / 0 |
| repeat | 3 | 2 of 3 | 2 of 3 | 2 / 0 |
| deregistration | 2 | 2 of 2 | 2 of 2 | 0 / 2 |
| duration | 2 | 2 of 2 | 2 of 2 | 0 / 1 |
| grading | 2 | 1 of 2 | 2 of 2 | 1 / 0 |
| credits | 1 | 0 of 1 | 1 of 1 | 1 / 0 |
| deadlines | 1 | 1 of 1 | 1 of 1 | 1 / 0 |
| recognition | 1 | 1 of 1 | 1 of 1 | 0 / 0 |
| **all** | 24 | 15 of 24 | 23 of 24 | 12 / 4 |
<!-- eval-summary:end -->

![Rank of the first correct chunk per question, before and after](docs/eval_before_after.png)

- **8 questions entered the top 5 and none dropped out.** Only q024 is still missed (rank 6).
- **Vector search found the right regulation but the wrong § in all 9 misses.** The hard part is
  telling similar §§ of one regulation apart, not finding the document.
- **The reranker moves correct chunks away from rank 1.** Of the 12 questions `hybrid` has at rank 1,
  it demotes 6 and promotes 3 others. All 6 stay in the top 5.
- **Do not compare the types with each other:** 6 of 9 types have only 1 or 2 questions.
- **One run only** (2026-12-22). Answer quality and refusals have no saved run yet (see TODO).

```bash
uv pip install -e ".[analysis]" jupyterlab && jupyter lab notebooks/eval_analysis.ipynb
```

### Design decisions

- **BM25 written in SQL** (`BM25_SQL` in `vector_store.py`). Postgres' own `ts_rank` has no IDF, so
  a common word like "Prüfung" would count as much as a rare one like "Kolloquium". The `german`
  text search config does stemming and stop words, a GIN index finds the matching rows, and the
  query computes BM25 (k1 = 1.2, b = 0.75). No extension or separate search engine is needed.
- **Generated column:** `tsv` is computed by Postgres from heading, title and text, so it cannot
  get out of sync with the chunk.
- **OR, not AND:** a chunk matches if it contains any question word. A full question almost never
  has all its words in one §; BM25 ranks chunks with more and rarer matches higher.
- **RRF** (`score = Σ 1 / (60 + rank)`) uses ranks only. BM25 scores are unbounded and cosine
  scores sit close together, so adding them would need a normalisation that has to be tuned.
- **Cross-encoder** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (multilingual including German,
  Apache-2.0, local). It reads question and chunk together, which is more precise than comparing
  two separate vectors, but nothing can be precomputed. So it only sees 20 candidates.
- **`score` in `/ask`** depends on the mode (BM25, cosine, RRF or reranker score). Compare scores
  within one response only.

Tests use fake searches and a fake cross-encoder; the integration tests compare the SQL with BM25
written out in Python and check the in-place upgrade of an old table.

## Stage 6: React UI

Chat on the left; a click on a citation opens the cited PDF page next to it, so the reader can
check the answer against the original.

```bash
python -m po_rag.sources                          # PDFs into data/raw (needed for the preview)
python -m po_rag.ingest data/raw/*.pdf            # build the index (needs the [embed] extra)
(cd ui && npm ci && npm run build)                # Node >= 20.19; writes ui/dist
uvicorn --factory po_rag.api.app:create_app       # UI + API on http://localhost:8000
```

For UI work, run `npm run dev` in `ui/` next to the API: Vite reloads on save and forwards
`/ask` and `/documents` to port 8000. Checks: `npm run lint`, `npm test`, `npm run build`.

Design decisions:

- **The API returns `parts`, the UI does not parse text.** `/ask` cuts the answer into text and
  citation parts, each citation with its source number. A regex in the browser would be a second,
  fragile copy of the citation format. `answer` stays as the joined text for other clients.
- **The preview is an image rendered by the server** (`GET /documents/{doc_id}/pages/{n}`,
  PyMuPDF, PNG). PDF.js would add a large dependency, and the university site may not
  allow embedding. The cost: text in the image cannot be selected, so the panel also shows the
  retrieved text and links to the official PDF at that page.
- **`doc_id` is looked up in `data/sources.csv`**, never used directly as a path, so
  `../something` cannot read other files.
- **One origin.** FastAPI serves the built UI, so there is no CORS setup and no second server.
- **LLM output is rendered as text, never as HTML.** An answer without any citation gets a
  visible warning.
- **No chat memory.** Every question is answered on its own; the page says so.

## Data

Only publicly available regulation PDFs from uni-koblenz.de are used. PDFs are not committed;
`data/sources.csv` lists them (doc_id, kind, title, program, URL, landing page, SHA-256):
5 Prüfungsordnungen / Änderungsordnungen (FB 4 Informatik, Computational Social Science,
Applied Physics, MBA) and 2 Modulhandbücher, 8 files in total.

```bash
python -m po_rag.sources            # downloads into data/raw/, skips files already present
python -m po_rag.sources --force    # re-download everything
```

The downloader only accepts `https://*.uni-koblenz.de` URLs, checks the `%PDF-` header, caps
files at 50 MB, writes atomically (`.part` then rename) and compares the SHA-256 with the pinned
value. A mismatch is reported as `changed` (exit code 1): the university replaced the file, so
the hash and any derived numbers should be reviewed before updating the pin.

Parser check on these files: all 5 regular POs yield their §§ (22–40 each); the two
Modulhandbücher have no §§ (expected, they are module tables); the Änderungsordnung
`aeo4_fb4_2024` yields only one §, because an amendment order is structured as "Artikel 1, 2, …" with
numbered changes to the base PO, not as § headings.

## Known limitations

- Reading order follows the PDF content stream; two-column layouts and tables are not re-ordered.
- No OCR: scanned pages are only flagged (`needs_ocr`), not read.
- Heading detection is heuristic; unusual typography may need new rules in `patterns.py`.
- The German stemmer does not split compounds: "Wiederholungsprüfung" does not match "Prüfung" in
  BM25. The vector search has to cover such cases.
- The programme name is not searchable unless the chunk text mentions it, so similar §§ of different
  programmes compete with each other.
- The reranker cuts question + chunk at 512 model tokens; the end of a long chunk is not read.

## TODO

- [x] Project scaffold: FastAPI app, docker-compose with Postgres + pgvector, GitHub Actions CI
      (ruff + mypy + pytest, integration test against a pgvector service container).
- [x] Download script + source list with 8 public Uni Koblenz PO/MHB PDFs (`data/sources.csv`,
      CSV instead of the planned `sources.md` so the downloader can read it and pin hashes).
- [ ] Decide how to handle Änderungsordnungen (amendments): parse numbered changes or prefer
      the consolidated "Lesefassung" and drop the amendment from the index.
- [x] Persist chunks + embeddings in pgvector: `chunks` table + HNSW index, created by
      `ensure_schema()` because the dimension depends on the model; ingestion CLI.
- [x] Hybrid search (BM25 + vector, RRF), cross-encoder reranker, retrieval eval with before/after table.
- [x] Error analysis notebook over the saved retrieval run.
- [ ] Add the answer and refusal runs to the notebook once they exist.
- [ ] Cache embeddings and answers (invalidate the answers when the index changes).
- [ ] Golden set: 24 of the planned 50 questions; add a held-out part for choosing settings.
- [ ] Evaluate answers: faithfulness, citation accuracy and cost per question.
- [ ] Measure retrieval (hit@k on the golden set) for e5-small vs. e5-base / bge-m3
      and fixed vs. section chunks before picking the final model.
- [ ] Chunk text often starts with "§ n Titel" itself, so the context header repeats it; drop
      the header when the chunk already starts with it.
- [ ] Use the GPU when available (needs the CUDA torch wheel; today's run was CPU-only, 85 s).
- [ ] Re-run chunk stats on the real PDFs and replace the fixture numbers above.
- [ ] Chunking follow-ups: merge very short §§ with their neighbour, count model tokens
      (e5 tokenizer) instead of words. (Context header before embedding: done in stage 3.)
- [x] `POST /ask`: top-k retrieval, prompt template file, German answer with § citations,
      one OpenAI-SDK client with configurable base_url/model, mocked-client tests.
- [x] React UI: chat, clickable § citations, source page preview.
- [ ] UI: highlight the cited § on the page image; browser test (Playwright) in CI.
- [ ] The Docker image installs without the `[embed]` extra, so `/ask` in the container
      returns 503 until the image gets the embedding model (CPU torch, ~1 GB) or a separate
      embedding service (e.g. Ollama `/v1/embeddings`).
- [ ] Retrieval returns near-duplicate chunks from the original PO and its "Lesefassung";
      deduplicate (or prefer the Lesefassung) so k=5 covers more distinct §§.
- [ ] Use a connection pool (psycopg_pool) in `PgVectorRetriever` instead of one connection
      per request; stream the answer (SSE) for slow local models.
- [x] Architecture diagrams and design decisions.
- [ ] Refuse when the best retrieval score is too low, and measure it with unanswerable questions.
- [ ] Filter by programme and version, so similar §§ of other programmes do not compete.
- [ ] Choose a license (note: PyMuPDF is AGPL-3.0).
