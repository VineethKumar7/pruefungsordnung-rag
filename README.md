# pruefungsordnung-rag

A German RAG (retrieval-augmented generation) assistant for the **public** exam regulations
(Prüfungsordnungen, Modulhandbücher) of Universität Koblenz. Students ask questions in German
("Wie oft darf ich eine Prüfung wiederholen?") and get an answer with **§ and page citations**.

[![CI](https://github.com/VineethKumar7/pruefungsordnung-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/VineethKumar7/pruefungsordnung-rag/actions/workflows/ci.yml)

Status: early. Stage 1 (PDF parsing), stage 2 (chunking) and stage 3 (local embeddings into a
pgvector HNSW index, with an ingestion CLI) work and are tested. A FastAPI scaffold
(health/readiness), Postgres + pgvector via docker-compose, CI and a pinned source list of 8
public PDFs are in place. The `/ask` endpoint (retrieval + LLM answer) comes next.

## Pipeline

```
PDF ──► parsing (PyMuPDF) ──► chunking ──► embeddings + pgvector ──► retrieval ──► LLM answer + § citations
        ✅ done               ✅ done     ✅ done                search ✅      next
```

## Quickstart

```bash
uv venv --python 3.11 && uv pip install -e ".[dev]"   # or: python -m venv .venv && pip install -e ".[dev]"
cp .env.example .env                                   # dev-only credentials, never real secrets
docker compose up -d --build                           # Postgres 16 + pgvector, then the API
curl localhost:8000/health                             # liveness: {"status":"ok","version":"0.1.0"}
curl localhost:8000/ready                              # readiness: 200 with pgvector version, or 503
```

Without Docker for the API: `docker compose up -d db` and then
`uvicorn --factory po_rag.api.app:create_app --reload`. OpenAPI docs are at `/docs`.

`/health` never touches the database (a restart loop must not depend on Postgres); `/ready`
checks the connection and that the `vector` extension exists (created by
`db/init/001_extensions.sql` on the first start of an empty volume).

## Project layout

```
src/po_rag/
  api/app.py      FastAPI app factory: /health, /ready
  config.py       settings from PO_RAG_* environment variables
  db.py           Postgres + pgvector readiness check (psycopg 3)
  sources.py      source list loader + idempotent, hash-checked PDF downloader
  parsing/        stage 1: PDF -> pages, § headings, metadata
  chunking/       stage 2: fixed-size vs. by-§ chunks
  embedding/      stage 3: local multilingual embedder (e5) + hashing stand-in for tests
  vector_store.py chunks table, HNSW index, idempotent upserts, top-k cosine search
  ingest.py       CLI: PDF -> parse -> chunk -> embed -> pgvector (python -m po_rag.ingest)
db/init/          SQL run by the Postgres image on first start
data/sources.csv  public PDF URLs with pinned SHA-256
tests/            pytest (integration tests need PO_RAG_TEST_DATABASE_URL)
```

## CI

GitHub Actions (`.github/workflows/ci.yml`) runs `ruff check`, `ruff format --check`,
`mypy src tests` and `pytest` on Python 3.11, with a `pgvector/pgvector:pg16` service container so
the integration test (`-m integration`) runs against a real database. Locally it is skipped unless
`PO_RAG_TEST_DATABASE_URL` is set.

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

## TODO

- [x] Project scaffold: FastAPI app, docker-compose with Postgres + pgvector, GitHub Actions CI
      (ruff + mypy + pytest, integration test against a pgvector service container).
- [x] Download script + source list with 8 public Uni Koblenz PO/MHB PDFs (`data/sources.csv`,
      CSV instead of the planned `sources.md` so the downloader can read it and pin hashes).
- [ ] Decide how to handle Änderungsordnungen (amendments): parse numbered changes or prefer
      the consolidated "Lesefassung" and drop the amendment from the index.
- [x] Persist chunks + embeddings in pgvector: `chunks` table + HNSW index, created by
      `ensure_schema()` because the dimension depends on the model; ingestion CLI.
- [ ] Measure retrieval (hit@k on the golden set, day 12+) for e5-small vs. e5-base / bge-m3
      and fixed vs. section chunks before picking the final model.
- [ ] Chunk text often starts with "§ n Titel" itself, so the context header repeats it; drop
      the header when the chunk already starts with it.
- [ ] Use the GPU when available (needs the CUDA torch wheel; today's run was CPU-only, 85 s).
- [ ] Re-run chunk stats on the real PDFs and replace the fixture numbers above.
- [ ] Chunking follow-ups: merge very short §§ with their neighbour, count model tokens
      (e5 tokenizer) instead of words. (Context header before embedding: done in stage 3.)
- [ ] Choose a license (note: PyMuPDF is AGPL-3.0).
