# pruefungsordnung-rag

A German RAG (retrieval-augmented generation) assistant for the **public** exam regulations
(Prüfungsordnungen, Modulhandbücher) of Universität Koblenz. Students ask questions in German
("Wie oft darf ich eine Prüfung wiederholen?") and get an answer with **§ and page citations**.

Status: early. Stage 1 (PDF parsing) works and is tested. Retrieval and the API come next.

## Pipeline

```
PDF ──► parsing (PyMuPDF) ──► chunking ──► embeddings + pgvector ──► retrieval ──► LLM answer + § citations
        ✅ today              next        planned                  planned        planned
```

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

## Data

Only publicly available regulation PDFs from uni-koblenz.de are used. PDFs are not committed;
a source list with URLs will be added with the download script.

## Known limitations

- Reading order follows the PDF content stream; two-column layouts and tables are not re-ordered.
- No OCR: scanned pages are only flagged (`needs_ocr`), not read.
- Heading detection is heuristic; unusual typography may need new rules in `patterns.py`.

## TODO

- [ ] Project scaffold from the plan's previous step: FastAPI app, docker-compose with
      Postgres + pgvector, GitHub Actions CI (ruff + mypy + pytest).
- [ ] Download script + `data/sources.md` with 5–10 public Uni Koblenz PO/MHB PDF URLs, then
      run the parser on them and tune heuristics (real-PDF smoke test).
- [ ] Chunking: fixed-size vs. by § section, with overlap.
- [ ] Choose a license (note: PyMuPDF is AGPL-3.0).
