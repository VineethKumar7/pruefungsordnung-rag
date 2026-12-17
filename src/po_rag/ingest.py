# Ingestion job and CLI: PDF -> parse -> chunk -> embed -> pgvector, in one command.
# This is the top of the offline pipeline: it wires stage 1 (po_rag.parsing), stage 2
# (po_rag.chunking), stage 3 (po_rag.embedding) and the vector store (po_rag.vector_store).
# The online side (/ask, day 11) only reads what this job wrote.
#
#   python -m po_rag.ingest data/raw/*.pdf                    # real model, section chunks
#   python -m po_rag.ingest data/raw/*.pdf --embedder hashing # no model download (dry run)
#   python -m po_rag.ingest --query "Wie oft darf ich eine Prüfung wiederholen?"
#
# Re-running is cheap: chunks whose text + model did not change are not embedded again.

from __future__ import annotations  # Modern type hints.

import argparse  # Standard-library CLI parsing.
import sys  # stderr and exit codes.
import time  # Wall-clock timing for the summary line.
from collections.abc import Sequence  # Abstract input types.
from dataclasses import dataclass  # Report record.
from pathlib import Path  # File system paths.
from typing import get_args  # Allowed strategy names from the Strategy Literal.

import psycopg  # PostgreSQL driver.

from po_rag.chunking import Chunk, Strategy, chunk_document  # Stage 2.
from po_rag.chunking.chunker import (  # Chunking defaults.
    DEFAULT_MAX_SECTION,
    DEFAULT_OVERLAP,
    DEFAULT_SIZE,
)
from po_rag.config import load_settings  # PO_RAG_DATABASE_URL, PO_RAG_EMBEDDING_MODEL.
from po_rag.embedding import Embedder, make_embedder, passage_text  # Stage 3.
from po_rag.parsing.pdf_parser import parse_pdf  # Stage 1.
from po_rag.vector_store import (  # Storage.
    content_hash,
    ensure_schema,
    search,
    stored_hashes,
    upsert_document,
)


@dataclass(frozen=True)
class IngestReport:
    """Per-document result printed by the CLI.

    Fields: doc_id, strategy, chunks (total), embedded / unchanged / deleted counts
    (see vector_store.UpsertResult).
    """

    doc_id: str
    strategy: str
    chunks: int
    embedded: int
    unchanged: int
    deleted: int


def plan_embedding(
    chunks: Sequence[Chunk], model_name: str, existing: dict[str, str]
) -> tuple[list[str], list[str], list[int]]:
    """Decide which chunks need a new vector (pure function, unit-tested without a DB).

    Inputs: chunks, model name, stored chunk_id -> content_hash map.
    Output: (texts to embed for every chunk, hashes for every chunk, indexes of chunks that
    must be embedded because they are new or their hash changed).
    Why: embedding is the slow, costly step; skipping unchanged chunks makes re-runs fast.
    """
    texts = [passage_text(c) for c in chunks]  # Context header + chunk text.
    hashes = [content_hash(model_name, t) for t in texts]  # Fingerprint per chunk.
    todo = [i for i, c in enumerate(chunks) if existing.get(c.chunk_id) != hashes[i]]  # Changed.
    return texts, hashes, todo


def ingest_chunks(
    conn: psycopg.Connection,
    doc_id: str,
    strategy: str,
    chunks: Sequence[Chunk],
    embedder: Embedder,
) -> IngestReport:
    """Embed the changed chunks of one document and upsert them (one transaction per document).

    Inputs: open connection (schema already ensured), document id, strategy, its chunks, embedder.
    Output: IngestReport. What can go wrong: ValueError if a chunk belongs to another doc or
    strategy than the arguments; model or DB errors propagate to the caller, which
    reports them per file; the document's previous rows stay intact (transaction rollback).
    """
    # Guard: rows are written with each chunk's own doc_id/strategy, but the hash lookup and
    # the stale-row DELETE use the arguments. A mismatch would re-embed everything every run
    # and could delete the wrong document's rows, so refuse it.
    if any(c.doc_id != doc_id or c.strategy != strategy for c in chunks):
        raise ValueError(f"chunks do not all belong to {doc_id!r} / {strategy!r}")
    existing = stored_hashes(conn, doc_id, strategy)  # What is already in the table.
    texts, hashes, todo = plan_embedding(chunks, embedder.model_name, existing)
    new_vectors = embedder.embed_passages([texts[i] for i in todo])  # Only the changed ones.
    vectors = {chunks[i].chunk_id: v for i, v in zip(todo, new_vectors, strict=True)}
    result = upsert_document(
        conn, doc_id, strategy, chunks, hashes, vectors, embedder.model_name
    )  # Insert/update + delete stale rows.
    return IngestReport(
        doc_id=doc_id,
        strategy=strategy,
        chunks=len(chunks),
        embedded=result.embedded,
        unchanged=result.unchanged,
        deleted=result.deleted,
    )


def chunk_size(strategy: str, size: int | None) -> int:
    """Resolve the chunk size: explicit --size wins, else the strategy's own default.

    Why: "fixed" means window size (200 words), "section" means the longest § kept whole
    (300 words); one shared default would silently change one of them.
    """
    if size is not None:
        return size
    return DEFAULT_SIZE if strategy == "fixed" else DEFAULT_MAX_SECTION


def build_arg_parser() -> argparse.ArgumentParser:
    """Define the CLI options (separate function so tests can inspect/parse arguments)."""
    settings = load_settings()  # Env-based defaults (database URL, model name).
    p = argparse.ArgumentParser(
        prog="python -m po_rag.ingest", description="Embed regulation PDFs into pgvector."
    )
    p.add_argument("pdfs", nargs="*", type=Path, help="PDF files to ingest")
    p.add_argument(
        "--strategy",
        choices=[*get_args(Strategy), "both"],
        default="section",  # Section chunks are the project default (see README stage 2).
        help="chunking strategy to index (default: section)",
    )
    p.add_argument(
        "--size",
        type=int,
        default=None,  # None = per-strategy default, resolved by chunk_size().
        help=f"chunk size in words (default: {DEFAULT_SIZE} fixed, {DEFAULT_MAX_SECTION} section)",
    )
    p.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="overlap in words")
    p.add_argument(
        "--embedder",
        choices=["model", "hashing"],
        default="model",
        help="'model' = local sentence-transformers model; 'hashing' = no-download test stand-in",
    )
    p.add_argument("--model", default=settings.embedding_model, help="Hugging Face model id")
    p.add_argument("--device", default=None, help="cpu / cuda (default: auto)")
    p.add_argument("--database-url", default=settings.database_url, help="libpq URL")
    p.add_argument("--reset", action="store_true", help="drop and rebuild the chunks table")
    p.add_argument("--query", default=None, help="after ingesting, run one search and print hits")
    p.add_argument("-k", type=int, default=5, help="number of hits for --query")
    return p


def main(argv: list[str] | None = None) -> int:
    """Run the ingestion (and optionally one test query). Returns the process exit code.

    Input: argv (None = sys.argv) so tests can call main([...]).
    Output: 0 if every PDF was ingested, 1 if any failed, 2 for setup errors (DB, model, args).
    What can go wrong: unreachable DB or a dimension mismatch stop the run before any PDF is
    processed; a broken PDF is reported and skipped so one bad file does not block the batch.
    """
    args = build_arg_parser().parse_args(argv)  # Read CLI arguments.
    if not args.pdfs and args.query is None:
        print("nothing to do: pass PDFs and/or --query", file=sys.stderr)
        return 2
    strategies: list[str] = list(get_args(Strategy)) if args.strategy == "both" else [args.strategy]
    try:
        embedder = make_embedder(args.embedder, args.model, args.device)  # Loads the model once.
        conn = psycopg.connect(args.database_url)  # One connection for the whole run.
    except (ImportError, ValueError, psycopg.Error) as exc:  # Never print the URL (password).
        print(f"ERROR: setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    failures = 0  # PDFs that could not be ingested.
    with conn:  # Closes the connection at the end.
        try:
            ensure_schema(conn, embedder.dim, reset=args.reset)  # Table + HNSW index.
        except ValueError as exc:  # Dimension mismatch with an existing table.
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        start = time.perf_counter()  # Time only the ingestion, not the model load.
        for pdf in args.pdfs:
            try:
                doc = parse_pdf(pdf)  # Stage 1.
                for strategy in strategies:
                    chunks = chunk_document(  # Stage 2.
                        doc.segments,
                        strategy,  # type: ignore[arg-type]  # Validated by argparse choices.
                        size=chunk_size(strategy, args.size),
                        overlap=args.overlap,
                    )
                    rep = ingest_chunks(conn, doc.doc_id, strategy, chunks, embedder)  # Stage 3.
                    print(
                        f"{rep.doc_id} [{rep.strategy}]: {rep.chunks} chunks, "
                        f"{rep.embedded} embedded, {rep.unchanged} unchanged, {rep.deleted} deleted"
                    )
            except ValueError as exc:  # Bad --size/--overlap: same for every file, stop.
                print(f"ERROR: {exc}", file=sys.stderr)
                return 2
            except Exception as exc:  # noqa: BLE001  # Parser/model/DB error: report, go on.
                print(f"ERROR {pdf}: {type(exc).__name__}: {exc}", file=sys.stderr)
                failures += 1
        if args.pdfs:
            print(
                f"{len(args.pdfs) - failures}/{len(args.pdfs)} PDF(s) ingested with "
                f"{embedder.model_name} (dim {embedder.dim}) in {time.perf_counter() - start:.1f}s"
            )
        if args.query is not None:  # Quick manual check that retrieval works end to end.
            qvec = embedder.embed_query(args.query)  # Query prefix for E5.
            for hit in search(conn, qvec, k=args.k, strategy=strategies[0]):
                snippet = " ".join(hit.text.split())[:100]  # One line, max 100 chars.
                print(f"{hit.score:.3f}  {hit.citation()}  {snippet}")
    return 1 if failures else 0  # Non-zero tells shells/CI that something failed.


if __name__ == "__main__":  # Run only when executed as a module.
    raise SystemExit(main())  # Pass the exit code to the shell.
