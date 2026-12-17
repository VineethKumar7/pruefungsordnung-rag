# Integration tests for the pgvector store and the ingestion CLI against a real Postgres +
# pgvector (docker compose locally, a service container in CI). Skipped unless
# PO_RAG_TEST_DATABASE_URL is set. WARNING: they drop and rebuild the `chunks` table, so point
# the variable at a throwaway database, never at one with data you want to keep.

from __future__ import annotations  # Modern type hints.

import os  # Read the test database URL.
from collections.abc import Iterator  # Fixture return type.
from pathlib import Path  # Fixture PDF paths.

import psycopg  # Direct SQL checks.
import pytest  # Test framework.

from po_rag.chunking import Chunk, section_chunks  # Build chunks.
from po_rag.embedding import HashingEmbedder  # No-download embedder.
from po_rag.ingest import ingest_chunks  # Function under test.
from po_rag.ingest import main as ingest_main  # CLI under test.
from po_rag.parsing import parse_pdf  # Stage 1 for fixture PDFs.
from po_rag.vector_store import ensure_schema, existing_dimension, search  # Store API.

DB_URL = os.environ.get("PO_RAG_TEST_DATABASE_URL")  # e.g. postgresql://...@localhost:5432/po_rag

# Applies to every test in this module.
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(DB_URL is None, reason="PO_RAG_TEST_DATABASE_URL not set"),
]


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """Fresh chunks table (dim 384) on the test database; closed after the test."""
    assert DB_URL is not None  # For mypy; skipif guarantees it.
    with psycopg.connect(DB_URL) as c:
        ensure_schema(c, 384, reset=True)  # Empty table for every test.
        yield c


def _bachelor_chunks(pdf: Path) -> list[Chunk]:
    """Section chunks of the synthetic Bachelor PO."""
    return section_chunks(parse_pdf(pdf).segments)


def test_schema_has_hnsw_cosine_index(conn: psycopg.Connection) -> None:
    """The ANN index exists, uses HNSW and the cosine operator class."""
    row = conn.execute(
        "SELECT indexdef FROM pg_indexes WHERE indexname = 'chunks_embedding_hnsw_idx'"
    ).fetchone()
    assert row is not None
    assert "hnsw" in row[0] and "vector_cosine_ops" in row[0]
    assert existing_dimension(conn) == 384


def test_dimension_mismatch_is_refused(conn: psycopg.Connection) -> None:
    """A 1024-dim model must not write into a 384-dim table without --reset."""
    with pytest.raises(ValueError, match="--reset"):
        ensure_schema(conn, 1024)
    ensure_schema(conn, 1024, reset=True)  # Explicit reset rebuilds it.
    assert existing_dimension(conn) == 1024


def test_ingest_is_idempotent_and_removes_stale_chunks(
    conn: psycopg.Connection, bachelor_pdf: Path
) -> None:
    """Second run embeds nothing; a shorter document deletes its leftover rows."""
    emb = HashingEmbedder()
    chunks = _bachelor_chunks(bachelor_pdf)
    doc_id = chunks[0].doc_id  # File stem of the fixture PDF.
    with pytest.raises(ValueError, match="do not all belong"):
        ingest_chunks(conn, "other_doc", "section", chunks, emb)  # Mismatch is refused.
    first = ingest_chunks(conn, doc_id, "section", chunks, emb)
    assert first.embedded == len(chunks) and first.deleted == 0
    second = ingest_chunks(conn, doc_id, "section", chunks, emb)
    assert (second.embedded, second.unchanged) == (0, len(chunks))
    third = ingest_chunks(conn, doc_id, "section", chunks[:2], emb)
    assert third.deleted == len(chunks) - 2
    count = conn.execute("SELECT count(*) FROM chunks").fetchone()
    assert count is not None and count[0] == 2


def test_search_finds_the_matching_section(conn: psycopg.Connection, bachelor_pdf: Path) -> None:
    """A question using the § title's words ranks that § first, with its citation metadata."""
    emb = HashingEmbedder()
    chunks = _bachelor_chunks(bachelor_pdf)
    ingest_chunks(conn, chunks[0].doc_id, "section", chunks, emb)
    hits = search(conn, emb.embed_query("Teilzeitstudium"), k=3)
    assert len(hits) == 3
    assert hits[0].section_numbers == ("3a",)
    assert hits[0].score >= hits[1].score  # Sorted by similarity.
    assert "§ 3a" in hits[0].citation()
    assert search(conn, emb.embed_query("x"), k=3, strategy="fixed") == []  # Filter works.


def test_cli_ingests_pdfs_and_answers_a_query(
    conn: psycopg.Connection,
    bachelor_pdf: Path,
    master_pdf: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End to end: PDFs -> both strategies -> pgvector -> --query prints ranked citations."""
    assert DB_URL is not None
    argv = [str(bachelor_pdf), str(master_pdf), "--embedder", "hashing", "--strategy", "both"]
    code = ingest_main([*argv, "--database-url", DB_URL, "--query", "Masterarbeit", "-k", "2"])
    out = capsys.readouterr().out
    assert code == 0
    assert "2/2 PDF(s) ingested with hashing-384" in out
    assert "§ 5" in out  # The Masterarbeit § is among the hits.
    strategies = conn.execute("SELECT DISTINCT strategy FROM chunks ORDER BY 1").fetchall()
    assert [s[0] for s in strategies] == ["fixed", "section"]
