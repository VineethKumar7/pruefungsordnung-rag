# Integration tests for the pgvector store and the ingestion CLI against a real Postgres +
# pgvector (docker compose locally, a service container in CI). Skipped unless
# PO_RAG_TEST_DATABASE_URL is set. WARNING: they drop and rebuild the `chunks` table, so point
# the variable at a throwaway database, never at one with data you want to keep.

from __future__ import annotations  # Modern type hints.

import math  # Hand-written BM25 for comparison.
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
from po_rag.retrieval import HybridRetriever  # BM25 + vector + RRF.
from po_rag.vector_store import (  # Store API.
    ensure_schema,
    existing_dimension,
    search,
    search_bm25,
    to_vector_literal,
)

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


def _insert(conn: psycopg.Connection, texts: list[str], strategy: str = "section") -> None:
    """Insert rows c0, c1, ... with the given texts and a dummy vector; words = n_tokens."""
    vector = to_vector_literal(HashingEmbedder().embed_query("egal"))  # Unused by BM25.
    for i, text in enumerate(texts):
        conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, strategy, chunk_index, text, n_tokens,"
            " page_numbers, section_numbers, embedding_model, content_hash, embedding)"
            " VALUES (%s, 'd', %s, %s, %s, %s, '{1}', '{1}', 'm', 'h', %s::vector)",
            (f"{strategy}{i}", strategy, i, text, len(text.split()), vector),
        )


def test_bm25_matches_the_textbook_formula(conn: psycopg.Connection) -> None:
    """The SQL gives the same numbers as BM25 written out by hand in Python."""
    texts = ["Kolloquium Kolloquium Note", "Kolloquium Antrag Frist Semester Modul", "Note Frist"]
    _insert(conn, texts)
    _insert(conn, ["Kolloquium"] * 5, strategy="fixed")  # Must not influence df, N or avgdl.
    hits = {h.chunk_id: h.score for h in search_bm25(conn, "Kolloquium Note", k=10)}
    docs = [t.split() for t in texts]  # Simple words that the stemmer keeps apart.
    avgdl = sum(map(len, docs)) / len(docs)

    def bm25(doc: list[str]) -> float:
        """Sum of idf * saturated, length-normalised tf over both query words."""
        total = 0.0
        for word in ("Kolloquium", "Note"):
            df = sum(word in d for d in docs)
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            tf = doc.count(word)
            total += idf * tf * (1.2 + 1) / (tf + 1.2 * (1 - 0.75 + 0.75 * len(doc) / avgdl))
        return total

    assert hits == pytest.approx({f"section{i}": bm25(d) for i, d in enumerate(docs)})


def test_bm25_stems_ranks_rare_words_first_and_handles_odd_input(
    conn: psycopg.Connection,
) -> None:
    """Inflected forms match, IDF favours the rare word, odd questions return [] not errors."""
    _insert(conn, ["Die Prüfungen sind schriftlich", "Eine Prüfung im Labor", "Das Kolloquium"])
    assert {h.chunk_id for h in search_bm25(conn, "Prüfung")} == {"section0", "section1"}
    assert search_bm25(conn, "Prüfung Kolloquium")[0].chunk_id == "section2"
    for question in ("", "und die der", "Raumschiff", "' | & ! <-> :* \\"):
        assert search_bm25(conn, question) == []
    assert len(search_bm25(conn, "Prüfung", k=1)) == 1
    with pytest.raises(ValueError):
        search_bm25(conn, "Prüfung", k=0)


def test_table_without_tsv_column_is_upgraded_in_place(conn: psycopg.Connection) -> None:
    """A stage-3 table gets the BM25 column from ensure_schema() and keeps its rows."""
    _insert(conn, ["Das Kolloquium"])
    conn.execute("ALTER TABLE chunks DROP COLUMN tsv")  # State before this feature.
    conn.commit()
    ensure_schema(conn, 384)
    assert [h.chunk_id for h in search_bm25(conn, "Kolloquium")] == ["section0"]


def test_hybrid_retriever_end_to_end(conn: psycopg.Connection, bachelor_pdf: Path) -> None:
    """Both real searches run through the retriever and return distinct chunks."""
    assert DB_URL is not None  # For mypy; skipif guarantees it.
    chunks = _bachelor_chunks(bachelor_pdf)
    ingest_chunks(conn, chunks[0].doc_id, "section", chunks, HashingEmbedder())
    conn.commit()  # The retriever opens its own connection and sees only committed rows.
    hits = HybridRetriever(DB_URL, HashingEmbedder()).retrieve("Wer organisiert die Prüfungen?", 3)
    ids = [h.chunk_id for h in hits]
    assert len(ids) == len(set(ids)) == 3
    assert hits[0].section_numbers == ("3",)  # The only § containing the word "Prüfungen".
