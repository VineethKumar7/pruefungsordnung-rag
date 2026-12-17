# Vector store on Postgres + pgvector: the `chunks` table, its HNSW index, idempotent upserts
# and top-k cosine search. Sits below the ingestion CLI (po_rag.ingest writes here) and the
# future /ask endpoint (day 11 reads with search()). All SQL for chunks lives in this module;
# po_rag.db only does the readiness check.
#
# Why the schema is created from Python and not in db/init/*.sql: the column type
# vector(<dim>) depends on the embedding model (384 for e5-small, 1024 for bge-m3), and an
# HNSW index needs a fixed dimension. ensure_schema(dim) creates it for the chosen model and
# refuses to mix dimensions later.

from __future__ import annotations  # Modern type hints.

import hashlib  # Content hashes to skip re-embedding unchanged chunks.
from collections.abc import Sequence  # Abstract input types.
from dataclasses import dataclass  # Result records.

import psycopg  # PostgreSQL driver (psycopg 3).

from po_rag.chunking.models import Chunk  # Rows we store.
from po_rag.embedding.embedder import Vector  # list[float].

TABLE = "chunks"  # One table for both chunking strategies; the strategy column separates them.

# HNSW build parameters (pgvector defaults, written out so they are visible and reviewable).
# m = links per node in the graph (more = better recall, bigger index);
# ef_construction = candidate list size while building (more = better graph, slower build).
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 64

# Each statement is commented in SQL so `\d+` readers and code reviewers see the intent.
SCHEMA_SQL = """
-- pgvector type + index methods; no-op if db/init already created it.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        text PRIMARY KEY,          -- "<doc_id>:<strategy>:<index>", stable across runs
    doc_id          text NOT NULL,             -- source PDF (file stem)
    strategy        text NOT NULL,             -- "fixed" or "section"
    chunk_index     integer NOT NULL,          -- order inside the document
    text            text NOT NULL,             -- original chunk text (what the LLM will read)
    n_tokens        integer NOT NULL,          -- word count from the chunker
    page_numbers    integer[] NOT NULL,        -- pages for the citation "S. 3-4"
    section_numbers text[] NOT NULL,           -- §§ for the citation "§ 12"
    section_title   text,                      -- title of the first §
    heading         text,                      -- Teil/Abschnitt/Anlage
    embedding_model text NOT NULL,             -- which model produced the vector
    content_hash    text NOT NULL,             -- sha256(model + embedded text): skip unchanged
    embedding       vector({dim}) NOT NULL,    -- unit-length embedding, fixed dimension
    updated_at      timestamptz NOT NULL DEFAULT now()  -- last (re)embedding time
);
-- Fast "all chunks of one document + strategy" lookups for re-ingestion and deletes.
CREATE INDEX IF NOT EXISTS chunks_doc_strategy_idx ON chunks (doc_id, strategy);
-- Approximate nearest-neighbour index. vector_cosine_ops = the index answers ORDER BY <=>
-- (cosine distance), which is what search() uses.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx ON chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m = {m}, ef_construction = {ef});
"""


@dataclass(frozen=True)
class UpsertResult:
    """What upsert_document() changed for one document + strategy.

    embedded: chunks whose vector was (re)computed (new or changed text/model).
    unchanged: chunks skipped because their content hash already matched.
    deleted: rows removed because the document now has fewer chunks.
    """

    embedded: int
    unchanged: int
    deleted: int


@dataclass(frozen=True)
class SearchHit:
    """One search result: the stored chunk fields needed for an answer plus its score.

    score is cosine similarity in [-1, 1] (1 = same direction), computed as 1 - distance.
    """

    chunk_id: str
    doc_id: str
    text: str
    page_numbers: tuple[int, ...]
    section_numbers: tuple[str, ...]
    section_title: str | None
    score: float

    def citation(self) -> str:
        """Short German citation like "po_fb4: § 12, S. 7" for logs and later for answers."""
        pages = self.page_numbers  # Short local name.
        page = f"S. {pages[0]}" if len(pages) == 1 else f"S. {pages[0]}-{pages[-1]}"
        secs = ", ".join(f"§ {s}" for s in self.section_numbers)  # Empty if no §.
        return f"{self.doc_id}: {secs + ', ' if secs else ''}{page}"


def to_vector_literal(vec: Sequence[float]) -> str:
    """Format a vector as pgvector's text input "[0.1,0.2,...]".

    Why text instead of the `pgvector` Python package: it avoids a numpy dependency and an
    adapter registration; the server parses it with `%s::vector`. 9 significant digits keep
    float32 precision. What can go wrong: NaN/inf are rejected by Postgres (good: fail loudly).
    """
    return "[" + ",".join(f"{x:.9g}" for x in vec) + "]"


def content_hash(model_name: str, text: str) -> str:
    """sha256 of model name + embedded text; equal hash = the stored vector is still valid.

    Why the model is included: switching models must re-embed everything even if text is equal.
    """
    return hashlib.sha256(f"{model_name}\n{text}".encode()).hexdigest()


def existing_dimension(conn: psycopg.Connection) -> int | None:
    """Return the vector dimension of chunks.embedding, or None if the table does not exist.

    Reads pg_attribute.atttypmod, where pgvector stores the declared dimension.
    """
    row = conn.execute(
        "SELECT a.atttypmod FROM pg_attribute a "
        "WHERE a.attrelid = to_regclass(%s) AND a.attname = 'embedding' AND NOT a.attisdropped",
        (TABLE,),
    ).fetchone()  # No row: to_regclass returned NULL (table missing).
    return None if row is None else int(row[0])


def ensure_schema(conn: psycopg.Connection, dim: int, reset: bool = False) -> None:
    """Create the chunks table and indexes for vectors of length `dim` (idempotent).

    Inputs: open connection, embedding dimension, reset=True drops the table first (needed
    when switching to a model with another dimension; all vectors must be recomputed anyway).
    What can go wrong: ValueError if the table exists with a different dimension and reset is
    False; we refuse instead of silently mixing incompatible vectors. Commits on success.
    """
    if reset:
        conn.execute(f"DROP TABLE IF EXISTS {TABLE}")  # Also drops its indexes.
    current = existing_dimension(conn)  # None for a fresh database.
    if current is not None and current != dim:
        raise ValueError(
            f"table {TABLE} stores vector({current}) but the model produces {dim} dims; "
            "re-run with --reset to rebuild the index for the new model"
        )
    sql = SCHEMA_SQL.format(dim=int(dim), m=HNSW_M, ef=HNSW_EF_CONSTRUCTION)  # ints only.
    conn.execute(sql)  # Built from constants + ints only, never from user input.
    conn.commit()  # DDL is transactional in Postgres; make it visible to other sessions.


def stored_hashes(conn: psycopg.Connection, doc_id: str, strategy: str) -> dict[str, str]:
    """Map chunk_id -> content_hash for the rows already stored for one document + strategy."""
    rows = conn.execute(
        f"SELECT chunk_id, content_hash FROM {TABLE} WHERE doc_id = %s AND strategy = %s",
        (doc_id, strategy),
    ).fetchall()
    return {str(cid): str(h) for cid, h in rows}


def upsert_document(
    conn: psycopg.Connection,
    doc_id: str,
    strategy: str,
    chunks: Sequence[Chunk],
    hashes: Sequence[str],
    vectors: dict[str, Vector],
    model_name: str,
) -> UpsertResult:
    """Write one document's chunks in a single transaction: insert/update, then delete leftovers.

    Inputs: chunks and the content hashes of their embedded texts (same order), vectors
    keyed by chunk_id for the chunks that needed (re)embedding, and the model name.
    Chunks not in `vectors` are left untouched (their stored hash already matches).
    Why one transaction: a crash mid-document leaves the old version intact, never half of it.
    What can go wrong: psycopg errors (e.g. a vector of the wrong length) roll back everything.
    """
    rows = [
        (
            c.chunk_id,
            c.doc_id,
            c.strategy,
            c.index,
            c.text,
            c.n_tokens,
            list(c.page_numbers),  # psycopg adapts list[int] to integer[].
            list(c.section_numbers),  # list[str] -> text[].
            c.section_title,
            c.heading,
            model_name,
            h,
            to_vector_literal(vectors[c.chunk_id]),  # Text form, cast to vector in SQL.
        )
        for c, h in zip(chunks, hashes, strict=True)
        if c.chunk_id in vectors  # Only new or changed chunks.
    ]
    keep = [c.chunk_id for c in chunks]  # Everything else of this doc+strategy is stale.
    with conn.transaction(), conn.cursor() as cur:  # Commit on success, rollback on error.
        if rows:
            cur.executemany(
                f"INSERT INTO {TABLE} (chunk_id, doc_id, strategy, chunk_index, text, n_tokens,"
                " page_numbers, section_numbers, section_title, heading, embedding_model,"
                " content_hash, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)"
                # Same chunk_id again (re-ingestion): overwrite instead of failing.
                " ON CONFLICT (chunk_id) DO UPDATE SET"
                " text = EXCLUDED.text, n_tokens = EXCLUDED.n_tokens,"
                " chunk_index = EXCLUDED.chunk_index,"
                " page_numbers = EXCLUDED.page_numbers,"
                " section_numbers = EXCLUDED.section_numbers,"
                " section_title = EXCLUDED.section_title, heading = EXCLUDED.heading,"
                " embedding_model = EXCLUDED.embedding_model,"
                " content_hash = EXCLUDED.content_hash, embedding = EXCLUDED.embedding,"
                " updated_at = now()",
                rows,
            )
        # The document got shorter (e.g. PDF replaced): remove chunk ids that no longer exist.
        cur.execute(
            f"DELETE FROM {TABLE} WHERE doc_id = %s AND strategy = %s AND NOT (chunk_id = ANY(%s))",
            (doc_id, strategy, keep),
        )
        deleted = cur.rowcount  # Rows removed by the DELETE.
    return UpsertResult(embedded=len(rows), unchanged=len(chunks) - len(rows), deleted=deleted)


def search(
    conn: psycopg.Connection,
    query_vector: Vector,
    k: int = 5,
    strategy: str | None = "section",
    ef_search: int = 100,
) -> list[SearchHit]:
    """Return the k chunks closest to query_vector by cosine distance, using the HNSW index.

    Inputs: query vector (same model and dim as the stored ones), k, optional strategy filter
    (None = both), ef_search = HNSW candidate list size at query time (higher = better recall,
    slower; must be >= k to be able to return k rows).
    Why iterative_scan: with a WHERE filter, HNSW first finds ef_search neighbours and THEN
    filters, which can return fewer than k rows; pgvector >= 0.8 keeps scanning until k match.
    What can go wrong: wrong dimension -> psycopg error; an empty table returns [].
    """
    if k <= 0:
        raise ValueError("k must be > 0")
    vec = to_vector_literal(query_vector)  # Text form for the ::vector cast.
    where = "WHERE strategy = %(strategy)s" if strategy is not None else ""  # Optional filter.
    with conn.transaction():  # SET LOCAL only lasts until the end of this transaction.
        conn.execute(f"SET LOCAL hnsw.ef_search = {max(int(ef_search), int(k))}")  # ints only.
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")  # Filter-safe top-k.
        rows = conn.execute(
            "SELECT chunk_id, doc_id, text, page_numbers, section_numbers, section_title,"
            " 1 - (embedding <=> %(vec)s::vector) AS score"  # <=> is cosine distance.
            f" FROM {TABLE} {where}"
            " ORDER BY embedding <=> %(vec)s::vector"  # This ORDER BY is what HNSW accelerates.
            " LIMIT %(k)s",
            {"vec": vec, "k": k, "strategy": strategy},
        ).fetchall()
    hits = [
        SearchHit(
            chunk_id=r[0],
            doc_id=r[1],
            text=r[2],
            page_numbers=tuple(r[3]),
            section_numbers=tuple(r[4]),
            section_title=r[5],
            score=float(r[6]),
        )
        for r in rows
    ]
    # relaxed_order may return rows slightly out of order; sort by score to be exact.
    return sorted(hits, key=lambda h: h.score, reverse=True)
