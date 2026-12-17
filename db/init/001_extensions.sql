-- Runs once when the Postgres container starts with an EMPTY data volume
-- (the official image executes /docker-entrypoint-initdb.d/*.sql in name order).
-- Also run explicitly in CI, where service containers cannot mount this folder.

-- pgvector adds the `vector` column type and ANN indexes (HNSW, IVFFlat) for embeddings.
-- IF NOT EXISTS makes the script idempotent, so re-running it is harmless.
CREATE EXTENSION IF NOT EXISTS vector;

-- The chunks table and its HNSW index are created by po_rag.vector_store.ensure_schema(),
-- because the vector(<dim>) column type depends on the chosen embedding model.
