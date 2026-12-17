# Integration test against a real Postgres + pgvector (docker compose locally, a service
# container in CI). Skipped unless PO_RAG_TEST_DATABASE_URL is set, so `pytest` works offline.

from __future__ import annotations  # Modern type hints.

import os

import pytest

from po_rag.db import check_database

DB_URL = os.environ.get(
    "PO_RAG_TEST_DATABASE_URL"
)  # e.g. postgresql://po_rag:po_rag@localhost:5432/po_rag


@pytest.mark.integration
@pytest.mark.skipif(DB_URL is None, reason="PO_RAG_TEST_DATABASE_URL not set")
def test_real_database_has_pgvector() -> None:
    """The database from db/init is reachable and has the vector extension."""
    assert DB_URL is not None  # For mypy; the skipif guarantees it.
    status = check_database(DB_URL)
    assert status.ok, status.error
    assert status.pgvector_version
