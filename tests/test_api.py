# Tests for the FastAPI app (src/po_rag/api/app.py). The DB check is injected as a fake, so
# these run without Postgres; the real DB path is covered by tests/test_db_integration.py.

from __future__ import annotations  # Modern type hints.

from fastapi.testclient import TestClient  # In-process HTTP client (uses httpx).

from po_rag import __version__
from po_rag.api import create_app
from po_rag.config import Settings
from po_rag.db import DbStatus


def _client(status: DbStatus) -> TestClient:
    """Build a TestClient whose readiness check always returns `status`."""
    return TestClient(create_app(Settings(), db_check=lambda _s: status))


def test_health_reports_version_without_db() -> None:
    """/health is pure liveness: 200 even when the database is down."""
    resp = _client(DbStatus(ok=False, error="down")).get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "version": __version__}


def test_ready_ok_returns_pgvector_version() -> None:
    """/ready is 200 with the extension version when the DB check passes."""
    resp = _client(DbStatus(ok=True, pgvector_version="0.8.0")).get("/ready")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ready"
    assert resp.json()["pgvector_version"] == "0.8.0"


def test_ready_failure_returns_503_with_reason() -> None:
    """/ready is 503 with a short reason when the DB or pgvector is missing."""
    resp = _client(DbStatus(ok=False, error="pgvector extension not installed")).get("/ready")
    assert resp.status_code == 503
    assert resp.json()["status"] == "not_ready"
    assert "pgvector" in resp.json()["error"]


def test_ready_passes_settings_to_check() -> None:
    """The app hands its Settings to the DB check (so the configured URL is the one used)."""
    seen: list[Settings] = []

    def fake(settings: Settings) -> DbStatus:
        seen.append(settings)
        return DbStatus(ok=True, pgvector_version="x")

    cfg = Settings(database_url="postgresql://u:p@db:5432/x", db_timeout_s=1)
    TestClient(create_app(cfg, db_check=fake)).get("/ready")
    assert seen == [cfg]


def test_openapi_schema_lists_endpoints() -> None:
    """OpenAPI docs are generated and contain both endpoints."""
    paths = _client(DbStatus(ok=True)).get("/openapi.json").json()["paths"]
    assert {"/health", "/ready"} <= set(paths)
