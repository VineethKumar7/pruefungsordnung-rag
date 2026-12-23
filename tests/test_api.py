# Tests for the FastAPI app (src/po_rag/api/app.py). The DB check is injected as a fake, so
# these run without Postgres; the real DB path is covered by tests/test_db_integration.py.

from __future__ import annotations  # Modern type hints.

from fastapi.testclient import TestClient  # In-process HTTP client (uses httpx).
from test_answer import HITS, FakeLLM, FakeRetriever  # Fakes shared with the unit tests.

from po_rag import __version__
from po_rag.api import create_app
from po_rag.config import Settings
from po_rag.db import DbStatus
from po_rag.llm import ChatMessage, LLMError
from po_rag.vector_store import SearchHit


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
    """OpenAPI docs are generated and list all endpoints."""
    paths = _client(DbStatus(ok=True)).get("/openapi.json").json()["paths"]
    assert {"/health", "/ready", "/ask"} <= set(paths)


# --- POST /ask (retriever and LLM are fakes from tests/test_answer.py) ---------------------


class FailingLLM(FakeLLM):
    """LLM fake that always fails, to check the 502 mapping."""

    def complete(self, messages: list[ChatMessage]) -> str:
        raise LLMError("LLM request failed: APITimeoutError")


def _ask_client(llm: FakeLLM, hits: list[SearchHit] = HITS) -> TestClient:
    """TestClient with fake retriever + LLM and default settings (top_k=5)."""
    app = create_app(
        Settings(), db_check=lambda _s: DbStatus(ok=True), retriever=FakeRetriever(hits), llm=llm
    )
    return TestClient(app)


def test_ask_returns_german_answer_with_citations() -> None:
    """/ask renders [n] as § citations and returns numbered sources with a cited flag."""
    resp = _ask_client(FakeLLM("Zweimal [1].")).post("/ask", json={"question": "Wie oft?", "k": 2})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Zweimal [po_fb4: § 20, S. 14]."
    assert body["parts"] == [
        {"text": "Zweimal ", "source": None},
        {"text": "[po_fb4: § 20, S. 14]", "source": 1},
        {"text": ".", "source": None},
    ]
    assert body["sources"][0]["pdf_url"] is None  # "po_fb4" is a fake id, not in sources.csv.
    assert body["model"] == "fake-llm"
    assert [(s["number"], s["cited"]) for s in body["sources"]] == [(1, True), (2, False)]
    assert body["sources"][1]["page_numbers"] == [9, 10]


def test_ask_validates_input() -> None:
    """Too short questions and k outside 1..20 are rejected with 422 before any work."""
    client = _ask_client(FakeLLM("x"))
    assert client.post("/ask", json={"question": "a"}).status_code == 422
    assert client.post("/ask", json={"question": "Wie oft?", "k": 99}).status_code == 422


def test_ask_llm_failure_is_502() -> None:
    """An LLM outage is an upstream error (502), with a short message and no secrets."""
    resp = _ask_client(FailingLLM("x")).post("/ask", json={"question": "Wie oft?"})
    assert resp.status_code == 502
    assert "APITimeoutError" in resp.json()["detail"]


def test_ask_no_hits_abstains() -> None:
    """With no retrieved chunks the API answers with the fixed German 'not found' text."""
    resp = _ask_client(FakeLLM("unused"), hits=[]).post("/ask", json={"question": "Wie oft?"})
    assert resp.status_code == 200 and resp.json()["sources"] == []
    assert "keine Angabe" in resp.json()["answer"]
