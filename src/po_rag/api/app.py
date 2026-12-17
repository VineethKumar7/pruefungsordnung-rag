# FastAPI application factory. Today: liveness (/health) and readiness (/ready, checks
# Postgres + pgvector). The /ask endpoint (retrieve -> prompt -> answer with § citations)
# is added on day 11. Run with: `uvicorn --factory po_rag.api.app:create_app`.
# A factory (instead of a module-level `app`) means importing this module has no side effects
# and tests can build an app with fake settings and a fake DB check.

from __future__ import annotations  # Modern type hints.

from collections.abc import Callable  # Type of the injectable DB check.

from fastapi import FastAPI, Response, status  # Web framework + HTTP status codes.
from pydantic import BaseModel  # Response schemas (also documented in /docs).

from po_rag import __version__  # Reported by /health so we can see what is deployed.
from po_rag.config import Settings, load_settings  # Env-based configuration.
from po_rag.db import DbStatus, check_database  # Readiness check against Postgres.

DbCheck = Callable[[Settings], DbStatus]  # settings -> status; tests pass a fake.


class HealthResponse(BaseModel):
    """Body of GET /health: the process is alive and which version it runs."""

    status: str
    version: str


class ReadyResponse(BaseModel):
    """Body of GET /ready: whether dependencies (Postgres + pgvector) are usable."""

    status: str  # "ready" or "not_ready".
    pgvector_version: str | None = None  # Installed extension version when ready.
    error: str | None = None  # Short reason when not ready (no secrets).


def _default_db_check(settings: Settings) -> DbStatus:
    """Production DB check: connect with the configured URL and timeout. See check_database."""
    return check_database(settings.database_url, settings.db_timeout_s)


def create_app(settings: Settings | None = None, db_check: DbCheck | None = None) -> FastAPI:
    """Build the FastAPI app.

    Why a factory: dependency injection without a framework; tests pass Settings and a fake
    db_check so they need no database. Inputs: optional settings (default: from env) and
    optional db_check (default: real Postgres check). Output: a configured FastAPI instance.
    Fails with ValueError at startup if the environment is invalid (see load_settings).
    """
    cfg = settings or load_settings()  # Read env once, at startup, not per request.
    check = db_check or _default_db_check
    app = FastAPI(
        title="pruefungsordnung-rag",
        version=__version__,
        description="German RAG assistant over public Uni Koblenz exam regulations.",
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Liveness: answers as long as the process runs. Never touches the DB, so a DB
        outage does not make an orchestrator restart a healthy API process."""
        return HealthResponse(status="ok", version=__version__)

    @app.get(
        "/ready",
        response_model=ReadyResponse,
        responses={503: {"model": ReadyResponse}},  # Documents the failure shape in /docs.
    )
    def ready(response: Response) -> ReadyResponse:
        """Readiness: 200 if Postgres is reachable and pgvector is installed, else 503.
        Why 503: load balancers and compose healthchecks treat it as "do not route yet".
        Sync def on purpose: FastAPI runs it in a thread pool, so the blocking psycopg call
        does not block the event loop."""
        result = check(cfg)
        if not result.ok:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return ReadyResponse(status="not_ready", error=result.error)
        return ReadyResponse(status="ready", pgvector_version=result.pgvector_version)

    return app
