# Runtime configuration for the API and later pipeline stages, read from environment variables.
# Sits below everything else: the API (and later ingestion) call load_settings() once at
# startup. Plain env vars instead of a settings library keep the dependency list short; the
# same names are documented in .env.example and set by docker-compose.yml.

from __future__ import annotations  # Modern type hints.

import os  # Environment access.
from collections.abc import Mapping  # Type of os.environ, also lets tests pass a plain dict.
from dataclasses import dataclass  # Immutable settings record.

# Local-dev default that matches docker-compose.yml. Not a secret: it only works against the
# throwaway database on localhost; real deployments must set PO_RAG_DATABASE_URL.
DEFAULT_DATABASE_URL = "postgresql://po_rag:po_rag@localhost:5432/po_rag"

# Local multilingual embedding model (Hugging Face id). Same value as
# po_rag.embedding.DEFAULT_MODEL; duplicated as a string so config stays import-light.
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


@dataclass(frozen=True)
class Settings:
    """All runtime settings in one immutable object.

    Why frozen: settings are read once and shared; nobody should mutate them at runtime.
    Fields: database_url (libpq connection string for Postgres + pgvector),
    db_timeout_s (seconds to wait for a DB connection before /ready reports failure) and
    embedding_model (Hugging Face id of the local embedding model used by ingestion/search).
    """

    database_url: str = DEFAULT_DATABASE_URL
    db_timeout_s: int = 3
    embedding_model: str = DEFAULT_EMBEDDING_MODEL


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from environment variables (prefix PO_RAG_).

    Input: a mapping (default: os.environ; tests pass a dict). Output: Settings.
    Fails with ValueError if PO_RAG_DB_TIMEOUT_S is not a positive integer, so a typo is
    caught at startup instead of as a confusing timeout later.
    """
    env = os.environ if env is None else env  # Real environment unless a test injects one.
    timeout_raw = env.get("PO_RAG_DB_TIMEOUT_S", str(Settings.db_timeout_s))
    timeout = int(timeout_raw)  # ValueError on non-numbers, which is what we want.
    if timeout <= 0:  # 0 would mean "wait forever" in libpq.
        raise ValueError("PO_RAG_DB_TIMEOUT_S must be > 0")
    return Settings(
        database_url=env.get("PO_RAG_DATABASE_URL", DEFAULT_DATABASE_URL),
        db_timeout_s=timeout,
        embedding_model=env.get("PO_RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),  # Model id.
    )
