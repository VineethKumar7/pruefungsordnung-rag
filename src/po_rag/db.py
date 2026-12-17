# Database access layer (Postgres + pgvector). Today it only answers "is the database
# reachable and is the pgvector extension installed?", which the API's /ready endpoint uses.
# The embeddings table, HNSW index and queries (day 10) will be added here, so all SQL lives
# in one module and the API never builds SQL itself.

from __future__ import annotations  # Modern type hints.

from dataclasses import dataclass  # Small result record.

import psycopg  # PostgreSQL driver (psycopg 3).


@dataclass(frozen=True)
class DbStatus:
    """Result of a readiness check.

    ok: True only if we could connect AND pgvector is installed.
    pgvector_version: e.g. "0.8.0", or None if the extension is missing / DB unreachable.
    error: short human-readable reason when ok is False (never contains the password).
    """

    ok: bool
    pgvector_version: str | None = None
    error: str | None = None


def check_database(database_url: str, timeout_s: int = 3) -> DbStatus:
    """Connect once and look up the installed pgvector version.

    Why: a container can be "up" while Postgres is still starting or the extension was never
    created; /ready must catch both so an orchestrator does not send traffic too early.
    Inputs: libpq connection string, connect timeout in seconds. Output: DbStatus.
    Never raises for DB problems: connection errors become ok=False with the error class name
    (not the message, which can echo the connection string including the password).
    """
    try:
        with (
            psycopg.connect(database_url, connect_timeout=timeout_s) as conn,  # Closes on exit.
            conn.cursor() as cur,
        ):
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            row = cur.fetchone()  # None if CREATE EXTENSION vector was never run.
    except psycopg.Error as exc:  # Unreachable host, wrong password, DB still starting, ...
        return DbStatus(ok=False, error=f"database unavailable ({type(exc).__name__})")
    if row is None:
        return DbStatus(ok=False, error="pgvector extension not installed")
    return DbStatus(ok=True, pgvector_version=str(row[0]))
