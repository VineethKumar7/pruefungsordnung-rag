# Tests for env-based settings (src/po_rag/config.py) and the DB check's failure path.

from __future__ import annotations  # Modern type hints.

import pytest

from po_rag.config import DEFAULT_DATABASE_URL, load_settings
from po_rag.db import check_database


def test_defaults_match_compose() -> None:
    """With an empty environment we get the docker-compose defaults."""
    s = load_settings({})
    assert s.database_url == DEFAULT_DATABASE_URL
    assert s.db_timeout_s == 3


def test_env_overrides() -> None:
    """PO_RAG_* variables override the defaults."""
    s = load_settings({"PO_RAG_DATABASE_URL": "postgresql://a@b/c", "PO_RAG_DB_TIMEOUT_S": "7"})
    assert (s.database_url, s.db_timeout_s) == ("postgresql://a@b/c", 7)


@pytest.mark.parametrize("bad", ["0", "-1", "abc"])
def test_invalid_timeout_fails_fast(bad: str) -> None:
    """A bad timeout is a startup error, not a silent misconfiguration."""
    with pytest.raises(ValueError):
        load_settings({"PO_RAG_DB_TIMEOUT_S": bad})


def test_check_database_unreachable_hides_password() -> None:
    """An unreachable DB gives ok=False and the error never echoes the connection string."""
    status = check_database("postgresql://user:s3cret@127.0.0.1:1/nodb", timeout_s=1)
    assert not status.ok
    assert status.error is not None and "s3cret" not in status.error


def test_embedding_model_default_and_override() -> None:
    """The local e5-small model is the default; PO_RAG_EMBEDDING_MODEL swaps it."""
    assert load_settings({}).embedding_model == "intfloat/multilingual-e5-small"
    assert load_settings({"PO_RAG_EMBEDDING_MODEL": "BAAI/bge-m3"}).embedding_model == "BAAI/bge-m3"


def test_retrieval_mode_default_override_and_typo() -> None:
    """Default is the best mode of the eval; an unknown mode fails at startup."""
    assert load_settings({}).retrieval_mode == "hybrid_rerank"
    custom = load_settings({"PO_RAG_RETRIEVAL_MODE": "vector", "PO_RAG_RERANKER_MODEL": "x/y"})
    assert (custom.retrieval_mode, custom.reranker_model) == ("vector", "x/y")
    with pytest.raises(ValueError, match="PO_RAG_RETRIEVAL_MODE"):
        load_settings({"PO_RAG_RETRIEVAL_MODE": "hybird"})
