# Runtime configuration for the API and later pipeline stages, read from environment variables.
# Sits below everything else: the API (and later ingestion) call load_settings() once at
# startup. Plain env vars instead of a settings library keep the dependency list short; the
# same names are documented in .env.example and set by docker-compose.yml.

from __future__ import annotations  # Modern type hints.

import os  # Environment access.
from collections.abc import Mapping  # Type of os.environ, also lets tests pass a plain dict.
from dataclasses import dataclass, field  # Immutable settings record; field() hides the key.
from pathlib import Path  # Folder settings.

# Local-dev default that matches docker-compose.yml. Not a secret: it only works against the
# throwaway database on localhost; real deployments must set PO_RAG_DATABASE_URL.
DEFAULT_DATABASE_URL = "postgresql://po_rag:po_rag@localhost:5432/po_rag"

# Local multilingual embedding model (Hugging Face id). Same value as
# po_rag.embedding.DEFAULT_MODEL; duplicated as a string so config stays import-light.
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# LLM defaults point at a LOCAL OpenAI-compatible server (Ollama's /v1 endpoint), so the
# project runs without a paid API key. OpenAI / Azure OpenAI only need different env values
# (see README "Switching LLM provider"); the code path is the same.
DEFAULT_LLM_BASE_URL = "http://localhost:11434/v1"
DEFAULT_LLM_MODEL = "qwen2.5:7b-instruct"  # Small instruct model that writes decent German.

# Folders in a source checkout: config.py is <repo>/src/po_rag/config.py. In the Docker image the
# package lives in site-packages instead, so the Dockerfile sets both paths explicitly.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_UI_DIR = REPO_ROOT / "ui" / "dist"

# How chunks are found (see po_rag.retrieval): keyword only, embeddings only, both fused with
# RRF, or fused and then re-ordered by a cross-encoder. Checked at startup.
RETRIEVAL_MODES = ("bm25", "vector", "hybrid", "hybrid_rerank")
# Default = best hit@5 in our eval (README "Stage 5"); costs ~1.7 s per question on a CPU. Use
# "hybrid" where that is too slow.
DEFAULT_RETRIEVAL_MODE = "hybrid_rerank"

# Multilingual cross-encoder (Apache-2.0, ~470 MB) that was trained on translated MS MARCO,
# German included. Only downloaded when the mode is "hybrid_rerank".
DEFAULT_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


@dataclass(frozen=True)
class Settings:
    """All runtime settings in one immutable object.

    Why frozen: settings are read once and shared; nobody should mutate them at runtime.
    Fields: database_url (libpq connection string for Postgres + pgvector),
    db_timeout_s (seconds to wait for a DB connection before /ready reports failure) and
    embedding_model (Hugging Face id of the local embedding model used by ingestion/search),
    llm_base_url / llm_model / llm_api_key (where and which chat model to call through the
    OpenAI SDK), llm_timeout_s (seconds per LLM request), llm_temperature (None = do not send
    the parameter, for models that reject it), top_k (chunks retrieved per question),
    retrieval_mode (one of RETRIEVAL_MODES) and reranker_model (Hugging Face id of the
    cross-encoder, only used by "hybrid_rerank"), data_dir (sources.csv and raw/ PDFs for the
    page preview) and ui_dir (built React app; not served if the folder does not exist).
    """

    database_url: str = DEFAULT_DATABASE_URL
    db_timeout_s: int = 3
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_model: str = DEFAULT_LLM_MODEL
    llm_api_key: str = field(default="", repr=False)  # repr=False: never printed in logs.
    llm_timeout_s: float = 60.0  # Local models on CPU can be slow; fail instead of hanging.
    llm_temperature: float | None = 0.0  # 0 = as deterministic as the server allows.
    top_k: int = 5  # Enough context for most § questions, small enough for a short prompt.
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE
    reranker_model: str = DEFAULT_RERANKER_MODEL
    data_dir: Path = DEFAULT_DATA_DIR
    ui_dir: Path = DEFAULT_UI_DIR


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from environment variables (prefix PO_RAG_).

    Input: a mapping (default: os.environ; tests pass a dict). Output: Settings.
    Fails with ValueError if PO_RAG_DB_TIMEOUT_S, PO_RAG_LLM_TIMEOUT_S or PO_RAG_TOP_K is not
    positive (or not a number), so a typo is caught at startup instead of as a confusing
    error later; the same goes for an unknown PO_RAG_RETRIEVAL_MODE.
    PO_RAG_LLM_TEMPERATURE="" means "do not send a temperature".
    """
    env = os.environ if env is None else env  # Real environment unless a test injects one.
    timeout_raw = env.get("PO_RAG_DB_TIMEOUT_S", str(Settings.db_timeout_s))
    timeout = int(timeout_raw)  # ValueError on non-numbers, which is what we want.
    if timeout <= 0:  # 0 would mean "wait forever" in libpq.
        raise ValueError("PO_RAG_DB_TIMEOUT_S must be > 0")
    llm_timeout = float(env.get("PO_RAG_LLM_TIMEOUT_S", str(Settings.llm_timeout_s)))
    if llm_timeout <= 0:  # The SDK would treat 0 as "time out immediately".
        raise ValueError("PO_RAG_LLM_TIMEOUT_S must be > 0")
    top_k = int(env.get("PO_RAG_TOP_K", str(Settings.top_k)))  # ValueError on non-numbers.
    if top_k <= 0:  # search() rejects k <= 0 anyway; fail at startup instead.
        raise ValueError("PO_RAG_TOP_K must be > 0")
    mode = env.get("PO_RAG_RETRIEVAL_MODE", DEFAULT_RETRIEVAL_MODE)
    if mode not in RETRIEVAL_MODES:  # A typo must not silently fall back to another mode.
        raise ValueError(f"PO_RAG_RETRIEVAL_MODE must be one of {', '.join(RETRIEVAL_MODES)}")
    temp_raw = env.get("PO_RAG_LLM_TEMPERATURE", "0").strip()  # Default: deterministic.
    temperature = float(temp_raw) if temp_raw else None  # Empty string -> omit the parameter.
    return Settings(
        database_url=env.get("PO_RAG_DATABASE_URL", DEFAULT_DATABASE_URL),
        db_timeout_s=timeout,
        embedding_model=env.get("PO_RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),  # Model id.
        llm_base_url=env.get("PO_RAG_LLM_BASE_URL", DEFAULT_LLM_BASE_URL),  # Provider endpoint.
        llm_model=env.get("PO_RAG_LLM_MODEL", DEFAULT_LLM_MODEL),  # Model / Azure deployment.
        llm_api_key=env.get("PO_RAG_LLM_API_KEY", ""),  # Empty is fine for local servers.
        llm_timeout_s=llm_timeout,
        llm_temperature=temperature,
        top_k=top_k,
        retrieval_mode=mode,
        reranker_model=env.get("PO_RAG_RERANKER_MODEL", DEFAULT_RERANKER_MODEL),  # Model id.
        data_dir=Path(env.get("PO_RAG_DATA_DIR", str(DEFAULT_DATA_DIR))),  # PDFs + source list.
        ui_dir=Path(env.get("PO_RAG_UI_DIR", str(DEFAULT_UI_DIR))),  # Output of `npm run build`.
    )
