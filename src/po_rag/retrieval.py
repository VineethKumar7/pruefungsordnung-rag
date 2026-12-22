# Retrieval: turns a question into the k best chunks. Sits between the store (vector_store.py:
# one SQL query per search type) and the answer service (answer.py, which only knows the
# Retriever protocol). Full flow for the "hybrid_rerank" mode:
#   question -> BM25 top-50 + vector top-50 -> RRF merge -> cross-encoder on top-20 -> top-k
# Each step can be switched off via PO_RAG_RETRIEVAL_MODE; po_rag.eval compares the modes.

from __future__ import annotations  # Modern type hints.

from collections.abc import Sequence  # Abstract input types.
from dataclasses import replace  # Copy a frozen hit with a new score.

import psycopg  # PostgreSQL driver.

from po_rag.answer import PgVectorRetriever, Retriever  # Vector-only retriever + interface.
from po_rag.config import Settings  # Which mode and which models.
from po_rag.embedding import Embedder, make_embedder  # Question -> vector.
from po_rag.rerank import CrossEncoderReranker, Reranker  # Optional last step.
from po_rag.vector_store import SearchHit, search, search_bm25  # The two searches.

# Constant from the original RRF paper (Cormack et al., 2009). It flattens the curve: rank 1
# scores 1/61 and rank 2 1/62, so one list alone cannot dominate; being in BOTH lists counts more.
RRF_K = 60

CANDIDATES = 50  # Hits taken from each search: deep enough that the lists can overlap.
RERANK_TOP_N = 20  # Fused hits the cross-encoder reads; latency grows linearly with this.


def rrf_merge(rankings: Sequence[Sequence[SearchHit]], k: int = RRF_K) -> list[SearchHit]:
    """Merge ranked lists with reciprocal rank fusion: score = sum of 1 / (k + rank).

    Why ranks and not scores: cosine similarity (about 0.8-0.9 here) and BM25 (0 to 20+) have
    different scales; ranks are comparable without any normalisation or training.
    Inputs: lists of hits, each best first and without duplicates; k = RRF constant.
    Output: every distinct chunk once, best first, with `score` = RRF score. Ties are broken by
    chunk_id so the order is reproducible. Raises ValueError for a negative k.
    """
    if k < 0:  # Could divide by zero or reverse the order.
        raise ValueError("k must be >= 0")
    scores: dict[str, float] = {}  # chunk_id -> sum over all lists.
    hits: dict[str, SearchHit] = {}  # chunk_id -> the hit itself (same row in every list).
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):  # The formula counts from 1.
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            hits.setdefault(hit.chunk_id, hit)
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))  # Best score first, then id.
    return [replace(hits[cid], score=scores[cid]) for cid in order]


class Bm25Retriever:
    """Keyword-only retrieval. Mainly the eval baseline; needs no embedding model at all.

    Inputs: database_url, connect timeout, chunking strategy filter.
    What can go wrong: psycopg errors if the DB is down or the tsv column is missing.
    """

    def __init__(
        self, database_url: str, timeout_s: int = 3, strategy: str | None = "section"
    ) -> None:
        self.database_url = database_url  # libpq connection string.
        self.timeout_s = timeout_s  # Connect timeout in seconds.
        self.strategy = strategy  # Which chunks to search.

    def retrieve(self, question: str, k: int) -> list[SearchHit]:
        """Return up to k hits by BM25 score, best first."""
        with psycopg.connect(self.database_url, connect_timeout=self.timeout_s) as conn:
            return search_bm25(conn, question, k=k, strategy=self.strategy)


class HybridRetriever:
    """BM25 + vector search, merged with RRF, optionally re-ordered by a cross-encoder.

    Inputs: database_url, embedder (same model as at ingestion), reranker (None = stop after
    RRF), connect timeout, strategy filter, candidates per search, rerank_top_n.
    What can go wrong: psycopg errors as in Bm25Retriever; with a reranker, a correct chunk
    below rank rerank_top_n of the fused list can never be rescued.
    """

    def __init__(
        self,
        database_url: str,
        embedder: Embedder,
        reranker: Reranker | None = None,
        timeout_s: int = 3,
        strategy: str | None = "section",
        candidates: int = CANDIDATES,
        rerank_top_n: int = RERANK_TOP_N,
    ) -> None:
        self.database_url = database_url  # libpq connection string.
        self.embedder = embedder  # Shared, loaded once.
        self.reranker = reranker  # None = plain hybrid.
        self.timeout_s = timeout_s  # Connect timeout in seconds.
        self.strategy = strategy  # Which chunks to search.
        self.candidates = candidates  # Depth of each single search.
        self.rerank_top_n = rerank_top_n  # Size of the cross-encoder's reading list.

    def retrieve(self, question: str, k: int) -> list[SearchHit]:
        """Return up to k hits, best first. See class docstring for the steps."""
        depth = max(self.candidates, k)  # Never fetch fewer than the caller wants.
        vector = self.embedder.embed_query(question)  # Before connecting: keeps the DB free.
        with psycopg.connect(self.database_url, connect_timeout=self.timeout_s) as conn:
            keyword_hits = search_bm25(conn, question, k=depth, strategy=self.strategy)
            vector_hits = search(conn, vector, k=depth, strategy=self.strategy)
        fused = rrf_merge([keyword_hits, vector_hits])  # Works if BM25 found nothing, too.
        if self.reranker is not None:  # The connection is closed: do not hold it while scoring.
            pool = fused[: max(self.rerank_top_n, k)]  # At least k, or we would return too few.
            return self.reranker.rerank(question, pool)[:k]
        return fused[:k]


def make_retriever(settings: Settings) -> Retriever:
    """Build the retriever for settings.retrieval_mode, loading only the models it needs.

    Input: Settings (mode already validated by load_settings). Output: a Retriever.
    What can go wrong: ImportError without the [embed] extra (all modes except "bm25");
    ValueError for an unknown mode if Settings was built by hand.
    """
    url, timeout = settings.database_url, settings.db_timeout_s  # Short local names.
    mode = settings.retrieval_mode
    if mode == "bm25":  # No model needed.
        return Bm25Retriever(url, timeout)
    if mode not in ("vector", "hybrid", "hybrid_rerank"):  # Check before the slow model load.
        raise ValueError(f"unknown retrieval mode: {mode}")
    embedder = make_embedder("model", settings.embedding_model)  # Must match ingestion.
    if mode == "vector":
        return PgVectorRetriever(url, embedder, timeout)
    # Loads the ~470 MB cross-encoder only when it is really used.
    reranker = CrossEncoderReranker(settings.reranker_model) if mode == "hybrid_rerank" else None
    return HybridRetriever(url, embedder, reranker, timeout)
