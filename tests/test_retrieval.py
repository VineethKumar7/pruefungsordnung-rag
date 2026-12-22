# Unit tests for rank fusion, reranking and the retriever factory (po_rag.retrieval,
# po_rag.rerank). No database and no model: searches and the cross-encoder are replaced by fakes.
# The SQL side is covered by tests/test_vector_store_integration.py.

from __future__ import annotations  # Modern type hints.

import sys  # Inject a fake sentence_transformers module.
from collections.abc import Sequence  # Abstract input types.
from types import SimpleNamespace  # Minimal stand-in for a module.
from typing import Any  # Fake context manager arguments.

import psycopg  # Its connect() is replaced.
import pytest  # Test framework.

from po_rag import retrieval  # Module whose searches we replace.
from po_rag.answer import PgVectorRetriever  # Expected class of "vector" mode.
from po_rag.config import Settings  # Input of the factory.
from po_rag.embedding import HashingEmbedder  # No-download embedder.
from po_rag.rerank import CrossEncoderReranker, rerank_text  # Under test.
from po_rag.retrieval import Bm25Retriever, HybridRetriever, make_retriever, rrf_merge
from po_rag.vector_store import SearchHit  # Test data.


def _hit(chunk_id: str, score: float = 0.0, title: str | None = None) -> SearchHit:
    """Small hit whose text names its id, so fakes can score by text."""
    return SearchHit(chunk_id, "doc", f"text {chunk_id}", (1,), ("1",), title, score)


class ReverseReranker:
    """Fake reranker: reverses the list and remembers how many hits it was given."""

    def __init__(self) -> None:
        self.seen = 0  # Size of the last candidate pool.

    def rerank(self, question: str, hits: Sequence[SearchHit]) -> list[SearchHit]:
        """Return the hits in opposite order."""
        self.seen = len(hits)
        return list(reversed(hits))


class FakeConnection:
    """Context manager in place of psycopg.connect(...); never talks to a database."""

    def __enter__(self) -> FakeConnection:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def test_rrf_scores_and_prefers_hits_found_by_both_lists() -> None:
    """b is second in both lists and beats a and c, which are first in only one."""
    merged = rrf_merge([[_hit("a"), _hit("b")], [_hit("c"), _hit("b")]])
    assert [h.chunk_id for h in merged] == ["b", "a", "c"]  # a and c tie: ordered by id.
    assert merged[0].score == pytest.approx(2 / 62)  # 1/(60+2) from each list.
    assert merged[1].score == pytest.approx(1 / 61)


def test_rrf_edge_cases() -> None:
    """Empty lists are fine (BM25 may find nothing); a negative constant is refused."""
    assert rrf_merge([[], []]) == []
    assert [h.chunk_id for h in rrf_merge([[], [_hit("a"), _hit("b")]])] == ["a", "b"]
    with pytest.raises(ValueError, match="k must be"):
        rrf_merge([], k=-1)


@pytest.fixture
def fake_searches(monkeypatch: pytest.MonkeyPatch) -> None:
    """BM25 returns b0..b29, vector search v0..v29, without a database."""

    def fake_bm25(conn: object, question: str, k: int, strategy: str | None) -> list[SearchHit]:
        return [_hit(f"b{i:02}") for i in range(30)][:k]

    def fake_vector(
        conn: object, vector: list[float], k: int, strategy: str | None
    ) -> list[SearchHit]:
        return [_hit(f"v{i:02}") for i in range(30)][:k]

    monkeypatch.setattr(retrieval, "search_bm25", fake_bm25)
    monkeypatch.setattr(retrieval, "search", fake_vector)
    monkeypatch.setattr(psycopg, "connect", lambda *a, **kw: FakeConnection())


@pytest.mark.usefixtures("fake_searches")
def test_hybrid_interleaves_both_lists() -> None:
    """Without a reranker the RRF order is returned, cut to k."""
    hits = HybridRetriever("unused", HashingEmbedder()).retrieve("Frage", 4)
    assert [h.chunk_id for h in hits] == ["b00", "v00", "b01", "v01"]


@pytest.mark.usefixtures("fake_searches")
def test_reranker_sees_only_top_n_but_never_fewer_than_k() -> None:
    """The pool is rerank_top_n; a larger k widens it so k hits can still be returned."""
    reranker = ReverseReranker()
    retriever = HybridRetriever("unused", HashingEmbedder(), reranker, rerank_top_n=6)
    hits = retriever.retrieve("Frage", 2)
    assert reranker.seen == 6
    assert [h.chunk_id for h in hits] == ["v02", "b02"]  # Last two of the pool, reversed.
    assert len(retriever.retrieve("Frage", 10)) == 10


def test_cross_encoder_sorts_by_model_score(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pairs are (question, title + text); hits come back sorted with the model's score."""
    calls: list[list[tuple[str, str]]] = []  # Pairs the fake model received.

    class FakeCrossEncoder:
        """Gives the second pair the highest score."""

        def __init__(self, name: str, device: str | None, max_length: int) -> None:
            assert max_length == 512  # Longer pairs must be cut, not crash.

        def predict(
            self, pairs: list[tuple[str, str]], batch_size: int, show_progress_bar: bool
        ) -> list[float]:
            """Record the input, return fixed scores."""
            calls.append(pairs)
            return [0.1, 0.9]

    fake_module = SimpleNamespace(CrossEncoder=FakeCrossEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    reranker = CrossEncoderReranker("fake")
    result = reranker.rerank("Frage", [_hit("a", title="§ 1 Titel"), _hit("b")])
    assert [(h.chunk_id, h.score) for h in result] == [("b", 0.9), ("a", 0.1)]
    assert calls == [[("Frage", "§ 1 Titel\ntext a"), ("Frage", "text b")]]
    assert reranker.rerank("Frage", []) == []  # Empty input never reaches the model.
    assert len(calls) == 1


def test_missing_extra_gives_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without sentence-transformers the message names the extra to install."""
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # None = import fails.
    with pytest.raises(ImportError, match="embed"):
        CrossEncoderReranker()


def test_rerank_text_without_title() -> None:
    """A chunk outside any § has no title line."""
    assert rerank_text(_hit("a")) == "text a"


def test_factory_builds_the_configured_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each mode gets its class; the cross-encoder is loaded only for hybrid_rerank."""
    loaded: list[str] = []  # Reranker models that were requested.

    def fake_reranker(name: str) -> ReverseReranker:
        loaded.append(name)
        return ReverseReranker()

    monkeypatch.setattr(retrieval, "make_embedder", lambda kind, model: HashingEmbedder())
    monkeypatch.setattr(retrieval, "CrossEncoderReranker", fake_reranker)
    assert isinstance(make_retriever(Settings(retrieval_mode="bm25")), Bm25Retriever)
    assert isinstance(make_retriever(Settings(retrieval_mode="vector")), PgVectorRetriever)
    plain = make_retriever(Settings(retrieval_mode="hybrid"))
    assert isinstance(plain, HybridRetriever) and plain.reranker is None
    assert loaded == []
    full = make_retriever(Settings(retrieval_mode="hybrid_rerank", reranker_model="m"))
    assert isinstance(full, HybridRetriever) and full.reranker is not None
    assert loaded == ["m"]
    with pytest.raises(ValueError, match="unknown retrieval mode"):
        make_retriever(Settings(retrieval_mode="magic"))
