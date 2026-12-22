# Reranking: re-order a short candidate list with a cross-encoder. Used by
# po_rag.retrieval.HybridRetriever as the last step before the chunks go into the LLM prompt.
# Bi-encoder (embedder.py): question and chunk are encoded separately, so chunk vectors can be
# stored and searched in an index: fast, but the two texts never "see" each other.
# Cross-encoder (here): question + chunk go through the model TOGETHER and give one relevance
# score: more precise, but one forward pass per pair, so only affordable for a few candidates.

from __future__ import annotations  # Modern type hints.

from collections.abc import Sequence  # Abstract input types.
from dataclasses import replace  # Copy a frozen hit with a new score.
from typing import Any, Protocol  # Untyped optional library; reranker interface.

from po_rag.config import DEFAULT_RERANKER_MODEL  # Default Hugging Face model id.
from po_rag.vector_store import SearchHit  # What we re-order.


class Reranker(Protocol):
    """Anything that re-orders hits by relevance to a question.

    Why an interface: tests use a fake without a model download, and a hosted rerank API could
    be added without touching the retriever.
    """

    def rerank(self, question: str, hits: Sequence[SearchHit]) -> list[SearchHit]:
        """Return the same hits, best first, with `score` replaced by the relevance score."""
        ...


def rerank_text(hit: SearchHit) -> str:
    """Build the text the cross-encoder reads for one hit: § title line + chunk text.

    Why the title: the second half of a split § no longer contains its topic (same reason as
    the context header at embedding time). Input: hit. Output: string. Cannot fail.
    """
    return f"{hit.section_title}\n{hit.text}" if hit.section_title else hit.text


class CrossEncoderReranker:
    """Local cross-encoder via sentence-transformers (the optional [embed] extra).

    Inputs: model_name (HF id), device (None = auto), batch_size (pairs per forward pass).
    What can go wrong: ImportError if the extra is missing; the first use downloads the model
    (~470 MB); pairs longer than 512 tokens are cut at the end, so the tail of a long chunk is
    not judged.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        try:  # Lazy import: torch is heavy, and unit tests/CI never need it.
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # Say what to do instead of showing a bare traceback.
            raise ImportError(
                'sentence-transformers is not installed; run: pip install -e ".[embed]" '
                "(or set PO_RAG_RETRIEVAL_MODE to a mode without a reranker)"
            ) from exc
        self.model_name = model_name  # Kept for the eval report.
        self.batch_size = batch_size  # Bigger = faster on GPU, more memory.
        self._model: Any = CrossEncoder(model_name, device=device, max_length=512)

    def rerank(self, question: str, hits: Sequence[SearchHit]) -> list[SearchHit]:
        """Score every (question, chunk) pair and sort by that score. See the protocol."""
        if not hits:  # Nothing to score; the model would fail on an empty batch.
            return []
        pairs = [(question, rerank_text(h)) for h in hits]  # One model input per candidate.
        scores = self._model.predict(
            pairs,
            batch_size=self.batch_size,  # Pairs per forward pass.
            show_progress_bar=False,  # Keep server and CLI output clean.
        )
        scored = [replace(h, score=float(s)) for h, s in zip(hits, scores, strict=True)]
        return sorted(scored, key=lambda h: h.score, reverse=True)  # Stable: ties keep RRF order.
