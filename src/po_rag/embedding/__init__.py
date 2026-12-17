# po_rag.embedding: stage 3 of the RAG pipeline (Chunk text -> unit-length vectors).
# Re-exports the public API so callers write `from po_rag.embedding import HashingEmbedder`.

from po_rag.embedding.embedder import (  # Interface, implementations and helpers.
    DEFAULT_MODEL,
    Embedder,
    HashingEmbedder,
    ModelProfile,
    SentenceTransformerEmbedder,
    Vector,
    make_embedder,
    passage_text,
    profile_for,
)

# __all__ documents the public API and controls `from po_rag.embedding import *`.
__all__ = [
    "DEFAULT_MODEL",
    "Embedder",
    "HashingEmbedder",
    "ModelProfile",
    "SentenceTransformerEmbedder",
    "Vector",
    "make_embedder",
    "passage_text",
    "profile_for",
]
