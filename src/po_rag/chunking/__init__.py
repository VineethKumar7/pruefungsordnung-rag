# po_rag.chunking: stage 2 of the RAG pipeline (Segments -> Chunks for embedding).
# Re-exports the public API so callers write `from po_rag.chunking import section_chunks`.

from po_rag.chunking.chunker import (  # Strategy functions and helpers.
    chunk_document,
    chunk_stats,
    count_tokens,
    fixed_size_chunks,
    section_chunks,
)
from po_rag.chunking.models import Chunk, ChunkStats, Strategy  # Data classes / type alias.

# __all__ documents the public API and controls `from po_rag.chunking import *`.
__all__ = [
    "Chunk",
    "ChunkStats",
    "Strategy",
    "chunk_document",
    "chunk_stats",
    "count_tokens",
    "fixed_size_chunks",
    "section_chunks",
]
