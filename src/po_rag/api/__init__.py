# HTTP API package (FastAPI). Outermost layer of the architecture: it only wires requests to
# the pipeline modules (db, later retrieval and answering) and contains no business logic.

from po_rag.api.app import create_app  # Re-export so callers write `from po_rag.api import ...`.

__all__ = ["create_app"]
