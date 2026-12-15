# po_rag.parsing: stage 1 of the RAG pipeline (PDF -> page text + § section metadata).
# Re-exports the public API so callers write `from po_rag.parsing import parse_pdf`
# instead of reaching into the individual modules.

from po_rag.parsing.models import ParsedDocument, ParsedPage, Segment  # Data classes.
from po_rag.parsing.pdf_parser import parse_pdf  # Main entry point: path -> ParsedDocument.

# __all__ defines exactly what `from po_rag.parsing import *` exposes (and documents the API).
__all__ = ["ParsedDocument", "ParsedPage", "Segment", "parse_pdf"]
