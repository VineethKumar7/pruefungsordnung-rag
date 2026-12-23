# Source documents for the UI: titles/links from data/sources.csv and PNG images of PDF pages.
# Used by api/app.py so a reader can click a § citation and see the original page. Sits beside
# the RAG pipeline: it reads the same PDFs as ingestion but never touches the vector store.

from __future__ import annotations  # Modern type hints.

import logging  # Warn when the source list is missing instead of crashing the API.
import threading  # PyMuPDF is not thread-safe, so rendering is guarded by a lock.
from pathlib import Path  # File locations.

import pymupdf  # PDF rendering (already a dependency of the parser).

from po_rag.sources import Source, load_sources  # Validated rows of data/sources.csv.

logger = logging.getLogger(__name__)  # Messages show up in the uvicorn log.

# 110 dpi: an A4 page becomes about 910 x 1290 px, readable in the side panel but small to send.
PREVIEW_DPI = 110


class PageNotFound(LookupError):
    """The document, its PDF file or the page number does not exist.

    Why its own type: the API maps exactly this to 404, while a corrupt PDF or a bug stays a
    500. The message is shown to users, so it never contains file system paths.
    """


class DocumentStore:
    """Read-only access to the public PDFs in <data_dir>/raw, limited to sources.csv.

    Why an allowlist: doc_id comes from the URL. It is only ever looked up in the source list
    and never turned into a path unchecked, so "../../etc/passwd" cannot reach the disk.
    Input: data_dir, the folder with sources.csv and raw/. What can go wrong: a missing
    sources.csv only logs a warning (answers still work, previews return 404); an invalid one
    raises SourceError at startup, because that is a mistake in the repo.
    """

    def __init__(self, data_dir: Path) -> None:
        self._raw_dir = data_dir / "raw"  # Where `python -m po_rag.sources` puts the PDFs.
        self._lock = threading.Lock()  # One render at a time, see render_page.
        try:
            rows = load_sources(data_dir / "sources.csv")
        except FileNotFoundError:  # E.g. installed as a package without the data folder.
            logger.warning("no sources.csv in %s: page previews are disabled", data_dir)
            rows = []
        self._sources = {row.doc_id: row for row in rows}  # Lookup by id = the allowlist.

    def get(self, doc_id: str) -> Source | None:
        """Return title and links of a document, or None if it is not in the source list."""
        return self._sources.get(doc_id)

    def render_page(self, doc_id: str, page_number: int) -> bytes:
        """Render one page (1-based, as cited) and return PNG bytes.

        Why an image and not the PDF: it looks the same in every browser, loads one page
        instead of the whole file and needs no PDF viewer in the frontend.
        Raises PageNotFound for an unknown document, a PDF that is not downloaded, or a page
        outside the document. The file is opened per call: simple, and fast enough here.
        """
        if doc_id not in self._sources:  # Allowlist check before any path is built.
            raise PageNotFound(f"unknown document: {doc_id}")
        path = self._raw_dir / f"{doc_id}.pdf"
        if not path.is_file():  # PDFs are not in git, so this is common on a fresh clone.
            raise PageNotFound(f"PDF of {doc_id} is not downloaded")
        # FastAPI runs sync endpoints in several threads; MuPDF keeps global state, and
        # parallel use can crash the whole process. The lock trades speed for safety.
        with self._lock, pymupdf.open(path) as pdf:
            if not 1 <= page_number <= pdf.page_count:
                raise PageNotFound(f"{doc_id} has no page {page_number}")
            pixmap = pdf[page_number - 1].get_pixmap(dpi=PREVIEW_DPI)  # PyMuPDF counts from 0.
            return bytes(pixmap.tobytes("png"))
