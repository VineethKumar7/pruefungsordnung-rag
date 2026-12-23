# Tests for source documents (src/po_rag/documents.py), the page image endpoint and serving the
# built UI. The PDF is the synthetic Bachelor PO from conftest.py, so no download is needed.

from __future__ import annotations  # Modern type hints.

import shutil  # Copies the generated PDF into a fake data folder.
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_answer import FakeLLM, FakeRetriever  # Fakes shared with the unit tests.

from po_rag.api import create_app
from po_rag.config import DEFAULT_DATA_DIR, Settings, load_settings
from po_rag.documents import DocumentStore, PageNotFound
from po_rag.vector_store import SearchHit

PDF_URL = "https://www.uni-koblenz.de/po.pdf"  # Never requested, only passed through.


@pytest.fixture
def data_dir(tmp_path: Path, bachelor_pdf: Path) -> Path:
    """Data folder with two listed documents, of which only "po_test" is downloaded."""
    (tmp_path / "raw").mkdir()
    shutil.copy(bachelor_pdf, tmp_path / "raw" / "po_test.pdf")
    shutil.copy(bachelor_pdf, tmp_path / "secret.pdf")  # Outside raw/: must stay unreachable.
    row = f"pruefungsordnung,Test-PO,Informatik,{PDF_URL},{PDF_URL},"  # Empty hash = not pinned.
    (tmp_path / "sources.csv").write_text(
        f"doc_id,kind,title,program,url,landing_page,sha256\npo_test,{row}\npo_missing,{row}\n",
        encoding="utf-8",
    )
    return tmp_path


def _client(data_dir: Path, ui_dir: Path | None = None) -> TestClient:
    """App on the fake data folder. The UI folder defaults to one that does not exist, so a
    local `npm run build` cannot change the test result."""
    hit = SearchHit("c1", "po_test", "Text", (2,), ("1",), "Geltungsbereich", 0.9)
    settings = Settings(data_dir=data_dir, ui_dir=ui_dir or data_dir / "no-ui")
    return TestClient(create_app(settings, retriever=FakeRetriever([hit]), llm=FakeLLM("Ja [1].")))


def test_page_endpoint_returns_png(data_dir: Path) -> None:
    """A listed, downloaded document gives a cacheable PNG; different pages differ."""
    client = _client(data_dir)
    first, second = (client.get(f"/documents/po_test/pages/{n}") for n in (1, 2))
    assert first.status_code == second.status_code == 200
    assert first.headers["content-type"] == "image/png"
    assert "max-age" in first.headers["cache-control"]
    assert first.content.startswith(b"\x89PNG")  # Signature of every PNG file.
    assert first.content != second.content


@pytest.mark.parametrize(
    "path",
    [
        "po_unknown/pages/1",  # Not in sources.csv.
        "po_missing/pages/1",  # Listed, but the PDF was never downloaded.
        "po_test/pages/0",  # Pages are 1-based; 0 must not become the last page.
        "po_test/pages/99",  # Behind the last page.
        "..%2Fsecret/pages/1",  # Path traversal attempt.
    ],
)
def test_page_endpoint_404(data_dir: Path, path: str) -> None:
    """Everything that does not exist is a 404 and never leaks a file system path."""
    resp = _client(data_dir).get(f"/documents/{path}")
    assert resp.status_code == 404
    assert str(data_dir) not in resp.text


def test_store_rejects_path_traversal(data_dir: Path) -> None:
    """Same check without HTTP, where no router or client can normalise the id first."""
    with pytest.raises(PageNotFound):
        DocumentStore(data_dir).render_page("../secret", 1)


def test_store_without_source_list_is_empty(tmp_path: Path) -> None:
    """A missing sources.csv disables previews but does not stop the API."""
    assert DocumentStore(tmp_path).get("po_test") is None


def test_ask_includes_title_and_official_link(data_dir: Path) -> None:
    """Sources carry the human title and PDF link from sources.csv."""
    body = _client(data_dir).post("/ask", json={"question": "Wie oft?"}).json()
    assert body["sources"][0]["doc_title"] == "Test-PO"
    assert body["sources"][0]["pdf_url"] == PDF_URL


def test_ui_is_served_only_if_built(data_dir: Path, tmp_path: Path) -> None:
    """With a build, "/" is the UI and the API routes still win; without one, "/" is 404."""
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<title>UI</title>", encoding="utf-8")
    with_ui = _client(data_dir, dist)
    assert "<title>UI</title>" in with_ui.get("/").text
    assert with_ui.get("/health").json()["status"] == "ok"
    assert _client(data_dir).get("/").status_code == 404


def test_folder_settings() -> None:
    """Folders default to the checkout and can be overridden (needed in Docker)."""
    assert load_settings({}).data_dir == DEFAULT_DATA_DIR
    s = load_settings({"PO_RAG_DATA_DIR": "/app/data", "PO_RAG_UI_DIR": "/app/ui"})
    assert (s.data_dir, s.ui_dir) == (Path("/app/data"), Path("/app/ui"))
