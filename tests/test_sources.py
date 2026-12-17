# Tests for the source list and downloader (src/po_rag/sources.py). The network is replaced by
# a fake fetch function, so these are fast and deterministic.

from __future__ import annotations  # Modern type hints.

from pathlib import Path

import pytest

from po_rag.sources import (
    DEFAULT_CSV,
    Source,
    SourceError,
    download_source,
    load_sources,
    main,
    sha256_of,
)

PDF = b"%PDF-1.7\nfake body"  # Smallest thing that passes the PDF magic check.
HEADER = "doc_id,kind,title,program,url,landing_page,sha256\n"
URL = "https://www.uni-koblenz.de/x.pdf"


def _source(sha: str = "") -> Source:
    """A valid Source with an optional pinned hash."""
    return Source("doc_a", "pruefungsordnung", "T", "P", URL, URL, sha)


def _write_csv(tmp_path: Path, *rows: str) -> Path:
    """Write a CSV with the standard header and the given rows; return its path."""
    p = tmp_path / "s.csv"
    p.write_text(HEADER + "".join(r + "\n" for r in rows), encoding="utf-8")
    return p


def test_committed_source_list_is_valid() -> None:
    """data/sources.csv: 5-10 documents, all pinned, both POs and Modulhandbücher."""
    sources = load_sources(DEFAULT_CSV)
    assert 5 <= len(sources) <= 10
    assert all(len(s.sha256) == 64 for s in sources)
    assert {"pruefungsordnung", "modulhandbuch"} <= {s.kind for s in sources}


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (f"a,pruefungsordnung,T,P,http://www.uni-koblenz.de/x.pdf,{URL},", "https"),
        (f"a,pruefungsordnung,T,P,https://evil-uni-koblenz.de/x.pdf,{URL},", "uni-koblenz"),
        (f"a,flyer,T,P,{URL},{URL},", "kind"),
        (f"../a,pruefungsordnung,T,P,{URL},{URL},", "doc_id"),
        (f"a,pruefungsordnung,T,P,{URL},{URL},abc", "sha256"),
    ],
)
def test_invalid_rows_are_rejected(tmp_path: Path, row: str, message: str) -> None:
    """Wrong scheme, foreign host, unknown kind, path-like id or bad hash fail loudly."""
    with pytest.raises(SourceError, match=message):
        load_sources(_write_csv(tmp_path, row))


def test_duplicate_doc_id_is_rejected(tmp_path: Path) -> None:
    """Two rows with the same id would overwrite one file, so it is an error."""
    row = f"a,modulhandbuch,T,P,{URL},{URL},"
    with pytest.raises(SourceError, match="duplicate"):
        load_sources(_write_csv(tmp_path, row, row))


def test_download_then_cached(tmp_path: Path) -> None:
    """First call downloads, second call with a pinned hash does not hit the network."""
    calls: list[str] = []

    def fetch(url: str) -> bytes:
        calls.append(url)
        return PDF

    src = _source(sha256_of(PDF))
    first = download_source(src, tmp_path, fetch=fetch)
    second = download_source(src, tmp_path, fetch=fetch)
    assert (first.status, second.status) == ("downloaded", "cached")
    assert calls == [URL]
    assert (tmp_path / "doc_a.pdf").read_bytes() == PDF
    assert not list(tmp_path.glob("*.part"))  # Temp file was renamed away.


def test_force_redownloads(tmp_path: Path) -> None:
    """force=True ignores the cache."""
    calls: list[str] = []

    def fetch(url: str) -> bytes:
        calls.append(url)
        return PDF

    src = _source(sha256_of(PDF))
    download_source(src, tmp_path, fetch=fetch)
    download_source(src, tmp_path, fetch=fetch, force=True)
    assert len(calls) == 2


def test_hash_mismatch_is_reported_as_changed(tmp_path: Path) -> None:
    """A new upstream version is kept but flagged, not silently accepted."""
    res = download_source(_source("0" * 64), tmp_path, fetch=lambda _u: PDF)
    assert res.status == "changed"
    assert res.sha256 == sha256_of(PDF)


def test_html_instead_of_pdf_is_an_error(tmp_path: Path) -> None:
    """An HTML error/login page must not end up in data/raw as a '.pdf'."""
    with pytest.raises(SourceError, match="not a PDF"):
        download_source(_source(), tmp_path, fetch=lambda _u: b"<!doctype html>")
    assert not (tmp_path / "doc_a.pdf").exists()


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI returns 0 on success, 1 if a download fails, 2 for an invalid CSV."""
    good = _write_csv(tmp_path, f"a,modulhandbuch,T,P,{URL},{URL},")
    out = tmp_path / "raw"
    assert main(["--csv", str(good), "--out", str(out)], fetch=lambda _u: PDF) == 0

    def boom(_u: str) -> bytes:
        raise OSError("network down")

    assert main(["--csv", str(good), "--out", str(out), "--force"], fetch=boom) == 1
    assert "FAIL" in capsys.readouterr().err
    bad = _write_csv(tmp_path, f"a,flyer,T,P,{URL},{URL},")
    assert main(["--csv", str(bad), "--out", str(out)]) == 2
