# Integration tests for po_rag.parsing.parse_pdf on the two synthetic regulation PDFs
# built in conftest.py, plus the JSONL command-line entry point.
# Optional: drop real public PDFs into data/raw/ and the last test smoke-tests them too.

from __future__ import annotations  # Modern type hints.

import json  # Reading the CLI's JSONL output.
from pathlib import Path  # Paths.

import pytest  # Test framework.

from po_rag.parsing import ParsedDocument, parse_pdf
from po_rag.parsing.__main__ import main as cli_main
from po_rag.sources import load_sources

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"  # Optional real PDFs (gitignored).


@pytest.fixture(scope="module")
def bachelor(bachelor_pdf: Path) -> ParsedDocument:
    """Parse the Bachelor fixture once per module (parsing is the slow part)."""
    return parse_pdf(bachelor_pdf)


@pytest.fixture(scope="module")
def master(master_pdf: Path) -> ParsedDocument:
    """Parse the Master fixture once per module."""
    return parse_pdf(master_pdf)


# ---------- PDF 1: bold headings, TOC, header/footer, annex ----------


def test_bachelor_pages_and_title(bachelor: ParsedDocument) -> None:
    """One record per page, 1-based numbers, visual title beats the junk metadata title."""
    assert [p.page_number for p in bachelor.pages] == [1, 2, 3]
    assert bachelor.doc_id == "po_informatik_bsc_sample"
    assert bachelor.title == "Prüfungsordnung für den Bachelorstudiengang Informatik (Beispiel)"


def test_bachelor_sections_found_and_toc_ignored(bachelor: ParsedDocument) -> None:
    """All four §§ are found once; TOC entries on page 1 do not create sections."""
    assert bachelor.section_numbers() == ["1", "2", "3", "3a"]
    assert bachelor.pages[0].section_numbers == ()  # Page 1 only has title + TOC.


def test_bachelor_section_metadata_per_page(bachelor: ParsedDocument) -> None:
    """§ 3 crosses the page break, so it is listed on page 2 and page 3."""
    assert bachelor.pages[1].section_numbers == ("1", "2", "3")
    assert bachelor.pages[2].section_numbers == ("3", "3a")


def test_bachelor_reference_is_not_a_section(bachelor: ParsedDocument) -> None:
    """The wrapped "§ 4 Abs. 2 ..." line stays inside § 2."""
    assert "4" not in bachelor.section_numbers()
    sec2 = [s for s in bachelor.segments if s.section_number == "2"]
    assert len(sec2) == 1
    assert "§ 4 Abs. 2 der Rahmenordnung" in sec2[0].text


def test_bachelor_bare_section_number_takes_title_from_next_line(
    bachelor: ParsedDocument,
) -> None:
    """ "§ 2" on its own line gets "Regelstudienzeit" as title."""
    sec2 = next(s for s in bachelor.segments if s.section_number == "2")
    assert sec2.section_title == "Regelstudienzeit"


def test_bachelor_continuation_segment_keeps_section(bachelor: ParsedDocument) -> None:
    """The first text on page 3 still belongs to § 3 Prüfungsausschuss."""
    first_p3 = next(s for s in bachelor.segments if s.page_number == 3)
    assert (first_p3.section_number, first_p3.section_title) == ("3", "Prüfungsausschuss")
    assert first_p3.text.startswith("(2) Der Prüfungsausschuss")


def test_bachelor_headings(bachelor: ParsedDocument) -> None:
    """Teil heading is attached to §§; annex text has no § but the annex heading."""
    sec1 = next(s for s in bachelor.segments if s.section_number == "1")
    assert sec1.heading == "Teil 1 Allgemeine Bestimmungen"
    annex = bachelor.segments[-1]
    assert annex.section_number is None
    assert annex.heading == "Anlage 1: Studienverlaufsplan"
    assert "Grundlagen der Programmierung" in annex.text
    assert bachelor.pages[2].headings == (
        "Teil 1 Allgemeine Bestimmungen",
        "Anlage 1: Studienverlaufsplan",
    )


def test_bachelor_headers_footers_removed(bachelor: ParsedDocument) -> None:
    """Running header and "Seite n von m" never reach page text."""
    for page in bachelor.pages:
        assert "Amtliche Mitteilungen" not in page.text
        assert "Seite" not in page.text


def test_bachelor_text_cleaning(bachelor: ParsedDocument) -> None:
    """Hyphenated word re-joined, compound hyphen and umlauts kept."""
    text = bachelor.pages[1].text
    assert "Bachelorprüfung im Studiengang" in text
    assert "Bachelor- und Masterstudiengänge" in text


def test_segments_never_cross_pages_and_are_ordered(bachelor: ParsedDocument) -> None:
    """Segment page numbers are non-decreasing and every segment has text."""
    pages = [s.page_number for s in bachelor.segments]
    assert pages == sorted(pages)
    assert all(s.text.strip() for s in bachelor.segments)


# ---------- PDF 2: font-size headings, empty page ----------


def test_master_sections_from_font_size(master: ParsedDocument) -> None:
    """Without bold, larger font is enough to detect § headings and Abschnitt."""
    assert master.section_numbers() == ["4", "4a", "5"]
    assert master.pages[0].headings == ("Abschnitt II Prüfungen",)
    titles = {s.section_number: s.section_title for s in master.segments if s.section_number}
    assert titles == {"4": "Prüfungsleistungen", "4a": "Nachteilsausgleich", "5": "Masterarbeit"}


def test_master_empty_page_flagged_and_section_carries_over(master: ParsedDocument) -> None:
    """Page 2 has no text -> needs_ocr; § 4a continues on page 3 after the gap."""
    assert master.pages[1].needs_ocr
    assert master.pages[1].text == ""
    assert not master.pages[0].needs_ocr
    assert master.pages[2].section_numbers == ("4a", "5")


def test_master_footer_removed(master: ParsedDocument) -> None:
    """ "- 1 -" style page numbers are removed."""
    assert all("- 1 -" not in p.text and "- 3 -" not in p.text for p in master.pages)


# ---------- errors and CLI ----------


def test_missing_file_raises(tmp_path: Path) -> None:
    """A missing path gives a clear FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        parse_pdf(tmp_path / "nope.pdf")


def test_cli_writes_jsonl(bachelor_pdf: Path, master_pdf: Path, tmp_path: Path) -> None:
    """The CLI writes one JSONL per PDF with the Segment fields; bad files give exit 1."""
    assert cli_main([str(bachelor_pdf), str(master_pdf), "--out", str(tmp_path)]) == 0
    rows = [
        json.loads(line)
        for line in (tmp_path / "po_informatik_bsc_sample.jsonl").read_text("utf-8").splitlines()
    ]
    assert {r["section_number"] for r in rows} >= {"1", "2", "3", "3a"}
    assert set(rows[0]) == {
        "doc_id",
        "page_number",
        "section_number",
        "section_title",
        "heading",
        "text",
    }
    assert cli_main([str(tmp_path / "missing.pdf"), "--out", str(tmp_path)]) == 1


@pytest.mark.skipif(not any(RAW_DIR.glob("*.pdf")), reason="no real PDFs in data/raw")
def test_real_pdfs_smoke() -> None:
    """Optional: every real PDF in data/raw parses; regulations (not Modulhandbücher, which
    are module tables without §§) must yield at least one §. Kinds come from data/sources.csv."""
    kinds = {s.doc_id: s.kind for s in load_sources()}  # doc_id -> document type.
    for pdf in sorted(RAW_DIR.glob("*.pdf")):
        doc = parse_pdf(pdf)
        assert doc.pages, pdf
        if kinds.get(pdf.stem) != "modulhandbuch":  # Unknown files are treated as regulations.
            assert doc.section_numbers(), f"no § found in {pdf.name}"
