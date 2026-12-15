# Shared pytest fixtures: builds two small, synthetic regulation PDFs with PyMuPDF.
# Why generated instead of committed binaries: the files are tiny, deterministic, reviewable as
# code, and we know exactly which § and headings they contain, so tests can assert precisely.
# The two PDFs cover two common layouts:
#   1. Bachelor PO: bold headings, table of contents, running header + "Seite n von m" footer,
#      a bare "§ 2" heading with the title on the next line, a § that crosses a page break,
#      a hyphenated word, a wrapped "§ 4 Abs. 2" reference, § 3a, and an annex.
#   2. Master PO: no bold, headings only by larger font, "Abschnitt" heading, "- n -" footer,
#      and an empty page that simulates a scanned page without text layer.

from __future__ import annotations  # Modern type hints.

from pathlib import Path  # File paths.

import pymupdf  # Used here only to *write* the fixture PDFs.
import pytest  # Fixture decorator.

REGULAR = "helv"  # PyMuPDF short name for the built-in Helvetica font.
BOLD = "hebo"  # Built-in Helvetica-Bold.
LEFT = 72.0  # Left margin in points (1 inch).
LINE_GAP = 1.4  # Line height as a multiple of font size.

# A page script is a list of (y, lines, font, size): each entry is one paragraph (one
# insert_text call -> one PyMuPDF text block), starting at baseline y.
Paragraph = tuple[float, list[str], str, float]


def _write_pdf(path: Path, pages: list[list[Paragraph]], title: str) -> Path:
    """Write a PDF from page scripts and return its path.

    Inputs: target path, one list of paragraphs per page, and a metadata title.
    Output: the path. Fails only if the directory is not writable.
    """
    doc = pymupdf.open()  # New empty in-memory PDF.
    for script in pages:  # One script per page.
        page = doc.new_page(width=595, height=842)  # A4 portrait in points.
        for y, lines, font, size in script:  # Draw each paragraph.
            page.insert_text(
                (LEFT, y),
                "\n".join(lines),
                fontname=font,
                fontsize=size,
                lineheight=LINE_GAP,  # Multi-line string -> consecutive lines, one block.
            )
    doc.set_metadata({"title": title})  # Metadata title (should NOT win over visual title).
    doc.save(path)  # Write to disk.
    doc.close()  # Release the in-memory document.
    return path


HEADER = "Amtliche Mitteilungen der Universität Koblenz Nr. 7/2026"  # Running header text.


@pytest.fixture(scope="session")
def bachelor_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic Bachelor PO with bold headings, TOC, header/footer and an annex (3 pages)."""
    out = tmp_path_factory.mktemp("pdfs") / "po_informatik_bsc_sample.pdf"  # Session temp dir.
    page1: list[Paragraph] = [
        (30, [HEADER], REGULAR, 8),  # Running header (top margin).
        (120, ["Prüfungsordnung für den Bachelorstudiengang", "Informatik (Beispiel)"], BOLD, 16),
        (200, ["Inhaltsverzeichnis"], BOLD, 11),
        (
            225,
            [
                "Teil 1 Allgemeine Bestimmungen",
                "§ 1 Geltungsbereich ........ 2",
                "§ 2 Regelstudienzeit ........ 2",
                "§ 3 Prüfungsausschuss ........ 2",
                "§ 3a Teilzeitstudium ........ 3",
                "Anlage 1 Studienverlaufsplan ........ 3",
            ],
            REGULAR,
            10,
        ),  # TOC entries look like headings but must not open sections.
        (810, ["Seite 1 von 3"], REGULAR, 8),  # Footer page number (bottom margin).
    ]
    page2: list[Paragraph] = [
        (30, [HEADER], REGULAR, 8),
        (110, ["Teil 1 Allgemeine Bestimmungen"], BOLD, 12),
        (140, ["§ 1 Geltungsbereich"], BOLD, 11),
        (
            160,
            [
                "Diese Prüfungsordnung regelt die Bachelorprü-",  # Hyphenated across the line.
                "fung im Studiengang Informatik.",
            ],
            REGULAR,
            10,
        ),
        (210, ["§ 2"], BOLD, 11),  # Bare § number, title on the next line.
        (226, ["Regelstudienzeit"], BOLD, 11),
        (
            250,
            [
                "Die Regelstudienzeit beträgt sechs Semester. Für Bachelor-",  # Compound hyphen.
                "und Masterstudiengänge gilt",
                "§ 4 Abs. 2 der Rahmenordnung entsprechend.",  # Wrapped reference, not a heading.
            ],
            REGULAR,
            10,
        ),
        (320, ["§ 3 Prüfungsausschuss"], BOLD, 11),
        (
            340,
            ["(1) Für die Organisation der Prüfungen wird ein Prüfungsausschuss gebildet."],
            REGULAR,
            10,
        ),
        (810, ["Seite 2 von 3"], REGULAR, 8),
    ]
    page3: list[Paragraph] = [
        (30, [HEADER], REGULAR, 8),
        (
            110,
            [
                "(2) Der Prüfungsausschuss achtet darauf, dass die Bestimmungen eingehalten",
                "werden.",
            ],
            REGULAR,
            10,
        ),  # § 3 continues from page 2.
        (160, ["§ 3a Teilzeitstudium"], BOLD, 11),
        (180, ["Ein Studium in Teilzeit ist auf Antrag möglich."], REGULAR, 10),
        (230, ["Anlage 1: Studienverlaufsplan"], BOLD, 12),
        (255, ["1. Semester: Grundlagen der Programmierung, Mathematik I"], REGULAR, 10),
        (810, ["Seite 3 von 3"], REGULAR, 8),
    ]
    return _write_pdf(out, [page1, page2, page3], title="Microsoft Word - po_final.docx")


@pytest.fixture(scope="session")
def master_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic Master PO: headings by font size only, '- n -' footer, one empty page."""
    out = tmp_path_factory.mktemp("pdfs") / "mpo_data_science_msc_sample.pdf"
    page1: list[Paragraph] = [
        (100, ["Masterprüfungsordnung Data Science (Beispiel)"], REGULAR, 18),  # Title.
        (150, ["Abschnitt II Prüfungen"], REGULAR, 12),  # Larger font, not bold.
        (180, ["§ 4 Prüfungsleistungen"], REGULAR, 12),
        (
            200,
            ["Prüfungsleistungen werden schriftlich, mündlich oder als Projekt erbracht."],
            REGULAR,
            10,
        ),
        (240, ["§ 4a Nachteilsausgleich"], REGULAR, 12),
        (
            260,
            ["Studierende mit Behinderung können einen Nachteilsausgleich beantragen."],
            REGULAR,
            10,
        ),
        (815, ["- 1 -"], REGULAR, 9),
    ]
    page2: list[Paragraph] = []  # Empty page: stands in for a scanned page without text.
    page3: list[Paragraph] = [
        (100, ["Über den Antrag entscheidet der Prüfungsausschuss."], REGULAR, 10),  # § 4a cont.
        (140, ["§ 5 Masterarbeit"], REGULAR, 12),
        (160, ["Die Masterarbeit ist innerhalb von sechs Monaten anzufertigen."], REGULAR, 10),
        (815, ["- 3 -"], REGULAR, 9),
    ]
    return _write_pdf(out, [page1, page2, page3], title="")
