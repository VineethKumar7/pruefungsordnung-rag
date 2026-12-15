# Unit tests for the pure text rules in po_rag.parsing.patterns (no PDFs needed).
# Each test pins one layout rule so a later tweak cannot silently break another case.

from __future__ import annotations  # Modern type hints.

import pytest  # Test framework.

from po_rag.parsing.patterns import (
    SectionHeading,
    is_annex_heading,
    is_page_number,
    is_structure_heading,
    is_toc_heading,
    join_lines,
    match_section_heading,
    normalise_for_repeat_check,
)


@pytest.mark.parametrize(
    ("line", "styled", "expected"),
    [
        ("§ 3 Regelstudienzeit", True, SectionHeading("3", "Regelstudienzeit")),  # Classic.
        ("§3a Teilzeitstudium", True, SectionHeading("3a", "Teilzeitstudium")),  # No space + a.
        ("§ 12. Wiederholung", True, SectionHeading("12", "Wiederholung")),  # Trailing dot.
        ("§ 2", False, SectionHeading("2", "")),  # Bare number: title on the next line.
        ("§ 1 Geltungsbereich ........ 2", False, SectionHeading("1", "Geltungsbereich")),  # TOC.
        ("§ 5 Masterarbeit", False, SectionHeading("5", "Masterarbeit")),  # Unstyled but short.
        ("§ 4 Abs. 2 der Rahmenordnung entsprechend.", False, None),  # Reference.
        ("§ 4 Abs. 2", True, None),  # References are rejected even when bold.
        ("§§ 3 und 4 gelten entsprechend", True, None),  # "§§" = several sections.
        ("§ 7 regelt die Einzelheiten der Anmeldung.", False, None),  # Lowercase -> sentence.
        ("Gemäß § 3 gilt", True, None),  # § not at line start.
        ("§ 10 Satz 1", True, None),  # Reference with "Satz".
    ],
)
def test_match_section_heading(line: str, styled: bool, expected: SectionHeading | None) -> None:
    """§ headings are recognised and references/body text are rejected."""
    assert match_section_heading(line, styled=styled) == expected


def test_structure_and_annex_headings() -> None:
    """Teil/Abschnitt and Anlage headings are recognised; long sentences are not."""
    assert is_structure_heading("Teil 2: Prüfungen", styled=False)  # Arabic number.
    assert is_structure_heading("Abschnitt III Schlussbestimmungen", styled=False)  # Roman.
    assert not is_structure_heading("Teilzeitstudium ist möglich", styled=True)  # No number.
    assert is_annex_heading("Anlage 1: Studienverlaufsplan", styled=True)
    assert not is_annex_heading("Anlage 2 enthält den Studienverlaufsplan.", styled=False)


@pytest.mark.parametrize("line", ["3", "Seite 3", "Seite 3 von 12", "- 3 -", "3/12"])
def test_page_numbers(line: str) -> None:
    """Common page-number footers are recognised."""
    assert is_page_number(line)


def test_not_page_number() -> None:
    """Numbered list items and years are not page numbers."""
    assert not is_page_number("(3) Die Prüfung ist bestanden.")
    assert not is_page_number("Nr. 7/2026 Amtliche Mitteilungen")


def test_toc_heading() -> None:
    """Both common German TOC titles are recognised, plain text is not."""
    assert is_toc_heading("Inhaltsverzeichnis")
    assert is_toc_heading("Inhaltsübersicht:")
    assert not is_toc_heading("Inhalt der Prüfung")


def test_normalise_for_repeat_check() -> None:
    """Headers that differ only by page number map to the same key."""
    a = normalise_for_repeat_check("Amtliche Mitteilungen  Nr. 7, Seite 3")
    b = normalise_for_repeat_check("Amtliche Mitteilungen Nr. 7, Seite 14")
    assert a == b


def test_join_lines_dehyphenates_words_but_keeps_compounds() -> None:
    """Broken words are re-joined; "Bachelor- und Master..." keeps its hyphen."""
    assert join_lines(["die Bachelorprü-", "fung im Fach"]) == "die Bachelorprüfung im Fach"
    assert join_lines(["für Bachelor-", "und Masterstudiengänge"]) == (
        "für Bachelor- und Masterstudiengänge"
    )
    assert join_lines(["", "eine Zeile", ""]) == "eine Zeile"  # Empty lines are skipped.
