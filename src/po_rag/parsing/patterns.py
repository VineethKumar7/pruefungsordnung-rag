# Text patterns for German exam regulations (Prüfungsordnungen), as pure functions.
# Sits under pdf_parser.py: the parser extracts lines with PyMuPDF and asks these helpers
# "is this a § heading?", "is this a page number?", etc. Keeping the rules here, free of any
# PDF library, makes them easy to unit-test and to tune for new document layouts.

from __future__ import annotations  # Allows modern type-hint syntax everywhere.

import re  # Regular expressions for the layout rules.
from dataclasses import dataclass  # Small result type for a matched § heading.

# "§ 3 Regelstudienzeit", "§3a Teilzeitstudium", "§ 12. Wiederholung" or just "§ 2".
# The number may carry one lowercase letter (inserted sections such as § 3a). A line that starts
# with "§§" (a reference to several sections) does not match because the 2nd char is not a digit.
SECTION_RE = re.compile(r"^§\s*(?P<number>\d+[a-z]?)(?![\d])\.?\s*(?P<title>.*)$")

# Words that start a legal *reference* rather than a heading: "§ 4 Abs. 2 gilt entsprechend".
# Such lines appear when a sentence wraps right before a "§", and must not open a new section.
REFERENCE_START_RE = re.compile(
    r"^(Abs\.|Absatz|Satz|S\.|Nr\.|Nummer|Buchst\.|lit\.|bis\b|und\b|oder\b|ff\.|f\.)"
)

# Structural headings above the § level: "Teil 2: Prüfungen", "Abschnitt III", "Kapitel 1".
STRUCTURE_RE = re.compile(r"^(Teil|Abschnitt|Unterabschnitt|Kapitel)\s+(\d+|[IVXLC]+)\b")

# Annex headings: "Anlage 1", "Anhang A: Modulübersicht". Text after these is not part of any §.
ANNEX_RE = re.compile(r"^(Anlage|Anhang)(\s+(\d+|[IVXLC]+|[A-Z]))?\b")

# Table-of-contents heading. While inside a TOC, "§ n Title" lines are entries, not sections.
TOC_RE = re.compile(r"^(Inhaltsverzeichnis|Inhaltsübersicht|Inhalt)\s*:?$", re.IGNORECASE)

# Dot leaders with a trailing page number in TOC entries: "§ 1 Geltungsbereich ........ 3".
TOC_LEADER_RE = re.compile(r"\s*\.{3,}\s*\d+\s*$")

# Lines that are only a page number: "3", "- 3 -", "Seite 3", "Seite 3 von 12", "3/12".
PAGE_NUMBER_RE = re.compile(r"^(-\s*)?(Seite\s+)?\d+(\s*(von|/)\s*\d+)?(\s*-)?$", re.IGNORECASE)

# A word broken at the end of a line: lowercase letter followed by "-" ("Prü-" / "fung").
HYPHEN_END_RE = re.compile(r"[a-zäöüß]-$")

# Words that follow a *kept* hyphen in German elliptical compounds: "Bachelor- und Master...",
# "Lehr- oder Lernformen". If the next line starts with one of these, the hyphen is real.
ELLIPSIS_FOLLOWERS = frozenset({"und", "oder", "bzw.", "sowie", "bis", "als", "noch", "wie"})

# Max length of an unstyled line we are still willing to treat as a heading. Real headings are
# short; a long line starting with "§" is almost always wrapped body text.
MAX_UNSTYLED_HEADING_LEN = 80


@dataclass(frozen=True)
class SectionHeading:
    """Result of recognising a § heading line.

    Fields:
        number: The § number as text ("3", "3a").
        title: The heading title on the same line, or "" if the title is on the next line.
    """

    number: str  # § number without the "§" sign.
    title: str  # Title text, may be empty.


def match_section_heading(line: str, *, styled: bool) -> SectionHeading | None:
    """Decide whether a text line opens a new § section, and parse it.

    Why: § numbers are the citation unit students and examiners use ("siehe § 15"), so they are
    the most important metadata. But "§" also appears in references, so a plain regex is not
    enough; we combine the pattern with typography and wording cues.

    Inputs:
        line: One visual line of text, already stripped.
        styled: True if the line is bold or set in a larger font than the body text. Most
            regulations typeset § headings this way, which is the strongest signal we have.

    Output: a SectionHeading, or None if the line is not a § heading.

    What can go wrong: an unstyled body line that starts with "§ 5 Hochschulgesetz ..." and has
    no reference word could be accepted (false positive); an unusual heading such as
    "§ 5 Abs. 1 bleibt unberührt" (repealed text) would be rejected (false negative).
    """
    m = SECTION_RE.match(line)  # Try the basic "§ <number> <title>" shape.
    if m is None:  # Not even shaped like a § line.
        return None
    number = m.group("number")  # E.g. "3a".
    title = TOC_LEADER_RE.sub("", m.group("title")).strip()  # Drop TOC dot leaders, trim spaces.
    if REFERENCE_START_RE.match(title):  # "§ 4 Abs. 2 ..." is a reference, never a heading.
        return None
    if styled or title == "":  # Bold/large text, or a bare "§ 2" line, is trusted as a heading.
        return SectionHeading(number=number, title=title)
    # Unstyled lines need extra evidence: short, title starts with a capital (German nouns do),
    # and no sentence-ending punctuation (headings rarely end with "." or ",").
    if (
        len(line) <= MAX_UNSTYLED_HEADING_LEN
        and title[:1].isupper()
        and not title.endswith((".", ",", ";", ":"))
    ):
        return SectionHeading(number=number, title=title)
    return None  # Looks like wrapped body text.


def is_structure_heading(line: str, *, styled: bool) -> bool:
    """Return True for a Teil/Abschnitt/Kapitel heading line.

    Why: these headings group §§ ("Teil 2: Prüfungen") and are useful context metadata.
    Inputs: the stripped line and whether it is bold/large. Output: bool.
    What can go wrong: a body sentence starting with "Teil 2 ..." would match if styled or short;
    the length/punctuation guard below keeps that rare.
    """
    if not STRUCTURE_RE.match(line):  # Must start with the keyword and a number.
        return False
    # Accept styled lines directly; unstyled ones only if short and not a full sentence.
    return styled or (len(line) <= MAX_UNSTYLED_HEADING_LEN and not line.endswith("."))


def is_annex_heading(line: str, *, styled: bool) -> bool:
    """Return True for an annex heading ("Anlage 1: Studienverlaufsplan").

    Why: annexes come after the last §; without this rule their text would be attributed to the
    final § of the regulation, producing wrong citations.
    Inputs: the stripped line and whether it is bold/large. Output: bool.
    What can go wrong: a body sentence such as "Anlage 2 enthält ..." is rejected only if it is
    unstyled and long or ends with a full stop.
    """
    if not ANNEX_RE.match(line):  # Must start with "Anlage" or "Anhang".
        return False
    return styled or (len(line) <= MAX_UNSTYLED_HEADING_LEN and not line.endswith("."))


def is_toc_heading(line: str) -> bool:
    """Return True if the line starts a table of contents ("Inhaltsverzeichnis").

    Why: TOC entries look exactly like § headings; the parser switches to "TOC mode" after
    this line so the entries do not create empty sections. Input: stripped line. Output: bool.
    """
    return TOC_RE.match(line) is not None  # Whole-line match, case-insensitive.


def is_page_number(line: str) -> bool:
    """Return True if the line is only a page number ("3", "Seite 3 von 12", "- 3 -").

    Why: page numbers are layout noise that would otherwise end up inside chunks.
    Input: stripped line. Output: bool.
    """
    return PAGE_NUMBER_RE.match(line) is not None  # Whole-line match.


def normalise_for_repeat_check(line: str) -> str:
    """Map a line to a key that is identical for repeated headers/footers on different pages.

    Why: running headers often contain the page number ("Amtliche Mitteilungen Nr. 5, Seite 3"),
    so we replace every digit run with "#" before counting how often a line repeats.
    Input: a line. Output: the normalised key (lowercased, digits replaced, spaces collapsed).
    """
    key = re.sub(r"\d+", "#", line)  # "Seite 3" and "Seite 4" both become "Seite #".
    return re.sub(r"\s+", " ", key).strip().lower()  # Make whitespace and case irrelevant.


def join_lines(lines: list[str]) -> str:
    """Join visual lines into running text, repairing words hyphenated across line breaks.

    Why: PDFs store visual lines, so "Prü-" / "fung" must become "Prüfung" or search and
    embeddings see two half-words. Compound words such as "Bachelor-" / "und Masterstudium"
    must keep their hyphen, which is why we only join when the hyphen follows a lowercase
    letter AND the next line starts lowercase AND its first word is not a conjunction such as
    "und"/"oder" (German elliptical compounds).

    Input: stripped lines in reading order. Output: one string; lines are joined with a space,
    except hyphenated words, which are joined without hyphen and space.

    What can go wrong: a genuine hyphenated compound broken exactly at its hyphen before a
    lowercase word (rare in German, e.g. "E-" / "mail") loses its hyphen.
    """
    out = ""  # The text built so far.
    for line in lines:  # Process lines in reading order.
        if not line:  # Skip empty lines; they carry no text.
            continue
        if not out:  # First non-empty line: nothing to join with yet.
            out = line
        elif (
            HYPHEN_END_RE.search(out)  # Previous line ends with letter + "-" ("Prü-").
            and line[:1].islower()  # Next line continues a word ("fung ...").
            and line.split()[0] not in ELLIPSIS_FOLLOWERS  # Not "Bachelor-" + "und ...".
        ):
            out = out[:-1] + line  # Drop the hyphen and glue the word back together.
        else:
            out = f"{out} {line}"  # Normal line break becomes a single space.
    return out
