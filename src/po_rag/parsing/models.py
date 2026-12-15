# Data model for parsed regulation PDFs.
# Sits between the PDF parser (which creates these objects) and the next pipeline stages
# (chunking, embedding) which consume them. Plain frozen dataclasses: no PyMuPDF types leak
# out of the parser, so later stages never need to import the PDF library.

from __future__ import annotations  # Lets type hints reference classes defined later in the file.

from dataclasses import asdict, dataclass, field  # Standard-library tools for value objects.
from typing import Any  # Used for the loosely typed dict returned by to_dict().


@dataclass(frozen=True)
class Segment:
    """A run of text on one page that belongs to exactly one § section.

    Why it exists: a § can span several pages and a page can contain several §§. A segment is
    the smallest unit where both "page" and "section" are unambiguous, so every chunk built from
    it later can cite "§ 3, page 4" correctly.

    Fields:
        doc_id: Stable document id (the PDF file name without extension).
        page_number: 1-based page number, as a human would cite it.
        section_number: The § number as a string ("3", "3a"), or None for text that is not
            inside any § (title page, preamble, annexes).
        section_title: Heading text of the §, e.g. "Regelstudienzeit"; None if unknown.
        heading: The enclosing structural heading ("Teil 2 ...", "Anlage 1 ..."), or None.
        text: Cleaned text of the segment (de-hyphenated, headers/footers removed).

    What can go wrong: if the heading heuristics miss a § heading, its text is attributed to
    the previous section; tests on the fixture PDFs guard the common layouts.
    """

    doc_id: str  # Which document the text came from.
    page_number: int  # 1-based page number.
    section_number: str | None  # "3", "3a" or None outside any §.
    section_title: str | None  # Title of the §, if detected.
    heading: str | None  # Enclosing Teil/Abschnitt/Anlage heading, if any.
    text: str  # The cleaned segment text.

    def to_dict(self) -> dict[str, Any]:
        """Return the segment as a JSON-serialisable dict (used by the JSONL writer).

        Inputs: none. Output: a flat dict with the same keys as the dataclass fields.
        Cannot fail: all fields are already JSON-friendly types (str, int, None).
        """
        return asdict(self)  # asdict copies field values into a new plain dict.


@dataclass(frozen=True)
class ParsedPage:
    """Text of one PDF page plus the section metadata visible on it.

    Why it exists: the task needs "text per page"; page-level records are also what you show a
    user when they click a citation ("open page 4").

    Fields:
        doc_id: Document id, same as in Segment.
        page_number: 1-based page number.
        text: Cleaned full text of the page.
        section_numbers: §§ that have text on this page, in reading order, including a § that
            started on an earlier page and continues here.
        headings: Structural headings (Teil/Abschnitt/Anlage) active on this page, in order.
        needs_ocr: True if the page has (almost) no text layer, i.e. it is probably a scan and
            would need OCR to be searchable.

    What can go wrong: needs_ocr is a simple character-count threshold, so a truly blank page
    is also flagged; that is acceptable because it is only a warning signal.
    """

    doc_id: str  # Document id.
    page_number: int  # 1-based page number.
    text: str  # Cleaned page text.
    section_numbers: tuple[str, ...] = ()  # Tuple (not list) so the frozen object is hashable.
    headings: tuple[str, ...] = ()  # Structural headings active on the page.
    needs_ocr: bool = False  # Probably a scanned page without a text layer.


@dataclass(frozen=True)
class ParsedDocument:
    """Everything the parser extracted from one PDF.

    Why it exists: one return value that carries the document title, the per-page view and the
    per-section view, so callers pick whichever granularity they need.

    Fields:
        doc_id: File name without extension, used as a stable id across the pipeline.
        source_path: Path of the PDF as given to the parser (for provenance).
        title: Document title (largest text on page 1, else PDF metadata, else doc_id).
        pages: One ParsedPage per PDF page, in order.
        segments: Section-aware text segments, in reading order.
    """

    doc_id: str  # Stable id of the document.
    source_path: str  # Where the PDF was read from.
    title: str  # Human-readable title.
    pages: tuple[ParsedPage, ...] = field(default_factory=tuple)  # Per-page records.
    segments: tuple[Segment, ...] = field(default_factory=tuple)  # Per-section records.

    def section_numbers(self) -> list[str]:
        """List every § number found in the document, unique and in reading order.

        Why: a quick sanity check ("did we find § 1 to § 30?") and handy for tests and stats.
        Output: list of strings such as ["1", "2", "3", "3a"]. Cannot fail.
        """
        seen: dict[str, None] = {}  # A dict keeps insertion order, so it doubles as an ordered set.
        for seg in self.segments:  # Walk segments in reading order.
            if seg.section_number is not None:  # Skip text outside any §.
                seen.setdefault(seg.section_number, None)  # Add only the first occurrence.
        return list(seen)  # Keys in first-seen order.
