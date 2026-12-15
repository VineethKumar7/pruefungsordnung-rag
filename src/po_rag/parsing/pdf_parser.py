# PDF -> structured text for German exam regulations, using PyMuPDF.
# Stage 1 of the RAG pipeline: data/raw/*.pdf -> ParsedDocument (pages + § segments).
# Flow: extract lines with font info -> drop running headers/footers and page numbers ->
# walk lines with a small state machine that tracks the current Teil/Anlage heading and § ->
# emit one ParsedPage per page and one Segment per (page, §) run of text.
# Only this module imports PyMuPDF, so the PDF library can be swapped without touching the rest.

from __future__ import annotations  # Modern type hints.

import math  # ceil() for the header/footer repetition threshold.
import unicodedata  # NFC normalisation so "ü" is one code point, whatever the PDF stored.
from collections import Counter  # Counting font sizes and repeated margin lines.
from dataclasses import dataclass, field  # Internal helper records.
from pathlib import Path  # Path handling for the input file.

import pymupdf  # PyMuPDF: fast C-based PDF text extraction with font and position data.

from po_rag.parsing.models import ParsedDocument, ParsedPage, Segment  # Output types.
from po_rag.parsing.patterns import (  # Pure text rules, tested separately.
    is_annex_heading,
    is_page_number,
    is_structure_heading,
    is_toc_heading,
    join_lines,
    match_section_heading,
    normalise_for_repeat_check,
)

# Fraction of the page height at the top and bottom treated as header/footer zone.
MARGIN_FRACTION = 0.08
# A margin line repeated on at least this share of pages is treated as a running header/footer.
REPEAT_SHARE = 0.5
# A page with fewer non-space characters than this is flagged as "probably needs OCR".
MIN_TEXT_CHARS = 20
# Font size difference (in points) above body text that counts as "larger" (heading style).
LARGER_FONT_DELTA = 1.0
# PyMuPDF span flag bit for bold text (bit 4 of the span "flags" field).
BOLD_FLAG = 16


@dataclass(frozen=True)
class _Line:
    """One visual text line with the layout facts the heuristics need (internal only).

    Fields: page index, PyMuPDF block number (≈ paragraph), text, max font size, bold flag,
    and vertical position (top y0, bottom y1) for header/footer detection.
    """

    page_index: int  # 0-based page index.
    block: int  # Block number from PyMuPDF; lines in one block form a paragraph.
    text: str  # Stripped, NFC-normalised line text.
    size: float  # Largest font size in the line.
    bold: bool  # True if every visible span is bold.
    y0: float  # Top of the line's bounding box.
    y1: float  # Bottom of the line's bounding box.


@dataclass
class _State:
    """Mutable walker state while reading the document line by line (internal only).

    Why a class: keeps the state machine explicit (what § and heading are we in, are we inside
    the table of contents) instead of a handful of loose local variables.
    """

    section_number: str | None = None  # Current § number, None before § 1 and in annexes.
    section_title: str | None = None  # Current § title.
    heading: str | None = None  # Current Teil/Abschnitt/Anlage heading.
    in_toc: bool = False  # True while inside the table of contents.
    toc_keys: set[str] = field(default_factory=set)  # Entries already listed in the TOC.
    awaiting_title: bool = False  # Last line was a bare "§ n"; the next line is its title.


@dataclass
class _PageAccumulator:
    """Collects the lines of the current segment on one page and emits Segments (internal).

    Why a class: the walker must close ("flush") a segment whenever the § or heading changes
    and at every page end. Keeping the buffer and the per-page §/heading lists together makes
    that one method call and avoids closures over loop variables.
    """

    doc_id: str  # Document the page belongs to.
    page_number: int  # 1-based page number.
    buffer: list[_Line] = field(default_factory=list)  # Lines of the open segment.
    sections: dict[str, None] = field(default_factory=dict)  # Ordered set of §§ on the page.
    headings: dict[str, None] = field(default_factory=dict)  # Ordered set of headings on page.

    def flush(self, state: _State, segments: list[Segment]) -> None:
        """Emit the buffered lines as one Segment with the current metadata, then clear.

        Inputs: walker state (gives §, title, heading) and the output list to append to.
        Output: none (appends to `segments`, updates the page's §/heading lists).
        Guarantees: a Segment never spans two pages or two sections; empty text is skipped.
        """
        text = _text_of(self.buffer)  # Build paragraph text from the buffered lines.
        if text.strip():  # Do not emit empty segments.
            segments.append(
                Segment(
                    doc_id=self.doc_id,
                    page_number=self.page_number,
                    section_number=state.section_number,
                    section_title=state.section_title,
                    heading=state.heading,
                    text=text,
                )
            )
            if state.section_number is not None:  # Record the § as present on the page.
                self.sections.setdefault(state.section_number, None)
            if state.heading is not None:  # Record the heading as active on the page.
                self.headings.setdefault(state.heading, None)
        self.buffer.clear()  # Start a fresh segment .


def _is_bold(span: dict[str, object]) -> bool:
    """Return True if a PyMuPDF span is bold.

    Why: PDFs mark bold either via the span flag bit or only via the font name ("...-Bold"),
    so we check both. Input: a span dict from page.get_text("dict"). Output: bool.
    """
    flags = int(span.get("flags", 0))  # type: ignore[call-overload]  # Bit field from PyMuPDF.
    font = str(span.get("font", ""))  # Font name, e.g. "Helvetica-Bold".
    return bool(flags & BOLD_FLAG) or "bold" in font.lower()  # Either signal is enough.


def _extract_lines(doc: pymupdf.Document) -> list[list[_Line]]:
    """Read every text line of every page with font size, boldness and position.

    Why: the plain-text API loses typography, but headings are recognised mostly by font. The
    "dict" output gives blocks -> lines -> spans with font data.

    Input: an open PyMuPDF document. Output: one list of _Line per page, in PDF reading order.

    What can go wrong: reading order follows the PDF content stream; for multi-column layouts or
    tables this can interleave columns (we do not reorder; see README TODO).
    """
    pages: list[list[_Line]] = []  # Result: lines per page.
    for page_index in range(doc.page_count):  # Iterate pages in order by index.
        page: pymupdf.Page = doc[page_index]  # Explicit type: PyMuPDF's typing is partial.
        lines: list[_Line] = []  # Lines of this page.
        data = page.get_text("dict")  # Nested blocks/lines/spans with font info.
        for block in data["blocks"]:  # Each block is roughly a paragraph or an image.
            if block.get("type", 0) != 0:  # Type 1 = image block: no text to read.
                continue
            for line in block["lines"]:  # Visual lines inside the block.
                spans = [s for s in line["spans"] if s["text"].strip()]  # Ignore blank spans.
                if not spans:  # Line consisting only of whitespace.
                    continue
                raw = "".join(s["text"] for s in line["spans"])  # Full line text incl. spaces.
                text = unicodedata.normalize("NFC", " ".join(raw.split()))  # Collapse spaces.
                lines.append(
                    _Line(
                        page_index=page_index,
                        block=int(block["number"]),  # Block id groups lines into paragraphs.
                        text=text,
                        size=max(float(s["size"]) for s in spans),  # Largest glyph size.
                        bold=all(_is_bold(s) for s in spans),  # Bold only if all spans are.
                        y0=float(line["bbox"][1]),  # Top edge of the line.
                        y1=float(line["bbox"][3]),  # Bottom edge of the line.
                    )
                )
        pages.append(lines)  # Keep empty lists for empty pages so page numbers stay aligned.
    return pages


def _body_font_size(pages: list[list[_Line]]) -> float:
    """Estimate the body text font size as the size covering the most characters.

    Why: "larger than body text" is our heading signal, and the body size differs per document
    (10 pt, 11 pt, ...). Weighting by characters stops many short headings from winning.
    Input: lines per page. Output: font size in points (defaults to 10.0 for empty documents).
    """
    counts: Counter[float] = Counter()  # font size -> number of characters.
    for lines in pages:  # All pages.
        for ln in lines:  # All lines.
            counts[round(ln.size, 1)] += len(ln.text)  # Round to merge 10.98 and 11.0.
    return counts.most_common(1)[0][0] if counts else 10.0  # Most frequent size or a default.


def _remove_headers_footers(
    pages: list[list[_Line]], page_heights: list[float]
) -> list[list[_Line]]:
    """Drop page numbers and running headers/footers from the top and bottom margins.

    Why: lines like "Amtliche Mitteilungen 12/2024 – Seite 3" repeat on every page and would
    pollute every chunk and embedding.

    Inputs: lines per page and each page's height (points). Output: the same structure with the
    noise lines removed.

    Rules: a line is removed only if it sits in the top/bottom MARGIN_FRACTION of the page AND
    (it is a bare page number OR its digit-normalised text appears in the margin of at least
    REPEAT_SHARE of the pages, minimum 2 pages). Body text is never touched.

    What can go wrong: a genuine one-line heading that sits at the very top of many pages with
    identical text would be removed; regulations practically never do that.
    """

    def in_margin(ln: _Line, height: float) -> bool:
        """True if the line lies in the header or footer zone of its page."""
        return ln.y1 <= height * MARGIN_FRACTION or ln.y0 >= height * (1 - MARGIN_FRACTION)

    repeats: Counter[str] = Counter()  # normalised margin text -> number of pages it is on.
    for lines, height in zip(pages, page_heights, strict=True):  # Count once per page.
        keys = {normalise_for_repeat_check(ln.text) for ln in lines if in_margin(ln, height)}
        repeats.update(keys)  # A set, so a line repeated twice on one page counts once.
    threshold = max(2, math.ceil(REPEAT_SHARE * len(pages)))  # Needs >= 2 pages to "repeat".

    cleaned: list[list[_Line]] = []  # Output pages.
    for lines, height in zip(pages, page_heights, strict=True):
        kept = [
            ln
            for ln in lines
            if not (
                in_margin(ln, height)  # Only margin lines are candidates for removal.
                and (
                    is_page_number(ln.text)  # Bare page number.
                    or repeats[normalise_for_repeat_check(ln.text)] >= threshold  # Running line.
                )
            )
        ]
        cleaned.append(kept)
    return cleaned


def _detect_title(pages: list[list[_Line]], metadata_title: str, fallback: str) -> str:
    """Pick a document title: largest text on page 1, else PDF metadata, else the file name.

    Why: the title is shown next to citations ("Prüfungsordnung B.Sc. Informatik, § 3, p. 4").
    PDF metadata titles are often empty or junk ("Microsoft Word - po_final.docx"), so the
    visual title on the first page is preferred.
    Inputs: lines per page, the metadata title, a fallback string. Output: the title.
    """
    first = pages[0] if pages else []  # Lines of page 1 (may be empty for scans).
    if first:
        top = max(ln.size for ln in first)  # Largest font size on page 1.
        title_lines = [ln.text for ln in first if ln.size >= top - 0.5]  # All lines that big.
        if title_lines:
            return join_lines(title_lines)  # Multi-line titles are joined into one string.
    return metadata_title.strip() or fallback  # No visual title: use metadata or file name.


def _text_of(lines: list[_Line]) -> str:
    """Turn lines into text: lines in one block are joined, blocks are separated by newlines.

    Why: keeps paragraph boundaries (useful for chunking tomorrow) while repairing hyphenated
    words inside a paragraph. Input: lines in reading order. Output: text string.
    """
    paragraphs: list[str] = []  # Finished paragraph strings.
    current: list[str] = []  # Lines of the paragraph being built.
    current_block: int | None = None  # Block id of the paragraph being built.
    for ln in lines:
        if current and ln.block != current_block:  # New block -> close the paragraph.
            paragraphs.append(join_lines(current))
            current = []
        current.append(ln.text)  # Add the line to the open paragraph.
        current_block = ln.block  # Remember which block we are in.
    if current:  # Close the last paragraph.
        paragraphs.append(join_lines(current))
    return "\n".join(paragraphs)


def _heading_key(line: str) -> str:
    """Key for comparing a Teil/Anlage heading with its TOC entry: keyword + number only.

    Why: the TOC entry may differ in punctuation or leaders ("Anlage 1 Studienverlaufsplan
    .... 3" vs "Anlage 1: Studienverlaufsplan"), but "anlage 1" is the same in both.
    Input: a heading line. Output: e.g. "anlage 1".
    """
    words = line.replace(":", " ").split()  # Treat "1:" like "1".
    return " ".join(words[:2]).lower()  # Keyword and number, case-insensitive.


def parse_pdf(path: str | Path) -> ParsedDocument:
    """Parse one regulation PDF into per-page text and § section segments.

    Why: retrieval quality and correct citations depend on knowing, for every piece of text,
    which document, page and § it came from. This is the single entry point for that.

    Input: path to a PDF file.
    Output: ParsedDocument with title, one ParsedPage per page, and Segments in reading order.

    What can go wrong:
      - FileNotFoundError / pymupdf.FileDataError for a missing or corrupt file (not caught:
        the caller should know the file is bad).
      - Scanned PDFs have no text layer: pages come back empty with needs_ocr=True.
      - Unusual heading typography can make § detection miss or over-detect sections.
    """
    pdf_path = Path(path)  # Accept str or Path.
    if not pdf_path.is_file():  # Fail early with a clear message instead of a PyMuPDF error.
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    doc_id = pdf_path.stem  # "po_informatik_bsc.pdf" -> "po_informatik_bsc".

    with pymupdf.open(pdf_path) as doc:  # Context manager closes the file handle.
        raw_pages = _extract_lines(doc)  # Lines with font info per page.
        heights = [
            float(doc[i].rect.height) for i in range(doc.page_count)
        ]  # Page heights for margin zones.
        meta_title = str((doc.metadata or {}).get("title") or "")  # May be None or empty.

    pages = _remove_headers_footers(raw_pages, heights)  # Strip running noise first.
    body_size = _body_font_size(pages)  # Baseline for the "larger font" heading signal.
    title = _detect_title(pages, meta_title, doc_id)  # Human-readable document title.

    state = _State()  # Walker state shared across pages (a § can continue on the next page).
    parsed_pages: list[ParsedPage] = []  # Output: per-page records.
    segments: list[Segment] = []  # Output: per-section records.

    for page_index, lines in enumerate(pages):
        page_number = page_index + 1  # Humans and citations use 1-based page numbers.
        acc = _PageAccumulator(doc_id=doc_id, page_number=page_number)  # Per-page buffers.

        for ln in lines:  # Walk the page line by line.
            # Styled = bold or clearly larger than body text: the main heading signal.
            styled = ln.bold or ln.size >= body_size + LARGER_FONT_DELTA

            if state.awaiting_title:  # Previous line was a bare "§ n" heading.
                state.awaiting_title = False  # Only the very next line can be the title.
                if match_section_heading(ln.text, styled=styled) is None:  # Not another §.
                    state.section_title = ln.text  # e.g. "Regelstudienzeit".
                    acc.buffer.append(ln)  # The title line belongs to the § text.
                    continue

            if is_toc_heading(ln.text):  # "Inhaltsverzeichnis": entries follow.
                state.in_toc = True
                acc.buffer.append(ln)  # Keep the TOC text itself (it is harmless context).
                continue

            sec = match_section_heading(ln.text, styled=styled)  # Is this a § heading?
            annex = is_annex_heading(ln.text, styled=styled)  # "Anlage 1 ..."?
            structure = is_structure_heading(ln.text, styled=styled)  # "Teil 2 ..."?

            if state.in_toc and (sec is not None or annex or structure):
                # TOC mode: the first time we see an entry it is a TOC line. When the same
                # entry (same § number, or same "Teil 1"/"Anlage 1") shows up again, the real
                # body has started, so TOC mode ends and the line is handled normally below.
                key = f"§{sec.number}" if sec is not None else _heading_key(ln.text)
                if key not in state.toc_keys:
                    state.toc_keys.add(key)  # Remember the entry for the repeat check.
                    acc.buffer.append(ln)  # TOC entry stays as plain text of the current segment.
                    continue
                state.in_toc = False  # Repeat seen -> leave TOC mode.

            if sec is not None:  # A new § begins.
                acc.flush(state, segments)  # Close the previous segment with the old § metadata.
                state.section_number = sec.number  # Switch to the new §.
                state.section_title = sec.title or None  # Title may follow on the next line.
                state.awaiting_title = sec.title == ""  # Bare "§ 2": take the next line.
                acc.buffer.append(ln)  # The heading line starts the new segment's text.
                continue

            # "Anlage 1": the §§ are over, following text belongs to the annex.
            if annex:
                acc.flush(state, segments)
                state.section_number = None  # Annex text belongs to no §.
                state.section_title = None
                state.heading = ln.text  # The annex name is the heading metadata.
                continue  # Heading lives in metadata and page text, not in segment text.

            if structure:  # "Teil 2": new structural block of §§.
                acc.flush(state, segments)
                state.heading = ln.text  # New structural context for the following §§.
                continue

            acc.buffer.append(ln)  # Ordinary body line: belongs to the current segment.

        acc.flush(
            state, segments
        )  # End of page: close the open segment so segments never cross pages.
        page_text = _text_of(lines)  # Full cleaned page text, including heading lines.
        parsed_pages.append(
            ParsedPage(
                doc_id=doc_id,
                page_number=page_number,
                text=page_text,
                section_numbers=tuple(acc.sections),
                headings=tuple(acc.headings),
                # Few characters on a page usually means a scanned image without text layer.
                needs_ocr=len("".join(page_text.split())) < MIN_TEXT_CHARS,
            )
        )

    return ParsedDocument(
        doc_id=doc_id,
        source_path=str(pdf_path),
        title=title,
        pages=tuple(parsed_pages),
        segments=tuple(segments),
    )
