# Data model for chunks: the units we will embed, index and cite.
# Sits between parsing (Segment objects from po_rag.parsing) and the embedding/index stage
# (day 10). Every chunk carries the pages and §§ its text came from, so an answer built on it
# can cite "§ 3, S. 4" without going back to the PDF.

from __future__ import annotations  # Lets type hints reference classes defined later.

from dataclasses import asdict, dataclass  # Standard-library value objects.
from typing import Any, Literal  # Any for to_dict(); Literal restricts the strategy names.

# The two chunking strategies we compare. A Literal type lets mypy reject typos like "fixed".
Strategy = Literal["fixed", "section"]


@dataclass(frozen=True)
class Chunk:
    """One piece of regulation text that will be embedded and retrieved as a unit.

    Why it exists: retrieval works on chunks, not on whole PDFs or pages. Keeping the source
    metadata on the chunk is what makes cited answers possible later.

    Fields:
        chunk_id: Deterministic id "<doc_id>:<strategy>:<index>", so re-ingesting the same PDF
            with the same settings produces the same ids (safe upserts in the vector table).
        doc_id: Document the text came from.
        strategy: "fixed" (sliding word window) or "section" (one § per chunk, split if long).
        index: Position of the chunk within the document for this strategy (0-based).
        text: The chunk text (original whitespace kept, ends stripped).
        n_tokens: Length in tokens. Here a token is a whitespace-separated word (see chunker).
        page_numbers: All 1-based pages the text touches, ascending.
        section_numbers: All §§ the text touches, in reading order; empty if none.
        section_title: Title of the first § in the chunk, if any (useful as a context header).
        heading: Structural heading (Teil/Abschnitt/Anlage) of the first token, if any.

    What can go wrong: n_tokens counts words, not model tokens; German subword tokenizers
    produce roughly 1.3-2x more tokens, so leave head-room below a model's input limit.
    """

    chunk_id: str  # Stable id for upserts and for citing in answers.
    doc_id: str  # Source document id.
    strategy: Strategy  # Which strategy produced this chunk.
    index: int  # Order within the document.
    text: str  # Chunk text.
    n_tokens: int  # Number of word tokens.
    page_numbers: tuple[int, ...]  # Pages covered (tuple keeps the frozen object hashable).
    section_numbers: tuple[str, ...]  # §§ covered, in reading order.
    section_title: str | None  # Title of the first § in the chunk.
    heading: str | None  # Heading active at the chunk start.

    def citation(self) -> str:
        """Return a short German citation like "§ 3, S. 4-5" for showing next to an answer.

        Why: the whole point of keeping metadata; the answer stage (day 11) prints this.
        Output: "§ 3, § 4, S. 2" style string; without §§ only the pages ("S. 1").
        Cannot fail: page_numbers is never empty for chunks built by the chunker.
        """
        pages = self.page_numbers  # Short local name.
        # One page -> "S. 4"; a range -> "S. 4-5" (pages are sorted, so first/last is the span).
        page_part = f"S. {pages[0]}" if len(pages) == 1 else f"S. {pages[0]}-{pages[-1]}"
        section_part = ", ".join(f"§ {s}" for s in self.section_numbers)  # "§ 3, § 3a".
        return (
            f"{section_part}, {page_part}" if section_part else page_part
        )  # §§ first, then pages.

    def to_dict(self) -> dict[str, Any]:
        """Return the chunk as a JSON-serialisable dict (used by the JSONL writer in the CLI).

        Output: flat dict with the dataclass fields; tuples become lists in JSON. Cannot fail.
        """
        return asdict(self)  # Copies all fields into a plain dict.


@dataclass(frozen=True)
class ChunkStats:
    """Summary numbers for one strategy on one set of chunks (printed by the CLI, in README).

    Why it exists: choosing a chunking strategy is a trade-off; these numbers make it visible
    instead of a gut feeling.

    Fields:
        strategy: Strategy name the stats belong to.
        n_chunks: Number of chunks.
        tokens_min / tokens_median / tokens_mean / tokens_max: Chunk length distribution.
        multi_section_share: Fraction of chunks that mix text from more than one §. High is bad
            for citations: the retriever returns text from § 4 although the question was § 5.
        multi_page_share: Fraction of chunks spanning a page break (citation needs a page range).
        duplication: Total chunk tokens / source tokens. 1.0 = no overlap; overlap raises it and
            so raises embedding cost and index size.
    """

    strategy: str  # Strategy name.
    n_chunks: int  # Number of chunks.
    tokens_min: int  # Shortest chunk.
    tokens_median: float  # Median chunk length.
    tokens_mean: float  # Mean chunk length.
    tokens_max: int  # Longest chunk.
    multi_section_share: float  # Share of chunks covering >1 §.
    multi_page_share: float  # Share of chunks covering >1 page.
    duplication: float  # Indexed tokens / source tokens.
