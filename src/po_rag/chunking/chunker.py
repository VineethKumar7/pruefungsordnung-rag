# Chunking strategies: turn parsed Segments (one § on one page) into Chunks for embedding.
# Stage 2 of the pipeline: parsing -> **chunking** -> embeddings/pgvector -> retrieval -> answer.
# Two strategies are implemented so we can compare them with numbers (chunk_stats):
#   fixed_size_chunks: a sliding window of N words over the whole document, ignoring §§.
#   section_chunks:    one chunk per §; only a § longer than the limit is split (with overlap),
#                      and a chunk never crosses a § boundary.
# Both share one tokenizer and one windowing function, so the only difference is the grouping.

from __future__ import annotations  # Modern type hints.

import re  # Regex-based word tokenizer.
import statistics  # Median for the stats.
from collections.abc import Iterable, Sequence  # Abstract input types (accept list or tuple).
from dataclasses import dataclass  # Small internal record type.
from itertools import groupby  # Groups consecutive tokens that belong to the same §.

from po_rag.chunking.models import Chunk, ChunkStats, Strategy  # Output data model.
from po_rag.parsing.models import Segment  # Input data model from stage 1.

# A token is a run of non-space characters plus the whitespace after it. Keeping the trailing
# whitespace means joining tokens gives back the original text (newlines between paragraphs
# survive), instead of re-joining words with single spaces.
_TOKEN_RE = re.compile(r"\S+\s*")

DEFAULT_SIZE = 200  # Words per fixed chunk: ~1-2 paragraphs of a PO, well under 512 model tokens.
DEFAULT_OVERLAP = 40  # 20 % overlap: a sentence cut at a border is still whole in one chunk.
DEFAULT_MAX_SECTION = 300  # Longest § kept as one chunk; longer §§ get split.


@dataclass(frozen=True)
class _Token:
    """One word with the metadata of the segment it came from (internal to this module).

    Why: chunk borders do not align with segment borders, so each word must remember its own
    page and §; a chunk's metadata is then simply the union over its words.
    """

    text: str  # The word including its trailing whitespace.
    page_number: int  # Page of the source segment.
    section_number: str | None  # § of the source segment (None outside any §).
    section_title: str | None  # Title of that §.
    heading: str | None  # Structural heading of that segment.


def count_tokens(text: str) -> int:
    """Count word tokens in text, using the same definition as the chunker.

    Why words and not model tokens: no tokenizer dependency yet (the embedding model is chosen
    on day 10) and words are easy to reason about. Input: any string. Output: int >= 0.
    """
    return len(_TOKEN_RE.findall(text))  # One match per word.


def _tokenize(segments: Iterable[Segment]) -> list[_Token]:
    """Split segments into word tokens that carry their segment's page/§ metadata.

    Inputs: segments in reading order (as produced by parse_pdf). Output: flat token list.
    Edge cases: empty segments add no tokens; the last word of each segment gets a newline if
    it has no trailing whitespace, so words from two segments are never glued together.
    """
    tokens: list[_Token] = []  # Result, in reading order.
    for seg in segments:  # Segments are already in reading order.
        words = _TOKEN_RE.findall(seg.text)  # "\S+\s*" matches; empty text -> no words.
        if not words:  # Nothing to add for an empty segment.
            continue
        if not words[-1][-1].isspace():  # Segment text ends without whitespace...
            words[-1] += "\n"  # ...so add a separator before the next segment's first word.
        tokens.extend(
            _Token(w, seg.page_number, seg.section_number, seg.section_title, seg.heading)
            for w in words  # Every word inherits the metadata of its segment.
        )
    return tokens


def _windows(n: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Return [start, end) index pairs of a sliding window over n items.

    Why one shared function: both strategies cut long text the same way, so tests of the
    window logic cover both. Example: n=10, size=4, overlap=1 -> (0,4) (3,7) (6,10).
    Inputs: n >= 0 items, size > 0, 0 <= overlap < size (checked by the public functions).
    Output: list of pairs; empty if n == 0. The last window ends exactly at n, and we stop
    as soon as a window reaches the end, so there is never a tail chunk made only of overlap.
    """
    step = size - overlap  # How far the window moves; > 0 because overlap < size.
    spans: list[tuple[int, int]] = []  # Collected windows.
    start = 0  # First window starts at the beginning.
    while start < n:  # Stop once the start passes the end.
        end = min(start + size, n)  # Last window may be shorter than size.
        spans.append((start, end))
        if end == n:  # This window already covers the end: no more windows needed.
            break
        start += step  # Move forward, keeping `overlap` items shared with the previous window.
    return spans


def _check_params(size: int, overlap: int) -> None:
    """Validate window parameters and raise ValueError with a clear message.

    Why: overlap >= size would make the window never advance (infinite loop) and size <= 0 is
    meaningless; failing fast is better than a hang during ingestion.
    """
    if size <= 0:  # A window must hold at least one word.
        raise ValueError(f"size must be > 0, got {size}")
    if not 0 <= overlap < size:  # Overlap must leave a positive step.
        raise ValueError(f"overlap must be in [0, size), got overlap={overlap}, size={size}")


def _make_chunk(doc_id: str, strategy: Strategy, index: int, tokens: Sequence[_Token]) -> Chunk:
    """Build a Chunk from a non-empty run of tokens, merging their metadata.

    Inputs: document id, strategy name, chunk index, tokens (at least one).
    Output: a Chunk whose pages are sorted and whose §§ keep reading order without duplicates.
    What can go wrong: an empty token list would raise IndexError; callers never pass one.
    """
    first = tokens[0]  # The chunk's title/heading come from where it starts.
    sections = dict.fromkeys(t.section_number for t in tokens if t.section_number is not None)
    # dict.fromkeys = ordered set: unique §§ in first-seen (reading) order.
    first_titled = next((t for t in tokens if t.section_number is not None), None)  # First §.
    return Chunk(
        chunk_id=f"{doc_id}:{strategy}:{index:04d}",  # Zero-padded so ids sort in order.
        doc_id=doc_id,
        strategy=strategy,
        index=index,
        text="".join(t.text for t in tokens).strip(),  # Re-assemble with original spacing.
        n_tokens=len(tokens),
        page_numbers=tuple(sorted({t.page_number for t in tokens})),  # Unique, ascending.
        section_numbers=tuple(sections),
        section_title=first_titled.section_title if first_titled else None,
        heading=first.heading,
    )


def fixed_size_chunks(
    segments: Sequence[Segment],
    size: int = DEFAULT_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Chunk a document with a sliding window of `size` words, ignoring § boundaries.

    Why it exists: the simple baseline every RAG system starts with. Chunks have predictable
    length (good for embedding models with a fixed input limit), but a chunk can end in the
    middle of § 4 and continue into § 5, which blurs retrieval and citations.
    Inputs: segments of ONE document in reading order; size in words; overlap in words.
    Output: chunks in order, ids "<doc_id>:fixed:0000"...; empty list for no text.
    What can go wrong: ValueError for size <= 0 or overlap outside [0, size); segments from
    several documents would be chunked together (doc_id is taken from the first segment).
    """
    _check_params(size, overlap)  # Fail fast on bad settings.
    tokens = _tokenize(segments)  # Whole document as one token stream.
    if not tokens:  # Nothing to chunk.
        return []
    doc_id = segments[0].doc_id  # All segments belong to one document.
    return [
        _make_chunk(doc_id, "fixed", i, tokens[start:end])  # One chunk per window.
        for i, (start, end) in enumerate(_windows(len(tokens), size, overlap))
    ]


def section_chunks(
    segments: Sequence[Segment],
    max_tokens: int = DEFAULT_MAX_SECTION,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Chunk a document by § section: one chunk per §, long §§ split with overlap.

    Why it exists: a § is the unit students and lawyers cite, and it is usually about one topic
    ("§ 12 Wiederholung von Prüfungen"). Keeping it whole gives clean citations and coherent
    embeddings. Trade-off: chunk lengths vary a lot (a one-line § 1 vs. a two-page § 12).
    Grouping: consecutive tokens with the same (§, heading) form one group, so text outside
    any § (title page, preamble, each Anlage) also becomes its own group; a § that crosses a
    page break stays one group (the chunk then cites a page range).
    Inputs: segments of ONE document in reading order; max_tokens per chunk; overlap used
    only when a § is split. Output: chunks in order, ids "<doc_id>:section:0000"...
    What can go wrong: ValueError for bad parameters; if the parser mis-detected a § heading,
    two §§ end up in one chunk (the chunker trusts the parser's metadata).
    """
    _check_params(max_tokens, overlap)  # Same validation as the fixed strategy.
    tokens = _tokenize(segments)  # Token stream with per-word metadata.
    if not tokens:  # Nothing to chunk.
        return []
    doc_id = segments[0].doc_id  # One document per call.
    chunks: list[Chunk] = []  # Result.
    # groupby only merges *consecutive* equal keys, so a § number that appears again later
    # (e.g. "§ 1" inside an annex) starts a new group instead of being merged with the first.
    for _, group in groupby(tokens, key=lambda t: (t.section_number, t.heading)):
        section_tokens = list(group)  # Materialise: we need its length and slices.
        for start, end in _windows(len(section_tokens), max_tokens, overlap):  # 1 window if short.
            chunks.append(_make_chunk(doc_id, "section", len(chunks), section_tokens[start:end]))
    return chunks


def chunk_document(
    segments: Sequence[Segment],
    strategy: Strategy,
    size: int = DEFAULT_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Dispatch to one strategy by name (used by the CLI and, later, the ingestion job).

    Inputs: segments, strategy "fixed" or "section", size (window size for "fixed", max §
    length for "section"), overlap. Output: list of chunks.
    What can go wrong: ValueError for an unknown strategy name or bad parameters.
    """
    if strategy == "fixed":
        return fixed_size_chunks(segments, size=size, overlap=overlap)
    if strategy == "section":
        return section_chunks(segments, max_tokens=size, overlap=overlap)
    raise ValueError(f"unknown strategy: {strategy!r}")  # Guards callers that bypass typing.


def chunk_stats(chunks: Sequence[Chunk], source_tokens: int) -> ChunkStats:
    """Compute summary numbers for a list of chunks of one strategy.

    Why: makes the strategy trade-off measurable (length spread, § mixing, overlap cost).
    Inputs: chunks (may be empty) and the number of tokens in the source text (for duplication;
    use count_tokens over the segment texts). Output: ChunkStats; all zeros for no chunks.
    What can go wrong: passing chunks of mixed strategies gives meaningless numbers; the
    strategy name is taken from the first chunk.
    """
    if not chunks:  # Avoid division by zero and statistics errors on empty input.
        return ChunkStats("-", 0, 0, 0.0, 0.0, 0, 0.0, 0.0, 0.0)
    lengths = [c.n_tokens for c in chunks]  # Chunk lengths in tokens.
    n = len(chunks)  # Number of chunks, used for the shares.
    return ChunkStats(
        strategy=chunks[0].strategy,
        n_chunks=n,
        tokens_min=min(lengths),
        tokens_median=float(statistics.median(lengths)),
        tokens_mean=round(sum(lengths) / n, 1),  # One decimal is enough for a README table.
        tokens_max=max(lengths),
        multi_section_share=round(sum(len(c.section_numbers) > 1 for c in chunks) / n, 3),
        multi_page_share=round(sum(len(c.page_numbers) > 1 for c in chunks) / n, 3),
        duplication=round(sum(lengths) / source_tokens, 3) if source_tokens else 0.0,
    )
