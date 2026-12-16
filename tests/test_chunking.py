# Unit tests for po_rag.chunking: window maths, both strategies, metadata, stats and the CLI.
# Most tests use hand-built Segments (fast, exact expectations); two tests run the full
# parse -> chunk path on the synthetic fixture PDFs from conftest.py.

from __future__ import annotations  # Modern type hints.

from pathlib import Path  # Paths for fixture PDFs and CLI output.

import pytest  # Test framework.

from po_rag.chunking import (  # Public API under test.
    chunk_document,
    chunk_stats,
    count_tokens,
    fixed_size_chunks,
    section_chunks,
)
from po_rag.chunking.__main__ import main as cli_main  # CLI entry point.
from po_rag.chunking.chunker import _windows  # Internal helper, tested directly.
from po_rag.parsing import Segment, parse_pdf  # Inputs.


def _words(prefix: str, n: int) -> str:
    """Return n distinct words like "a0 a1 a2" so tests can see exactly where chunks cut."""
    return " ".join(f"{prefix}{i}" for i in range(n))


def _seg(text: str, page: int, section: str | None, title: str | None = None) -> Segment:
    """Build a Segment of document "doc" with no heading (keeps test data short)."""
    return Segment("doc", page, section, title, None, text)


@pytest.fixture
def segments() -> list[Segment]:
    """A tiny document: preamble, § 1 (5 words), § 2 (12 words over two pages), § 3 (3 words)."""
    return [
        _seg(_words("p", 4), 1, None),  # Text before any §.
        _seg(_words("a", 5), 1, "1", "Geltungsbereich"),
        _seg(_words("b", 7), 1, "2", "Regelstudienzeit"),  # § 2 starts on page 1...
        _seg(_words("c", 5), 2, "2", "Regelstudienzeit"),  # ...and continues on page 2.
        _seg(_words("d", 3), 2, "3", "Module"),
    ]


@pytest.mark.parametrize(
    ("n", "size", "overlap", "expected"),
    [
        (10, 4, 1, [(0, 4), (3, 7), (6, 10)]),  # Regular sliding window.
        (10, 5, 0, [(0, 5), (5, 10)]),  # No overlap: windows tile exactly.
        (3, 5, 2, [(0, 3)]),  # Shorter than one window: one window.
        (0, 5, 2, []),  # Nothing in, nothing out.
        (6, 4, 2, [(0, 4), (2, 6)]),  # Stops when a window reaches the end: no overlap-only tail.
    ],
)
def test_windows(n: int, size: int, overlap: int, expected: list[tuple[int, int]]) -> None:
    assert _windows(n, size, overlap) == expected


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (5, 5), (5, 7), (5, -1)])
def test_invalid_parameters_raise(segments: list[Segment], size: int, overlap: int) -> None:
    # overlap >= size would never advance the window (infinite loop), so it must fail fast.
    with pytest.raises(ValueError):
        fixed_size_chunks(segments, size=size, overlap=overlap)
    with pytest.raises(ValueError):
        section_chunks(segments, max_tokens=size, overlap=overlap)


def test_fixed_chunks_have_size_overlap_and_cover_everything(segments: list[Segment]) -> None:
    chunks = fixed_size_chunks(segments, size=10, overlap=3)  # 24 words -> windows 0,7,14.
    assert [c.n_tokens for c in chunks] == [10, 10, 10]
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-3:] == second[:3]  # The last 3 words repeat at the start of the next chunk.
    all_words = {w for c in chunks for w in c.text.split()}
    assert all_words == {w for s in segments for w in s.text.split()}  # No word is lost.


def test_fixed_chunks_mix_sections_and_pages(segments: list[Segment]) -> None:
    chunks = fixed_size_chunks(segments, size=10, overlap=3)
    assert chunks[0].section_numbers == ("1", "2")  # Preamble + § 1 + start of § 2.
    assert chunks[1].page_numbers == (1, 2)  # Crosses the page break inside § 2.
    assert chunks[2].section_numbers == ("2", "3")
    assert chunks[0].section_title == "Geltungsbereich"  # Title of the first § in the chunk.


def test_section_chunks_follow_section_borders(segments: list[Segment]) -> None:
    chunks = section_chunks(segments, max_tokens=50, overlap=5)
    assert [c.section_numbers for c in chunks] == [(), ("1",), ("2",), ("3",)]
    assert [c.n_tokens for c in chunks] == [4, 5, 12, 3]
    assert chunks[2].page_numbers == (1, 2)  # § 2 stays one chunk across the page break.
    assert chunks[2].citation() == "§ 2, S. 1-2"
    assert chunks[0].citation() == "S. 1"  # Preamble: no §, page only.


def test_long_section_is_split_without_crossing_borders(segments: list[Segment]) -> None:
    chunks = section_chunks(segments, max_tokens=5, overlap=1)
    two = [c for c in chunks if "2" in c.section_numbers]
    assert [c.n_tokens for c in two] == [5, 5, 4]  # 12 words: windows (0,5) (4,9) (8,12).
    assert all(len(c.section_numbers) <= 1 for c in chunks)  # Never two §§ in one chunk.


def test_repeated_section_number_later_is_a_new_group() -> None:
    # "§ 1" again after § 2 (e.g. inside an annex) must not be merged with the first § 1.
    segs = [_seg("x y", 1, "1"), _seg("z", 1, "2"), _seg("w v", 2, "1")]
    assert [c.text for c in section_chunks(segs)] == ["x y", "z", "w v"]


def test_ids_are_deterministic_and_ordered(segments: list[Segment]) -> None:
    a = chunk_document(segments, "section", size=5, overlap=1)
    b = chunk_document(segments, "section", size=5, overlap=1)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]  # Same input -> same ids.
    assert a[0].chunk_id == "doc:section:0000"
    assert [c.index for c in a] == list(range(len(a)))


def test_segment_texts_are_not_glued_together() -> None:
    chunks = fixed_size_chunks([_seg("ende", 1, "1"), _seg("anfang", 1, "2")], size=10, overlap=0)
    assert chunks[0].text == "ende\nanfang"  # Separator added between segments.


def test_paragraph_breaks_survive() -> None:
    chunks = section_chunks([_seg("(1) Satz eins.\n(2) Satz zwei.", 1, "1")])
    assert chunks[0].text == "(1) Satz eins.\n(2) Satz zwei."  # Original whitespace kept.


def test_empty_input_and_unknown_strategy() -> None:
    assert fixed_size_chunks([]) == [] and section_chunks([_seg("   ", 1, "1")]) == []
    with pytest.raises(ValueError, match="unknown strategy"):
        chunk_document([], "semantic", size=5, overlap=1)  # type: ignore[arg-type]


def test_stats(segments: list[Segment]) -> None:
    source = sum(count_tokens(s.text) for s in segments)  # 24 words.
    fixed = chunk_stats(fixed_size_chunks(segments, size=10, overlap=3), source)
    section = chunk_stats(section_chunks(segments, max_tokens=50, overlap=5), source)
    assert fixed.multi_section_share == 1.0  # Every fixed chunk mixes §§ here.
    assert section.multi_section_share == 0.0  # Section chunks never do.
    assert fixed.duplication == 1.25  # 30 indexed words for 24 source words.
    assert section.duplication == 1.0  # No split -> no overlap.
    assert (section.tokens_min, section.tokens_max, section.tokens_median) == (3, 12, 4.5)
    assert chunk_stats([], 0).n_chunks == 0  # Empty input does not crash.


def test_real_parse_then_chunk(bachelor_pdf: Path) -> None:
    doc = parse_pdf(bachelor_pdf)  # Full stage 1 -> stage 2 path on the fixture PDF.
    chunks = section_chunks(doc.segments, max_tokens=300)
    found = [c.section_numbers[0] for c in chunks if c.section_numbers]
    assert found == doc.section_numbers()  # One chunk per § (all fixture §§ are short).
    words = sum(count_tokens(s.text) for s in doc.segments)
    assert sum(c.n_tokens for c in chunks) == words  # No overlap needed -> nothing duplicated.


def test_cli_prints_stats_and_writes_jsonl(
    bachelor_pdf: Path, master_pdf: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli_main(
        [
            str(bachelor_pdf),
            str(master_pdf),
            "--size",
            "40",
            "--overlap",
            "8",
            "--out",
            str(tmp_path),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "| fixed |" in out and "| section |" in out  # Both strategies in the table.
    assert (tmp_path / f"{bachelor_pdf.stem}.section.jsonl").read_text(encoding="utf-8")
    assert cli_main([str(bachelor_pdf), "--size", "5", "--overlap", "5"]) == 1  # Bad params.
