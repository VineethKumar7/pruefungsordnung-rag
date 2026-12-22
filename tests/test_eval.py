# Unit tests for the retrieval evaluation (po_rag.eval): metric definitions on hand-checked
# numbers, golden-set validation and the CLI with fake retrievers. No database, no model.

from __future__ import annotations  # Modern type hints.

import json  # Read the report back.
from pathlib import Path  # Temp files.

import pytest  # Test framework.

from po_rag.config import Settings  # Argument of the injected factory.
from po_rag.eval import (  # Under test.
    DEFAULT_GOLDEN,
    evaluate,
    first_rank,
    load_golden,
    main,
    markdown_table,
    percentile,
)
from po_rag.vector_store import SearchHit  # Test data.

REPO = Path(__file__).parent.parent  # The golden set path is relative to the repo root.


def _hit(doc_id: str, section: str) -> SearchHit:
    """Hit for one § of one document."""
    return SearchHit(f"{doc_id}:{section}", doc_id, "text", (1,), (section,), None, 1.0)


class FakeRetriever:
    """Returns the same hits for every question."""

    def __init__(self, hits: list[SearchHit]) -> None:
        self.hits = hits  # Fixed answer.

    def retrieve(self, question: str, k: int) -> list[SearchHit]:
        """Ignore the question."""
        return self.hits[:k]


GOLDEN_LINES = [
    {"id": "q1", "question": "Eins?", "expected": [{"doc_id": "a", "section": "1"}]},
    {"id": "q2", "question": "Zwei?", "expected": [{"doc_id": "a", "section": "2"}]},
    {"id": "q3", "question": "Drei?", "expected": [{"doc_id": "a", "section": "3"}]},
]


@pytest.fixture
def golden_file(tmp_path: Path) -> Path:
    """Three questions, each with one expected §."""
    path = tmp_path / "golden.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in GOLDEN_LINES), encoding="utf-8")
    return path


def test_first_rank_needs_document_and_section() -> None:
    """The same § number in another regulation is not a hit."""
    expected = frozenset({("a", "20")})
    assert first_rank([_hit("b", "20"), _hit("a", "19"), _hit("a", "20")], expected) == 3
    assert first_rank([_hit("b", "20")], expected) is None


def test_metrics_on_known_ranks(golden_file: Path) -> None:
    """Ranks 1, 4 and "missing" give hit@1 = hit@3 = 1/3, hit@5 = 2/3, MRR = (1 + 1/4) / 3."""
    hits = [_hit("a", "1"), _hit("b", "2"), _hit("b", "3"), _hit("a", "2")]
    report = evaluate("vector", FakeRetriever(hits), load_golden(golden_file), repeats=2)
    assert [q.rank for q in report.questions] == [1, 4, None]
    assert report.hit_at_1 == report.hit_at_3 == pytest.approx(1 / 3)
    assert report.hit_at_5 == pytest.approx(2 / 3)
    assert report.mrr_at_10 == pytest.approx((1 + 0.25) / 3)


def test_percentile_is_nearest_rank() -> None:
    """p50 / p95 are real measured values; invalid input is refused."""
    assert percentile([4, 1, 3, 2], 50) == 2
    assert percentile([4, 1, 3, 2], 95) == 4
    with pytest.raises(ValueError):
        percentile([], 50)


def test_table_counts_better_and_worse_questions(golden_file: Path) -> None:
    """Compared with vector: q1 drops from rank 1 to 2, q2 is newly found, q3 stays missing."""
    golden = load_golden(golden_file)
    before = evaluate("vector", FakeRetriever([_hit("a", "1")]), golden, repeats=1)
    after = evaluate("hybrid", FakeRetriever([_hit("a", "2"), _hit("a", "1")]), golden, repeats=1)
    rows = markdown_table([before, after]).splitlines()
    assert rows[2].startswith("| vector | 0.33 |") and rows[2].endswith("| - |")
    assert rows[3].endswith("| 1 / 1 |")


@pytest.mark.parametrize(
    "content",
    [
        "",  # No questions at all.
        "{broken",  # Not JSON.
        '{"id": "q1", "question": "?"}',  # expected missing.
        '{"id": "q1", "question": "?", "expected": []}',  # Could never be a hit.
        "\n".join([json.dumps(GOLDEN_LINES[0])] * 2),  # Same id twice.
    ],
)
def test_invalid_golden_sets_are_refused(tmp_path: Path, content: str) -> None:
    """Broken data stops the run instead of quietly changing the averages."""
    path = tmp_path / "bad.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_golden(path)


def test_committed_golden_set_is_valid() -> None:
    """The real file in the repo parses, so a typo in a new question fails in CI."""
    assert len(load_golden(REPO / DEFAULT_GOLDEN)) >= 24


def test_cli_runs_each_mode_and_writes_report(
    golden_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One retriever is built per mode; the JSON has the ranks but no database URL."""
    built: list[str] = []  # Modes the factory was asked for.

    def factory(settings: Settings) -> FakeRetriever:
        built.append(settings.retrieval_mode)
        return FakeRetriever([_hit("a", "1")])

    out = tmp_path / "sub" / "report.json"  # The parent folder does not exist yet.
    argv = ["--golden", str(golden_file), "--modes", "vector", "hybrid", "--out", str(out)]
    assert main([*argv, "--repeats", "1"], factory=factory) == 0
    assert built == ["vector", "hybrid"]
    assert "| hybrid |" in capsys.readouterr().out
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["modes"][0]["questions"][0]["rank"] == 1
    assert "postgresql" not in out.read_text(encoding="utf-8")
