# Retrieval evaluation CLI: runs the golden questions through each retrieval mode and compares
# hit@k, MRR@10 and latency (python -m po_rag.eval). It uses the same retriever classes as
# POST /ask, so it measures the real code path, but stops before the LLM: only the question
# "did the right § reach the prompt?" is scored here, not the wording of the answer.

from __future__ import annotations  # Modern type hints.

import argparse  # Command-line options.
import json  # Golden set (JSONL) and the report file.
import math  # Rounding up for the percentile rank.
import sys  # Exit code.
import time  # Latency measurement.
from collections.abc import Callable, Sequence  # Abstract input types.
from dataclasses import asdict, dataclass, replace  # Records, JSON export, settings per mode.
from pathlib import Path  # File locations.

from po_rag.answer import Retriever  # Interface of everything we measure.
from po_rag.config import RETRIEVAL_MODES, Settings, load_settings  # Modes and DB URL.
from po_rag.retrieval import make_retriever  # Builds the retriever for a mode.
from po_rag.vector_store import SearchHit  # One retrieved chunk.

DEFAULT_GOLDEN = Path("data/golden/questions.jsonl")  # Relative to the repo root.
DEPTH = 10  # Hits fetched per question: enough for hit@5 and MRR@10.
BASELINE = "vector"  # "Before": the retrieval /ask used until hybrid search was added.


@dataclass(frozen=True)
class GoldenQuestion:
    """One golden question. expected = all (doc_id, §) pairs that contain the answer; finding
    ANY of them is a hit (the FB4 rules exist as original and as consolidated version)."""

    id: str
    question: str
    expected: frozenset[tuple[str, str]]


@dataclass(frozen=True)
class QuestionResult:
    """Outcome for one question: rank of the first correct chunk (1-based; None = not in the
    top DEPTH), the median latency of the repeats and what was retrieved (for error analysis)."""

    id: str
    rank: int | None
    latency_ms: float
    retrieved: list[str]


@dataclass(frozen=True)
class ModeReport:
    """Aggregated metrics of one retrieval mode plus the per-question results behind them."""

    mode: str
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr_at_10: float
    p50_ms: float
    p95_ms: float
    questions: list[QuestionResult]


def load_golden(path: Path) -> list[GoldenQuestion]:
    """Read the golden set (one JSON object per line, blank lines ignored).

    What can go wrong: FileNotFoundError; ValueError naming the line if JSON or a field is
    broken, if a question has no expected §, or if an id is used twice.
    """
    questions: list[GoldenQuestion] = []
    seen: set[str] = set()  # Ids already used.
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            expected = frozenset((str(e["doc_id"]), str(e["section"])) for e in raw["expected"])
            item = GoldenQuestion(str(raw["id"]), str(raw["question"]), expected)
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{number}: invalid golden question: {exc!r}") from exc
        if not item.expected or item.id in seen:  # Would silently distort the metrics.
            raise ValueError(f"{path}:{number}: empty 'expected' or duplicate id {item.id}")
        seen.add(item.id)
        questions.append(item)
    if not questions:  # Averages over nothing are meaningless.
        raise ValueError(f"{path}: no questions")
    return questions


def first_rank(hits: Sequence[SearchHit], expected: frozenset[tuple[str, str]]) -> int | None:
    """Rank (1-based) of the first hit with an expected document AND §, or None.

    Why both: "§ 20" exists in several regulations, and the § of the wrong degree programme is
    a wrong answer for the student.
    """
    for rank, hit in enumerate(hits, start=1):
        if any((hit.doc_id, section) in expected for section in hit.section_numbers):
            return rank
    return None


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile (p in (0, 100]): the smallest value with p% of values <= it.

    Why not interpolate: the result is always a latency that really happened.
    Raises ValueError for an empty list or p out of range.
    """
    if not values or not 0 < p <= 100:
        raise ValueError("need values and 0 < p <= 100")
    return sorted(values)[math.ceil(p / 100 * len(values)) - 1]


def evaluate(
    mode: str, retriever: Retriever, golden: Sequence[GoldenQuestion], repeats: int = 3
) -> ModeReport:
    """Run all questions through one retriever and aggregate the metrics.

    Inputs: mode name for the report, retriever, golden questions, repeats per question (only
    for a steadier latency; the ranking is taken from the first run).
    Output: ModeReport. Errors from the retriever (DB down) are not caught.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    retriever.retrieve(golden[0].question, DEPTH)  # Warm-up, not timed: caches, lazy init.
    results: list[QuestionResult] = []
    latencies: list[float] = []  # Every single timed call, for the percentiles.
    for q in golden:
        runs: list[list[SearchHit]] = []
        times: list[float] = []
        for _ in range(repeats):
            start = time.perf_counter()  # Monotonic clock, made for measuring durations.
            runs.append(retriever.retrieve(q.question, DEPTH))
            times.append((time.perf_counter() - start) * 1000)  # Seconds -> milliseconds.
        latencies += times
        results.append(
            QuestionResult(
                id=q.id,
                rank=first_rank(runs[0], q.expected),
                latency_ms=round(percentile(times, 50), 1),
                retrieved=[h.chunk_id for h in runs[0]],
            )
        )

    def hit_at(k: int) -> float:
        """Share of questions with a correct chunk in the top k."""
        return sum(r.rank is not None and r.rank <= k for r in results) / len(results)

    return ModeReport(
        mode=mode,
        hit_at_1=hit_at(1),
        hit_at_3=hit_at(3),
        hit_at_5=hit_at(5),
        # Reciprocal rank: 1 for rank 1, 0.5 for rank 2, ..., 0 if not found.
        mrr_at_10=sum(1 / r.rank if r.rank else 0.0 for r in results) / len(results),
        p50_ms=percentile(latencies, 50),
        p95_ms=percentile(latencies, 95),
        questions=results,
    )


def markdown_table(reports: Sequence[ModeReport]) -> str:
    """Format the reports as the README table, one row per mode.

    The last column counts questions whose first correct chunk ranks better / worse than with
    the baseline mode ("-" if the baseline was not run). Why: with few questions an average
    hides whether a change helped one question or helped five and broke four.
    """
    base = next((r for r in reports if r.mode == BASELINE), None)
    lines = [
        "| Mode | hit@1 | hit@3 | hit@5 | MRR@10 | p50 ms | p95 ms | better/worse |",
        "|---|---|---|---|---|---|---|---|",
    ]
    miss = DEPTH + 1  # "Not found" counts as worse than any real rank.
    for rep in reports:
        change = "-"
        if base is not None and rep is not base:
            pairs = [
                (new.rank or miss, old.rank or miss)
                for new, old in zip(rep.questions, base.questions, strict=True)
            ]
            change = f"{sum(n < o for n, o in pairs)} / {sum(n > o for n, o in pairs)}"
        lines.append(
            f"| {rep.mode} | {rep.hit_at_1:.2f} | {rep.hit_at_3:.2f} | {rep.hit_at_5:.2f} "
            f"| {rep.mrr_at_10:.2f} | {rep.p50_ms:.0f} | {rep.p95_ms:.0f} | {change} |"
        )
    return "\n".join(lines)


def main(
    argv: list[str] | None = None, factory: Callable[[Settings], Retriever] = make_retriever
) -> int:
    """CLI entry point: evaluate the chosen modes, print the table, optionally write JSON.

    Inputs: argv (None = sys.argv), factory (tests inject fake retrievers). The database and
    models come from the PO_RAG_* variables. Output: exit code 0; errors end with a traceback,
    because a half-finished evaluation must not look like a result.
    """
    parser = argparse.ArgumentParser(prog="python -m po_rag.eval", description="Retrieval eval")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN, help="golden set (JSONL)")
    parser.add_argument("--modes", nargs="+", choices=RETRIEVAL_MODES, default=RETRIEVAL_MODES)
    parser.add_argument("--repeats", type=int, default=3, help="timed runs per question")
    parser.add_argument("--out", type=Path, help="write metrics and per-question ranks as JSON")
    args = parser.parse_args(argv)
    golden = load_golden(args.golden)
    settings = load_settings()
    reports = [  # One retriever per mode; each loads its own models.
        evaluate(mode, factory(replace(settings, retrieval_mode=mode)), golden, args.repeats)
        for mode in args.modes
    ]
    print(f"{len(golden)} questions, {args.repeats} timed runs each\n")
    print(markdown_table(reports))
    if args.out is not None:
        payload = {  # Model names make old reports comparable; no DB URL (has a password).
            "n_questions": len(golden),
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "modes": [asdict(r) for r in reports],
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # python -m po_rag.eval
    sys.exit(main())
