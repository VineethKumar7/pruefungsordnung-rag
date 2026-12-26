# Offline analysis of saved evaluation runs with pandas: reads eval/retrieval_*.json (written by
# po_rag.eval), joins the golden questions and builds the tables behind
# notebooks/eval_analysis.ipynb and the README summary. It needs no database, model or LLM, so the
# analysis can be repeated on any machine. The logic lives here and not in the notebook because
# functions in a module can be type-checked and unit-tested.

from __future__ import annotations  # Modern type hints.

import json  # Run files.
from pathlib import Path  # File locations.

import pandas as pd  # Tables; only installed with the [analysis] or [dev] extra.

from po_rag.eval import BASELINE, DEPTH  # Same baseline and search depth as the evaluation.

AFTER = "hybrid_rerank"  # The mode /ask uses by default, i.e. the "after" of the comparison.
MISS_RANK = DEPTH + 1  # Stand-in rank for "not in the top 10": worse than any real rank.
README_START = "<!-- eval-summary:start -->"  # Everything between the two markers is generated.
README_END = "<!-- eval-summary:end -->"


def classify(rank: int | None, retrieved: list[str], expected_docs: set[str], k: int = 5) -> str:
    """Name the outcome of one question, to see which kind of error dominates.

    Inputs: rank of the first correct chunk (None = not found), retrieved chunk ids (best first),
    documents that contain the answer, k = number of chunks that reach the prompt.
    Output: "hit" (correct chunk in the top k), "wrong section" (the right regulation is in the
    top k, but not the right §) or "wrong document" (only other regulations in the top k).
    Limit: a chunk id has no § number, so the wrong § itself cannot be named here.
    """
    if rank is not None and rank <= k:
        return "hit"
    # Chunk ids look like "<doc_id>:section:0030"; the part before the first colon is the document.
    top_docs = {chunk_id.split(":", 1)[0] for chunk_id in retrieved[:k]}
    return "wrong section" if top_docs & expected_docs else "wrong document"


def load_runs(eval_dir: Path, golden_path: Path) -> pd.DataFrame:
    """Load all saved retrieval runs as one long table: one row per run, mode and question.

    Why long format: every later question ("by type", "by mode") is then one groupby or pivot.
    Output columns: run, mode, id, question, type, program, rank (10 + 1 if not found), found,
    hit_at_1, hit_at_3, hit_at_5, reciprocal_rank, latency_ms, outcome.
    What can go wrong: FileNotFoundError if there is no run; ValueError if a run contains a
    question id that is no longer in the golden set (its type would silently be missing).
    """
    paths = sorted(eval_dir.glob("retrieval_*.json"))  # The date in the name gives the order.
    if not paths:
        raise FileNotFoundError(f"no retrieval_*.json in {eval_dir}")
    # Read the JSONL by hand: pandas would turn the nested "expected" list into objects anyway.
    lines = golden_path.read_text(encoding="utf-8").splitlines()
    golden = {q["id"]: q for q in (json.loads(line) for line in lines if line.strip())}
    rows: list[dict[str, object]] = []
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        for mode in report["modes"]:
            for result in mode["questions"]:
                question = golden.get(result["id"])  # Join run and golden set on the id.
                if question is None:
                    raise ValueError(f"{path}: question {result['id']} is not in {golden_path}")
                rank: int | None = result["rank"]
                docs = {e["doc_id"] for e in question["expected"]}
                rows.append(
                    {
                        "run": path.stem.removeprefix("retrieval_"),
                        "mode": mode["mode"],
                        "id": result["id"],
                        "question": question["question"],
                        "type": question["type"],
                        "program": question["program"],
                        "rank": rank or MISS_RANK,  # A number, so ranks can be compared.
                        "found": rank is not None,
                        "reciprocal_rank": 1 / rank if rank else 0.0,
                        "latency_ms": result["latency_ms"],
                        "outcome": classify(rank, result["retrieved"], docs),
                    }
                )
    df = pd.DataFrame(rows)
    for k in (1, 3, 5):  # True/False columns: their mean is directly the hit rate.
        df[f"hit_at_{k}"] = df["rank"] <= k
    return df


def latest_run(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of the newest run only.

    Why: averaging over runs with different code or settings would describe no real system.
    """
    newest: pd.DataFrame = df[df["run"] == df["run"].max()]  # ISO dates sort correctly as text.
    return newest


def hits_by_type(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Number of hits in the top k per question type (rows) and mode (columns), plus n.

    Input: rows of one run; k is 1, 3 or 5. Largest type first.
    Why counts and not percentages: most types have 1 to 3 questions, and "100 %" of one
    question looks far more certain than "1 of 1".
    """
    hits = df.pivot_table(index="type", columns="mode", values=f"hit_at_{k}", aggfunc="sum")
    hits = hits.astype(int)
    hits.insert(0, "n", df.groupby("type")["id"].nunique())  # Aligned on the type index.
    # Second key: a fixed order for types with the same n, so the README does not change randomly.
    ordered: pd.DataFrame = hits.reset_index().sort_values(["n", "type"], ascending=[False, True])
    return ordered.set_index("type")


def compare_modes(df: pd.DataFrame, before: str = BASELINE, after: str = AFTER) -> pd.DataFrame:
    """Rank of every question before and after a change, biggest improvement first.

    Input: rows of one run and two mode names. Output: columns before, after, gain (positive =
    the correct chunk moved up), type, question; index = question id.
    Why paired: both modes answered the same questions, so the change per question says more
    than two averages. Raises KeyError if a mode is not part of the run.
    """
    ranks = df.pivot(index="id", columns="mode", values="rank")  # Fails on duplicate rows.
    out = pd.DataFrame({"before": ranks[before], "after": ranks[after]})
    out["gain"] = out["before"] - out["after"]
    info = df.drop_duplicates("id").set_index("id")[["type", "question"]]
    return out.join(info).sort_values("gain", ascending=False, kind="stable")


def latency_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Min, median, p95 and max latency in ms per mode, fastest first.

    Limit: a run stores the median of the repeats per question, not each single call. Outliers are
    therefore smoothed, and p95 is slightly lower than the one po_rag.eval prints.
    """
    grouped = df.groupby("mode")["latency_ms"]
    table = pd.DataFrame(
        {
            "min": grouped.min(),
            "median": grouped.median(),
            "p95": grouped.quantile(0.95),
            "max": grouped.max(),
        }
    )
    return table.sort_values("median")


def summary_markdown(df: pd.DataFrame) -> str:
    """README table of one run: hit@5 by question type, before vs. after, with a total row.

    Written by hand instead of DataFrame.to_markdown(), which needs the extra package tabulate.
    Raises KeyError if the run does not contain both the "before" and the "after" mode.
    """
    hits = hits_by_type(df)
    pairs = compare_modes(df)
    lines = [
        f"| Question type | n | hit@5 before (`{BASELINE}`) | hit@5 after (`{AFTER}`) "
        "| rank better / worse |",
        "|---|---|---|---|---|",
    ]
    for name in [*hits.index, None]:  # None = the total row over all types.
        rows = pairs if name is None else pairs[pairs["type"] == name]
        n = len(rows)
        lines.append(
            f"| {'**all**' if name is None else name} | {n} "
            f"| {(rows['before'] <= 5).sum()} of {n} | {(rows['after'] <= 5).sum()} of {n} "
            f"| {(rows['gain'] > 0).sum()} / {(rows['gain'] < 0).sum()} |"
        )
    return "\n".join(lines)


def update_readme(readme: Path, table: str) -> None:
    """Replace the text between the two markers in the README with the new table.

    Why generated: a number copied by hand is soon out of date. Running it twice changes nothing.
    Raises ValueError if a marker is missing or not unique; the file is then left untouched.
    """
    text = readme.read_text(encoding="utf-8")
    if text.count(README_START) != 1 or text.count(README_END) != 1:
        raise ValueError(f"{readme}: need exactly one {README_START} and one {README_END}")
    head, rest = text.split(README_START)
    if README_END not in rest:  # End marker before the start marker.
        raise ValueError(f"{readme}: {README_END} comes before {README_START}")
    tail = rest.split(README_END)[1]
    readme.write_text(f"{head}{README_START}\n{table}\n{README_END}{tail}", encoding="utf-8")
