# Tests for the evaluation analysis: small hand-made runs with results that can be checked by
# eye, plus one test that executes the real notebook on a copy of the repository files.

from __future__ import annotations  # Modern type hints.

import json  # Writes the fake run files.
import shutil  # Copies the repo files the notebook needs.
from pathlib import Path  # File locations.

import nbformat  # Reads the notebook file.
import pytest  # Fixtures and expected errors.
from nbclient import NotebookClient  # Executes a notebook without a browser.

from po_rag import eval_analysis as ea

REPO = Path(__file__).resolve().parent.parent  # Independent of the folder pytest runs in.


def write_run(folder: Path, date: str, ranks: dict[str, list[int | None]]) -> None:
    """Write a run file in the format of po_rag.eval; ranks = mode -> rank of q1, q2, q3."""
    modes = [
        {
            "mode": mode,
            "questions": [
                # Only document "b" is retrieved: right for q3, wrong for q1 and q2.
                {"id": f"q{i}", "rank": r, "latency_ms": 10.0 * i, "retrieved": ["b:section:0001"]}
                for i, r in enumerate(values, start=1)
            ],
        }
        for mode, values in ranks.items()
    ]
    (folder / f"retrieval_{date}.json").write_text(json.dumps({"modes": modes}))


@pytest.fixture
def golden(tmp_path: Path) -> Path:
    """Golden set with two "thesis" questions (document a) and one "repeat" question (b)."""
    path = tmp_path / "golden.jsonl"
    entries = [("q1", "thesis", "a"), ("q2", "thesis", "a"), ("q3", "repeat", "b")]
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": id_,
                    "question": f"Frage {id_}?",
                    "type": type_,
                    "program": "fb4",
                    "expected": [{"doc_id": doc, "section": "1"}],
                }
            )
            for id_, type_, doc in entries
        )
    )
    return path


def test_load_runs_flags_hits_and_errors(tmp_path: Path, golden: Path) -> None:
    """A missing rank becomes 11, never a hit, and gets the matching error name."""
    write_run(tmp_path, "2026-01-01", {"vector": [1, None, 6]})
    df = ea.load_runs(tmp_path, golden).set_index("id")
    assert df["rank"].tolist() == [1, 11, 6]
    assert df["hit_at_5"].tolist() == [True, False, False]
    assert df["reciprocal_rank"].tolist() == pytest.approx([1, 0, 1 / 6])
    assert df["outcome"].tolist() == ["hit", "wrong document", "wrong section"]


def test_load_runs_rejects_unusable_input(tmp_path: Path, golden: Path) -> None:
    """No run at all, or a question that the golden set does not know, must not pass silently."""
    with pytest.raises(FileNotFoundError):
        ea.load_runs(tmp_path, golden)
    write_run(tmp_path, "2026-01-01", {"vector": [1, 1, 1, 1]})  # q4 does not exist.
    with pytest.raises(ValueError, match="q4"):
        ea.load_runs(tmp_path, golden)


def test_tables_of_the_latest_run(tmp_path: Path, golden: Path) -> None:
    """Only the newest run counts; counts, gains and latencies match the hand-made ranks."""
    write_run(tmp_path, "2026-01-01", {"vector": [9, 9, 9], "hybrid_rerank": [9, 9, 9]})
    write_run(tmp_path, "2026-01-02", {"vector": [1, None, 2], "hybrid_rerank": [2, 3, 2]})
    df = ea.latest_run(ea.load_runs(tmp_path, golden))
    assert set(df["run"]) == {"2026-01-02"}

    hits = ea.hits_by_type(df)
    assert hits.index.tolist() == ["thesis", "repeat"]  # Largest type first.
    assert hits["n"].tolist() == [2, 1]
    assert hits["vector"].tolist() == [1, 1]
    assert hits["hybrid_rerank"].tolist() == [2, 1]

    assert ea.compare_modes(df)["gain"].to_dict() == {"q2": 8, "q3": 0, "q1": -1}
    assert ea.latency_summary(df).loc["vector", "median"] == 20.0

    table = ea.summary_markdown(df).splitlines()
    assert table[2] == "| thesis | 2 | 1 of 2 | 2 of 2 | 1 / 1 |"
    assert table[-1] == "| **all** | 3 | 2 of 3 | 3 of 3 | 1 / 1 |"


def test_update_readme_replaces_only_the_marked_part(tmp_path: Path) -> None:
    """Text around the markers stays, and a second run gives the same file."""
    readme = tmp_path / "README.md"
    readme.write_text(f"before\n{ea.README_START}\nold\n{ea.README_END}\nafter\n")
    ea.update_readme(readme, "new")
    ea.update_readme(readme, "new")
    assert readme.read_text() == f"before\n{ea.README_START}\nnew\n{ea.README_END}\nafter\n"


@pytest.mark.parametrize("text", ["no markers", f"{ea.README_END} {ea.README_START}"])
def test_update_readme_needs_its_markers(tmp_path: Path, text: str) -> None:
    """Without usable markers the file must stay exactly as it was."""
    readme = tmp_path / "README.md"
    readme.write_text(text)
    with pytest.raises(ValueError):
        ea.update_readme(readme, "new")
    assert readme.read_text() == text


def test_notebook_runs_and_readme_is_current(tmp_path: Path) -> None:
    """Every cell runs, and the committed README table is what the notebook generates.

    The notebook works on a copy, so the test never changes the repository itself.
    """
    for folder in ("notebooks", "eval", "data/golden"):
        shutil.copytree(REPO / folder, tmp_path / folder)
    shutil.copy(REPO / "README.md", tmp_path / "README.md")
    source = (tmp_path / "notebooks/eval_analysis.ipynb").read_text(encoding="utf-8")
    notebook = nbformat.reads(source, as_version=4)  # type: ignore[no-untyped-call]
    # path = working directory of the cells, the same as when it is opened in Jupyter.
    resources = {"metadata": {"path": str(tmp_path / "notebooks")}}
    NotebookClient(notebook, timeout=120, kernel_name="python3", resources=resources).execute()
    assert (tmp_path / "README.md").read_text() == (REPO / "README.md").read_text()
    assert (tmp_path / "docs/eval_before_after.png").stat().st_size > 0
