# Command-line entry point: `python -m po_rag.chunking data/raw/*.pdf [--out data/chunks]`.
# Parses the PDFs, chunks them with BOTH strategies and prints a stats table to compare them
# (this is how the README numbers are produced). With --out it also writes one JSONL file per
# document and strategy, which the embedding stage (day 10) will read.

from __future__ import annotations  # Modern type hints.

import argparse  # Standard-library CLI parsing.
import json  # JSONL output.
import sys  # stderr and exit codes.
from pathlib import Path  # File system paths.
from typing import get_args  # Reads the allowed names out of the Strategy Literal.

from po_rag.chunking.chunker import (  # Chunking API.
    DEFAULT_OVERLAP,
    DEFAULT_SIZE,
    chunk_document,
    chunk_stats,
    count_tokens,
)
from po_rag.chunking.models import Chunk, ChunkStats, Strategy  # Data model.
from po_rag.parsing.pdf_parser import parse_pdf  # Stage 1.

STRATEGIES: tuple[Strategy, ...] = get_args(Strategy)  # ("fixed", "section"), one source of truth.


def build_arg_parser() -> argparse.ArgumentParser:
    """Define the CLI arguments. Output: a configured ArgumentParser. Cannot fail."""
    ap = argparse.ArgumentParser(
        prog="python -m po_rag.chunking",
        description="Chunk regulation PDFs with both strategies and print comparison stats.",
    )
    ap.add_argument("pdfs", nargs="+", type=Path, help="One or more PDF files.")  # Inputs.
    ap.add_argument(
        "--size", type=int, default=DEFAULT_SIZE, help="Fixed window / max § length in words."
    )  # Same number for both strategies so the comparison is fair.
    ap.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="Overlap in words.")
    ap.add_argument("--out", type=Path, default=None, help="Write JSONL chunks to this folder.")
    return ap


def format_stats(rows: list[ChunkStats]) -> str:
    """Render stats rows as a Markdown table (pasteable into the README).

    Input: one ChunkStats per strategy. Output: multi-line string. Cannot fail.
    """
    header = (
        "| strategy | chunks | min | median | mean | max | multi-§ | multi-page | duplication |\n"
        "|---|---|---|---|---|---|---|---|---|"
    )  # Column names match the ChunkStats fields.
    lines = [
        f"| {r.strategy} | {r.n_chunks} | {r.tokens_min} | {r.tokens_median:g} | "
        f"{r.tokens_mean:g} | {r.tokens_max} | {r.multi_section_share:.0%} | "
        f"{r.multi_page_share:.0%} | {r.duplication:.2f} |"
        for r in rows  # One row per strategy; shares shown as percentages.
    ]
    return "\n".join([header, *lines])


def main(argv: list[str] | None = None) -> int:
    """Chunk every PDF with both strategies, print stats, optionally write JSONL.

    Inputs: argv (None = sys.argv) so tests can call main([...]).
    Output: exit code 0 if all PDFs worked, 1 if any failed or the parameters are invalid.
    What can go wrong: unreadable PDFs are reported on stderr and skipped (batch keeps going).
    """
    args = build_arg_parser().parse_args(argv)  # Read CLI arguments.
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)  # Create output folder if needed.
    all_chunks: dict[Strategy, list[Chunk]] = {s: [] for s in STRATEGIES}  # Pooled per strategy.
    source_tokens = 0  # Words in all parsed text, the denominator for duplication.
    failures = 0  # PDFs that could not be processed.
    for pdf in args.pdfs:
        try:
            doc = parse_pdf(pdf)  # PDF -> segments with page/§ metadata.
            per_strategy = {  # Chunk the same segments with each strategy.
                s: chunk_document(doc.segments, s, size=args.size, overlap=args.overlap)
                for s in STRATEGIES
            }
        except ValueError as exc:  # Bad --size/--overlap: same for every file, so stop now.
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001  # Any parser error: report and continue.
            print(f"ERROR {pdf}: {exc}", file=sys.stderr)
            failures += 1
            continue
        source_tokens += sum(count_tokens(seg.text) for seg in doc.segments)  # Source size.
        for strategy, chunks in per_strategy.items():
            all_chunks[strategy].extend(chunks)  # Pool for the summary table.
            if args.out is not None:  # Optional JSONL output, one file per doc and strategy.
                target = args.out / f"{doc.doc_id}.{strategy}.jsonl"
                with target.open("w", encoding="utf-8") as fh:  # UTF-8 keeps umlauts and §.
                    for c in chunks:
                        fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    rows = [chunk_stats(all_chunks[s], source_tokens) for s in STRATEGIES]  # One row each.
    print(
        f"{len(args.pdfs) - failures} PDF(s), {source_tokens} words, "
        f"size={args.size}, overlap={args.overlap}"
    )
    print(format_stats(rows))  # Markdown table on stdout.
    return 1 if failures else 0  # Non-zero tells shells/CI that something failed.


if __name__ == "__main__":  # Run only when executed as a module.
    raise SystemExit(main())  # Pass the exit code to the shell.
