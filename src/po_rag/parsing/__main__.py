# Command-line entry point: `python -m po_rag.parsing data/raw/*.pdf --out data/parsed`.
# Runs the parser over one or more PDFs and writes one JSONL file per document (one Segment
# per line), which is the hand-off format to the chunking stage. Also prints a short summary.

from __future__ import annotations  # Modern type hints.

import argparse  # Standard-library CLI argument parsing.
import json  # JSONL output.
import sys  # Exit codes and stderr.
from pathlib import Path  # File system paths.

from po_rag.parsing.pdf_parser import parse_pdf  # The parser itself.


def build_arg_parser() -> argparse.ArgumentParser:
    """Define the CLI arguments.

    Why a separate function: tests can inspect the parser, and main() stays short.
    Output: a configured ArgumentParser. Cannot fail.
    """
    ap = argparse.ArgumentParser(
        prog="python -m po_rag.parsing",
        description="Parse regulation PDFs into page/section-annotated JSONL segments.",
    )
    ap.add_argument("pdfs", nargs="+", type=Path, help="One or more PDF files.")  # Inputs.
    ap.add_argument(
        "--out", type=Path, default=Path("data/parsed"), help="Output directory for JSONL."
    )  # Where the JSONL files go; created if missing.
    return ap


def main(argv: list[str] | None = None) -> int:
    """Parse every given PDF and write <out>/<doc_id>.jsonl; return a process exit code.

    Inputs: argv (None = use sys.argv), so tests can call main([...]) directly.
    Output: 0 if all files parsed, 1 if any file failed (others are still processed).
    What can go wrong: unreadable or missing PDFs are reported on stderr, not raised, so one
    bad file does not stop a batch run.
    """
    args = build_arg_parser().parse_args(argv)  # Read CLI arguments.
    args.out.mkdir(parents=True, exist_ok=True)  # Make sure the output folder exists.
    failures = 0  # Number of PDFs that could not be parsed.
    for pdf in args.pdfs:  # Process files one by one.
        try:
            doc = parse_pdf(pdf)  # PDF -> ParsedDocument.
        except Exception as exc:  # noqa: BLE001  # Report any parser error, keep going.
            print(f"ERROR {pdf}: {exc}", file=sys.stderr)
            failures += 1
            continue
        target = args.out / f"{doc.doc_id}.jsonl"  # One JSONL file per document.
        with target.open("w", encoding="utf-8") as fh:  # UTF-8 keeps umlauts and "§" intact.
            for seg in doc.segments:  # One JSON object per line.
                fh.write(json.dumps(seg.to_dict(), ensure_ascii=False) + "\n")
        ocr_pages = [p.page_number for p in doc.pages if p.needs_ocr]  # Pages to check by hand.
        print(
            f"{doc.doc_id}: {len(doc.pages)} pages, {len(doc.segments)} segments, "
            f"{len(doc.section_numbers())} §§, needs_ocr pages={ocr_pages} -> {target}"
        )
    return 1 if failures else 0  # Non-zero exit code signals failure to shells and CI.


if __name__ == "__main__":  # Only run when executed as a module, not when imported.
    raise SystemExit(main())  # SystemExit passes the return code to the shell.
