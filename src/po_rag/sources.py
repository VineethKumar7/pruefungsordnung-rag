# Source list + downloader for the public regulation PDFs (stage 0 of the pipeline).
# data/sources.csv is the single source of truth: which PDFs we use, where they come from
# (official uni-koblenz.de URLs only) and their expected SHA-256. This module reads that list,
# downloads each PDF into data/raw/<doc_id>.pdf and verifies it, so every later stage
# (parsing -> chunking -> embeddings) runs on a reproducible, documented corpus.
# CLI: `python -m po_rag.sources [--csv data/sources.csv] [--out data/raw] [--force]`.

from __future__ import annotations  # Modern type hints on Python 3.11.

import argparse  # Standard-library CLI parsing.
import csv  # The source list is a CSV so GitHub renders it as a table.
import hashlib  # SHA-256 to detect corrupted or silently updated PDFs.
import sys  # stderr and exit codes.
import urllib.request  # Stdlib HTTP: no extra dependency for a handful of downloads.
from collections.abc import Callable, Sequence  # Types for the injectable fetch function.
from dataclasses import dataclass  # Small immutable records.
from pathlib import Path  # File system paths.
from typing import Literal, get_args  # Closed sets of allowed values.
from urllib.parse import urlparse  # URL validation (host + scheme).

REPO_ROOT = Path(__file__).resolve().parents[2]  # src/po_rag/sources.py -> repo root.
DEFAULT_CSV = REPO_ROOT / "data" / "sources.csv"  # Committed source list.
DEFAULT_OUT = REPO_ROOT / "data" / "raw"  # Gitignored download folder.
ALLOWED_HOST_SUFFIX = "uni-koblenz.de"  # Public-data rule: only official university hosts.
MAX_BYTES = 50 * 1024 * 1024  # 50 MB cap: a regulation PDF is ~1 MB; protects disk and memory.
PDF_MAGIC = b"%PDF-"  # Every PDF starts with these bytes; an HTML error page does not.
USER_AGENT = "pruefungsordnung-rag/0.1 (+https://github.com/VineethKumar7/pruefungsordnung-rag)"

Kind = Literal["pruefungsordnung", "aenderungsordnung", "modulhandbuch"]  # Document types.
Status = Literal["downloaded", "cached", "changed"]  # Outcome of one download.
Fetch = Callable[[str], bytes]  # url -> body; injectable so tests never touch the network.


class SourceError(ValueError):
    """Raised when the source list or a downloaded file is invalid.

    Why: one exception type lets the CLI report a clean message per document instead of a
    traceback. Subclasses ValueError because the cause is always bad data, not a bug.
    """


@dataclass(frozen=True)
class Source:
    """One row of data/sources.csv: a public PDF and where it comes from.

    Fields: doc_id (file stem, also the doc_id used by the parser), kind, title (official
    German title), program (study programme), url (direct PDF link), landing_page (the page a
    human can open to check the document), sha256 (expected hash, "" if not pinned yet).
    """

    doc_id: str
    kind: Kind
    title: str
    program: str
    url: str
    landing_page: str
    sha256: str


@dataclass(frozen=True)
class DownloadResult:
    """Outcome of downloading one Source.

    status: "downloaded" (new file, hash ok), "cached" (file already there with the pinned
    hash, no network call) or "changed" (downloaded, but the hash differs from the pinned one,
    e.g. the university published a corrected version; the file is kept, the caller warns).
    """

    doc_id: str
    path: Path
    sha256: str
    status: Status


def _validate_row(row: dict[str, str], line: int) -> Source:
    """Turn one CSV row into a Source, or raise SourceError explaining what is wrong.

    Why: catching a typo in the CSV here (wrong host, bad hash) is cheaper than debugging a
    strange parse result later. Input: the DictReader row and its line number for messages.
    Output: a validated Source. Fails on a missing field, unknown kind, non-https or
    non-uni-koblenz.de URL, an unsafe doc_id or a malformed hash.
    """
    try:  # Pull every column; a missing column is a KeyError.
        values = {f: (row[f] or "").strip() for f in Source.__dataclass_fields__}
    except KeyError as exc:  # Header is missing a column.
        raise SourceError(f"line {line}: missing column {exc}") from exc
    doc_id = values["doc_id"]
    # doc_id becomes a filename, so only [A-Za-z0-9_]: no "/" or ".." path tricks.
    if not doc_id or not all(c.isalnum() or c == "_" for c in doc_id):
        raise SourceError(f"line {line}: doc_id must be [A-Za-z0-9_]+, got {doc_id!r}")
    if values["kind"] not in get_args(Kind):  # Only the three known document types.
        raise SourceError(f"line {line}: unknown kind {values['kind']!r}")
    for field in ("url", "landing_page"):  # Both links must be official and encrypted.
        parsed = urlparse(values[field])
        host = parsed.hostname or ""
        if parsed.scheme != "https" or not (
            host == ALLOWED_HOST_SUFFIX or host.endswith("." + ALLOWED_HOST_SUFFIX)
        ):  # endswith(".uni-koblenz.de") so "evil-uni-koblenz.de" is rejected.
            raise SourceError(f"line {line}: {field} must be https://*.uni-koblenz.de")
    sha = values["sha256"].lower()
    if sha and (len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha)):
        raise SourceError(f"line {line}: sha256 must be 64 hex characters or empty")
    return Source(  # mypy cannot narrow str -> Literal from the check above, hence the ignore.
        doc_id=doc_id,
        kind=values["kind"],  # type: ignore[arg-type]
        title=values["title"],
        program=values["program"],
        url=values["url"],
        landing_page=values["landing_page"],
        sha256=sha,
    )


def load_sources(csv_path: Path = DEFAULT_CSV) -> list[Source]:
    """Read and validate the source list.

    Input: path to the CSV (UTF-8, header row). Output: Sources in file order.
    Fails with SourceError on an invalid row or a duplicate doc_id (two rows would overwrite
    the same file), and with OSError if the file cannot be read.
    """
    with csv_path.open(encoding="utf-8", newline="") as fh:  # newline="" is what csv expects.
        rows = list(csv.DictReader(fh))
    sources = [_validate_row(r, i) for i, r in enumerate(rows, start=2)]  # Line 1 = header.
    seen: set[str] = set()
    for s in sources:  # Duplicate ids would silently overwrite each other's PDF.
        if s.doc_id in seen:
            raise SourceError(f"duplicate doc_id {s.doc_id!r}")
        seen.add(s.doc_id)
    return sources


def http_get(url: str) -> bytes:
    """Download a URL with a timeout, a polite User-Agent and a size cap.

    Why stdlib urllib: eight GET requests do not justify a dependency. Input: an https URL.
    Output: the response body. Fails with urllib.error.URLError/HTTPError on network or HTTP
    errors and SourceError if the body is larger than MAX_BYTES.
    """
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # Identify ourselves.
    with urllib.request.urlopen(req, timeout=60) as resp:  # Host was validated in load_sources.
        body: bytes = resp.read(MAX_BYTES + 1)  # Read one byte more to detect "too big".
    if len(body) > MAX_BYTES:
        raise SourceError(f"{url}: larger than {MAX_BYTES} bytes")
    return body


def sha256_of(data: bytes) -> str:
    """Hex SHA-256 of a byte string. Pure helper, cannot fail."""
    return hashlib.sha256(data).hexdigest()


def download_source(
    source: Source, out_dir: Path, *, fetch: Fetch = http_get, force: bool = False
) -> DownloadResult:
    """Make sure data/raw/<doc_id>.pdf exists and is the right file.

    Why: idempotent downloads (re-running is free) plus hash pinning make the corpus
    reproducible. Inputs: the Source, the output folder, an injectable fetch (tests pass a
    fake), force=True to re-download even if a matching file exists.
    Output: a DownloadResult. Fails with SourceError if the body is not a PDF (e.g. an HTML
    error page), and with whatever fetch raises on network errors. A hash mismatch is NOT an
    error (status "changed") because the university may legitimately replace a file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)  # Create data/raw on first run.
    target = out_dir / f"{source.doc_id}.pdf"
    if not force and source.sha256 and target.exists():  # Fast path: already have it?
        current = sha256_of(target.read_bytes())
        if current == source.sha256:
            return DownloadResult(source.doc_id, target, current, "cached")  # No network.
    body = fetch(source.url)
    if not body.startswith(PDF_MAGIC):  # Server returned HTML/login page instead of a PDF.
        raise SourceError(f"{source.doc_id}: response is not a PDF")
    tmp = target.with_suffix(".pdf.part")  # Write to a temp file first ...
    tmp.write_bytes(body)
    tmp.replace(target)  # ... then rename atomically: no half-written PDF if we crash.
    digest = sha256_of(body)
    status: Status = "changed" if source.sha256 and digest != source.sha256 else "downloaded"
    return DownloadResult(source.doc_id, target, digest, status)


def main(argv: Sequence[str] | None = None, *, fetch: Fetch = http_get) -> int:
    """CLI: download every source, print one line per document, return an exit code.

    Input: argv (None = sys.argv) and an injectable fetch for tests. Output: 0 if every
    document is present (hash changes only warn), 1 if any download failed, 2 if the CSV is
    invalid. Never raises for per-document errors; they are reported and counted.
    """
    ap = argparse.ArgumentParser(
        prog="python -m po_rag.sources", description="Download the public regulation PDFs."
    )
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Source list (CSV).")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Download folder.")
    ap.add_argument("--force", action="store_true", help="Re-download even if cached.")
    args = ap.parse_args(argv)
    try:
        sources = load_sources(args.csv)
    except (OSError, SourceError) as exc:  # Bad list: nothing sensible to download.
        print(f"error: {exc}", file=sys.stderr)
        return 2
    failures = 0
    for src in sources:  # Sequential on purpose: polite to the university server.
        try:
            res = download_source(src, args.out, fetch=fetch, force=args.force)
        except Exception as exc:  # Report any per-document failure, keep going.
            failures += 1
            print(f"FAIL     {src.doc_id}: {exc}", file=sys.stderr)
            continue
        print(f"{res.status:<10} {res.doc_id}  {res.sha256[:12]}  {res.path}")
        if res.status == "changed":  # Visible warning: update the pinned hash after review.
            print(f"warning: {src.doc_id} differs from pinned sha256", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":  # `python -m po_rag.sources`
    raise SystemExit(main())
