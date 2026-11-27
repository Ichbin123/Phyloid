#!/usr/bin/env python3
"""Remove author-identifying absolute paths from outputs before a double-blind submission.

The frozen cache builder records ``code_sha256`` with *absolute* file paths as keys
(e.g. ``/Users/<name>/Desktop/<repo>/phyloid/likelihood.py``).  These paths end up
in every ``evidence_cache.npz`` (``manifest_json``), ``manifest.json``, the
``summary.json`` of each evaluation (``cache_manifests``) and ``run.json`` of the
real-data applications.  This script rewrites them as ``<repo>/...`` or
``<home>``.  Array contents are untouched; only the JSON text changes, so every
downstream script still works (they compare hashes by the last two path parts).

  python scripts/anonymize_outputs.py --check results/          # list offending files, exit 1 if any
  python scripts/anonymize_outputs.py results/ caches/           # rewrite in place, log checksums
  python scripts/anonymize_outputs.py --pattern myname results/  # also flag a custom string

Every rewritten file is listed with its SHA-256 before and after in
``ANONYMIZATION_LOG.csv`` (in the current directory, or --log), so published
checksums can be updated.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from phyloid.paper_utils import anonymise_text

TEXT_SUFFIXES = {".json", ".csv", ".txt", ".md", ".log", ".tex"}
HOME = re.compile(r"/Users/[^/\s\"']+|/home/[^/\s\"']+")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def offending(text: str, patterns) -> list[str]:
    hits = sorted(set(HOME.findall(text)))
    hits += [p for p in patterns if p and p in text]
    return hits


def process(path: Path, patterns, check: bool):
    if path.suffix in TEXT_SUFFIXES:
        text = path.read_text(encoding="utf-8", errors="replace")
        hits = offending(text, patterns)
        if hits and not check:
            new = anonymise_text(text)
            for pat in patterns:
                new = new.replace(pat, "<anon>")
            path.write_text(new, encoding="utf-8")
        return hits
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as d:
            if "manifest_json" not in d.files:
                return []
            arrays = {k: d[k] for k in d.files}
        text = str(arrays["manifest_json"])
        hits = offending(text, patterns)
        if hits and not check:
            new = anonymise_text(text)
            for pat in patterns:
                new = new.replace(pat, "<anon>")
            arrays["manifest_json"] = np.asarray(new)
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrays)
            tmp = path.with_suffix(".anon.tmp")
            tmp.write_bytes(buf.getvalue())
            tmp.replace(path)
        return hits
    return []


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+")
    p.add_argument("--check", action="store_true", help="report only; exit status 1 if anything is found")
    p.add_argument("--pattern", action="append", default=[], help="extra identifying string (repeatable)")
    p.add_argument("--log", default="ANONYMIZATION_LOG.csv")
    a = p.parse_args()
    files = []
    for item in a.paths:
        q = Path(item)
        files += [f for f in q.rglob("*") if f.is_file()] if q.is_dir() else [q]
    found, log = 0, []
    for f in sorted(files):
        if f.suffix not in TEXT_SUFFIXES | {".npz"}:
            continue
        before = sha(f)
        hits = process(f, a.pattern, a.check)
        if hits:
            found += 1
            after = before if a.check else sha(f)
            log.append({"file": str(f), "hits": len(hits), "sha256_before": before, "sha256_after": after})
            print(f"{'FOUND' if a.check else 'FIXED'} {f} ({len(hits)} identifying string(s))")
    if log and not a.check:
        with open(a.log, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(log[0]))
            w.writeheader()
            w.writerows(log)
    print(f"{'checked' if a.check else 'anonymized'}: {found} file(s) with identifying paths")
    if a.check and found:
        sys.exit(1)


if __name__ == "__main__":
    main()
