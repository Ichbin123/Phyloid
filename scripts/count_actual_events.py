#!/usr/bin/env python3
"""Count the single events that were *actually* applied in simulated caches.

Why this script exists
----------------------
``phyloid.evolution.simulate_environment`` (frozen code) draws a non-null event
"whenever one exists" and otherwise falls back to the event-free clone matrix:

* a star tree has no strict descendant, so the ``dollo1`` (single-loss) model
  cannot place a loss;
* in a chain tree every subtree contains the leaf, which carries every mutation,
  so the ``parallel1`` (single recurrent gain) model cannot place a gain.

The per-case label ``case_model`` therefore over-counts event cases.  The
paper's statements "every case carried a single loss/gain" and "the 110 event
cases" must be based on the ``event`` field, which records what was applied.

Inputs
------
* ``--cache PATH`` (repeatable): ``evidence_cache.npz`` or ``simulated.npz``;
  both store ``event``, ``case_model`` and ``prior``.
* ``--regenerate``: re-simulate a cache from its recorded simulation arguments
  through the frozen ``simulate_all`` of ``scripts/build_relation_evidence_cache.py``
  (no scoring, a few seconds per 1000 cases).  Arguments mirror the builder.

Output: a table on stdout and, with ``--out``, a CSV with one row per cache.
With ``--tex PATH`` the rows (or, with ``--from-csv CSV``, the rows of an existing
CSV) are also written as a LaTeX table labelled ``tab:events``, which the
corrected captions of Table 1 and Table S2 cite.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np


def _load_builder():
    path = REPO_ROOT / "scripts" / "build_relation_evidence_cache.py"
    spec = importlib.util.spec_from_file_location("frozen_cache_builder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def regenerate(args) -> dict:
    builder = _load_builder()
    argv = [
        "--n", str(args.n), "--m", str(args.m), "--cases", str(args.cases),
        "--environment", args.environment, "--event-prob", str(args.event_prob),
        "--alpha-obs", str(args.alpha_obs), "--beta-obs", str(args.beta_obs),
        "--missing", str(args.missing), "--seed", str(args.seed), "--out-dir", "unused",
    ]
    ns = builder.build_parser().parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        sim = builder.simulate_all(ns, Path(tmp))
    return {k: np.asarray(v) for k, v in sim.items()}


def load(path: str) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in ("event", "case_model", "prior") if k in data.files}


def summarize(name: str, sim: dict) -> dict:
    events = [json.loads(str(e)) for e in sim["event"]]
    actual = [e.get("type", "none") for e in events]
    models = [str(m) for m in sim["case_model"]]
    priors = [str(p) for p in sim["prior"]]
    total = len(actual)
    labelled_event = sum(m != "isa" for m in models)
    actual_event = sum(a != "none" for a in actual)
    fallback = Counter((m, p) for m, a, p in zip(models, actual, priors) if m != "isa" and a == "none")
    row = {
        "cache": name,
        "cases": total,
        "labelled_event_cases": labelled_event,
        "actual_event_cases": actual_event,
        "actual_loss": sum(a == "loss" for a in actual),
        "actual_gain": sum(a == "parallel_gain" for a in actual),
        "labelled_but_event_free": labelled_event - actual_event,
        "labelled_event_rate": labelled_event / total,
        "actual_event_rate": actual_event / total,
        "fallback_by_model_prior": "; ".join(f"{m}/{p}:{c}" for (m, p), c in sorted(fallback.items())),
    }
    return row


LABELS = {
    "final_n5_m100_mix10": ("$n=5$, $m=100$", "10\\% mixture", 33004),
    "final_n4_m30_mix10": ("$n=4$, $m=30$", "10\\% mixture", 33204),
    "final_n4_m30_dollo1": ("$n=4$, $m=30$", "single loss", 33202),
    "final_n4_m30_parallel1": ("$n=4$, $m=30$", "single recurrent gain", 33203),
    "real_n4_m300_mix10_b10": ("run B calibration", "10\\% mixture, $b=0.10$", 35001),
    "real_n4_m300_mix10_b20": ("run B calibration", "10\\% mixture, $b=0.20$", 35002),
    "real_n4_m300_dollo1_b20": ("run B calibration", "single loss, $b=0.20$", 35003),
    "real_n4_m300_parallel1_b20": ("run B calibration", "single recurrent gain, $b=0.20$", 35004),
}


def write_tex(rows: list[dict], path: str) -> None:
    """LaTeX table of applied events; event-free environments (no draws) are omitted."""

    body = []
    for r in rows:
        if int(r["labelled_event_cases"]) == 0:
            continue
        setting, env, seed = LABELS.get(str(r["cache"]), (str(r["cache"]).replace("_", "\\_"), "", ""))
        cases, drawn, actual = int(r["cases"]), int(r["labelled_event_cases"]), int(r["actual_event_cases"])
        body.append(
            f"{setting} & {env} & {seed} & {cases} & {drawn} & {actual} & {int(r['actual_loss'])} & "
            f"{int(r['actual_gain'])} & {100.0 * actual / cases:.1f}\\\\"
        )
    tex = "\n".join([
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{Single events actually applied in the simulated caches. Each case draws an event model "
        "(in the mixtures the loss or the gain model with probability 0.05 each; in the single-event "
        "environments always), and the simulator places the event only when the tree admits one: no loss is "
        "possible on a star tree and no recurrent gain on a chain, because every subtree of a chain contains "
        "the leaf, which carries every mutation. ``Drawn'' counts cases that drew an event model, ``Applied'' "
        "cases that carry an event.}",
        "\\label{tab:events}",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        "Setting & Environment & Seed & Cases & Drawn & Applied & Loss & Gain & Applied (\\%)\\\\",
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tex, encoding="utf-8")
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", action="append", default=[], metavar="[NAME=]PATH")
    p.add_argument("--regenerate", action="store_true")
    p.add_argument("--name", default=None, help="label for a regenerated cache")
    p.add_argument("--n", type=int)
    p.add_argument("--m", type=int)
    p.add_argument("--cases", type=int)
    p.add_argument("--environment", default="isa")
    p.add_argument("--event-prob", type=float, default=0.0)
    p.add_argument("--alpha-obs", type=float, default=0.01)
    p.add_argument("--beta-obs", type=float, default=0.10)
    p.add_argument("--missing", type=float, default=0.05)
    p.add_argument("--seed", type=int)
    p.add_argument("--out", default=None, help="CSV output (appends a header if new)")
    p.add_argument("--tex", default=None, help="also write a LaTeX table (label tab:events)")
    p.add_argument("--from-csv", default=None, help="with --tex: convert an existing CSV and exit")
    a = p.parse_args()

    if a.from_csv:
        if not a.tex:
            raise SystemExit("--from-csv requires --tex")
        with open(a.from_csv, newline="") as fh:
            write_tex(list(csv.DictReader(fh)), a.tex)
        return

    rows = []
    for spec in a.cache:
        name, path = spec.split("=", 1) if "=" in spec else (Path(spec).parent.name, spec)
        rows.append(summarize(name, load(path)))
    if a.regenerate:
        missing = [k for k in ("n", "m", "cases", "seed") if getattr(a, k) is None]
        if missing:
            raise SystemExit(f"--regenerate needs {missing}")
        rows.append(summarize(a.name or f"n{a.n}_m{a.m}_{a.environment}_s{a.seed}", regenerate(a)))
    if not rows:
        raise SystemExit("give --cache and/or --regenerate")

    for r in rows:
        print(f"{r['cache']:>34}  cases={r['cases']:5d}  labelled={r['labelled_event_cases']:4d}  "
              f"actual={r['actual_event_cases']:4d} (loss {r['actual_loss']}, gain {r['actual_gain']})  "
              f"event-free despite label={r['labelled_but_event_free']}  [{r['fallback_by_model_prior']}]")
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        new = not out.exists()
        with out.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
    if a.tex:
        write_tex(rows, a.tex)


if __name__ == "__main__":
    main()
