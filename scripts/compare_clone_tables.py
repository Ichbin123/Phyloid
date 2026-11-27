#!/usr/bin/env python3
"""Compare real-data assertions with the clone genotypes published by Miles et al. (2020).

The clone tables come from ``data/tapestri_msk/final_sample_summary.rds`` (per
sample: ``Clones`` with Count/Clone/LCI/UCI, and ``NGT`` whose columns give the
variant order of the clone codes such as ``2_0_1``; 0 wild type, 1 HET, 2 HOM).
Variant names are matched after R-style normalisation (``NPM1:p.W288Cfs*12`` ->
``NPM1.p.W288Cfs.12``).

Rules (a clone *carries* a variant when its code is 1 or 2):
* an ancestral assertion i < j contradicts the tables if some clone carries j without i;
* a non-ancestral assertion i !< j contradicts them if every clone carrying j also
  carries i and some clone carries i without j.
An assertion is *checkable* when both variants are in the sample's table and
each is carried by at least one listed clone.  The tables can refute but never
confirm an ancestral relation, and they cannot separate dropout from a small branch.

Because a variant observed in (almost) no analysed cell makes "j is not ancestral
to i" nearly automatic, every assertion is also labelled with the carrier
fraction of both variants in the analysed matrix, and agreement is reported
separately for assertions whose variants are both carried by >= --min-carrier-frac.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from phyloid.paper_utils import r_name


def load_tables(path: str, min_count: int):
    import rdata

    raw = rdata.read_rds(path, default_encoding="utf8")
    tables = {}
    for sample, d in raw.items():
        ngt, clones = d["NGT"], d["Clones"]
        cols = [str(c) for c in ngt.columns if str(c) != "Clone"]
        rows = []
        for _, r in clones.iterrows():
            code = [int(x) for x in str(r["Clone"]).split("_")]
            if len(code) != len(cols) or float(r["Count"]) < min_count:
                continue
            rows.append((np.asarray(code) > 0, float(r["Count"])))
        if rows:
            tables[str(sample)] = (cols, np.stack([c for c, _ in rows]), np.array([w for _, w in rows]))
    return tables


def check(table, i_name, j_name, state):
    cols, carry, counts = table
    lookup = {c: k for k, c in enumerate(cols)}
    a, b = lookup.get(r_name(i_name)), lookup.get(r_name(j_name))
    if a is None or b is None:
        return None
    ci, cj = carry[:, a], carry[:, b]
    if not ci.any() or not cj.any():
        return None
    total, j_cells = counts.sum(), counts[cj].sum()
    if state == 1:  # i ancestral to j
        bad = cj & ~ci
        if bad.any():
            return {"agree": False, "contradicting_frac_all": counts[bad].sum() / total,
                    "contradicting_frac_desc": counts[bad].sum() / j_cells}
        return {"agree": True}
    implies_anc = (not (cj & ~ci).any()) and (ci & ~cj).any()
    return {"agree": not implies_anc}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    p.add_argument("--clone-tables", default="data/tapestri_msk/final_sample_summary.rds")
    p.add_argument("--min-count", type=int, default=0, help="ignore clones with fewer cells")
    p.add_argument("--min-carrier-frac", type=float, default=0.02)
    p.add_argument("--top-k", default="full", help="'full' or an integer K")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = load_tables(a.clone_tables, a.min_count)
    print(f"clone tables for {len(tables)} samples", flush=True)

    rows, summary = [], []
    for spec in a.run:
        name, d = spec.split("=", 1)
        run_dir = Path(d)
        run = json.loads((run_dir / "run.json").read_text())
        rel = pd.read_csv(run_dir / "relations.csv")
        k = int(rel.top_k.max()) if a.top_k == "full" else int(a.top_k)
        rel = rel[(rel.top_k == k) & (rel.state != 0)]
        freq = {}
        for case in run["real_cases"]:
            f = Path(case["file"])
            f = f if f.exists() else REPO_ROOT / f
            G = np.load(f)["G"]
            obs = np.maximum((G >= 0).sum(axis=0), 1)
            freq[case["sample"]] = dict(zip(case["mutations"], (G == 1).sum(axis=0) / obs))
        for r in rel.itertuples():
            t = tables.get(str(r.sample))
            res = check(t, r.i, r.j, int(r.state)) if t is not None else None
            fi, fj = freq[r.sample][r.i], freq[r.sample][r.j]
            rows.append({"run": name, "sample": r.sample, "i": r.i, "j": r.j, "state": int(r.state),
                         "margin": r.margin, "checkable": res is not None,
                         "agree": (res or {}).get("agree", math.nan),
                         "contradicting_frac_all": (res or {}).get("contradicting_frac_all", math.nan),
                         "contradicting_frac_desc": (res or {}).get("contradicting_frac_desc", math.nan),
                         "carrier_frac_i": fi, "carrier_frac_j": fj,
                         "both_common": bool(min(fi, fj) >= a.min_carrier_frac)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "clone_table_checks.csv", index=False)
    for (name, state), g in df.groupby(["run", "state"]):
        ch = g[g.checkable]
        common = ch[ch.both_common]
        bad = ch[ch.agree == False]  # noqa: E712
        summary.append({"run": name, "direction": "ancestral" if state == 1 else "non-ancestral",
                        "asserted": len(g), "checkable": len(ch), "agree": int((ch.agree == True).sum()),  # noqa: E712
                        "checkable_both_common": len(common),
                        "agree_both_common": int((common.agree == True).sum()),  # noqa: E712
                        "median_contradicting_frac_all": float(bad.contradicting_frac_all.median()) if len(bad) else math.nan,
                        "median_contradicting_frac_desc": float(bad.contradicting_frac_desc.median()) if len(bad) else math.nan,
                        "assertions_with_rare_variant": int((~g.both_common).sum())})
    s = pd.DataFrame(summary)
    s.to_csv(out / "clone_table_summary.csv", index=False)
    print(s.to_string(index=False))
    print(f"CLONE_TABLES_OK {out}")


if __name__ == "__main__":
    main()
