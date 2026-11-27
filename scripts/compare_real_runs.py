#!/usr/bin/env python3
"""Truth-free checks of a real-data run against another run and against the published clone tables.

--other  Two assertions about the same ordered pair in the same sample cannot both be correct when their
         signs differ.  A relation of two mutations does not depend on which other mutations are in the
         panel, so runs on different panels of one sample (for example n = 4 and n = 8) can be compared.
--clones Miles et al. clone tables (final_sample_summary.rds).  A non-ancestral assertion i, j contradicts
         them if every clone carrying j also carries i and some clone carries i without j; an ancestral
         assertion contradicts them if some clone carries j without i.

Both use the largest top_k of each file, which is the full pool.  Names in the clone tables differ only
in punctuation, so names are compared with every other character mapped to a dot.

  python scripts/compare_real_runs.py --run results/relation_conformal/real/C_miles_n8_m300/relations.csv \
      --other results/relation_conformal/real/B_miles_n4_m300_b10b20/relations.csv \
      --clones data/tapestri_msk/final_sample_summary.rds --out results/relation_conformal/real/C_miles_n8_m300/checks
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def norm(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", ".", str(name))


def asserted(path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[(d.top_k == d.top_k.max()) & (d.state != 0)].copy()
    d["direction"] = np.where(d.state == 1, "ancestral", "non-ancestral")
    return d


def tier(margin: pd.Series, lam: float) -> np.ndarray:
    a = margin.abs().to_numpy()
    return np.where(a > lam + 1e-6, ">lambda", np.where(np.isclose(a, lam, atol=1e-6), "=lambda", "<lambda"))


def against_other(run: pd.DataFrame, other: pd.DataFrame, lam: float) -> pd.DataFrame:
    m = run.merge(other[["sample", "i", "j", "state", "margin"]], on=["sample", "i", "j"], suffixes=("", "_other"))
    m["contradiction"] = m.state * m.state_other == -1
    m["tier"], m["tier_other"] = tier(m.margin, lam), tier(m.margin_other, lam)
    return m


def clone_tables(path) -> dict:
    import rdata  # pip install rdata

    out = {}
    for sample, s in rdata.read_rds(path).items():
        ngt = s["NGT"]
        cols = [c for c in ngt.columns if c != "Clone"]
        g = s["Clones"].Clone.str.split("_", expand=True).astype(int)
        g.columns = [norm(c) for c in cols]
        out[str(sample)] = (g > 0).astype(bool)
    return out


def against_clones(run: pd.DataFrame, tables: dict) -> pd.DataFrame:
    rows = []
    for r in run.itertuples():
        t = tables.get(str(r.sample))
        i, j = norm(r.i), norm(r.j)
        if t is None or i not in t or j not in t or i == j or not t[j].any():
            continue
        carries_j = t[j]
        if r.state == 1:
            bad = bool((carries_j & ~t[i]).any())
        else:
            bad = bool(t.loc[carries_j, i].all() and (t[i] & ~carries_j).any())
        rows.append({"sample": r.sample, "i": r.i, "j": r.j, "direction": r.direction, "margin": r.margin, "agrees": not bad})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="relations.csv to check")
    ap.add_argument("--other", default=None, help="relations.csv of another run")
    ap.add_argument("--clones", default=None, help="final_sample_summary.rds")
    ap.add_argument("--lam", type=float, default=6.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run = asserted(a.run)
    run["tier"] = tier(run.margin, a.lam)
    print(f"run: {len(run)} assertions in {run['sample'].nunique()} samples\n" + pd.crosstab(run.tier, run.direction).to_string())
    if a.other:
        m = against_other(run, asserted(a.other), a.lam)
        m.to_csv(out / "against_other.csv", index=False)
        print(f"\nagainst other run: {m['sample'].nunique()} samples, {len(m)} pairs asserted in both, {int(m.contradiction.sum())} contradictions")
        print(m[m.contradiction][["sample", "i", "j", "margin", "margin_other"]].to_string(index=False))
    if a.clones:
        c = against_clones(run, clone_tables(a.clones))
        c.to_csv(out / "against_clones.csv", index=False)
        print("\nagainst clone tables (agreeing / checkable):")
        print(c.groupby("direction").agrees.agg(["sum", "size"]).to_string())
        print("above lambda: " + c[c.margin.abs() > a.lam + 1e-6].groupby("direction").agrees.agg(["sum", "size"]).to_string())
    print("COMPARE_OK", out)


if __name__ == "__main__":
    main()
