#!/usr/bin/env python3
"""Compact text report of relation_variant_eval.py outputs.

    python scripts/report_variants.py results/relation_conformal/variants/n5_cal_mix10 [more dirs]
        [--lambdas 4,6,8,inf] [--metric mean_resolved]

For every run: resolution (or another metric) by rule x K at each lambda for every test
environment, the worst calibrated error and z over K, vacuity / cliff fractions, and the
dominance / q-order diagnostics.  Short enough to paste into a message.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--lambdas", default=None, help="subset of lambdas to show (default: all)")
    ap.add_argument("--metric", default="mean_resolved")
    args = ap.parse_args()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    for run in args.runs:
        path = Path(run)
        csv_path = path / "variant_eval_summary.csv" if path.is_dir() else path
        s = pd.read_csv(csv_path)
        lams = sorted(s["lambda"].unique())
        if args.lambdas:
            wanted = [math.inf if t.strip() == "inf" else float(t) for t in args.lambdas.split(",")]
            def same(a, b):
                return (math.isinf(a) and math.isinf(b)) or (math.isfinite(a) and math.isfinite(b) and abs(a - b) < 1e-12)

            lams = [l for l in lams if any(same(l, w) for w in wanted)]
        print(f"\n######## {csv_path.parent.name}   calibration={s.calibration.iloc[0]}")
        flags = {env: bool(s[s.test_env == env].in_distribution.iloc[0]) for env in s.test_env.unique()}
        for env in sorted(flags, key=lambda e: (not flags[e], e)):  # in-distribution first
            in_dist = flags[env]
            for lam in lams:
                x = s[(s.test_env == env) & (s["lambda"] == lam)]
                if x.empty:
                    continue
                table = x.pivot(index="method", columns="top_k", values=args.metric).round(3)
                err = x.groupby("method").calibrated_error.max().round(3)
                table["max_err"] = err
                if in_dist:
                    table["max_z"] = x.groupby("method").z_vs_bound.max().round(1)
                table["qinf_max"] = x.groupby("method").frac_q_inf.max().round(2)
                cliff = x.groupby("method").frac_cliff.max()
                if cliff.notna().any():
                    table["cliff_max"] = cliff.round(2)
                tag = "in-distribution" if in_dist else "SHIFTED"
                print(f"\n-- test={env} ({tag}) lambda={lam:g}  [{args.metric} by K]")
                print(table.to_string())
        if "dominance_checked" in s.columns:
            d = s[s.method == "tree"]
            print(f"\ndominance: checked={int(d.dominance_checked.fillna(0).sum())} "
                  f"raw_violations={int(d.dominance_raw_violation_cases.fillna(0).sum())} "
                  f"coherent_violations={int(d.dominance_coherent_violation_cases.fillna(0).sum())}")
        if "q_order_violations" in s.columns:
            print(f"q_order_violations={int(s.q_order_violations.fillna(0).sum())}")


if __name__ == "__main__":
    main()
