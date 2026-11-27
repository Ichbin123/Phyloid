#!/usr/bin/env python3
"""Table 6 (S3) and Figure 1: resolution versus robustness to single events (exploratory).

Inputs are two ``variant_eval_summary.csv`` files from ``scripts/relation_variant_eval.py``
run on the confirmatory n=4 caches at full K with the floor4 rule:

  --sweep   calibration on mix10, lambda grid 1.5,2,3,4,6,8,12,inf, tests mix10/isa/dollo1/parallel1
  --robust  calibration on max(mix10, dollo1, parallel1) at lambda = 6, same tests

(the commands are in REPRODUCE.md, section 5).  Outputs S3_tradeoff_n4.tex/.csv
and fig1_tradeoff.pdf/.png.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

ENVS = [("mix10", "mixture"), ("isa", "no event"), ("dollo1", "loss"), ("parallel1", "gain")]


def lam_value(x):
    return math.inf if str(x).lower() in ("inf", "infinity") else float(x)


def pick(df, env, lam):
    m = df[(df.test_env == env) & (df.method == "floor4") & (df["lambda"].map(lam_value) == lam)]
    m = m[m.top_k == m.top_k.max()]
    if not len(m):
        raise SystemExit(f"no row for env={env} lambda={lam}")
    return m.iloc[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", required=True)
    p.add_argument("--robust", required=True)
    p.add_argument("--robust-lambda", type=float, default=6.0)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sweep, robust = pd.read_csv(a.sweep), pd.read_csv(a.robust)
    lams = sorted({lam_value(x) for x in sweep["lambda"]})

    rows = []
    for lam in lams:
        r = {"calibration": "10% mixture", "lambda": lam, "resolved": pick(sweep, "mix10", lam).mean_resolved}
        for env, label in ENVS:
            r[f"fwer_{label}"] = pick(sweep, env, lam).calibrated_error
        rows.append(r)
    rr = {"calibration": "max over mixture, loss, gain", "lambda": a.robust_lambda,
          "resolved": pick(robust, "mix10", a.robust_lambda).mean_resolved}
    for env, label in ENVS:
        rr[f"fwer_{label}"] = pick(robust, env, a.robust_lambda).calibrated_error
    rows.append(rr)
    table = pd.DataFrame(rows)
    table.to_csv(out / "S3_tradeoff_n4.csv", index=False)

    lines = [r"\begin{table}[ht]", r"\centering",
             r"\caption{Exploratory trade-off for $n=4$, $m=30$ at full $K$, computed on the confirmatory caches after "
             r"the confirmatory run (data of Figure~\ref{fig:tradeoff}). Resolved fractions refer to the 10\% mixture.}",
             r"\label{tab:s3}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Calibration & $\lambda$ & Resolved & FWER (mixture) & FWER (no event) & FWER (loss) & FWER (gain)\\",
             r"\midrule"]
    for r in rows:
        cal = r["calibration"].replace("%", r"\%")  # a single backslash: "\\%" would end the row and comment out the rest
        lam = r"$\infty$" if math.isinf(r["lambda"]) else f"{r['lambda']:g}"
        vals = [cal, lam, f"{r['resolved']:.3f}"] + [f"{r[f'fwer_{lab}']:.3f}" for _, lab in ENVS]
        lines.append(" & ".join(vals) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "S3_tradeoff_n4.tex").write_text("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    finite = [l for l in lams if math.isfinite(l)]
    xpos = {l: i for i, l in enumerate(lams)}
    labels = [r"$\infty$" if math.isinf(l) else f"{l:g}" for l in lams]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    markers = {"mixture": "o", "no event": "s", "loss": "v", "gain": "^"}
    for _, lab in ENVS:
        y = [r[f"fwer_{lab}"] for r in rows[:-1]]
        axes[0].plot([xpos[l] for l in lams], y, marker=markers[lab], ms=4, lw=1.2, label=lab)
        axes[0].scatter([xpos[a.robust_lambda]], [rr[f"fwer_{lab}"]], marker="D", s=36, facecolors="none",
                        edgecolors="black", zorder=5)
    axes[0].axhline(0.1, ls="--", lw=0.8, color="grey")
    axes[0].set_ylabel("FWER")
    axes[0].set_title("(a) FWER by test environment", fontsize=9, loc="left")
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].plot([xpos[l] for l in lams], [r["resolved"] for r in rows[:-1]], marker="o", ms=4, lw=1.2,
                 label="calibrated on mixture")
    axes[1].scatter([xpos[a.robust_lambda]], [rr["resolved"]], marker="D", s=36, facecolors="none",
                    edgecolors="black", zorder=5, label="max over mixture, loss, gain")
    axes[1].set_ylabel("Resolved fraction (mixture)")
    axes[1].set_title("(b) Resolution", fontsize=9, loc="left")
    axes[1].legend(fontsize=7, frameon=False)
    for ax in axes:
        ax.set_xticks(range(len(lams)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel(r"event penalty $\lambda$")
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig1_tradeoff.pdf")
    fig.savefig(out / "fig1_tradeoff.png", dpi=300)
    print(f"TRADEOFF_OK {out}")


if __name__ == "__main__":
    main()
