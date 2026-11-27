#!/usr/bin/env python3
"""Tables 1, 4 (S1), 5 (S2) (confirmatory evaluation) and split variability, from evaluation outputs.

Inputs are the outputs of ``scripts/relation_variant_eval.py --protocol ...``:
``<final>/n5/variant_eval_summary.csv``, ``<final>/n4/variant_eval_summary.csv``
and the matching ``variant_eval_reps.csv`` (per-split rows).

Outputs (in --out-dir): table1.tex, S1_confirmatory_n5.tex, S2_confirmatory_n4.tex
(+ .csv), split_variability.csv/.tex (quantiles of the realised FWER over
splits, the training-conditional view of the marginal guarantee) and
shift_uncertainty.csv (binomial standard errors of shifted-environment FWER,
which are limited by the finite test cache, not by the number of splits).

Example:
  python scripts/make_sim_tables.py --final results/relation_conformal/final --out-dir paper_outputs/tables
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

RULE = "floor4"


def fmt(x, d):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def k_label(k, kmax):
    return "full" if k == kmax else str(int(k))


def rows_for(summary: pd.DataFrame, shifts: list[str], ks=None):
    s = summary
    kmax = int(s.top_k.max())
    ks = ks or sorted(s.top_k.unique())
    out = []
    for k in ks:
        f = s[(s.method == RULE) & (s.test_env == "mix10") & (s.top_k == k)].iloc[0]
        t = s[(s.method == "tree") & (s.test_env == "mix10") & (s.top_k == k)].iloc[0]
        row = {"K": k_label(k, kmax), "fwer": f.calibrated_error, "z": f.z_vs_bound,
               "frac_above_alpha": f.frac_reps_error_above_alpha, "resolved": f.mean_resolved,
               "tree_resolved": t.mean_resolved, "tree_vacuous": t.frac_q_inf}
        for env, label in shifts:
            m = s[(s.method == RULE) & (s.test_env == env) & (s.top_k == k)]
            row[label] = float(m.calibrated_error.iloc[0]) if len(m) else math.nan
        out.append(row)
    return out


def table1(r5, r4, consistent: bool) -> str:
    d2 = 3 if consistent else 2
    head = r"""\begin{table}[t]
\centering
\caption{Confirmatory evaluation under the frozen protocol (floor rule with $d=4$, $\lambda=6$, $\alpha=0.1$; calibration on the 10\% event mixture; 200 calibration and 400 test cases; 200 random splits). FWER is measured in the calibration environment, where the finite-sample bound is 0.0995. $z$ is the deviation from that bound in Monte Carlo standard errors over splits, and ``$>\!\alpha$'' is the share of splits whose realized FWER exceeds 0.1. ``Tree'' gives the resolved fraction of tree-level conformal calibration on the same pool, and ``vac.'' the share of splits in which its threshold is infinite. The last three columns apply the same thresholds to test environments without events and to environments in which a single loss or a single recurrent gain is placed whenever the tree admits one (73.5\% and 69.2\% of the $n=4$ cases; the rest carry no event, see Table~\ref{tab:events}).}
\label{tab:confirm}
\small
\setlength{\tabcolsep}{4.2pt}
\begin{tabular}{llrrrrrrrrr}
\toprule
 & & \multicolumn{6}{c}{10\% mixture (calibration environment)} & \multicolumn{3}{c}{FWER under shift}\\
\cmidrule(lr){3-8}\cmidrule(lr){9-11}
$n$ & $K$ & FWER & $z$ & $>\!\alpha$ & Resolved & Tree & Tree vac. & no event & loss & gain\\
\midrule
"""
    body = []
    for n, rows in (("5", r5), ("4", r4)):
        keep = [r for r in rows if r["K"] in ("2", "5", "10", "full")]
        for i, r in enumerate(keep):
            body.append(f"{n if i == 0 else ''} & {r['K']} & {fmt(r['fwer'], 4)} & {fmt(r['z'], 2)} & "
                        f"{fmt(r['frac_above_alpha'], d2)} & {fmt(r['resolved'], 3)} & {fmt(r['tree_resolved'], 3)} & "
                        f"{fmt(r['tree_vacuous'], d2)} & {fmt(r.get('no_event'), 3)} & {fmt(r.get('loss'), 3)} & "
                        f"{fmt(r.get('gain'), 3)}\\\\")
        if n == "5":
            body.append(r"\midrule")
    return head + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"


def table_s(rows, n, label, caption, shift_cols) -> str:
    cols = "l" + "r" * (6 + len(shift_cols))
    heads = " & ".join(["$K$", "FWER", "$z$", r"$>\!\alpha$", "Resolved", "Tree", "Tree vac."] + [c[1] for c in shift_cols])
    lines = [r"\begin{table}[ht]", r"\centering", caption, rf"\label{{{label}}}", r"\small",
             r"\setlength{\tabcolsep}{4pt}", rf"\begin{{tabular}}{{{cols}}}", r"\toprule", heads + r"\\", r"\midrule"]
    for r in rows:
        vals = [r["K"], fmt(r["fwer"], 4), fmt(r["z"], 2), fmt(r["frac_above_alpha"], 3), fmt(r["resolved"], 3),
                fmt(r["tree_resolved"], 3), fmt(r["tree_vacuous"], 3)] + [fmt(r.get(c[0]), 3) for c in shift_cols]
        lines.append(" & ".join(vals) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def split_variability(reps: pd.DataFrame, n_label: str, alpha=0.10):
    out = []
    r = reps[(reps.method == RULE) & (reps.test_env == "mix10")]
    kmax = int(r.top_k.max())
    for k, g in r.groupby("top_k"):
        f = g.fwer.to_numpy()
        out.append({"n": n_label, "K": k_label(k, kmax), "splits": len(f), "mean": f.mean(),
                    "q05": np.quantile(f, 0.05), "q50": np.quantile(f, 0.5), "q95": np.quantile(f, 0.95),
                    "frac_gt_0.10": np.mean(f > alpha), "frac_gt_0.12": np.mean(f > 0.12),
                    "frac_gt_0.15": np.mean(f > 0.15), "max": f.max()})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final", default="results/relation_conformal/final")
    p.add_argument("--manuscript-format", action="store_true",
                   help="two decimals for '>alpha' and 'vac.' in Table 1, as in the submitted draft")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    final = Path(a.final)
    s5 = pd.read_csv(final / "n5" / "variant_eval_summary.csv")
    s4 = pd.read_csv(final / "n4" / "variant_eval_summary.csv")
    r5 = rows_for(s5, [("isa", "no_event")])
    r4 = rows_for(s4, [("isa", "no_event"), ("dollo1", "loss"), ("parallel1", "gain")])
    (out / "table1.tex").write_text(table1(r5, r4, consistent=not a.manuscript_format))
    cap5 = (r"\caption{Confirmatory evaluation for $n=5$, $m=100$, all $K$. Columns as in Table~\ref{tab:confirm}; "
            r"the last column gives the FWER of the same thresholds in environments where no case carries an event.}")
    cap4 = (r"\caption{Confirmatory evaluation for $n=4$, $m=30$, all $K$. Columns as in Table~\ref{tab:confirm}; "
            r"the last three columns give the FWER of the same thresholds in environments without events, and with a "
            r"single loss or a single recurrent gain placed whenever the tree admits one.}")
    (out / "S1_confirmatory_n5.tex").write_text(table_s(r5, 5, "tab:s1", cap5, [("no_event", "No event")]))
    (out / "S2_confirmatory_n4.tex").write_text(table_s(r4, 4, "tab:s2", cap4,
                                                       [("no_event", "No event"), ("loss", "Loss"), ("gain", "Gain")]))
    pd.DataFrame(r5).to_csv(out / "S1_confirmatory_n5.csv", index=False)
    pd.DataFrame(r4).to_csv(out / "S2_confirmatory_n4.csv", index=False)

    var = []
    for n_label in ("n5", "n4"):
        reps = final / n_label / "variant_eval_reps.csv"
        if reps.exists():
            var += split_variability(pd.read_csv(reps), n_label)
    if var:
        v = pd.DataFrame(var)
        v.to_csv(out / "split_variability.csv", index=False)
        lines = [r"\begin{table}[ht]", r"\centering",
                 r"\caption{Realized FWER of the frozen rule over the 200 calibration splits (calibration environment). "
                 r"The guarantee bounds the mean; individual splits vary around it.}", r"\label{tab:splitvar}", r"\small",
                 r"\begin{tabular}{llrrrrrr}", r"\toprule",
                 r"$n$ & $K$ & Mean & 5\% & Median & 95\% & $>0.12$ & $>0.15$\\", r"\midrule"]
        for _, r in v.iterrows():
            lines.append(f"{r.n[1:]} & {r.K} & {r['mean']:.4f} & {r.q05:.3f} & {r.q50:.3f} & {r.q95:.3f} & "
                         f"{r['frac_gt_0.12']:.3f} & {r['frac_gt_0.15']:.3f}\\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (out / "split_variability.tex").write_text("\n".join(lines) + "\n")

    unc = []
    for n_label, s in (("n5", s5), ("n4", s4)):
        man = None
        sj = final / n_label / "summary.json"
        if sj.exists():
            import json
            man = json.loads(sj.read_text()).get("cache_manifests", {})
        for _, r in s[(s.method == RULE) & (s.in_distribution == 0)].iterrows():
            cases = int(man[r.test_env]["simulation_args"]["cases"]) if man and r.test_env in man else math.nan
            se = math.sqrt(r.calibrated_error * (1 - r.calibrated_error) / cases) if cases == cases else math.nan
            unc.append({"n": n_label, "test_env": r.test_env, "K": int(r.top_k), "fwer": r.calibrated_error,
                        "cache_cases": cases, "binomial_se_cache": se, "se_over_splits": r.se_error})
    pd.DataFrame(unc).to_csv(out / "shift_uncertainty.csv", index=False)
    print(f"SIM_TABLES_OK {out}")


if __name__ == "__main__":
    main()
