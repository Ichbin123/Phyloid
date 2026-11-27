#!/usr/bin/env python3
"""Real-data tables and figure (printed Table 3 = table2.tex, Tables 7-9 = S6, S5, S4, Figure 2).

Inputs are output directories of ``scripts/apply_relation_to_real.py``:

  --run A=DIR --calib-label A="mixture, $b=0.10$, 5\\% missing" --fit-cache A=final_n5 cache
  --run B=DIR --calib-label B="mixtures, $b\\in\\{0.10,0.20\\}$" --fit-cache B=real b20 cache
  --robust B=DIR (event-robust variant of B; optional)

Per run and sample the script classifies assertions at full K by the margin of
the asserted pair: |M| > lambda, |M| = lambda (the twin atom of Corollary 1),
q < |M| < lambda, and "implied" (added by the coherence projection, |M| <= q).
The fit percentile is the rank of the sample's best score per observed entry
among the cases of --fit-cache.  Notes flag identical columns, insertions called
at one position, and samples with identical variant sets (possible repeat
samples of one patient).  S6 compares run A with run B on shared samples (all
combinations of K) and same-variant-set pairs within each run.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from phyloid.paper_utils import gene_of, insertion_site


def kv(values):
    out = {}
    for v in values or []:
        k, x = v.split("=", 1)
        out[k] = x
    return out


class Run:
    def __init__(self, name: str, path: str):
        self.name, self.dir = name, Path(path)
        self.run = json.loads((self.dir / "run.json").read_text())
        self.lam = float(self.run["settings"]["lambda"])
        self.rel = pd.read_csv(self.dir / "relations.csv")
        self.summ = pd.read_csv(self.dir / "summary.csv")
        self.kmax = int(self.rel.top_k.max())
        self.cases = {r["sample"]: r for r in self.run["real_cases"]}
        first = next(iter(self.cases.values()))
        self.n = len(first["mutations"])
        self.m = int(np.load(self.resolve(first["file"]))["G"].shape[0])

    def resolve(self, f: str) -> Path:
        p = Path(f)
        return p if p.is_absolute() or p.exists() else REPO_ROOT / p

    def full(self, k=None):
        k = self.kmax if k is None else k
        return self.rel[self.rel.top_k == k]

    def q(self, k=None):
        k = self.kmax if k is None else k
        return float(self.run["deployed_threshold"][str(k)])

    def classify(self, df):
        q = float(df.q.iloc[0]) if len(df) else math.nan
        a = df[df.state != 0].copy()
        absm = a.margin.abs()
        at = np.isclose(absm.fillna(-1), self.lam, atol=1e-6)
        a["cls"] = np.where(absm.isna() | (absm <= q + 1e-12), "implied",
                            np.where(at, "at", np.where(absm > self.lam, "above", "between")))
        return a

    def ks(self):
        return sorted(self.rel.top_k.unique())


def fit_percentiles(run: Run, cache_path: str) -> dict:
    from phyloid.relation_evidence_cache import load_cache, scores_at_lambda

    c = load_cache(cache_path)
    sc = scores_at_lambda(c["ll_null"], c["ll_event"], run.lam)
    obs = (np.asarray(c["G"]) >= 0).reshape(len(sc), -1).sum(axis=1)
    sim = sc.max(axis=1) / obs
    best = run.summ[run.summ.top_k == run.kmax].set_index("sample").best_score
    out = {}
    for s, b in best.items():
        G = np.load(run.resolve(run.cases[s]["file"]))["G"]
        out[s] = float(np.mean(sim <= b / float((G >= 0).sum())))
    out["_below_sim_min"] = int(sum(1 for s, b in best.items()
                                    if b / float((np.load(run.resolve(run.cases[s]['file']))['G'] >= 0).sum()) < sim.min()))
    return out


def sample_notes(run: Run, partners: dict) -> dict:
    notes = {}
    for s, case in run.cases.items():
        G = np.load(run.resolve(case["file"]))["G"]
        names = case["mutations"]
        parts = []
        groups = defaultdict(list)
        for j in range(G.shape[1]):
            groups[G[:, j].tobytes()].append(j)
        for cols in groups.values():
            if len(cols) > 1:
                genes = sorted({gene_of(names[j]) for j in cols})
                parts.append(f"{len(cols)} identical columns ({'/'.join(genes)})")
        sites = defaultdict(int)
        for nm in names:
            site = insertion_site(nm)
            if site:
                sites[site] += 1
        for site, c in sites.items():
            if c > 1:
                parts.append(f"{c} {site.split('@')[0]} insertions at one position")
        if s in partners:
            parts.append("same variant set as " + ", ".join(sorted(partners[s])))
        notes[s] = "; ".join(parts)
    return notes


def same_set_partners(runs) -> dict:
    by_set = defaultdict(set)
    for run in runs:
        for s, case in run.cases.items():
            by_set[(run.n, frozenset(case["mutations"]))].add(s)
    partners = defaultdict(set)
    for samples in by_set.values():
        for a, b in itertools.permutations(sorted(samples), 2):
            partners[a].add(b)
    return partners


def relation_map(df):
    return {(r.sample, r.i, r.j): int(r.state) for r in df.itertuples() if int(r.state) != 0}


def compare(da, db, pairs):
    both = contra = 0
    for (sa, sb) in pairs:
        ra = {(i, j): v for (s, i, j), v in da.items() if s == sa}
        rb = {(i, j): v for (s, i, j), v in db.items() if s == sb}
        for key in set(ra) & set(rb):
            both += 1
            contra += int(ra[key] != rb[key])
    return both, contra


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    p.add_argument("--robust", action="append", default=[], metavar="NAME=DIR")
    p.add_argument("--fit-cache", action="append", default=[], metavar="NAME=CACHE")
    p.add_argument("--calib-label", action="append", default=[], metavar="NAME=TEXT")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = {k: Run(k, v) for k, v in kv(a.run).items()}
    robust = {k: Run(k + " robust", v) for k, v in kv(a.robust).items()}
    labels, fits = kv(a.calib_label), kv(a.fit_cache)
    partners = same_set_partners(list(runs.values()))

    t2, fig_counts = [], {}
    for name, run in list(runs.items()) + [(k + ", event-robust", r) for k, r in robust.items()]:
        cls = run.classify(run.full())
        pairs = len(run.cases) * run.n * (run.n - 1)
        anc = cls[cls.state == 1]
        t2.append({"run": name, "samples": len(run.cases), "n": run.n, "m": run.m,
                   "calibration": labels.get(name.split(",")[0], ""), "q": run.q(),
                   "asserted": len(cls), "asserted_pct": 100 * len(cls) / pairs, "at_lambda": int((cls.cls == "at").sum()),
                   "ancestral": len(anc), "ancestral_at_lambda": int((anc.cls == "at").sum()),
                   "above_lambda": int((cls.cls == "above").sum()), "implied": int((cls.cls == "implied").sum()),
                   "ancestral_above_lambda": int((anc.cls == "above").sum()),
                   "samples_with_assertion": int(cls.groupby("sample").size().gt(0).sum())})
        fig_counts[name] = {(d, c): int(((cls.state == (1 if d == "ancestral" else -1)) & (cls.cls == c)).sum())
                            for d in ("ancestral", "non-ancestral") for c in ("above", "at", "between", "implied")}
    tab2 = pd.DataFrame(t2)
    tab2.to_csv(out / "table2_real.csv", index=False)
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Real-data applications at full $K$ on the data of Miles et al.~\cite{miles2020}. ``At $\lambda$'' "
             r"counts assertions whose margin equals the event penalty; Corollary~\ref{cor:cap} shows that such assertions "
             r"are decided by $\lambda$ alone. The event-robust run deploys the maximum threshold over four calibration "
             r"environments.}", r"\label{tab:real}", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{lrrrlrrrrr}", r"\toprule",
             r"Run & Samples & $n$ & $m$ & Calibration & $q$ & Asserted & At $\lambda$ & Ancestral (at $\lambda$) & $|M|>\lambda$\\",
             r"\midrule"]
    for r in t2:
        lines.append(f"{r['run']} & {r['samples']} & {r['n']} & {r['m']} & {r['calibration']} & {r['q']:.3f} & "
                     f"{r['asserted']} ({r['asserted_pct']:.1f}\\%) & {r['at_lambda']} & {r['ancestral']} "
                     f"({r['ancestral_at_lambda']}) & {r['above_lambda']}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "table2.tex").write_text("\n".join(lines) + "\n")

    for name, run in runs.items():
        fit = fit_percentiles(run, fits[name]) if name in fits else {}
        notes = sample_notes(run, partners)
        cls = run.classify(run.full())
        rob = robust[name].classify(robust[name].full()) if name in robust else None
        rows = []
        for s in sorted(run.cases):
            c = cls[cls["sample"] == s]
            case = run.cases[s]
            rows.append({"sample": s, "genes": ", ".join(gene_of(x) for x in case["mutations"]),
                         "resolved": len(c) / (run.n * (run.n - 1)), "asserted": len(c), "ancestral": int((c.state == 1).sum()),
                         "above_lambda": int((c.cls == "above").sum()), "at_lambda": int((c.cls == "at").sum()),
                         "between": int((c.cls == "between").sum()), "implied": int((c.cls == "implied").sum()),
                         "fit_pct": fit.get(s, math.nan),
                         "robust": int((rob["sample"] == s).sum()) if rob is not None else math.nan,
                         "note": notes.get(s, "")})
        df = pd.DataFrame(rows)
        tag = f"per_sample_run{name}"
        df.to_csv(out / f"{tag}.csv", index=False)
        has_rob = rob is not None
        has_impl = bool(df.implied.sum())
        cols = ["Sample", "Genes", "Resolved", "Asserted", "Anc.", r"$|M|>\lambda$", r"$|M|=\lambda$", r"$q<|M|<\lambda$"]
        cols += (["Implied"] if has_impl else []) + ["Fit pct."] + (["Robust"] if has_rob else []) + ["Note"]
        spec = "lp{4.2cm}" + "r" * (len(cols) - 3) + "p{4.6cm}"
        cap = (rf"\caption{{Run {name} per sample ({len(df)} samples, $n={run.n}$, $m={run.m}$, full $K$). "
               r"``Fit pct.'' is the percentile of the best score per observed entry among the calibration cases"
               + (r"; ``Robust'' counts assertions under event-robust calibration" if has_rob else "")
               + r". Notes flag identical columns, whose order the data cannot resolve, insertions called at one "
               r"position, and samples with identical variant sets.}" + rf"\label{{tab:real{name}}}\\")
        body = [r"\begin{landscape}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", rf"\begin{{longtable}}{{{spec}}}",
                cap, r"\toprule", " & ".join(cols) + r"\\", r"\midrule", r"\endfirsthead", r"\toprule",
                " & ".join(cols) + r"\\", r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
        for r in rows:
            vals = [r["sample"], r["genes"], f"{r['resolved']:.2f}", str(r["asserted"]), str(r["ancestral"]),
                    str(r["above_lambda"]), str(r["at_lambda"]), str(r["between"])]
            vals += ([str(r["implied"])] if has_impl else []) + [("--" if math.isnan(r["fit_pct"]) else f"{r['fit_pct']:.2f}")]
            vals += ([str(r["robust"])] if has_rob else []) + [r["note"].replace("_", r"\_").replace("%", r"\%")]
            body.append(" & ".join(vals) + r"\\")
        body += [r"\end{longtable}", r"\normalsize", r"\end{landscape}"]
        (out / f"{tag}.tex").write_text("\n".join(body) + "\n")
        if fit:
            (out / f"fit_summary_run{name}.json").write_text(json.dumps(
                {"below_simulated_min": fit.get("_below_sim_min"),
                 "below_p05": int(sum(1 for k, v in fit.items() if not k.startswith("_") and v < 0.05))}, indent=2))

    # S6 consistency
    s6 = []
    names = list(runs)
    if len(names) >= 2:
        A, B = runs[names[0]], runs[names[1]]
        shared = sorted(set(A.cases) & set(B.cases))
        worst, base = 0, None
        for ka, kb in itertools.product(A.ks(), B.ks()):
            both, contra = compare(relation_map(A.full(ka)), relation_map(B.full(kb)), [(s, s) for s in shared])
            worst = max(worst, contra)
            if ka == A.kmax and kb == B.kmax:
                base = (both, contra)
        s6.append({"comparison": f"Run {names[0]} vs run {names[1]} ({len(shared)} shared samples)",
                   "asserted_in_both": base[0], "contradictions": base[1], "max_contradictions_any_K": worst,
                   "robust": ""})
    for name, run in runs.items():
        seen = set()
        for s in sorted(run.cases):
            for t in sorted(partners.get(s, ())):
                if t in run.cases and (t, s) not in seen:
                    seen.add((s, t))
                    both, contra = compare(relation_map(run.full()), relation_map(run.full()), [(s, t)])
                    rob = ""
                    if name in robust:
                        rb, rc = compare(relation_map(robust[name].full()), relation_map(robust[name].full()), [(s, t)])
                        rob = f"{rc} of {rb}"
                    s6.append({"comparison": f"{s} vs {t} (identical variants, run {name})", "asserted_in_both": both,
                               "contradictions": contra, "max_contradictions_any_K": "", "robust": rob})
    if s6:
        pd.DataFrame(s6).to_csv(out / "S6_consistency.csv", index=False)
        lines = [r"\begin{table}[ht]", r"\centering",
                 r"\caption{Truth-free consistency checks at full $K$. Two assertions about the same ordered pair in the "
                 r"same patient cannot both be correct when their signs differ.}", r"\label{tab:s6}", r"\small",
                 r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrr}", r"\toprule",
                 r"Comparison & Asserted in both & Contradictions & Contradictions, event-robust\\", r"\midrule"]
        for r in s6:
            lines.append(f"{r['comparison']} & {r['asserted_in_both']} & {r['contradictions']} & {r['robust']}\\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (out / "S6_consistency.tex").write_text("\n".join(lines) + "\n")

    # Figure 2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs_order = list(fig_counts)
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    colors = {("ancestral", "above"): "#08519c", ("ancestral", "at"): "#6baed6", ("ancestral", "between"): "#c6dbef",
              ("ancestral", "implied"): "#deebf7", ("non-ancestral", "above"): "#a63603",
              ("non-ancestral", "at"): "#fd8d3c", ("non-ancestral", "between"): "#fdd0a2",
              ("non-ancestral", "implied"): "#feedde"}
    labels_cls = {"above": r"$|M|>\lambda$", "at": r"$|M|=\lambda$", "between": r"$q<|M|<\lambda$", "implied": "implied"}
    left = np.zeros(len(runs_order))
    for key, col in colors.items():
        vals = np.array([fig_counts[r][key] for r in runs_order])
        if vals.sum() == 0:
            continue
        ax.barh(range(len(runs_order)), vals, left=left, color=col, edgecolor="white", lw=0.5,
                label=f"{key[0]}, {labels_cls[key[1]]}")
        left += vals
    ax.set_yticks(range(len(runs_order)))
    ax.set_yticklabels([f"Run {r}" for r in runs_order], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("asserted relations (full $K$, summed over samples)", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=6.5, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig2_real.pdf")
    fig.savefig(out / "fig2_real.png", dpi=300)
    print(tab2.to_string(index=False))
    print(f"REAL_TABLES_OK {out}")


if __name__ == "__main__":
    main()
