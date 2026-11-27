#!/usr/bin/env python3
"""Cache-based checks for one real-data run of ``apply_relation_to_real.py``.

  python scripts/check_real_with_cache.py --run-dir results/relation_conformal/real/A_miles_n5_m100_mix10 \
      --cal mix10=results/relation_conformal/cache/final_n5_m100_mix10/evidence_cache.npz [--out checks_A.json]

1. Recomputes every split-conformal threshold from the caches and compares it with thresholds.csv.
2. Fit diagnostic: percentile of each real sample's best score per observed genotype entry among the
   simulated cases of each cache.
3. Lambda-atom check: at the deployed full-K threshold, share of simulated assertions with |M| == lambda
   and error rates of atom / non-atom assertions (in-sample, descriptive), grouped both by the drawn
   ``case_model`` and by the event that was actually applied (``event`` field).  A relaxed-model draw
   on a tree that admits no such event (loss on a star, recurrent gain on a chain) is event-free.
"""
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

from phyloid.calibration import conformal_quantile
from phyloid.relation_conformal import coherent_relation_state
from phyloid.relation_evidence_cache import ancestor_tensor, load_cache, prefix_evidence, scores_at_lambda, truth_tree_indices
from phyloid.relation_variants import pool_margin, state_at_threshold, wrong_signed_score


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() or p.exists() else REPO_ROOT / p


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--cal", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--out", default=None, help="write all results as JSON")
    a = p.parse_args()
    run = json.loads(Path(a.run_dir, "run.json").read_text())
    st = run["settings"]
    lam = float(st["lambda"])
    ks = [int(k) for k in st["top_k"]]
    alpha = float(st["alpha"])
    rule, dec = st["rule"], int(st.get("margin_decimals", 9))
    caches = {s.split("=", 1)[0]: load_cache(s.split("=", 1)[1]) for s in a.cal}
    trees = next(iter(caches.values()))["trees"]
    anc = ancestor_tensor(trees)
    n = trees.shape[1]
    kfull = ks[-1]
    thr = pd.read_csv(Path(a.run_dir, "thresholds.csv"))
    summ = pd.read_csv(Path(a.run_dir, "summary.csv"))
    real = summ[summ.top_k == kfull].set_index("sample").best_score
    obs = {r["sample"]: float((np.load(resolve(r["file"]))["G"] >= 0).sum()) for r in run["real_cases"]}
    real_pe = real / pd.Series(obs)
    qfull = float(thr[(thr.calibration == "DEPLOYED=max") & (thr.top_k == kfull)].q.iloc[0])
    report = {"run_dir": str(a.run_dir), "deployed_q_full": qfull, "caches": {}}
    for name, c in caches.items():
        ti = truth_tree_indices(trees, c["truth"])
        sc = scores_at_lambda(c["ll_null"], c["ll_event"], lam)
        pes = [prefix_evidence(sc[i], anc) for i in range(len(ti))]
        bad = []
        for k in ks:
            R = []
            for i, pe in enumerate(pes):
                M, el = pool_margin(pe.cum_plus[k - 1], pe.cum_minus[k - 1], pe.sorted_scores[k - 1], rule, dec)
                R.append(wrong_signed_score(M, el, anc[ti[i]]))
            q = conformal_quantile(R, alpha)
            ref = float(thr[(thr.calibration == name) & (thr.top_k == k)].q.iloc[0])
            if not math.isclose(q, ref, abs_tol=1e-9):
                bad.append((k, q, ref))
        print(f"[{name}] (1) thresholds recomputed for K={ks}; mismatches: {bad}")
        sim = sc.max(axis=1) / (np.asarray(c["G"]) >= 0).reshape(len(sc), -1).sum(axis=1)
        pct = real_pe.apply(lambda v: float(np.mean(sim <= v)))
        q_sim = np.percentile(sim, [1, 5, 50, 95])
        print(f"[{name}] (2) sim per-entry best p1/p5/p50/p95 = " + "/".join(f"{x:.4f}" for x in q_sim)
              + f"; real below sim min {int((real_pe < sim.min()).sum())}/{len(real_pe)}, below p5 "
              f"{int((pct < .05).sum())}, above p95 {int((pct > .95).sum())}")
        print(f"      lowest real percentiles: {pct.sort_values().head(6).round(3).to_dict()}")
        actual = np.asarray([json.loads(str(e)).get("type", "none") for e in c["event"]])
        rows = []
        for i, pe in enumerate(pes):
            M, el = pool_margin(pe.cum_plus[kfull - 1], pe.cum_minus[kfull - 1], pe.sorted_scores[kfull - 1], rule, dec)
            s = coherent_relation_state(state_at_threshold(M, el, qfull), M)
            T = anc[ti[i]]
            for x in range(n):
                for y in range(n):
                    if x != y and s[x, y] != 0:
                        rows.append((i, str(c["case_model"][i]), str(actual[i]), int(s[x, y]),
                                     bool(np.isclose(abs(M[x, y]), lam, atol=1e-6)),
                                     bool((s[x, y] == 1 and not T[x, y]) or (s[x, y] == -1 and T[x, y]))))
        d = pd.DataFrame(rows, columns=["case", "model", "actual_event", "sign", "atom", "wrong"])
        print(f"[{name}] (3) @q={qfull:.4f}: assertions {len(d)}, atom share {d.atom.mean():.3f}, "
              f"positive atom share {d[d.sign == 1].atom.mean():.3f}")
        groups = {}
        for col, label in (("model", "drawn case_model"), ("actual_event", "applied event")):
            print(f"      by {label}:")
            for key, g in d.groupby(col):
                ncase = int((c["case_model"] == key).sum()) if col == "model" else int((actual == key).sum())
                wa = g[g.atom].wrong.mean() if g.atom.any() else float("nan")
                wn = g[~g.atom].wrong.mean() if (~g.atom).any() else float("nan")
                ce = int(g.groupby("case").wrong.any().sum())
                print(f"        {key:13s} cases={ncase:4d} atom share={g.atom.mean():.3f} wrong|atom={wa:.3f} "
                      f"wrong|non-atom={wn:.3f} cases with error={ce}")
                groups[f"{col}={key}"] = {"cases": ncase, "atom_share": float(g.atom.mean()), "wrong_given_atom": float(wa),
                                          "wrong_given_nonatom": float(wn), "cases_with_error": ce}
        report["caches"][name] = {"threshold_mismatches": bad, "sim_per_entry_percentiles_1_5_50_95": q_sim.tolist(),
                                  "real_below_sim_min": int((real_pe < sim.min()).sum()),
                                  "real_below_p5": int((pct < .05).sum()), "fit_percentile": pct.round(4).to_dict(),
                                  "assertions": len(d), "atom_share": float(d.atom.mean()),
                                  "positive_atom_share": float(d[d.sign == 1].atom.mean()), "groups": groups}
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
