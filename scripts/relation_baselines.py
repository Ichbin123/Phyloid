#!/usr/bin/env python3
"""Relation calls compared on the same random splits of one cache (printed Table 2, file table3.tex).

Methods (all evaluated on the same splits; FWER = share of test cases with at
least one wrong assertion, resolved = share of the n(n-1) ordered pairs asserted):

  best_tree                 every relation of the highest-scoring tree under s_lambda
  posterior_ge_C            assert i<j when P(i<j) >= C and i!<j when P(i<j) <= 1-C (C = 0.95, 0.99)
  per_relation_alpha        one conformal threshold per ordered pair at level alpha (floor margins)
  per_relation_bonferroni   the same at level alpha / (n(n-1))
  posterior_calibrated      relation-level calibration of the posterior: score = largest posterior
                            mass on a wrong side; assert a side whose mass exceeds max(q, 0.5)
  posterior_calibrated_K    the same with the posterior restricted to the top-K trees
  floor_margin_calibrated   the frozen rule (floor margin, one relation-level threshold)
  scite_tree, scite_posterior_ge_0.95, scite_posterior_calibrated
                            when --scite-dir points to scripts/run_scite_on_cache.py output

Posterior frequencies use weights exp(s_lambda(T)).  Unless --no-projection is
given, every relation-set output is passed through the same coherence projection
as the deployed rule (posterior methods use p - 0.5 as the tie-breaking margin).

Example (Table 2):
  python scripts/relation_baselines.py --cache CACHE/final_n5_m100_mix10/evidence_cache.npz \
      --scite-dir results/relation_conformal/scite/final_n5_m100_mix10 --seed 20261023 \
      --out-dir results/relation_conformal/baselines/n5_mix10
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from amortclone.arborescence import parent_to_ancestor
from phyloid.paper_utils import (
    deployed_state,
    familywise_error,
    fixed_cutoff_state,
    load_cache_bundle,
    parse_k_list,
    posterior_ancestry,
    posterior_state,
    posterior_wrong_mass,
    q_conformal,
    reduce_case,
    resolved,
    tree_state,
)
from phyloid.relation_conformal import coherent_relation_state
from phyloid.relation_variants import canonical_rule, state_at_threshold


def per_pair_threshold_state(margin, eligible, qmat, project):
    n = margin.shape[0]
    state = np.zeros((n, n), dtype=np.int8)
    with np.errstate(invalid="ignore"):
        sel = eligible & np.isfinite(qmat) & (np.abs(margin) > qmat)
    state[sel & (margin > 0)] = 1
    state[sel & (margin < 0)] = -1
    np.fill_diagonal(state, 0)
    return coherent_relation_state(state, margin) if project else state


def load_scite(scite_dir: Path, cases: int, n: int):
    map_anc, post = [], []
    for c in range(cases):
        path = scite_dir / f"case_{c:05d}.npz"
        if not path.exists():
            raise SystemExit(f"missing SCITE output {path}; run scripts/run_scite_on_cache.py first")
        with np.load(path) as d:
            map_anc.append(parent_to_ancestor(d["map_parent"]).astype(bool))
            post.append(np.asarray(d["posterior_ancestry"], dtype=np.float64))
    return np.stack(map_anc), np.stack(post)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--scite-dir", default=None)
    p.add_argument("--rule", default="floor4")
    p.add_argument("--lam", type=float, default=6.0)
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--calibration-cases", type=int, default=200)
    p.add_argument("--test-cases", type=int, default=400)
    p.add_argument("--reps", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261023)
    p.add_argument("--margin-decimals", type=int, default=9)
    p.add_argument("--posterior-k", default="2,5,10,20,50,full", help="pool sizes for the pool-restricted posterior")
    p.add_argument("--cutoffs", default="0.95,0.99")
    p.add_argument("--no-projection", action="store_true")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    project = not a.no_projection
    rule = canonical_rule(a.rule)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cache, scores, anc, tidx, tanc = load_cache_bundle(a.cache, a.lam)
    C, T = scores.shape
    n = anc.shape[1]
    off = ~np.eye(n, dtype=bool)
    kfull = T
    pks = parse_k_list(a.posterior_k, T)
    cutoffs = [float(x) for x in a.cutoffs.split(",") if x.strip()]
    if a.calibration_cases + a.test_cases > C:
        raise SystemExit(f"cache has {C} cases; need {a.calibration_cases + a.test_cases}")

    print("reducing cases ...", flush=True)
    red = [reduce_case(scores[c], anc, int(tidx[c]), [kfull], rule, a.margin_decimals, tanc[c]) for c in range(C)]
    margin = np.stack([r.margins[kfull] for r in red])
    elig = np.stack([r.eligible[kfull] for r in red])
    R_floor = np.array([r.R[kfull] for r in red])
    wrong_margin = np.where(tanc, -margin, margin)
    wrong_margin = np.where(elig, np.maximum(wrong_margin, 0.0), 0.0)  # per-pair wrong-signed score
    post = {k: np.stack([posterior_ancestry(scores[c], anc, None if k == T else k) for c in range(C)]) for k in pks}
    R_post = {k: np.array([posterior_wrong_mass(post[k][c], tanc[c]) for c in range(C)]) for k in pks}
    best_anc = anc[np.argmax(scores, axis=1)]  # argmax is the first maximum = stable order's top tree
    scite = None
    if a.scite_dir:
        scite = load_scite(Path(a.scite_dir), C, n)
        R_scite = np.array([posterior_wrong_mass(scite[1][c], tanc[c]) for c in range(C)])

    rng = np.random.default_rng(a.seed)
    acc = defaultdict(lambda: {"fwer": [], "res": [], "q": []})
    level_bonf = a.alpha / (n * (n - 1))
    memo = {}

    def record(name, states, test, q=math.nan):
        errs = [familywise_error(s, tanc[c]) for s, c in zip(states, test)]
        acc[name]["fwer"].append(float(np.mean(errs)))
        acc[name]["res"].append(float(np.mean([resolved(s) for s in states])))
        acc[name]["q"].append(q)

    for rep in range(a.reps):
        perm = rng.permutation(C)
        cal, test = perm[: a.calibration_cases], perm[a.calibration_cases: a.calibration_cases + a.test_cases]
        # uncalibrated
        record("best_tree", [tree_state(best_anc[c]) for c in test], test)
        for cut in cutoffs:
            key = ("cut", cut)
            states = []
            for c in test:
                s = memo.get((key, c))
                if s is None:
                    s = memo[(key, c)] = fixed_cutoff_state(post[kfull][c], cut, project)
                states.append(s)
            record(f"posterior_ge_{cut:g}", states, test)
        if scite is not None:
            record("scite_tree", [tree_state(scite[0][c]) for c in test], test)
            record("scite_posterior_ge_0.95", [fixed_cutoff_state(scite[1][c], 0.95, project) for c in test], test)
        # per-relation conformal
        for name, level in (("per_relation_alpha", a.alpha), ("per_relation_bonferroni", level_bonf)):
            qmat = np.full((n, n), np.inf)
            for i in range(n):
                for j in range(n):
                    if i != j:
                        qmat[i, j] = q_conformal(wrong_margin[cal, i, j], level)
            record(name, [per_pair_threshold_state(margin[c], elig[c], qmat, project) for c in test], test,
                   float(np.nanmax(np.where(np.isfinite(qmat), qmat, np.nan))) if np.isfinite(qmat[off]).any() else math.inf)
        # relation-level calibration
        q = q_conformal(R_floor[cal], a.alpha)
        states = []
        for c in test:
            key = ("floor", c, q)
            s = memo.get(key)
            if s is None:
                s = memo[key] = deployed_state(margin[c], elig[c], q, project)
            states.append(s)
        record("floor_margin_calibrated", states, test, q)
        for k in pks:
            qk = q_conformal(R_post[k][cal], a.alpha)
            name = "posterior_calibrated" if k == T else f"posterior_calibrated_K{k}"
            record(name, [posterior_state(post[k][c], qk, project) for c in test], test, qk)
        if scite is not None:
            qs = q_conformal(R_scite[cal], a.alpha)
            record("scite_posterior_calibrated", [posterior_state(scite[1][c], qs, project) for c in test], test, qs)
        if (rep + 1) % max(1, a.reps // 4) == 0:
            print(f"rep {rep + 1}/{a.reps}", flush=True)

    rows = []
    for name, d in acc.items():
        f = np.asarray(d["fwer"])
        qv = np.asarray(d["q"], dtype=float)
        rows.append({"method": name, "fwer": float(f.mean()), "se_fwer": float(f.std(ddof=1) / math.sqrt(len(f))),
                     "resolved": float(np.mean(d["res"])), "frac_splits_fwer_above_alpha": float(np.mean(f > a.alpha)),
                     "frac_q_inf": float(np.mean(np.isinf(qv))) if np.isfinite(qv).any() or np.isinf(qv).any() else math.nan,
                     "mean_finite_q": float(np.mean(qv[np.isfinite(qv)])) if np.isfinite(qv).any() else math.nan,
                     "reps": len(f)})
    order = ["best_tree", "scite_tree"] + [f"posterior_ge_{c:g}" for c in cutoffs] + ["scite_posterior_ge_0.95",
             "per_relation_alpha", "per_relation_bonferroni", "scite_posterior_calibrated", "posterior_calibrated"] + \
            [f"posterior_calibrated_K{k}" for k in pks if k != T] + ["floor_margin_calibrated"]
    rows.sort(key=lambda r: order.index(r["method"]) if r["method"] in order else 99)
    with (out / "baselines_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "baselines_run.json").write_text(json.dumps({"args": vars(a), "cases": C, "trees": T, "n": n,
                                                        "bonferroni_level": level_bonf,
                                                        "command": " ".join(sys.argv)}, indent=2))
    for r in rows:
        print(f"{r['method']:>30}  FWER={r['fwer']:.3f}  resolved={r['resolved']:.3f}  q_inf={r['frac_q_inf']:.2f}")
    print(f"BASELINES_OK {out}")


if __name__ == "__main__":
    main()
