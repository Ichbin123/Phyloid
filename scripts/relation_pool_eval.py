#!/usr/bin/env python3
"""Evaluate the frozen relation rule on candidate-pool caches (``build_pool_cache.py``).

Each case has its own truth-free pool.  For K in --top-k the pool is truncated to
its K highest-scoring trees ('full' = the whole pool; pools smaller than K are
used whole).  Margins use the frozen floor rule, the calibration score is the
largest wrong-signed margin against the *true* ancestry (the truth need not be
in the pool), and the threshold is the split-conformal quantile (maximum over
calibration environments).  The tree-level baseline on the same pool scores a
case by the gap of the true tree, or +inf when the truth is not in the pool.

Reported per test environment and K: FWER (mean over splits), z against the
finite-sample bound for in-distribution tests, resolved fraction, share of
splits with infinite threshold, tree-level resolved fraction and vacuity, truth-
in-pool rate, mean pool size and median run times.

Example:
  python scripts/relation_pool_eval.py --cal mix10=results/relation_conformal/pool/n8_m100_mix10/pool_cache.npz \
      --test mix10=results/relation_conformal/pool/n8_m100_mix10/pool_cache.npz --out-dir results/relation_conformal/pool_eval/n8
"""
from __future__ import annotations

import argparse
import bisect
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
    make_splits,
    parse_named,
    q_conformal,
    registry_order,
    resolved,
)
from phyloid.relation_evidence_cache import ancestor_tensor, prefix_evidence, scores_at_lambda
from phyloid.relation_variants import canonical_rule, exact_error_bound, pool_margin, tree_set_state, wrong_signed_score
from phyloid.trees import tree_key


def reduce_pool_cache(path, lam, ks_tokens, rule, decimals):
    with np.load(path, allow_pickle=False) as d:
        c = {k: d[k] for k in d.files}
    if str(c["format_version"]) != "relation_pool_cache_v1":
        raise SystemExit(f"{path} is not a pool cache")
    off = c["offsets"]
    cases = []
    for i in range(len(c["truth"])):
        trees = c["trees"][off[i]:off[i + 1]].astype(np.int64)
        s = scores_at_lambda(c["ll_null"][off[i]:off[i + 1]], c["ll_event"][off[i]:off[i + 1]], lam)
        anc = ancestor_tensor(trees)
        truth = parent_to_ancestor(c["truth"][i]).astype(bool)
        pe = prefix_evidence(s, anc)
        P = len(s)
        tkey = tree_key(c["truth"][i])
        pos = next((r for r, t in enumerate(pe.order) if tree_key(trees[t]) == tkey), None)
        per_k = {}
        for tok in ks_tokens:
            k = P if tok == "full" else min(int(tok), P)
            m, e = pool_margin(pe.cum_plus[k - 1], pe.cum_minus[k - 1], pe.sorted_scores[k - 1], rule, decimals)
            gaps = pe.sorted_scores[0] - pe.sorted_scores[:k]
            if decimals is not None:
                gaps = np.round(gaps, decimals)
            tree_score = math.inf if pos is None or pos >= k else float(gaps[pos])
            per_k[tok] = {"margin": m, "eligible": e, "R": wrong_signed_score(m, e, truth), "k": k,
                          "gaps": gaps.tolist(), "tree_score": tree_score, "hit": pos is not None and pos < k}
        cases.append({"truth": truth, "anc": anc, "order": pe.order, "per_k": per_k, "pool": P})
    man = json.loads(str(c["manifest_json"]))
    return cases, c, man


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cal", action="append", required=True)
    p.add_argument("--test", action="append", required=True)
    p.add_argument("--rule", default="floor4")
    p.add_argument("--lam", type=float, default=6.0)
    p.add_argument("--top-k", default="2,5,10,20,50,full")
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--calibration-cases", type=int, default=200)
    p.add_argument("--test-cases", type=int, default=400)
    p.add_argument("--reps", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261101)
    p.add_argument("--margin-decimals", type=int, default=9)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    rule = canonical_rule(a.rule)
    toks = [t.strip() for t in a.top_k.split(",") if t.strip()]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cal, test = parse_named(a.cal), parse_named(a.test)
    paths = dict(cal)
    paths.update(dict(test))
    cal_envs, test_envs = [n for n, _ in cal], [n for n, _ in test]
    order = registry_order(cal_envs, test_envs)
    data, raw, mans = {}, {}, {}
    for name in order:
        data[name], raw[name], mans[name] = reduce_pool_cache(paths[name], a.lam, toks, rule, a.margin_decimals)
        print(f"{name}: {len(data[name])} cases, mean pool {np.mean([c['pool'] for c in data[name]]):.1f}", flush=True)
    counts = {n: len(data[n]) for n in order}
    for n in order:
        need = (a.calibration_cases if n in cal_envs else 0) + (a.test_cases if n in test_envs else 0)
        if need > counts[n]:
            raise SystemExit(f"{n} has {counts[n]} cases; need {need}")
    splits = make_splits(counts, cal_envs, test_envs, a.calibration_cases, a.test_cases, a.reps, a.seed)
    acc = defaultdict(lambda: defaultdict(list))
    memo = {}
    for cal_idx, test_idx in splits:
        for tok in toks:
            q = max(q_conformal([data[e][c]["per_k"][tok]["R"] for c in cal_idx[e]], a.alpha) for e in cal_envs)
            qt = max(q_conformal([data[e][c]["per_k"][tok]["tree_score"] for c in cal_idx[e]], a.alpha) for e in cal_envs)
            for env in test_envs:
                errs, ress, terr, tres = [], [], [], []
                for c in test_idx[env]:
                    case = data[env][c]
                    pk = case["per_k"][tok]
                    key = (env, int(c), tok, q, qt)
                    hit = memo.get(key)
                    if hit is None:
                        st = deployed_state(pk["margin"], pk["eligible"], q)
                        if math.isinf(qt):
                            ts = np.zeros_like(st)
                        else:
                            length = min(pk["k"], bisect.bisect_right(pk["gaps"], qt))
                            ts = tree_set_state(case["anc"], case["order"], length)
                        hit = (familywise_error(st, case["truth"]), resolved(st),
                               familywise_error(ts, case["truth"]), resolved(ts))
                        memo[key] = hit
                    errs.append(hit[0]); ress.append(hit[1]); terr.append(hit[2]); tres.append(hit[3])
                d = acc[(env, tok)]
                d["fwer"].append(np.mean(errs)); d["res"].append(np.mean(ress)); d["q"].append(q)
                d["tree_fwer"].append(np.mean(terr)); d["tree_res"].append(np.mean(tres)); d["tree_q"].append(qt)
    bound = exact_error_bound(a.calibration_cases, a.alpha)
    rows = []
    for (env, tok), d in acc.items():
        f = np.asarray(d["fwer"])
        se = f.std(ddof=1) / math.sqrt(len(f)) if len(f) > 1 else math.nan
        cases = data[env]
        rows.append({"test_env": env, "top_k": tok, "in_distribution": int(env in cal_envs), "fwer": f.mean(), "se": se,
                     "z_vs_bound": (f.mean() - bound) / se if env in cal_envs and se > 0 else math.nan,
                     "frac_splits_above_alpha": float(np.mean(f > a.alpha)), "resolved": float(np.mean(d["res"])),
                     "frac_q_inf": float(np.mean(np.isinf(d["q"]))),
                     "mean_finite_q": float(np.mean([x for x in d["q"] if math.isfinite(x)])) if any(map(math.isfinite, d["q"])) else math.nan,
                     "tree_fwer": float(np.mean(d["tree_fwer"])), "tree_resolved": float(np.mean(d["tree_res"])),
                     "tree_frac_q_inf": float(np.mean(np.isinf(d["tree_q"]))),
                     "truth_in_pool_rate": float(np.mean([c["per_k"][tok]["hit"] for c in cases])),
                     "mean_pool_size": float(np.mean([c["per_k"][tok]["k"] for c in cases])),
                     "median_scite_seconds": float(np.median(raw[env]["scite_seconds"])),
                     "median_score_seconds": float(np.median(raw[env]["score_seconds"]))})
    with (out / "pool_eval_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "pool_eval_run.json").write_text(json.dumps({"args": vars(a), "bound": bound,
                                                        "manifests": {k: v.get("simulation_args") for k, v in mans.items()}},
                                                       indent=2, default=str))
    for r in rows:
        print(f"{r['test_env']:>8} K={r['top_k']:>4}  FWER={r['fwer']:.3f}  resolved={r['resolved']:.3f}  "
              f"tree={r['tree_resolved']:.3f} (vac {r['tree_frac_q_inf']:.2f})  truth-in-pool={r['truth_in_pool_rate']:.3f}")
    print(f"POOL_EVAL_OK {out}")


if __name__ == "__main__":
    main()
