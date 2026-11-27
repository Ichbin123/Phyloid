#!/usr/bin/env python3
"""Recall by direction, margin tiers and FWER by realized event for pool caches (post hoc).

relation_pool_eval.py reports FWER and the resolved fraction.  At n = 8 and 12 most ordered pairs are
non-ancestral, so the resolved fraction alone cannot show whether ancestral relations are being asserted.
This script reuses the frozen rule from phyloid/ (prefix_evidence, pool_margin, wrong_signed_score,
ThresholdCurve, assertion metrics) on pool_cache.npz files and adds, per test environment and K:

  anc_recall, nonanc_recall         share of true ancestral / non-ancestral pairs asserted correctly
  share_true_ancestral              share of ordered pairs that are truly ancestral
  anc_assertions, nonanc_assertions mean assertions per case
  anc_precision, nonanc_precision   share of assertions of that direction that are correct
  resolved_if_nonanc_only           resolved fraction contributed by non-ancestral assertions
  at_lambda_share, above_lambda_share   margin tiers among assertions
  fwer_none, fwer_event, fwer_twin, fwer_other    FWER by the realized event

Splits replicate relation_variant_eval.py: one rng, one permutation per cache per repetition, in the order
--cal, then each new --test.  With --reference the script prints the largest difference from
pool_eval_summary.csv, which should be close to zero.  No cache is modified.

  python scripts/pool_recall_eval.py \
    --cal  mix10=results/relation_conformal/pool/n8_m100_mix10/pool_cache.npz \
    --test mix10=results/relation_conformal/pool/n8_m100_mix10/pool_cache.npz \
    --test isa=results/relation_conformal/pool/n8_m100_isa/pool_cache.npz \
    --test dollo1=results/relation_conformal/pool/n8_m100_dollo1/pool_cache.npz \
    --test parallel1=results/relation_conformal/pool/n8_m100_parallel1/pool_cache.npz \
    --reference results/relation_conformal/pool_eval/n8/pool_eval_summary.csv \
    --out results/relation_conformal/pool_eval/n8/pool_recall.csv
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from phyloid.relation_evidence_cache import prefix_evidence  # noqa: E402
from phyloid.relation_variants import ThresholdCurve, conformal_rank, pool_margin, wrong_signed_score  # noqa: E402


def parent_to_anc(parent) -> np.ndarray:
    parent = np.asarray(parent, dtype=np.int64)
    n = len(parent)
    A = np.zeros((n, n), dtype=bool)
    for v in range(n):
        u = int(parent[v])
        while u != n:
            A[u, v] = True
            u = int(parent[u])
    return A


def event_class(parent, ev: dict) -> str:
    kind = ev["type"]
    if kind == "none":
        return "none"
    i, c = int(ev["mutation"]), int(ev["subtree_root"])
    if kind == "loss":
        return "twin" if int(parent[c]) == i else "other"
    return "twin" if int(parent[c]) == int(parent[i]) else "other"


def q_conformal(values, alpha) -> float:
    v = np.sort(np.asarray(values, dtype=np.float64))
    r = conformal_rank(len(v), alpha)
    return math.inf if r > len(v) else float(v[max(r, 1) - 1])


class Env:
    def __init__(self, path, lam, ks, rule, decimals):
        z = np.load(path, allow_pickle=False)
        off = z["offsets"].astype(int)
        trees, ll0, ll1, truth = z["trees"].astype(np.int64), z["ll_null"], z["ll_event"], z["truth"].astype(np.int64)
        self.C = len(truth)
        self.T = np.stack([parent_to_anc(p) for p in truth])
        self.cls = np.array([event_class(p, json.loads(str(e))) for p, e in zip(truth, z["event"])])
        self.curves, self.score, self.margin = {}, {}, {}
        for k in ks:
            self.curves[k], self.score[k], self.margin[k] = [None] * self.C, np.zeros(self.C), [None] * self.C
        for c in range(self.C):
            a, b = off[c], off[c + 1]
            anc = np.stack([parent_to_anc(p) for p in trees[a:b]])
            s = np.maximum(ll0[a:b], ll1[a:b] - lam)
            pe = prefix_evidence(s, anc)
            for k in ks:
                j = len(s) if k == "full" else min(int(k), len(s))
                M, E = pool_margin(pe.cum_plus[j - 1], pe.cum_minus[j - 1], pe.sorted_scores[j - 1], rule, decimals)
                self.curves[k][c], self.margin[k][c] = ThresholdCurve.build(M, E), M
                self.score[k][c] = wrong_signed_score(M, E, self.T[c])
        self.memo = {}

    def case(self, k, c, q, lam):
        cur = self.curves[k][c]
        j = cur.interval(q)
        key = (k, c, j)
        hit = self.memo.get(key)
        if hit is None:
            S, T, M = cur.coherent_state(j), self.T[c], self.margin[k][c]
            off = ~np.eye(len(T), dtype=bool)
            pos, neg = S == 1, (S == -1) & off
            wrong = ((pos & ~T) | (neg & T)) & off
            nt, nf = (T & off).sum(), (~T & off).sum()
            with np.errstate(invalid="ignore"):
                am = np.abs(np.nan_to_num(M))
            at = np.isclose(am, lam, atol=1e-6)
            hit = dict(error=float(wrong.any()), resolved=float((pos | neg).sum() / off.sum()),
                       resolved_neg=float(neg.sum() / off.sum()),
                       anc_recall=float((pos & T).sum() / nt) if nt else math.nan,
                       nonanc_recall=float((neg & ~T).sum() / nf) if nf else math.nan,
                       share_true_anc=float(nt / off.sum()), n_pos=int(pos.sum()), n_neg=int(neg.sum()),
                       ok_pos=int((pos & T).sum()), ok_neg=int((neg & ~T).sum()),
                       n_at=int(((pos | neg) & at).sum()), n_above=int(((pos | neg) & (am > lam + 1e-6)).sum()))
            self.memo[key] = hit
        return hit


def named(items):
    return [tuple(x.split("=", 1)) for x in items]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cal", required=True, help="name=pool_cache.npz")
    ap.add_argument("--test", action="append", required=True, help="name=pool_cache.npz (repeat)")
    ap.add_argument("--rule", default="floor4")
    ap.add_argument("--lam", type=float, default=6.0)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--top-k", default="2,5,10,20,50,full")
    ap.add_argument("--calibration-cases", type=int, default=200)
    ap.add_argument("--test-cases", type=int, default=400)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--decimals", type=int, default=9)
    ap.add_argument("--reference", default=None, help="pool_eval_summary.csv to compare against")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ks = [x if x == "full" else int(x) for x in a.top_k.split(",")]
    cal_name, cal_path = a.cal.split("=", 1)
    tests = named(a.test)
    paths = {cal_name: cal_path, **dict(tests)}
    envs = {}
    for name, path in paths.items():
        print("loading", name, flush=True)
        envs[name] = Env(path, a.lam, ks, a.rule, a.decimals)

    rng = np.random.default_rng(a.seed)
    splits = []
    for _ in range(a.reps):
        cal, test = None, {}
        for name in paths:
            perm = rng.permutation(envs[name].C)
            if name == cal_name:
                cal, perm = perm[: a.calibration_cases], perm[a.calibration_cases:]
            if name in dict(tests):
                test[name] = perm[: a.test_cases]
        splits.append((cal, test))

    rows = []
    for k in ks:
        qs = [q_conformal(envs[cal_name].score[k][cal], a.alpha) for cal, _ in splits]
        for name, _ in tests:
            e = envs[name]
            rec, by = [], {"none": [], "event": [], "twin": [], "other": []}
            for q, (_, test) in zip(qs, splits):
                ms = [e.case(k, int(c), q, a.lam) for c in test[name]]
                rec.append(pd.DataFrame(ms).mean(numeric_only=True))
                for c, m in zip(test[name], ms):
                    cl = e.cls[int(c)]
                    by[cl].append(m["error"])
                    if cl != "none":
                        by["event"].append(m["error"])
            d = pd.DataFrame(rec)
            np_, nn = d.n_pos.mean(), d.n_neg.mean()
            tot = np_ + nn
            rows.append({"test_env": name, "top_k": str(k), "fwer": d.error.mean(), "resolved": d.resolved.mean(),
                         "resolved_nonanc_only": d.resolved_neg.mean(), "anc_recall": d.anc_recall.mean(),
                         "nonanc_recall": d.nonanc_recall.mean(), "share_true_ancestral": d.share_true_anc.mean(),
                         "anc_assertions": np_, "nonanc_assertions": nn,
                         "anc_precision": d.ok_pos.sum() / d.n_pos.sum() if d.n_pos.sum() else math.nan,
                         "nonanc_precision": d.ok_neg.sum() / d.n_neg.sum() if d.n_neg.sum() else math.nan,
                         "at_lambda_share": d.n_at.mean() / tot if tot else math.nan,
                         "above_lambda_share": d.n_above.mean() / tot if tot else math.nan,
                         **{f"fwer_{g}": (float(np.mean(v)) if v else math.nan) for g, v in by.items()},
                         "cases_event": int((e.cls != "none").sum()), "cases_twin": int((e.cls == "twin").sum()),
                         "mean_q": float(np.mean(qs))})
            print(k, name, {x: round(rows[-1][x], 3) for x in ("fwer", "resolved", "anc_recall", "nonanc_recall")}, flush=True)
    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    if a.reference:
        ref = pd.read_csv(a.reference).assign(top_k=lambda x: x.top_k.astype(str))
        m = out.merge(ref, on=["test_env", "top_k"], suffixes=("", "_ref"))
        print(f"\ncheck against {a.reference}: {len(m)} rows; "
              f"max |FWER diff| {np.abs(m.fwer - m.fwer_ref).max():.2e}; max |resolved diff| {np.abs(m.resolved - m.resolved_ref).max():.2e}")
    print("POOL_RECALL_OK", a.out)


if __name__ == "__main__":
    main()
