#!/usr/bin/env python3
"""FWER of the frozen rule split by whether a test case *actually* carries an event.

The splits, thresholds and deployed states are those of
``scripts/relation_variant_eval.py`` (same RNG consumption, same frozen functions),
so the ``all`` stratum reproduces its ``calibrated_error`` exactly; the script
checks this against ``--reference`` (a ``variant_eval_summary.csv``) when given.

Strata per test environment: ``all``, ``event`` (event field != none),
``event_free`` (no event applied, including relaxed-model draws that fell back to
the event-free clones), ``loss``, ``gain``.  For each stratum the script reports
the pooled error rate over all (split, test case) pairs and its share of errors.

It also reports, at each K, the share of assertions whose margin equals lambda
("atom") and the error rate of atom and non-atom assertions by stratum (the
descriptive analysis of Section 3, computed on held-out test cases).

Example (frozen n=4 evaluation):
  python scripts/relation_event_stratified_eval.py --protocol protocol/relation_final_protocol.json \
    --cal mix10=CACHE/final_n4_m30_mix10/evidence_cache.npz \
    --test mix10=CACHE/final_n4_m30_mix10/evidence_cache.npz --test isa=CACHE/final_n4_m30_isa/evidence_cache.npz \
    --test dollo1=CACHE/final_n4_m30_dollo1/evidence_cache.npz --test parallel1=CACHE/final_n4_m30_parallel1/evidence_cache.npz \
    --reference results/relation_conformal/final/n4/variant_eval_summary.csv --out-dir results/relation_conformal/stratified/n4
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

from phyloid.paper_utils import (
    actual_event_types,
    deployed_state,
    familywise_error,
    load_cache_bundle,
    make_splits,
    parse_k_list,
    parse_named,
    q_conformal,
    reduce_case,
    registry_order,
    resolved,
)
from phyloid.relation_variants import canonical_rule


def settings(args) -> dict:
    if args.protocol:
        p = json.loads(Path(args.protocol).read_text())
        lam = math.inf if str(p["lambda"]).lower() in ("inf", "infinity") else float(p["lambda"])
        return dict(rule=p["rule"], lam=lam, top_k=",".join(str(k) for k in p["top_k"]), alpha=float(p["alpha"]),
                    n_cal=int(p["calibration_cases"]), n_test=int(p["test_cases"]), reps=int(p["reps"]),
                    seed=int(p["eval_seed"]), decimals=int(p.get("margin_decimals", 9)))
    return dict(rule=args.rule, lam=float(args.lam), top_k=args.top_k, alpha=args.alpha, n_cal=args.calibration_cases,
                n_test=args.test_cases, reps=args.reps, seed=args.seed, decimals=args.margin_decimals)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cal", action="append", required=True)
    p.add_argument("--test", action="append", required=True)
    p.add_argument("--protocol", default=None)
    p.add_argument("--rule", default="floor4")
    p.add_argument("--lam", default="6")
    p.add_argument("--top-k", default="2,5,10,20,50,full")
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--calibration-cases", type=int, default=200)
    p.add_argument("--test-cases", type=int, default=400)
    p.add_argument("--reps", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261101)
    p.add_argument("--margin-decimals", type=int, default=9)
    p.add_argument("--reference", default=None, help="variant_eval_summary.csv to cross-check the 'all' stratum")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    s = settings(a)
    rule = canonical_rule(s["rule"])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cal = parse_named(a.cal)
    test = parse_named(a.test)
    paths = dict(cal)
    for name, path in test:
        if name in paths and paths[name] != path:
            raise SystemExit(f"environment {name!r} used for two caches")
        paths[name] = path
    cal_envs = [n for n, _ in cal]
    test_envs = [n for n, _ in test]
    order = registry_order(cal_envs, test_envs)

    bundles, red, events = {}, {}, {}
    ks = None
    for name in order:
        cache, scores, anc, tidx, tanc = load_cache_bundle(paths[name], s["lam"])
        if ks is None:
            ks = parse_k_list(s["top_k"], len(cache["trees"]))
        bundles[name] = (cache, tanc)
        red[name] = [reduce_case(scores[c], anc, int(tidx[c]), ks, rule, s["decimals"], tanc[c])
                     for c in range(len(tidx))]
        events[name] = actual_event_types(cache)
        print(f"reduced {name}: {len(tidx)} cases", flush=True)

    counts = {name: len(red[name]) for name in order}
    splits = make_splits(counts, cal_envs, test_envs, s["n_cal"], s["n_test"], s["reps"], s["seed"])
    lam = s["lam"]

    pooled = defaultdict(lambda: [0, 0])          # (env, K, stratum) -> [errors, cases]
    per_split_all = defaultdict(list)             # (env, K) -> per-split FWER
    per_split_res = defaultdict(list)
    atom = defaultdict(lambda: [0, 0, 0, 0])      # (env, K, stratum) -> [atom_n, atom_wrong, non_n, non_wrong]
    memo: dict = {}

    for cal_idx, test_idx in splits:
        for k in ks:
            q = max(q_conformal([red[e][c].R[k] for c in cal_idx[e]], s["alpha"]) for e in cal_envs)
            for env in test_envs:
                errs, ress = [], []
                truth = bundles[env][1]
                for c in test_idx[env]:
                    key = (env, int(c), k, q)
                    hit = memo.get(key)
                    if hit is None:
                        rc = red[env][c]
                        state = deployed_state(rc.margins[k], rc.eligible[k], q)
                        err = familywise_error(state, truth[c])
                        n = state.shape[0]
                        off = ~np.eye(n, dtype=bool)
                        asserted = (state != 0) & off
                        wrong = ((state == 1) & ~truth[c]) | ((state == -1) & truth[c])
                        m = rc.margins[k]
                        is_atom = asserted & np.isfinite(m) & np.isclose(np.abs(np.nan_to_num(m)), lam, atol=1e-6) \
                            if math.isfinite(lam) else np.zeros_like(asserted)
                        hit = (err, resolved(state), int(np.sum(is_atom)), int(np.sum(is_atom & wrong)),
                               int(np.sum(asserted & ~is_atom)), int(np.sum(asserted & ~is_atom & wrong)))
                        memo[key] = hit
                    err, res, an, aw, nn, nw = hit
                    errs.append(err)
                    ress.append(res)
                    ev = events[env][c]
                    strata = ["all", "event" if ev != "none" else "event_free"]
                    if ev == "loss":
                        strata.append("loss")
                    elif ev == "parallel_gain":
                        strata.append("gain")
                    for st in strata:
                        pooled[(env, k, st)][0] += int(err)
                        pooled[(env, k, st)][1] += 1
                        acc = atom[(env, k, st)]
                        acc[0] += an; acc[1] += aw; acc[2] += nn; acc[3] += nw
                per_split_all[(env, k)].append(float(np.mean(errs)))
                per_split_res[(env, k)].append(float(np.mean(ress)))

    rows = []
    for (env, k, st), (e, c) in sorted(pooled.items()):
        ac = atom[(env, k, st)]
        row = {"test_env": env, "top_k": k, "stratum": st, "pooled_cases": c, "pooled_errors": e,
               "fwer_pooled": e / c if c else math.nan,
               "atom_assertions": ac[0], "atom_error_rate": ac[1] / ac[0] if ac[0] else math.nan,
               "nonatom_assertions": ac[2], "nonatom_error_rate": ac[3] / ac[2] if ac[2] else math.nan,
               "atom_share": ac[0] / (ac[0] + ac[2]) if ac[0] + ac[2] else math.nan}
        if st == "all":
            row["fwer_mean_over_splits"] = float(np.mean(per_split_all[(env, k)]))
            row["resolved_mean_over_splits"] = float(np.mean(per_split_res[(env, k)]))
        rows.append(row)
    shares = []
    for env in test_envs:
        ev = events[env]
        shares.append({"test_env": env, "cases": len(ev), "actual_event": int(np.sum(ev != "none")),
                       "loss": int(np.sum(ev == "loss")), "gain": int(np.sum(ev == "parallel_gain"))})

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "stratified_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    check = None
    if a.reference:
        import pandas as pd
        ref = pd.read_csv(a.reference)
        ref = ref[ref.method == rule]
        diffs = []
        for r in rows:
            if r["stratum"] != "all":
                continue
            m = ref[(ref.test_env == r["test_env"]) & (ref.top_k == r["top_k"])]
            if len(m):
                diffs.append(abs(float(m.calibrated_error.iloc[0]) - r["fwer_mean_over_splits"]))
                diffs.append(abs(float(m.mean_resolved.iloc[0]) - r["resolved_mean_over_splits"]))
        check = {"compared_values": len(diffs), "max_abs_diff": max(diffs) if diffs else math.nan}
        print(f"cross-check vs {a.reference}: {check}", flush=True)
    (out / "stratified_run.json").write_text(json.dumps(
        {"settings": {**s, "lam": "inf" if math.isinf(s["lam"]) else s["lam"]}, "caches": paths,
         "event_counts": shares, "reference_check": check, "command": " ".join(sys.argv)}, indent=2))
    for r in rows:
        if r["top_k"] == ks[-1]:
            print(f"{r['test_env']:>10} K={r['top_k']:<5} {r['stratum']:>10}  FWER={r['fwer_pooled']:.3f} "
                  f"(n={r['pooled_cases']})  atom share={r['atom_share']:.3f}  "
                  f"wrong|atom={r['atom_error_rate']:.3f}  wrong|non-atom={r['nonatom_error_rate']:.3f}")
    print(f"STRATIFIED_EVAL_OK {out}")


if __name__ == "__main__":
    main()
