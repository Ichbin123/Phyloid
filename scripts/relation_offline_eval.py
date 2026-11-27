#!/usr/bin/env python3
"""Offline relation-conformal evaluation from a lambda-free evidence cache.

Nothing here re-scores trees.  For each event penalty ``lam`` in ``--lambdas``
and each top-K in ``--top-k``, every case is reduced to its relation margins and
nonconformity scores once; then ``--reps`` random calibration/test splits are
drawn and the following methods are evaluated on identical splits:

* ``joint``          original rule (one threshold at alpha; same as relation_conformal.py)
* ``sign_split_wX``  q_plus at alpha*X on S_plus, q_minus at alpha*(1-X) on S_minus
* ``tree_conformal`` complete-tree split conformal baseline (vacuous when q=inf)

Environments
------------
``--cal`` and ``--test`` take ``NAME=PATH`` (repeatable; a bare path uses the
cache's own environment name).  With several ``--cal`` caches every threshold is
the maximum of the per-environment split-conformal quantiles (the rule of
``calibrate_relation_threshold_by_environment``).  Results are reported per test
environment.  If ``--test`` is omitted the calibration caches are also the test
caches; whenever a cache is used for both, calibration and test cases are
disjoint within every split.

Protocol reminder
-----------------
Repeated splits of one cache measure split-to-split variability of the
procedure; they are not independent datasets.  ``lam`` and K choices made by
looking at this output are tuning decisions: freeze them, then evaluate on a
cache built with a different ``--seed``.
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

from phyloid.relation_evidence_cache import (
    ancestor_tensor,
    assertion_metrics,
    coherent_state,
    load_cache,
    prefix_evidence,
    quantile,
    raw_state_two_thresholds,
    scores_at_lambda,
    split_nonconformity,
    truth_tree_indices,
)


def floats(value: str) -> tuple[float, ...]:
    return tuple(float(v) for v in value.split(",") if v.strip())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cal", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--test", action="append", default=None, metavar="NAME=PATH")
    p.add_argument("--lambdas", type=floats, default=(0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
    p.add_argument("--top-k", default="full", help="comma list of K and/or 'full'")
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--pos-shares", type=floats, default=(0.5,),
                   help="sign-split share of alpha given to positive assertions")
    p.add_argument("--calibration-cases", type=int, default=50, help="per calibration environment")
    p.add_argument("--test-cases", type=int, default=200, help="per test environment")
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--margin-decimals", type=int, default=9,
                   help="round margins and tree gaps to this many decimals (negative disables); "
                        "removes rounding noise around the event-penalty atom")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    return p


def _round(value, decimals):
    return value if decimals is None else np.round(value, decimals)


def reduce_cache(cache: dict, lambdas, ks, anc, decimals: int | None = 9) -> dict:
    """Per (lam, K, case): margins, supports, nonconformity and tree-baseline data."""

    trees = cache["trees"]
    truths = cache["truth"]
    truth_idx = truth_tree_indices(trees, truths)
    if np.any(truth_idx < 0):
        raise ValueError("some truths are missing from the exact tree enumeration")
    truth_anc = anc[truth_idx]
    out = {"truth_anc": truth_anc, "per": {}, "prefix": {}}
    for li, lam in enumerate(lambdas):
        scores = scores_at_lambda(cache["ll_null"], cache["ll_event"], lam)
        for c in range(len(truths)):
            pe = prefix_evidence(scores[c], anc)
            pos = int(np.flatnonzero(pe.order == truth_idx[c])[0])
            best = pe.sorted_scores[0]
            for k in ks:
                margin, supported = pe.margin(k, decimals)
                s_plus, s_minus = split_nonconformity(margin, supported, truth_anc[c])
                hit = pos < k
                out["per"][(li, k, c)] = {
                    "margin": margin,
                    "supported": supported,
                    "s_plus": s_plus,
                    "s_minus": s_minus,
                    "truth_hit": hit,
                    "tree_gap": float(_round(best - scores[c, truth_idx[c]], decimals)) if hit else math.inf,
                    "truth_pos": pos,
                }
            # only what the tree baseline needs; cumulative tensors are discarded
            out["prefix"][(li, c)] = (pe.order.astype(np.int32), pe.sorted_scores)
    return out


def tree_set_state(anc: np.ndarray, order: np.ndarray, length: int) -> np.ndarray:
    """Same semantics as phyloid.trees.relation_state on the top-``length`` trees."""

    n = anc.shape[1]
    state = np.zeros((n, n), dtype=np.int8)
    A = anc[order[:length]]
    state[A.all(axis=0)] = 1
    state[~A.any(axis=0)] = -1
    np.fill_diagonal(state, 0)
    return state


def parse_named(values: list[str]) -> list[tuple[str, str]]:
    out = []
    for value in values:
        if "=" in value:
            name, path = value.split("=", 1)
        else:
            name, path = None, value
        out.append((name, path))
    return out


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    caches: dict[str, dict] = {}
    paths: dict[str, str] = {}

    def register(name, path):
        if not Path(path).exists():
            raise SystemExit(f"missing cache {path}: build it first (see scripts/run_next_step.sh)")
        cache = load_cache(path)
        name = name or str(cache["environment"])
        if name in paths and paths[name] != path:
            raise SystemExit(f"environment name {name!r} used for two different caches")
        caches[name], paths[name] = cache, path
        return name

    cal_envs = [register(n, p) for n, p in parse_named(args.cal)]
    test_envs = [register(n, p) for n, p in parse_named(args.test)] if args.test else list(cal_envs)
    if len(set(cal_envs)) != len(cal_envs) or len(set(test_envs)) != len(test_envs):
        raise SystemExit("duplicate environment names")

    trees = next(iter(caches.values()))["trees"]
    for name, cache in caches.items():
        if not np.array_equal(trees, cache["trees"]):
            raise SystemExit(f"cache {name!r} uses a different tree enumeration")
    T = len(trees)
    ks = sorted({T if tok.strip() == "full" else int(tok) for tok in args.top_k.split(",") if tok.strip()})
    if ks[0] < 1 or ks[-1] > T:
        raise SystemExit(f"top-k must lie in [1, {T}]")
    anc = ancestor_tensor(trees)
    lambdas = tuple(args.lambdas)
    decimals = None if args.margin_decimals < 0 else int(args.margin_decimals)

    reduced = {}
    for name, cache in caches.items():
        C = len(cache["truth"])
        need = (args.calibration_cases if name in cal_envs else 0) + (args.test_cases if name in test_envs else 0)
        if need > C:
            raise SystemExit(f"cache {name!r} has {C} cases; this design needs {need}")
        print(f"reducing {name}: {C} cases x {len(lambdas)} lambdas x {len(ks)} K", flush=True)
        reduced[name] = reduce_cache(cache, lambdas, ks, anc, decimals)

    methods = ["joint"] + [f"sign_split_w{w:g}" for w in args.pos_shares]
    shares = {f"sign_split_w{w:g}": float(w) for w in args.pos_shares}
    calibration_label = cal_envs[0] if len(cal_envs) == 1 else "max(" + ",".join(cal_envs) + ")"
    rng = np.random.default_rng(args.seed)
    memo: dict = {}
    rows: list[dict] = []

    for rep in range(args.reps):
        cal_idx, test_idx = {}, {}
        for name in caches:
            perm = rng.permutation(len(caches[name]["truth"]))
            if name in cal_envs:
                cal_idx[name] = perm[: args.calibration_cases]
                perm = perm[args.calibration_cases :]
            if name in test_envs:
                test_idx[name] = perm[: args.test_cases]

        for li, lam in enumerate(lambdas):
            for k in ks:
                # per-environment quantiles, deployed threshold = max over environments
                q = defaultdict(list)
                for env in cal_envs:
                    items = [reduced[env]["per"][(li, k, c)] for c in cal_idx[env]]
                    s_plus = [it["s_plus"] for it in items]
                    s_minus = [it["s_minus"] for it in items]
                    q["joint"].append(quantile([max(a, b) for a, b in zip(s_plus, s_minus)], args.alpha))
                    for name, w in shares.items():
                        q[name + "+"].append(quantile(s_plus, args.alpha * w))
                        q[name + "-"].append(quantile(s_minus, args.alpha * (1.0 - w)))
                    q["tree"].append(quantile([it["tree_gap"] for it in items], args.alpha))
                thresholds = {"joint": (max(q["joint"]), max(q["joint"]))}
                for name in shares:
                    thresholds[name] = (max(q[name + "+"]), max(q[name + "-"]))
                q_tree = max(q["tree"])

                for env in test_envs:
                    red = reduced[env]
                    for method in methods:
                        q_plus, q_minus = thresholds[method]
                        agg = defaultdict(list)
                        for c in test_idx[env]:
                            it = red["per"][(li, k, c)]
                            raw = raw_state_two_thresholds(it["margin"], it["supported"], q_plus, q_minus)
                            key = (env, li, k, int(c), raw.tobytes())
                            met = memo.get(key)
                            if met is None:
                                state = coherent_state(raw, it["margin"])
                                met = assertion_metrics(state, red["truth_anc"][c])
                                memo[key] = met
                            for name, value in met.items():
                                agg[name].append(value)
                            agg["truth_hit"].append(float(it["truth_hit"]))
                            if not it["truth_hit"]:
                                agg["error_truth_miss"].append(met["error"])
                        rows.append(make_row(rep, env, calibration_label, lam, k, method,
                                             args.alpha, q_plus, q_minus, agg))

                    # complete-tree conformal baseline on the same split
                    agg = defaultdict(list)
                    finite = math.isfinite(q_tree)
                    for c in test_idx[env]:
                        it = red["per"][(li, k, c)]
                        if finite:
                            order, sorted_scores = red["prefix"][(li, c)]
                            top = sorted_scores[:k]
                            length = int(np.count_nonzero(_round(top[0] - top, decimals) <= q_tree))
                            covered = it["truth_pos"] < length
                            tkey = ("tree", env, li, int(c), length)
                            met = memo.get(tkey)
                            if met is None:
                                state = tree_set_state(anc, order, length)
                                met = assertion_metrics(state, red["truth_anc"][c])
                                memo[tkey] = met
                            met = dict(met, error=float(not covered))
                            agg["set_size"].append(length)
                        else:
                            met = {"error": 0.0, "resolved_fraction": 0.0, "positive_recall": 0.0,
                                   "negative_recall": 0.0, "positive_assertions": 0.0,
                                   "negative_assertions": 0.0}
                            agg["set_size"].append(T)
                        for name, value in met.items():
                            agg[name].append(value)
                        agg["truth_hit"].append(float(it["truth_hit"]))
                        if not it["truth_hit"]:
                            agg["error_truth_miss"].append(met["error"])
                    row = make_row(rep, env, calibration_label, lam, k, "tree_conformal",
                                   args.alpha, q_tree, q_tree, agg)
                    row["tree_status"] = "finite" if finite else "vacuous_full_space"
                    rows.append(row)
        if (rep + 1) % max(1, args.reps // 10) == 0:
            print(f"rep {rep+1}/{args.reps}", flush=True)

    write_csv(out_dir / "offline_eval_reps.csv", rows)
    summary_rows = aggregate(rows, args.alpha)
    write_csv(out_dir / "offline_eval_summary.csv", summary_rows)
    summary = {
        "experiment": "relation_offline_eval",
        "calibration_environments": {e: paths[e] for e in cal_envs},
        "test_environments": {e: paths[e] for e in test_envs},
        "cache_manifests": {e: json.loads(str(caches[e]["manifest_json"])) for e in caches},
        "args": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()},
        "notes": [
            "error_rate = familywise relation error for relation methods, miscoverage for tree_conformal.",
            "With several calibration environments each threshold is the max of per-environment quantiles.",
            "frac_q_plus_at_lambda = fraction of splits whose positive threshold is >= lam (no positive assertion possible).",
            "Repeated splits of one cache are correlated; they quantify split variability, not independent replication.",
            "Choosing lam or K from this table is tuning; freeze and re-evaluate on caches built with new seeds.",
        ],
        "summary": summary_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print_table(summary_rows)
    print(f"RELATION_OFFLINE_EVAL_OK {out_dir}")


def make_row(rep, test_env, calibration, lam, k, method, alpha, q_plus, q_minus, agg) -> dict:
    def mean(name):
        vals = [v for v in agg.get(name, []) if not (isinstance(v, float) and math.isnan(v))]
        return float(np.mean(vals)) if vals else math.nan

    return {
        "rep": rep,
        "test_env": test_env,
        "calibration": calibration,
        "lambda": lam,
        "top_k": k,
        "method": method,
        "alpha": alpha,
        "q_plus": q_plus,
        "q_minus": q_minus,
        "q_plus_at_lambda": math.nan if method == "tree_conformal" else int(q_plus >= lam - 1e-9),
        "error_rate": mean("error"),
        "resolved_fraction": mean("resolved_fraction"),
        "positive_recall": mean("positive_recall"),
        "negative_recall": mean("negative_recall"),
        "positive_assertions": mean("positive_assertions"),
        "negative_assertions": mean("negative_assertions"),
        "test_truth_recall": mean("truth_hit"),
        "truth_miss_cases": len(agg.get("error_truth_miss", [])),
        "truth_miss_errors": int(sum(agg.get("error_truth_miss", []))),
        "mean_set_size": mean("set_size"),
    }


def aggregate(rows: list[dict], alpha: float) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["test_env"], row["lambda"], row["top_k"], row["method"])].append(row)
    out = []
    for (env, lam, k, method), rs in sorted(groups.items()):
        err = np.array([r["error_rate"] for r in rs])
        res = np.array([r["resolved_fraction"] for r in rs])
        miss_n = sum(r["truth_miss_cases"] for r in rs)
        miss_e = sum(r["truth_miss_errors"] for r in rs)
        out.append({
            "test_env": env,
            "calibration": rs[0]["calibration"],
            "lambda": lam,
            "top_k": k,
            "method": method,
            "reps": len(rs),
            "mean_error": float(err.mean()),
            "sd_error": float(err.std(ddof=1)) if len(rs) > 1 else math.nan,
            "frac_reps_error_above_alpha": float(np.mean(err > alpha)),
            "mean_resolved": float(res.mean()),
            "sd_resolved": float(res.std(ddof=1)) if len(rs) > 1 else math.nan,
            "p10_resolved": float(np.quantile(res, 0.10)),
            "mean_positive_recall": _nanmean([r["positive_recall"] for r in rs]),
            "mean_negative_recall": float(np.nanmean([r["negative_recall"] for r in rs])),
            "mean_positive_assertions": float(np.mean([r["positive_assertions"] for r in rs])),
            "frac_q_plus_at_lambda": _nanmean([r["q_plus_at_lambda"] for r in rs]),
            "mean_test_truth_recall": float(np.mean([r["test_truth_recall"] for r in rs])),
            "pooled_error_truth_miss": (miss_e / miss_n) if miss_n else math.nan,
            "pooled_truth_miss_cases": miss_n,
            "mean_set_size": _nanmean([r["mean_set_size"] for r in rs]),
        })
    return out


def _nanmean(values) -> float:
    vals = [float(v) for v in values if not math.isnan(float(v))]
    return float(np.mean(vals)) if vals else math.nan


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows: list[dict]) -> None:
    head = f"{'test_env':>10} {'lam':>5} {'K':>5} {'method':>18} {'err':>6} {'>a':>5} {'res':>6} {'p10':>6} {'pos':>6} {'neg':>6} {'cliff':>6}"
    print(head)
    for r in rows:
        print(f"{r['test_env']:>10} {r['lambda']:5g} {r['top_k']:5d} {r['method']:>18} {r['mean_error']:6.3f} "
              f"{r['frac_reps_error_above_alpha']:5.2f} {r['mean_resolved']:6.3f} {r['p10_resolved']:6.3f} "
              f"{r['mean_positive_recall']:6.3f} {r['mean_negative_recall']:6.3f} {r['frac_q_plus_at_lambda']:6.2f}")
    print("cols: err=mean familywise error (tree: miscoverage); >a=fraction of splits with err>alpha; "
          "res=mean resolved fraction; p10=10th pct over splits; pos/neg=recall of true ancestor / "
          "non-ancestor pairs; cliff=fraction of splits with q_plus>=lambda")


if __name__ == "__main__":
    main()
