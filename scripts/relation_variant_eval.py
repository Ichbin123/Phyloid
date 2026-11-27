#!/usr/bin/env python3
"""Offline evaluation of one-sided-support rules from lambda-free evidence caches.

Nothing is re-scored.  This extends ``relation_offline_eval.py`` (kept unchanged for
provenance) with:

* rules for pairs on which the top-K pool is unanimous: ``abstain`` (released rule,
  identical to the old ``joint`` method), ``floor<d>`` and ``unanimity``
  (see ``phyloid/relation_variants.py``);
* ``inf`` in the lambda grid (pure event-free profile score);
* the complete-tree conformal baseline on the same pool, now scored both by its
  calibrated miscoverage and by the familywise relation error of its tree set;
* a per-split check of the dominance proposition (unanimity vs tree baseline);
* an exact in-distribution validity check against the split-conformal bound;
* paired per-split comparisons between methods;
* ``--protocol`` mode for the frozen final evaluation.

Splits are drawn exactly as in ``relation_offline_eval.py`` (same seed, same cache
order), so ``abstain`` reproduces that script's ``joint`` rows and ``tree`` its
``tree_conformal`` error/resolution.

Repeated splits of one cache measure split-to-split variability for that finite
population; they are not independent datasets.  Choices made from this output are
tuning decisions: freeze them (``scripts/freeze_relation_protocol.py``) and evaluate
on caches built with new seeds.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import datetime as _dt
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from phyloid.relation_evidence_cache import (
    ancestor_tensor,
    load_cache,
    prefix_evidence,
    scores_at_lambda,
    sha256_of_files,
    truth_tree_indices,
)
from phyloid.relation_variants import (
    ABSTAIN,
    NULL_METRICS,
    UNANIMITY,
    ThresholdCurve,
    conformal_rank,
    dominance_violations,
    exact_error_bound,
    metric_vector,
    parse_rule_list,
    pool_margin,
    tree_gap_score,
    tree_set_state,
    wrong_signed_score,
)

# Files whose content determines the cached log-likelihoods.  Caches evaluated
# together must agree on these hashes.
CACHE_CONTENT_FILES = (
    "phyloid/relation_evidence_cache.py",
    "phyloid/likelihood.py",
    "phyloid/evolution.py",
    "phyloid/trees.py",
    "amortclone/simulate.py",
    "amortclone/arborescence.py",
    "scripts/build_relation_evidence_cache.py",
)
# Files frozen by the protocol (verified in --protocol mode).
PROTOCOL_CODE_FILES = CACHE_CONTENT_FILES + (
    "phyloid/relation_variants.py",
    "phyloid/relation_conformal.py",
    "phyloid/calibration.py",
    "scripts/relation_variant_eval.py",
)
DEFAULTS = {
    "lambdas": "1.5,2,3,4,6,8,12,inf",
    "top_k": "2,5,10,20,50,full",
    "rules": "abstain,floor0,floor2,unanimity",
    "alpha": 0.10,
    "calibration_cases": 50,
    "test_cases": 200,
    "reps": 200,
    "seed": 0,
    "margin_decimals": 9,
}
METRIC_INDEX = {name: i for i, name in enumerate(
    ("fwer", "resolved_fraction", "positive_recall", "negative_recall",
     "positive_assertions", "negative_assertions"))}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def floats(value: str) -> tuple[float, ...]:
    out = []
    for token in value.split(","):
        token = token.strip().lower()
        if token:
            out.append(math.inf if token in ("inf", "infinity") else float(token))
    if not out:
        raise argparse.ArgumentTypeError("expected a comma-separated list")
    return tuple(out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cal", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--test", action="append", default=None, metavar="NAME=PATH")
    p.add_argument("--lambdas", type=floats, default=None, help=f"default {DEFAULTS['lambdas']}")
    p.add_argument("--top-k", default=None, help=f"comma list of K and/or 'full' (default {DEFAULTS['top_k']})")
    p.add_argument("--rules", default=None, help=f"one-sided rules (default {DEFAULTS['rules']})")
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--calibration-cases", type=int, default=None, help="per calibration environment")
    p.add_argument("--test-cases", type=int, default=None, help="per test environment")
    p.add_argument("--reps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--margin-decimals", type=int, default=None, help="negative disables rounding")
    p.add_argument("--no-dominance", action="store_true", help="skip the per-split dominance check")
    p.add_argument("--protocol", default=None, help="frozen protocol JSON (final evaluation)")
    p.add_argument("--allow-code-mismatch", action="store_true",
                   help="continue when cache/protocol code hashes differ (recorded in summary.json)")
    p.add_argument("--out-dir", required=True)
    return p


def parse_named(values: list[str]) -> list[tuple[str | None, str]]:
    out = []
    for value in values:
        if "=" in value:
            name, path = value.split("=", 1)
            out.append((name.strip(), path.strip()))
        else:
            out.append((None, value.strip()))
    return out


def relative_hashes(code_sha256: dict) -> dict[str, str]:
    return {"/".join(Path(key).parts[-2:]): value for key, value in code_sha256.items()}


def current_hashes(files) -> dict[str, str]:
    raw = sha256_of_files([REPO_ROOT / f for f in files])
    return relative_hashes(raw)


def q_conformal(values: np.ndarray, alpha: float) -> float:
    """Same value as phyloid.calibration.conformal_quantile (rank > n gives +inf)."""

    v = np.sort(np.asarray(values, dtype=np.float64))
    rank = conformal_rank(len(v), alpha)
    if rank > len(v):
        return math.inf
    return float(v[max(rank, 1) - 1])


# --------------------------------------------------------------------------
# Reduction of one cache at one lambda
# --------------------------------------------------------------------------


class Reduced:
    """Everything the split loop needs for one cache at one lambda."""

    def __init__(self, C: int, ks, rules):
        self.C = C
        self.order: list[np.ndarray] = [None] * C
        self.gaps: list[list[float]] = [None] * C
        self.pos = np.zeros(C, dtype=np.int64)
        self.curves = {(k, r): [None] * C for k in ks for r in rules}
        self.score = {(k, r): np.zeros(C) for k in ks for r in rules}
        self.tree_score = {k: np.zeros(C) for k in ks}


def reduce_at_lambda(cache, lam, ks, rules, anc, truth_idx, truth_anc, decimals) -> Reduced:
    scores = scores_at_lambda(cache["ll_null"], cache["ll_event"], lam)
    C = scores.shape[0]
    red = Reduced(C, ks, rules)
    for c in range(C):
        pe = prefix_evidence(scores[c], anc)
        pos = int(np.flatnonzero(pe.order == truth_idx[c])[0])
        red.pos[c] = pos
        red.order[c] = pe.order.astype(np.int32)
        gaps = pe.sorted_scores[0] - pe.sorted_scores
        if decimals is not None:
            gaps = np.round(gaps, decimals)
        red.gaps[c] = gaps.tolist()
        shared: dict[tuple[bytes, bytes], ThresholdCurve] = {}
        for k in ks:
            red.tree_score[k][c] = tree_gap_score(pe.sorted_scores, pos, k, decimals)
            plus, minus, floor = pe.cum_plus[k - 1], pe.cum_minus[k - 1], pe.sorted_scores[k - 1]
            for rule in rules:
                margin, eligible = pool_margin(plus, minus, floor, rule, decimals)
                key = (margin.tobytes(), eligible.tobytes())
                curve = shared.get(key)
                if curve is None:
                    curve = ThresholdCurve.build(margin, eligible)
                    shared[key] = curve
                red.curves[(k, rule)][c] = curve
                red.score[(k, rule)][c] = wrong_signed_score(margin, eligible, truth_anc[c])
    return red


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    args = build_parser().parse_args()
    started = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = None
    protocol_violations: list[str] = []

    tunables = ("lambdas", "top_k", "rules", "alpha", "calibration_cases", "test_cases",
                "reps", "seed", "margin_decimals")
    if args.protocol:
        protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
        given = [name for name in tunables if getattr(args, name) is not None]
        if given:
            raise SystemExit(f"--protocol fixes {given}; do not pass them on the command line")
        args.lambdas = (math.inf if str(protocol["lambda"]).lower() in ("inf", "infinity")
                        else float(protocol["lambda"]),)
        args.top_k = ",".join(str(k) for k in protocol["top_k"])
        baselines = [b for b in protocol.get("baselines", [ABSTAIN, "tree"]) if b != "tree"]
        args.rules = ",".join([protocol["rule"]] + baselines)
        args.alpha = float(protocol["alpha"])
        args.calibration_cases = int(protocol["calibration_cases"])
        args.test_cases = int(protocol["test_cases"])
        args.reps = int(protocol["reps"])
        args.seed = int(protocol["eval_seed"])
        args.margin_decimals = int(protocol.get("margin_decimals", 9))
        frozen = protocol.get("code_sha256", {})
        now = current_hashes(PROTOCOL_CODE_FILES)
        changed = sorted(f for f in frozen if now.get(f) != frozen[f])
        if changed:
            msg = f"code changed since the protocol was frozen: {changed}"
            if not args.allow_code_mismatch:
                raise SystemExit("PROTOCOL_CODE_MISMATCH " + msg)
            protocol_violations.append(msg)
            print("WARNING " + msg, flush=True)
    else:
        for name in tunables:
            if getattr(args, name) is None:
                default = DEFAULTS[name]
                setattr(args, name, floats(default) if name == "lambdas" else default)

    rules = parse_rule_list(args.rules)
    decimals = None if args.margin_decimals < 0 else int(args.margin_decimals)
    alpha = float(args.alpha)

    # ---------------- caches ----------------
    caches: dict[str, dict] = {}
    paths: dict[str, str] = {}

    def register(name, path):
        if not Path(path).exists():
            raise SystemExit(f"missing cache {path}: build it first")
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
    manifests = {name: json.loads(str(cache["manifest_json"])) for name, cache in caches.items()}

    trees = next(iter(caches.values()))["trees"]
    for name, cache in caches.items():
        if not np.array_equal(trees, cache["trees"]):
            raise SystemExit(f"cache {name!r} uses a different tree enumeration")
    reference = next(iter(manifests.values()))
    sim_keys = {}
    for name, man in manifests.items():
        if man["likelihood_config"] != reference["likelihood_config"]:
            raise SystemExit(f"cache {name!r} was scored with a different likelihood_config")
        mismatched = [f for f in CACHE_CONTENT_FILES
                      if relative_hashes(man.get("code_sha256", {})).get(f)
                      != relative_hashes(reference.get("code_sha256", {})).get(f)]
        if mismatched:
            msg = f"cache {name!r} was built with different code for {mismatched}"
            if not args.allow_code_mismatch:
                raise SystemExit("CACHE_CODE_MISMATCH " + msg + " (use --allow-code-mismatch to override)")
            protocol_violations.append(msg)
            print("WARNING " + msg, flush=True)
        key = json.dumps(man["simulation_args"], sort_keys=True)
        if key in sim_keys:
            raise SystemExit(f"caches {sim_keys[key]!r} and {name!r} hold the same simulated data")
        sim_keys[key] = name
    if protocol is not None:
        tune_seeds = {int(s) for s in protocol.get("tune_seeds", [])}
        final_seeds = protocol.get("final_seeds", {})
        for name, man in manifests.items():
            seed = int(man["simulation_args"]["seed"])
            if seed in tune_seeds:
                raise SystemExit(f"cache {name!r} uses tuning seed {seed}; the final evaluation needs fresh caches")
            group = f"n{int(man['simulation_args']['n'])}"
            frozen_seed = final_seeds.get(group, {}).get(name)
            if frozen_seed is None:
                raise SystemExit(f"cache {name!r} ({group}) is not declared in the protocol's final_seeds")
            if int(frozen_seed) != seed:
                raise SystemExit(f"cache {name!r} ({group}) has seed {seed}; the protocol froze {frozen_seed}")
        if cal_envs != [protocol["calibration_env"]]:
            raise SystemExit(f"protocol calibrates on {protocol['calibration_env']!r}; got --cal {cal_envs}")

    T = len(trees)
    ks = sorted({T if tok.strip() == "full" else int(tok) for tok in str(args.top_k).split(",") if tok.strip()})
    if ks[0] < 1 or ks[-1] > T:
        raise SystemExit(f"top-k must lie in [1, {T}]")
    lambdas = tuple(args.lambdas)
    anc = ancestor_tensor(trees)
    truth_idx, truth_anc, counts = {}, {}, {}
    for name, cache in caches.items():
        idx = truth_tree_indices(trees, cache["truth"])
        if np.any(idx < 0):
            raise SystemExit(f"cache {name!r}: some truths are missing from the tree enumeration")
        truth_idx[name], truth_anc[name], counts[name] = idx, anc[idx], len(idx)
        need = (args.calibration_cases if name in cal_envs else 0) + (args.test_cases if name in test_envs else 0)
        if need > counts[name]:
            raise SystemExit(f"cache {name!r} has {counts[name]} cases; this design needs {need}")

    # ---------------- splits (identical to relation_offline_eval.py) ----------------
    rng = np.random.default_rng(args.seed)
    splits = []
    for _ in range(args.reps):
        cal_idx, test_idx = {}, {}
        for name in caches:
            perm = rng.permutation(counts[name])
            if name in cal_envs:
                cal_idx[name] = perm[: args.calibration_cases]
                perm = perm[args.calibration_cases:]
            if name in test_envs:
                test_idx[name] = perm[: args.test_cases]
        splits.append((cal_idx, test_idx))

    calibration_label = cal_envs[0] if len(cal_envs) == 1 else "max(" + ",".join(cal_envs) + ")"
    check_dominance = (UNANIMITY in rules) and not args.no_dominance
    rows: list[dict] = []

    for lam in lambdas:
        t0 = time.time()
        red = {name: reduce_at_lambda(cache, lam, ks, rules, anc, truth_idx[name], truth_anc[name], decimals)
               for name, cache in caches.items()}
        metric_memo: dict = {}
        raw_memo: dict = {}
        tree_memo: dict = {}

        def relation_metrics(env, c, curve, j):
            key = (id(curve), j, env, c)
            hit = metric_memo.get(key)
            if hit is None:
                state = curve.coherent_state(j)
                hit = (metric_vector(state, truth_anc[env][c]), state)
                metric_memo[key] = hit
            return hit

        def relation_raw(curve, j):
            key = (id(curve), j)
            hit = raw_memo.get(key)
            if hit is None:
                hit = curve.raw_state(j)
                raw_memo[key] = hit
            return hit

        def tree_metrics(env, c, length):
            key = (env, c, length)
            hit = tree_memo.get(key)
            if hit is None:
                state = tree_set_state(anc, red[env].order[c], length)
                hit = (metric_vector(state, truth_anc[env][c]), state)
                tree_memo[key] = hit
            return hit

        for rep, (cal_idx, test_idx) in enumerate(splits):
            for k in ks:
                thr = {}
                for rule in rules:
                    thr[rule] = max(q_conformal(red[e].score[(k, rule)][cal_idx[e]], alpha) for e in cal_envs)
                thr["tree"] = max(q_conformal(red[e].tree_score[k][cal_idx[e]], alpha) for e in cal_envs)
                q_order_violation = int(UNANIMITY in rules and thr[UNANIMITY] > thr["tree"])

                for env in test_envs:
                    R = red[env]
                    idx = test_idx[env]
                    hits = R.pos[idx] < k
                    states_u = {}
                    for rule in rules:
                        q = thr[rule]
                        mats = np.empty((len(idx), len(NULL_METRICS)))
                        for row, c in enumerate(idx):
                            curve = R.curves[(k, rule)][c]
                            if math.isinf(q):
                                mats[row] = NULL_METRICS
                                if rule == UNANIMITY:
                                    states_u[c] = None
                                continue
                            j = curve.interval(q)
                            met, coh = relation_metrics(env, c, curve, j)
                            mats[row] = met
                            if rule == UNANIMITY:
                                states_u[c] = (curve, j, coh)
                        rows.append(make_row(rep, env, calibration_label, lam, k, rule, alpha, q, mats,
                                             hits, None, None, q_order_violation if rule == UNANIMITY else None))

                    # complete-tree conformal on the same pool
                    q_t = thr["tree"]
                    mats = np.empty((len(idx), len(NULL_METRICS)))
                    miscov = np.zeros(len(idx))
                    sizes = np.empty(len(idx))
                    dom = [0, 0, 0]  # checked, raw-violation cases, coherent-violation cases
                    for row, c in enumerate(idx):
                        if math.isinf(q_t):
                            mats[row] = NULL_METRICS
                            sizes[row] = T
                            continue
                        length = min(k, bisect.bisect_right(R.gaps[c], q_t))
                        met, state = tree_metrics(env, c, length)
                        mats[row] = met
                        miscov[row] = float(not (R.pos[c] < length))
                        sizes[row] = length
                        if check_dominance and states_u.get(c) is not None:
                            curve, j, coh = states_u[c]
                            dom[0] += 1
                            dom[1] += int(dominance_violations(state, relation_raw(curve, j)) > 0)
                            dom[2] += int(dominance_violations(state, coh) > 0)
                    row = make_row(rep, env, calibration_label, lam, k, "tree", alpha, q_t, mats, hits,
                                   miscov, sizes, None)
                    row["tree_status"] = "finite" if math.isfinite(q_t) else "vacuous_full_space"
                    if check_dominance:
                        row["dominance_checked"] = dom[0]
                        row["dominance_raw_violation_cases"] = dom[1]
                        row["dominance_coherent_violation_cases"] = dom[2]
                    rows.append(row)
            if (rep + 1) % max(1, args.reps // 4) == 0:
                print(f"lambda={lam:g} rep {rep + 1}/{args.reps}", flush=True)
        print(f"lambda={lam:g} done in {time.time() - t0:.1f}s", flush=True)

    write_csv(out_dir / "variant_eval_reps.csv", rows)
    summary_rows = aggregate(rows, alpha, cal_envs, args.calibration_cases)
    write_csv(out_dir / "variant_eval_summary.csv", summary_rows)
    paired = paired_comparisons(rows, rules)
    write_csv(out_dir / "variant_eval_paired.csv", paired)
    summary = {
        "experiment": "relation_variant_eval",
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "seconds": round(time.time() - started, 1),
        "calibration_environments": {e: paths[e] for e in cal_envs},
        "test_environments": {e: paths[e] for e in test_envs},
        "cache_manifests": manifests,
        "cache_seeds": {e: int(m["simulation_args"]["seed"]) for e, m in manifests.items()},
        "args": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()},
        "rules": rules,
        "lambdas": [("inf" if math.isinf(x) else x) for x in lambdas],
        "top_k": ks,
        "tree_count": int(T),
        "protocol": protocol,
        "protocol_violations": protocol_violations,
        "code_sha256": current_hashes(PROTOCOL_CODE_FILES),
        "notes": [
            "calibrated_error = familywise relation error (FWER) for relation rules, miscoverage for 'tree'.",
            "mean_fwer for 'tree' is the FWER of the relations resolved by its tree set (<= miscoverage).",
            "error_bound = (n-r+1)/(n+1), r = ceil((n+1)(1-alpha)): expected error for continuous scores; "
            "z_vs_bound > 2 in-distribution deserves a closer look.",
            "frac_cliff = fraction of splits with q >= lambda (no two-sided positive assertion possible).",
            "dominance_* counts test cases where the tree set resolves a relation the unanimity rule does not "
            "assert with the same sign; raw violations must be 0 (Proposition in RELATION_CONFORMAL_SPEC.md).",
            "Repeated splits of one cache are correlated; they quantify split variability, not replication.",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    print_table(summary_rows)
    print(f"RELATION_VARIANT_EVAL_OK {out_dir}")


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def make_row(rep, env, calibration, lam, k, method, alpha, q, mats, hits, miscov, sizes, q_order_violation):
    def col(name):
        values = mats[:, METRIC_INDEX[name]]
        values = values[~np.isnan(values)]
        return float(values.mean()) if values.size else math.nan

    fwer = mats[:, METRIC_INDEX["fwer"]]
    miss = ~np.asarray(hits, dtype=bool)
    row = {
        "rep": rep,
        "test_env": env,
        "calibration": calibration,
        "lambda": lam,
        "top_k": k,
        "method": method,
        "alpha": alpha,
        "q": q,
        "q_inf": int(math.isinf(q)),
        "cliff": (math.nan if (method == "tree" or math.isinf(lam)) else int(q >= lam - 1e-9)),
        "fwer": float(fwer.mean()),
        "miscoverage": float(miscov.mean()) if miscov is not None else math.nan,
        "resolved_fraction": col("resolved_fraction"),
        "positive_recall": col("positive_recall"),
        "negative_recall": col("negative_recall"),
        "positive_assertions": col("positive_assertions"),
        "negative_assertions": col("negative_assertions"),
        "test_truth_recall": float(np.mean(hits)),
        "truth_miss_cases": int(miss.sum()),
        "truth_miss_fwer_errors": int(fwer[miss].sum()),
        "mean_set_size": float(sizes.mean()) if sizes is not None else math.nan,
    }
    if q_order_violation is not None:
        row["q_order_violation"] = q_order_violation
    return row


def aggregate(rows, alpha, cal_envs, n_cal):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["test_env"], row["lambda"], row["top_k"], row["method"])].append(row)
    bound = exact_error_bound(n_cal, alpha)
    out = []
    for (env, lam, k, method), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3])):
        calibrated = np.array([r["miscoverage"] if method == "tree" else r["fwer"] for r in rs])
        res = np.array([r["resolved_fraction"] for r in rs])
        n = len(rs)
        se = float(calibrated.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan
        in_dist = env in cal_envs
        miss_n = sum(r["truth_miss_cases"] for r in rs)
        miss_e = sum(r["truth_miss_fwer_errors"] for r in rs)
        qs = np.array([r["q"] for r in rs], dtype=float)
        finite_q = qs[np.isfinite(qs)]
        item = {
            "test_env": env,
            "calibration": rs[0]["calibration"],
            "in_distribution": int(in_dist),
            "lambda": lam,
            "top_k": k,
            "method": method,
            "reps": n,
            "calibrated_error": float(calibrated.mean()),
            "se_error": se,
            "error_bound": bound if in_dist else math.nan,
            "z_vs_bound": (float((calibrated.mean() - bound) / se) if in_dist and se and se > 0 else math.nan),
            "frac_reps_error_above_alpha": float(np.mean(calibrated > alpha)),
            "mean_fwer": float(np.mean([r["fwer"] for r in rs])),
            "mean_miscoverage": float(np.mean([r["miscoverage"] for r in rs])) if method == "tree" else math.nan,
            "mean_resolved": float(res.mean()),
            "sd_resolved": float(res.std(ddof=1)) if n > 1 else math.nan,
            "p10_resolved": float(np.quantile(res, 0.10)),
            "p50_resolved": float(np.quantile(res, 0.50)),
            "mean_positive_recall": _nanmean([r["positive_recall"] for r in rs]),
            "mean_negative_recall": _nanmean([r["negative_recall"] for r in rs]),
            "mean_positive_assertions": float(np.mean([r["positive_assertions"] for r in rs])),
            "mean_negative_assertions": float(np.mean([r["negative_assertions"] for r in rs])),
            "mean_finite_q": float(finite_q.mean()) if finite_q.size else math.nan,
            "frac_q_inf": float(np.mean(~np.isfinite(qs))),
            "frac_cliff": _nanmean([r["cliff"] for r in rs]),
            "mean_test_truth_recall": float(np.mean([r["test_truth_recall"] for r in rs])),
            "pooled_fwer_truth_miss": (miss_e / miss_n) if miss_n else math.nan,
            "pooled_truth_miss_cases": miss_n,
            "mean_set_size": _nanmean([r["mean_set_size"] for r in rs]),
        }
        if method == "tree" and "dominance_checked" in rs[0]:
            item["dominance_checked"] = int(sum(r["dominance_checked"] for r in rs))
            item["dominance_raw_violation_cases"] = int(sum(r["dominance_raw_violation_cases"] for r in rs))
            item["dominance_coherent_violation_cases"] = int(sum(r["dominance_coherent_violation_cases"] for r in rs))
        if method == UNANIMITY:
            item["q_order_violations"] = int(sum(r.get("q_order_violation", 0) for r in rs))
        out.append(item)
    return out


def paired_comparisons(rows, rules):
    """Per-split differences in mean resolved fraction (and FWER) between methods."""

    table = defaultdict(dict)
    for row in rows:
        table[(row["test_env"], row["lambda"], row["top_k"], row["rep"])][row["method"]] = row
    pairs = [(r, ABSTAIN) for r in rules if r != ABSTAIN and ABSTAIN in rules]
    pairs += [(r, "tree") for r in rules]
    acc = defaultdict(lambda: {"dres": [], "dfwer": []})
    for (env, lam, k, _rep), methods in table.items():
        for a, b in pairs:
            if a in methods and b in methods:
                acc[(env, lam, k, a, b)]["dres"].append(
                    methods[a]["resolved_fraction"] - methods[b]["resolved_fraction"])
                acc[(env, lam, k, a, b)]["dfwer"].append(methods[a]["fwer"] - methods[b]["fwer"])
    out = []
    for (env, lam, k, a, b), d in sorted(acc.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3], kv[0][4])):
        dres = np.asarray(d["dres"])
        out.append({
            "test_env": env, "lambda": lam, "top_k": k, "method": a, "versus": b, "reps": len(dres),
            "mean_delta_resolved": float(dres.mean()),
            "p2.5_delta_resolved": float(np.quantile(dres, 0.025)),
            "p97.5_delta_resolved": float(np.quantile(dres, 0.975)),
            "frac_reps_delta_resolved_ge0": float(np.mean(dres >= 0)),
            "mean_delta_fwer": float(np.mean(d["dfwer"])),
        })
    return out


def _nanmean(values) -> float:
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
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
    head = (f"{'test_env':>10} {'lam':>5} {'K':>5} {'method':>10} {'err':>6} {'z':>5} {'res':>6} "
            f"{'p10':>6} {'pos':>6} {'neg':>6} {'qinf':>5} {'cliff':>5}")
    print(head)
    for r in rows:
        z = r["z_vs_bound"]
        print(f"{r['test_env']:>10} {r['lambda']:5g} {r['top_k']:5d} {r['method']:>10} "
              f"{r['calibrated_error']:6.3f} {('' if math.isnan(z) else f'{z:5.1f}'):>5} "
              f"{r['mean_resolved']:6.3f} {r['p10_resolved']:6.3f} {r['mean_positive_recall']:6.3f} "
              f"{r['mean_negative_recall']:6.3f} {r['frac_q_inf']:5.2f} "
              f"{('' if math.isnan(r['frac_cliff']) else format(r['frac_cliff'], '5.2f')):>5}")
    print("cols: err = FWER (relation rules) / miscoverage (tree); z = (err - exact bound)/SE, in-distribution "
          "only; res = mean resolved fraction; p10 over splits; pos/neg = recall; qinf = vacuous splits; "
          "cliff = splits with q >= lambda")


if __name__ == "__main__":
    main()
