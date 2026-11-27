#!/usr/bin/env python3
"""Pre-declared selection rule and protocol freeze for the final relation-conformal run.

select   Rank (rule, lambda) candidates from tuning outputs of relation_variant_eval.py
         with a rule written down *before* the final caches exist:

           1. validity filter on the in-distribution target environment, for every K:
              z_vs_bound <= --max-z (default 2.5) and frac_cliff <= --max-cliff (0.02);
              optional --secondary summaries must pass the same filter;
           2. objective: mean resolved fraction averaged over the K grid;
           3. ties: among valid candidates within --tie (default 0.005) of the best
              objective, keep those within --tie of the best worst-K resolution, then
              take the smallest lambda, then the simplest rule
              (abstain < floor<d>, smaller d first < unanimity).

freeze   Write protocol/relation_final_protocol.json: rule, lambda, K grid, alpha,
         calibration environment, sample sizes, evaluation seed, tuning seeds that the
         final caches must not reuse, final cache seeds, rationale, and SHA-256 hashes
         of the code.  ``relation_variant_eval.py --protocol`` refuses to run if any
         hashed file changed, if a cache reuses a tuning seed, or if a final cache seed
         differs from the frozen one.  An existing protocol is never overwritten
         without --force (a timestamped backup is kept).
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import math
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phyloid.relation_evidence_cache import sha256_of_files  # noqa: E402
from phyloid.relation_variants import canonical_rule, parse_rule  # noqa: E402

PROTOCOL_VERSION = "relation_final_protocol_v1"
PROTOCOL_CODE_FILES = (
    "phyloid/relation_evidence_cache.py",
    "phyloid/likelihood.py",
    "phyloid/evolution.py",
    "phyloid/trees.py",
    "amortclone/simulate.py",
    "amortclone/arborescence.py",
    "scripts/build_relation_evidence_cache.py",
    "phyloid/relation_variants.py",
    "phyloid/relation_conformal.py",
    "phyloid/calibration.py",
    "scripts/relation_variant_eval.py",
)


def _float(value) -> float:
    text = str(value).strip().lower()
    if text in ("inf", "infinity"):
        return math.inf
    if text in ("", "nan"):
        return math.nan
    return float(text)


def _rule_order(rule: str) -> tuple[int, float]:
    kind, offset = parse_rule(rule)
    if kind == "abstain":
        return (0, 0.0)
    return (2, 0.0) if math.isinf(offset) else (1, offset)


def read_summary(spec: str):
    """``DIR`` or ``DIR:ENV``; returns (rows, env, summary_json)."""

    path, _, env = spec.partition(":")
    folder = Path(path)
    csv_path = folder / "variant_eval_summary.csv" if folder.is_dir() else folder
    meta_path = csv_path.parent / "summary.json"
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if not env:
        cal = list(meta.get("calibration_environments", {}))
        if len(cal) != 1:
            raise SystemExit(f"{spec}: give the target environment as DIR:ENV")
        env = cal[0]
    return rows, env, meta


def candidate_table(rows, env, k_set, max_z, max_cliff):
    table = {}
    for row in rows:
        if row["test_env"] != env or row["method"] == "tree":
            continue
        k = int(row["top_k"])
        if k_set is not None and k not in k_set:
            continue
        key = (canonical_rule(row["method"]), _float(row["lambda"]))
        table.setdefault(key, []).append(row)
    tree = {}
    for row in rows:
        if row["test_env"] == env and row["method"] == "tree" and (k_set is None or int(row["top_k"]) in k_set):
            tree.setdefault(_float(row["lambda"]), []).append(_float(row["mean_resolved"]))
    out = []
    for (rule, lam), rs in table.items():
        res = [_float(r["mean_resolved"]) for r in rs]
        zs = [_float(r["z_vs_bound"]) for r in rs]
        cliffs = [_float(r["frac_cliff"]) for r in rs]
        zs_f = [z for z in zs if not math.isnan(z)]
        cl_f = [c for c in cliffs if not math.isnan(c)]
        max_zv = max(zs_f) if zs_f else math.nan
        max_cl = max(cl_f) if cl_f else 0.0
        valid = (not math.isnan(max_zv)) and max_zv <= max_z and max_cl <= max_cliff
        tree_res = tree.get(lam)
        out.append({
            "rule": rule,
            "lambda": lam,
            "k_count": len(rs),
            "mean_resolved_over_k": sum(res) / len(res),
            "min_resolved_over_k": min(res),
            "max_z_vs_bound": max_zv,
            "max_frac_cliff": max_cl,
            "max_frac_q_inf": max(_float(r["frac_q_inf"]) for r in rs),
            "tree_mean_resolved_over_k": (sum(tree_res) / len(tree_res)) if tree_res else math.nan,
            "valid": bool(valid),
        })
    return out


def pick_candidate(cands, tie):
    """Lexicographic rule (well defined, unlike a tolerance-based pairwise comparator):
    valid only -> mean resolution within `tie` of the best -> worst-K resolution within
    `tie` of the best among those -> smallest lambda -> simplest rule."""

    pool = [c for c in cands if c["valid"]]
    if not pool:
        return None
    top = max(c["mean_resolved_over_k"] for c in pool)
    pool = [c for c in pool if top - c["mean_resolved_over_k"] < tie]
    top_min = max(c["min_resolved_over_k"] for c in pool)
    pool = [c for c in pool if top_min - c["min_resolved_over_k"] < tie]
    return min(pool, key=lambda c: (c["lambda"], _rule_order(c["rule"])))


def display_order(cands):
    return sorted(cands, key=lambda c: (not c["valid"], -c["mean_resolved_over_k"],
                                        -c["min_resolved_over_k"], c["lambda"], _rule_order(c["rule"])))


def cmd_select(args) -> None:
    k_set = None
    if args.k_set:
        k_set = set()
        for token in args.k_set.split(","):
            token = token.strip()
            if token and token != "full":
                k_set.add(int(token))
    rows, env, meta = read_summary(args.summary)
    if k_set is not None and "full" in args.k_set:
        k_set.add(int(meta.get("tree_count", 0)))
    cands = candidate_table(rows, env, k_set, args.max_z, args.max_cliff)
    if not cands:
        raise SystemExit("no candidates found; check --summary and the target environment")
    secondary_notes = []
    tune_seeds = set(int(s) for s in meta.get("cache_seeds", {}).values())
    for spec in args.secondary or []:
        s_rows, s_env, s_meta = read_summary(spec)
        tune_seeds |= set(int(s) for s in s_meta.get("cache_seeds", {}).values())
        s_k = None
        if k_set is not None:
            s_k = {k for k in k_set if k <= int(s_meta.get("tree_count", 10 ** 9))}
            if "full" in (args.k_set or ""):
                s_k.add(int(s_meta.get("tree_count", 0)))
        s_cands = {(c["rule"], c["lambda"]): c for c in candidate_table(s_rows, s_env, s_k, args.max_z, args.max_cliff)}
        for cand in cands:
            other = s_cands.get((cand["rule"], cand["lambda"]))
            cand[f"secondary_valid[{spec}]"] = bool(other and other["valid"])
            cand[f"secondary_mean_resolved[{spec}]"] = other["mean_resolved_over_k"] if other else math.nan
            if not (other and other["valid"]):
                cand["valid"] = False
        secondary_notes.append(spec)
    ranked = display_order(cands)
    pick = pick_candidate(cands, args.tie)
    if pick is None:
        raise SystemExit("no candidate passes the validity filter; do not freeze, investigate first")

    print(f"target={args.summary} env={env} K={sorted(k_set) if k_set else 'all'}")
    print(f"{'rank':>4} {'rule':>10} {'lambda':>7} {'res_avgK':>9} {'res_minK':>9} {'tree_avgK':>9} "
          f"{'max_z':>6} {'cliff':>6} {'qinf':>6} valid")
    for i, c in enumerate(ranked[: args.show], start=1):
        print(f"{i:4d} {c['rule']:>10} {c['lambda']:7g} {c['mean_resolved_over_k']:9.3f} "
              f"{c['min_resolved_over_k']:9.3f} {c['tree_mean_resolved_over_k']:9.3f} "
              f"{c['max_z_vs_bound']:6.2f} {c['max_frac_cliff']:6.3f} {c['max_frac_q_inf']:6.3f} {c['valid']}")
    report = {
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "selection_rule": {
            "validity": f"in-distribution z_vs_bound <= {args.max_z} and frac_cliff <= {args.max_cliff} for every K",
            "objective": "mean resolved fraction averaged over the K grid",
            "ties": f"within {args.tie} of the best objective, then within {args.tie} of the best worst-K "
                    "resolution, then smallest lambda, then simplest rule",
        },
        "target_summary": args.summary,
        "target_env": env,
        "k_set": sorted(k_set) if k_set else None,
        "secondary_summaries": secondary_notes,
        "tune_seeds": sorted(tune_seeds),
        "pick": {"rule": pick["rule"], "lambda": ("inf" if math.isinf(pick["lambda"]) else pick["lambda"])},
        "ranking": [{k: (("inf" if isinstance(v, float) and math.isinf(v) else v)) for k, v in c.items()}
                    for c in ranked],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"PICK rule={pick['rule']} lambda={pick['lambda']:g}")
    print(f"RELATION_SELECTION_OK {out}")


def parse_final_seeds(text: str) -> dict:
    """``n5:isa=33001,n5:mix10=33004`` -> {"n5": {"isa": 33001, "mix10": 33004}}."""

    out: dict = {}
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        group_env, _, seed = token.partition("=")
        group, _, env = group_env.partition(":")
        if not (group and env and seed):
            raise SystemExit(f"bad --final-seeds entry {token!r}; expected nX:ENV=SEED")
        out.setdefault(group, {})[env] = int(seed)
    return out


def cmd_freeze(args) -> None:
    selection = None
    if args.selection:
        selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    rule = args.rule or (selection["pick"]["rule"] if selection else None)
    lam = args.lam if args.lam is not None else (selection["pick"]["lambda"] if selection else None)
    if rule is None or lam is None:
        raise SystemExit("give --selection or both --rule and --lambda")
    rule = canonical_rule(rule)
    lam_value = _float(lam)
    followed = bool(selection) and rule == canonical_rule(selection["pick"]["rule"]) and \
        lam_value == _float(selection["pick"]["lambda"])
    tune_seeds = set(int(s) for s in (selection or {}).get("tune_seeds", []))
    for token in (args.extra_tune_seeds or "").split(","):
        if token.strip():
            tune_seeds.add(int(token))
    final_seeds = parse_final_seeds(args.final_seeds)
    clash = sorted({s for g in final_seeds.values() for s in g.values()} & tune_seeds)
    if clash:
        raise SystemExit(f"final seeds {clash} were used for tuning")
    top_k = [t.strip() for t in args.top_k.split(",") if t.strip()]
    protocol = {
        "protocol_version": PROTOCOL_VERSION,
        "frozen_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "rule": rule,
        "lambda": "inf" if math.isinf(lam_value) else lam_value,
        "top_k": [t if t == "full" else int(t) for t in top_k],
        "alpha": float(args.alpha),
        "calibration_env": args.calibration_env,
        "calibration_cases": int(args.calibration_cases),
        "test_cases": int(args.test_cases),
        "reps": int(args.reps),
        "eval_seed": int(args.eval_seed),
        "margin_decimals": int(args.margin_decimals),
        # Comparators reported next to the frozen rule (not tuned): the released rule,
        # the unanimity rule (dominance check vs the tree baseline) and the tree baseline.
        "baselines": ["abstain", "unanimity", "tree"],
        "tune_seeds": sorted(tune_seeds),
        "final_seeds": final_seeds,
        "selection_rule_followed": followed,
        "selection": selection,
        "rationale": args.rationale,
        "code_sha256": {"/".join(Path(k).parts[-2:]): v for k, v in
                        sha256_of_files([REPO_ROOT / f for f in PROTOCOL_CODE_FILES]).items()},
    }
    out = Path(args.out)
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists; a frozen protocol is not overwritten (use --force to replace it)")
        backup = out.with_name(out.stem + "." + _dt.datetime.now().strftime("%Y%m%d%H%M%S") + ".bak.json")
        shutil.copy2(out, backup)
        print(f"previous protocol kept as {backup}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if not followed:
        print("NOTE: the frozen (rule, lambda) differs from the rule-based pick; the protocol records this.")
    print(f"FROZEN rule={rule} lambda={protocol['lambda']} K={protocol['top_k']} cal={args.calibration_env}")
    print(f"RELATION_PROTOCOL_FROZEN {out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("select", help="rank (rule, lambda) by the pre-declared rule")
    s.add_argument("--summary", required=True, help="variant-eval output DIR[:ENV] (target, in-distribution)")
    s.add_argument("--secondary", action="append", help="further DIR[:ENV] that must also pass validity")
    s.add_argument("--k-set", default=None, help="K values to average over (default: all in the file)")
    s.add_argument("--max-z", type=float, default=2.5)
    s.add_argument("--max-cliff", type=float, default=0.02)
    s.add_argument("--tie", type=float, default=0.005)
    s.add_argument("--show", type=int, default=15)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_select)

    f = sub.add_parser("freeze", help="write the frozen protocol JSON")
    f.add_argument("--selection", default=None)
    f.add_argument("--rule", default=None)
    f.add_argument("--lambda", dest="lam", default=None)
    f.add_argument("--top-k", default="2,5,10,20,50,full")
    f.add_argument("--alpha", type=float, default=0.10)
    f.add_argument("--calibration-env", default="mix10")
    f.add_argument("--calibration-cases", type=int, default=200)
    f.add_argument("--test-cases", type=int, default=400)
    f.add_argument("--reps", type=int, default=200)
    f.add_argument("--eval-seed", type=int, default=20261101)
    f.add_argument("--margin-decimals", type=int, default=9)
    f.add_argument("--extra-tune-seeds", default="")
    f.add_argument("--final-seeds", required=True, help="e.g. n5:isa=33001,n5:mix10=33004")
    f.add_argument("--rationale", required=True)
    f.add_argument("--force", action="store_true")
    f.add_argument("--out", default="protocol/relation_final_protocol.json")
    f.set_defaults(func=cmd_freeze)
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
