#!/usr/bin/env python3
"""Apply the frozen relation-conformal procedure to real genotype matrices.

Steps (the same code paths as build_relation_evidence_cache.py and relation_variant_eval.py):

1. Read one or more lambda-free calibration caches (``--cal NAME=PATH``).  They must share
   the tree enumeration, the likelihood configuration and the scored model families.
2. For every K: calibration score R of every cache case at (lambda, rule, K), split-conformal
   quantile per cache, deployed threshold q = max over caches (one guarantee per declared
   environment, as in the paper's multi-environment calibration).
3. Score each real G over the exact tree space with ``pool_components`` (resumable: scores
   are stored in ``<out-dir>/scores/``).
4. Margins of the top-K pool under the rule, assert sign(M) where |M| > q, coherence
   projection.  Output per sample and K.

Real cases must match the caches in n and m (margins are log-likelihood differences and
grow with m); the script refuses a mismatch.  The guarantee holds only if the real case is
exchangeable with the declared simulator, which no script can check.

Input files are .npz with G (cells x mutations, int8: 1 mutated, 0 wild type, -1 missing),
mutations and sample, as written by scripts/tapestri_to_G.py.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import datetime as _dt
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from phyloid.calibration import conformal_quantile
from phyloid.likelihood import LikelihoodConfig
from phyloid.relation_conformal import coherent_relation_state
from phyloid.relation_evidence_cache import (
    ancestor_tensor,
    build_pool_structure,
    engine_agreement,
    load_cache,
    pool_components,
    prefix_evidence,
    scores_at_lambda,
    sha256_of_files,
    truth_tree_indices,
)
from phyloid.relation_variants import canonical_rule, pool_margin, state_at_threshold, wrong_signed_score

FROZEN = {"rule": "floor4", "lambda": 6.0, "top_k": "2,5,10,20,50,full", "alpha": 0.10, "margin_decimals": 9}
CACHE_CONTENT_FILES = (
    "phyloid/relation_evidence_cache.py",
    "phyloid/likelihood.py",
    "phyloid/evolution.py",
    "phyloid/trees.py",
    "amortclone/simulate.py",
    "amortclone/arborescence.py",
)
HASHED_FILES = CACHE_CONTENT_FILES + (
    "phyloid/relation_variants.py",
    "phyloid/relation_conformal.py",
    "phyloid/calibration.py",
    "scripts/apply_relation_to_real.py",
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real", nargs="+", required=True, help=".npz files or directories holding them")
    p.add_argument("--cal", action="append", required=True, metavar="NAME=PATH",
                   help="calibration cache; repeat for several declared environments (q = max)")
    p.add_argument("--protocol", default=None, help="frozen protocol JSON: takes rule, lambda, K, alpha, rounding")
    p.add_argument("--rule", default=None, help=f"default {FROZEN['rule']}")
    p.add_argument("--lambda", dest="lam", default=None, help=f"default {FROZEN['lambda']:g}; 'inf' allowed")
    p.add_argument("--top-k", default=None, help=f"default {FROZEN['top_k']}")
    p.add_argument("--alpha", type=float, default=None, help=f"default {FROZEN['alpha']}")
    p.add_argument("--margin-decimals", type=int, default=None, help=f"default {FROZEN['margin_decimals']}")
    p.add_argument("--calibration-cases", type=int, default=0,
                   help="use the first N cases of each cache (0 = all)")
    p.add_argument("--verify", type=int, default=1,
                   help="re-score this many cases of the first cache through the real-data path and "
                        "compare with the stored values (0 disables)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--engine", choices=("batched", "reference"), default="batched")
    p.add_argument("--allow-code-mismatch", action="store_true")
    p.add_argument("--out-dir", required=True)
    return p


def _float(value) -> float:
    text = str(value).strip().lower()
    return math.inf if text in ("inf", "infinity") else float(text)


def relative_hashes(raw: dict) -> dict:
    return {"/".join(Path(k).parts[-2:]): v for k, v in raw.items()}


def settings(args) -> dict:
    if args.protocol:
        given = [n for n in ("rule", "lam", "top_k", "alpha", "margin_decimals") if getattr(args, n) is not None]
        if given:
            raise SystemExit(f"--protocol fixes {given}; do not pass them on the command line")
        proto = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
        return {"rule": proto["rule"], "lambda": _float(proto["lambda"]),
                "top_k": ",".join(str(k) for k in proto["top_k"]), "alpha": float(proto["alpha"]),
                "margin_decimals": int(proto.get("margin_decimals", 9)), "source": str(args.protocol)}
    return {"rule": args.rule or FROZEN["rule"],
            "lambda": _float(args.lam) if args.lam is not None else FROZEN["lambda"],
            "top_k": args.top_k or FROZEN["top_k"],
            "alpha": args.alpha if args.alpha is not None else FROZEN["alpha"],
            "margin_decimals": args.margin_decimals if args.margin_decimals is not None else FROZEN["margin_decimals"],
            "source": "command line / defaults (frozen values)"}


def load_caches(specs):
    caches, manifests = {}, {}
    for spec in specs:
        name, path = spec.split("=", 1) if "=" in spec else (Path(spec).parent.name, spec)
        if name in caches:
            raise SystemExit(f"duplicate calibration name {name!r}")
        caches[name] = load_cache(path)
        manifests[name] = json.loads(str(caches[name]["manifest_json"]))
        manifests[name]["path"] = str(path)
    first = next(iter(caches))
    ref = manifests[first]
    for name, cache in caches.items():
        man = manifests[name]
        if not np.array_equal(cache["trees"], caches[first]["trees"]):
            raise SystemExit(f"cache {name!r} uses a different tree enumeration")
        if man["likelihood_config"] != ref["likelihood_config"]:
            raise SystemExit(f"cache {name!r} was scored with a different likelihood_config")
        for key in ("n", "m", "models"):
            if man["simulation_args"][key] != ref["simulation_args"][key]:
                raise SystemExit(f"cache {name!r} differs in {key}: {man['simulation_args'][key]} "
                                 f"vs {ref['simulation_args'][key]}")
    return caches, manifests


def calibration_thresholds(caches, ks, lam, rule, alpha, decimals, n_cal, anc):
    rows, q_by_k = [], {}
    for k in ks:
        qs = {}
        for name, cache in caches.items():
            truth_idx = truth_tree_indices(cache["trees"], cache["truth"])
            if np.any(truth_idx < 0):
                raise SystemExit(f"cache {name!r}: some truths are missing from the tree enumeration")
            scores = scores_at_lambda(cache["ll_null"], cache["ll_event"], lam)
            use = range(len(truth_idx)) if n_cal <= 0 else range(min(n_cal, len(truth_idx)))
            R = []
            for c in use:
                pe = prefix_evidence(scores[c], anc)
                margin, eligible = pool_margin(pe.cum_plus[k - 1], pe.cum_minus[k - 1],
                                               pe.sorted_scores[k - 1], rule, decimals)
                R.append(wrong_signed_score(margin, eligible, anc[truth_idx[c]]))
            R = np.asarray(R)
            q = conformal_quantile(R, alpha)
            qs[name] = q
            rows.append({"calibration": name, "top_k": k, "cases": len(R), "q": q,
                         "frac_R_at_lambda": float(np.mean(np.isclose(R, lam))) if math.isfinite(lam) else 0.0,
                         "q_at_or_above_lambda": bool(q >= lam)})
        q_by_k[k] = max(qs.values())
        rows.append({"calibration": "DEPLOYED=max", "top_k": k, "cases": "", "q": q_by_k[k],
                     "frac_R_at_lambda": "", "q_at_or_above_lambda": bool(q_by_k[k] >= lam)})
    return q_by_k, rows


_WORKER: dict = {}


def _init_worker(structure, cfg_dict, engine):
    _WORKER.update(structure=structure, cfg=LikelihoodConfig(**cfg_dict), engine=engine)


def _score(name, G):
    t0 = time.time()
    ll_null, ll_event = pool_components(G, _WORKER["structure"], _WORKER["cfg"], engine=_WORKER["engine"])
    return name, ll_null, ll_event, time.time() - t0


def real_files(items):
    out = []
    for item in items:
        p = Path(item)
        out.extend(sorted(p.glob("*.npz")) if p.is_dir() else [p])
    if not out:
        raise SystemExit("no real .npz files found")
    return out


def main() -> None:
    args = build_parser().parse_args()
    out = Path(args.out_dir)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    s = settings(args)
    rule, lam, alpha = canonical_rule(s["rule"]), float(s["lambda"]), float(s["alpha"])
    decimals = None if int(s["margin_decimals"]) < 0 else int(s["margin_decimals"])

    caches, manifests = load_caches(args.cal)
    first = next(iter(caches))
    trees = caches[first]["trees"]
    sim = manifests[first]["simulation_args"]
    n, m, models = int(sim["n"]), int(sim["m"]), tuple(sim["models"])
    T = len(trees)
    ks = sorted({T if t.strip() == "full" else int(t) for t in str(s["top_k"]).split(",") if t.strip()})
    if ks[0] < 1 or ks[-1] > T:
        raise SystemExit(f"top-k must lie in [1, {T}]")

    cfg = LikelihoodConfig()
    current_cfg = json.loads(json.dumps({k: v for k, v in asdict(cfg).items() if k != "event_penalty"}))
    if current_cfg != manifests[first]["likelihood_config"]:
        raise SystemExit("LikelihoodConfig() in this checkout differs from the caches' likelihood_config")
    now = relative_hashes(sha256_of_files([REPO_ROOT / f for f in HASHED_FILES]))
    mismatch = sorted({f for name in caches for f in CACHE_CONTENT_FILES
                       if relative_hashes(manifests[name].get("code_sha256", {})).get(f) != now.get(f)})
    if mismatch:
        msg = f"scoring code differs from the code that built the caches: {mismatch}"
        if not args.allow_code_mismatch:
            raise SystemExit("CODE_MISMATCH " + msg + " (use --allow-code-mismatch to override)")
        print("WARNING " + msg, flush=True)

    # real cases: shape and coding checks before any expensive work
    real = []
    for f in real_files(args.real):
        with np.load(f, allow_pickle=False) as d:
            G = np.asarray(d["G"], dtype=np.int8)
            names = [str(x) for x in d["mutations"]] if "mutations" in d.files else [f"mut{i}" for i in range(G.shape[1])]
            sample = str(d["sample"]) if "sample" in d.files else f.stem
        if G.shape != (m, n):
            raise SystemExit(f"{f}: G has shape {G.shape}; the caches need (m, n) = ({m}, {n})")
        if not set(np.unique(G).tolist()) <= {-1, 0, 1}:
            raise SystemExit(f"{f}: G must be coded 1 / 0 / -1")
        miss = float(np.mean(G == -1))
        if abs(miss - float(sim["missing"])) > 0.02:
            print(f"WARNING {sample}: missing rate {miss:.3f} vs simulated {sim['missing']}", flush=True)
        real.append({"sample": sample, "G": G, "mutations": names, "file": str(f), "missing": miss})
    if len({r["sample"] for r in real}) != len(real):
        raise SystemExit("duplicate sample names among the real cases")

    t0 = time.time()
    anc = ancestor_tensor(trees)
    q_by_k, thr_rows = calibration_thresholds(caches, ks, lam, rule, alpha, decimals, args.calibration_cases, anc)
    print(f"calibration: rule={rule} lambda={lam:g} alpha={alpha} "
          + " ".join(f"K={k}:q={q_by_k[k]:.4g}" for k in ks) + f" ({time.time() - t0:.1f}s)", flush=True)

    t0 = time.time()
    structure = build_pool_structure(list(trees), models=models, config=cfg)
    print(f"pool structure: trees={structure.tree_count} unique_clone_matrices="
          f"{structure.unique_clone_count} ({time.time() - t0:.1f}s)", flush=True)

    verify = None
    if args.verify > 0:
        _init_worker(structure, asdict(cfg), args.engine)
        a_null, a_event, b_null, b_event = [], [], [], []
        for c in range(min(args.verify, len(caches[first]["G"]))):
            _, ln, le, sec = _score(f"verify{c}", caches[first]["G"][c])
            a_null.append(ln); a_event.append(le)
            b_null.append(caches[first]["ll_null"][c]); b_event.append(caches[first]["ll_event"][c])
        verify = {"null": engine_agreement(np.ravel(a_null), np.ravel(b_null)),
                  "event": engine_agreement(np.ravel(a_event), np.ravel(b_event)), "cases": len(a_null)}
        ok = verify["null"]["ok"] and verify["event"]["ok"]
        print(f"verify: re-scored {len(a_null)} cache case(s): max|diff| null="
              f"{verify['null']['max_abs_diff']:.2e} event={verify['event']['max_abs_diff']:.2e} "
              f"-> {'OK' if ok else 'MISMATCH'}", flush=True)
        if not ok:
            raise SystemExit("VERIFY_MISMATCH: the real-data scoring path does not reproduce the cache")

    todo = [r for r in real if not (out / "scores" / f"{r['sample']}.npz").exists()]
    print(f"real cases: {len(real)} ({len(todo)} to score, workers={args.workers})", flush=True)

    def save(name, ll_null, ll_event, sec):
        tmp = out / "scores" / f"{name}.tmp.npz"
        np.savez(tmp, ll_null=ll_null, ll_event=ll_event, seconds=np.asarray(sec))
        tmp.replace(out / "scores" / f"{name}.npz")
        print(f"scored {name} in {sec:.1f}s", flush=True)

    if todo:
        if args.workers <= 1 or len(todo) == 1:
            _init_worker(structure, asdict(cfg), args.engine)
            for r in todo:
                save(*_score(r["sample"], r["G"]))
        else:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(todo)), initializer=_init_worker,
                                     initargs=(structure, asdict(cfg), args.engine)) as pool:
                futures = [pool.submit(_score, r["sample"], r["G"]) for r in todo]
                for fut in as_completed(futures):
                    save(*fut.result())

    summary_rows, relation_rows = [], []
    for r in real:
        with np.load(out / "scores" / f"{r['sample']}.npz") as d:
            scores = scores_at_lambda(d["ll_null"], d["ll_event"], lam)
        pe = prefix_evidence(scores, anc)
        names = r["mutations"]
        best = trees[pe.order[0]]
        best_edges = "; ".join(f"{'ROOT' if int(best[c]) == n else names[int(best[c])]} -> {names[c]}" for c in range(n))
        for k in ks:
            margin, eligible = pool_margin(pe.cum_plus[k - 1], pe.cum_minus[k - 1], pe.sorted_scores[k - 1],
                                           rule, decimals)
            q = q_by_k[k]
            raw = state_at_threshold(margin, eligible, q)
            state = coherent_relation_state(raw, margin) if math.isfinite(q) else raw
            off = ~np.eye(n, dtype=bool)
            summary_rows.append({
                "sample": r["sample"], "top_k": k, "q": q, "resolved_fraction": float(np.mean(state[off] != 0)),
                "ancestral_assertions": int(np.sum((state == 1) & off)),
                "non_ancestral_assertions": int(np.sum((state == -1) & off)),
                "best_tree": best_edges, "best_score": float(pe.sorted_scores[0]),
                "missing": round(r["missing"], 4),
            })
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    relation_rows.append({
                        "sample": r["sample"], "top_k": k, "i": names[i], "j": names[j],
                        "assertion": {1: "i ancestral to j", -1: "i not ancestral to j", 0: "abstain"}[int(state[i, j])],
                        "state": int(state[i, j]), "raw_state": int(raw[i, j]),
                        "margin": None if not eligible[i, j] else float(margin[i, j]),
                        "eligible": bool(eligible[i, j]), "q": q,
                    })

    def write(path, rows):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    write(out / "thresholds.csv", thr_rows)
    write(out / "summary.csv", summary_rows)
    write(out / "relations.csv", relation_rows)
    run = {
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.executable).name] + sys.argv),
        "settings": {**s, "rule": rule, "lambda": "inf" if math.isinf(lam) else lam, "top_k": ks},
        "calibration_caches": {k: {"path": v["path"], "simulation_args": v["simulation_args"]}
                               for k, v in manifests.items()},
        "deployed_threshold": {str(k): q for k, q in q_by_k.items()},
        "real_cases": [{key: r[key] for key in ("sample", "file", "mutations", "missing")} for r in real],
        "verify": verify,
        "code_sha256": now,
        "notes": [
            "Deployed q = max over calibration caches of the split-conformal quantile at alpha.",
            "Familywise validity requires the real case to be exchangeable with each declared simulator.",
            "This is a post hoc application of the frozen rule, not part of the confirmatory protocol.",
        ],
    }
    (out / "run.json").write_text(json.dumps(run, indent=2, default=float))

    for row in summary_rows:
        if row["top_k"] == ks[-1]:
            print(f"{row['sample']:>14}  K={row['top_k']}  q={row['q']:.3g}  resolved={row['resolved_fraction']:.2f}  "
                  f"anc={row['ancestral_assertions']} non-anc={row['non_ancestral_assertions']}", flush=True)
    print(f"RELATION_REAL_OK {out}", flush=True)


if __name__ == "__main__":
    main()
