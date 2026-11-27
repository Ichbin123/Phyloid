#!/usr/bin/env python3
"""Apply the frozen relation rule to real samples with search-based candidate pools (n >= 6).

The pool counterpart of apply_relation_to_real.py, which scores the exact tree space.  Each real G goes
through the same path as the calibration cases of build_pool_cache.py:

1. Read the calibration caches (--cal NAME=pool_cache.npz).  They must agree on n, m, the pool settings
   and the likelihood settings, and the scoring code must match the code that built them.
2. For every K: calibration score R of each cache case, split-conformal quantile per cache, deployed
   threshold q = max over caches.  K = full uses each case's whole pool; a pool smaller than K stays as it is.
3. For each real G: run make_pool with the settings recorded in the caches (never with new ones), score the
   pool with build_pool_structure / pool_components, and store the result in <out-dir>/scores/ (resumable).
4. Margins of the top-K trees under the rule, assert sign(M) where |M| > q, coherence projection.

Outputs: thresholds.csv, summary.csv, relations.csv, run.json.  relations.csv has the columns of
apply_relation_to_real.py, so the revision scripts can read it; K = full is written as top_k = 1000000 so
that "top_k.max()" still means the full pool, and pool_size gives the real size.

The guarantee holds only if a real sample is exchangeable with a declared simulator, which no script can
check.  Pool validity needs the same pool rule for calibration and target, so the SCITE rates, chain length,
neighbors and limits come from the caches and cannot be changed here.  Only --scite-bin may differ.

  python scripts/tapestri_to_G.py --source miles --input data/raw/scDNA_myeloid/data/final_NGTs.rds \
      --n 8 --allow-larger --m 300 --seed 2027 --out-dir data/tapestri/miles_n8_m300
  python scripts/apply_pool_to_real.py --real data/tapestri/miles_n8_m300 \
      --cal b10=results/relation_conformal/pool/real_n8_m300_mix10_b10/pool_cache.npz \
      --cal b20=results/relation_conformal/pool/real_n8_m300_mix10_b20/pool_cache.npz \
      --workers 7 --out-dir results/relation_conformal/real/C_miles_n8_m300
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import datetime as _dt
import hashlib
import importlib.util
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from phyloid.calibration import conformal_quantile
from phyloid.likelihood import LikelihoodConfig
from phyloid.relation_conformal import coherent_relation_state
from phyloid.relation_evidence_cache import ancestor_tensor, build_pool_structure, engine_agreement, pool_components, prefix_evidence
from phyloid.relation_variants import canonical_rule, pool_margin, state_at_threshold, wrong_signed_score

FROZEN = {"rule": "floor4", "lambda": 6.0, "top_k": "2,5,10,20,50,full", "alpha": 0.10, "margin_decimals": 9}
FULL = 1_000_000
POOL_KEYS = ("loops", "every", "fp", "fn", "neighbors", "max_pool", "models", "max_event_configs")
_BUILDER = None


def builder():
    """The module scripts/build_pool_cache.py, so that real samples use the very same make_pool."""
    global _BUILDER
    if _BUILDER is None:
        spec = importlib.util.spec_from_file_location("build_pool_cache", REPO_ROOT / "scripts" / "build_pool_cache.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _BUILDER = mod
    return _BUILDER


def load_cal(specs):
    caches, manifests = {}, {}
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"--cal expects NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        if name in caches:
            raise SystemExit(f"duplicate calibration name {name!r}")
        with np.load(path, allow_pickle=False) as z:
            caches[name] = {k: z[k] for k in z.files}
        manifests[name] = json.loads(str(caches[name]["manifest_json"]))
    first = next(iter(caches))
    ref = manifests[first]
    for name, man in manifests.items():
        for key in ("n", "m"):
            if man["simulation_args"][key] != ref["simulation_args"][key]:
                raise SystemExit(f"cache {name!r} differs in {key}")
        if man["likelihood_config"] != ref["likelihood_config"]:
            raise SystemExit(f"cache {name!r} was scored with a different likelihood_config")
        for key in POOL_KEYS:
            if man["pool"][key] != ref["pool"][key]:
                raise SystemExit(f"cache {name!r} differs in pool setting {key}: {man['pool'][key]} vs {ref['pool'][key]}")
    return caches, manifests


def code_mismatch(manifests):
    bad = set()
    for man in manifests.values():
        for f, h in man.get("code_sha256", {}).items():
            p = REPO_ROOT / f
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
                bad.add(f)
    return sorted(bad)


def case_slice(cache, c):
    a, b = int(cache["offsets"][c]), int(cache["offsets"][c + 1])
    return cache["trees"][a:b].astype(np.int64), cache["ll_null"][a:b], cache["ll_event"][a:b]


def ancestors(trees):
    return ancestor_tensor(np.asarray(trees, dtype=np.int64))


def k_size(k, size):
    return size if k == FULL else min(int(k), size)


def margins_at(pe, k, size, rule, decimals):
    j = k_size(k, size)
    return pool_margin(pe.cum_plus[j - 1], pe.cum_minus[j - 1], pe.sorted_scores[j - 1], rule, decimals)


def thresholds(caches, ks, lam, rule, alpha, decimals):
    rows, q_by_k = [], {}
    per = {name: {k: [] for k in ks} for name in caches}
    fit = {}
    for name, cache in caches.items():
        truth = ancestors(cache["truth"])
        fit[name] = []
        for c in range(len(cache["truth"])):
            trees, ln, le = case_slice(cache, c)
            s = np.maximum(ln, le - lam)
            pe = prefix_evidence(s, ancestors(trees))
            for k in ks:
                M, E = margins_at(pe, k, len(s), rule, decimals)
                per[name][k].append(wrong_signed_score(M, E, truth[c]))
            fit[name].append(float(pe.sorted_scores[0]) / max(1, int(np.sum(cache["G"][c] >= 0))))
    for k in ks:
        qs = {}
        for name in caches:
            R = np.asarray(per[name][k])
            qs[name] = conformal_quantile(R, alpha)
            rows.append({"calibration": name, "top_k": k, "cases": len(R), "q": qs[name],
                         "frac_R_at_lambda": float(np.mean(np.isclose(R, lam))), "q_at_or_above_lambda": bool(qs[name] >= lam)})
        q_by_k[k] = max(qs.values())
        rows.append({"calibration": "DEPLOYED=max", "top_k": k, "cases": "", "q": q_by_k[k], "frac_R_at_lambda": "",
                     "q_at_or_above_lambda": bool(q_by_k[k] >= lam)})
    return q_by_k, rows, {k: np.asarray(v) for k, v in fit.items()}


def sample_seed(sample: str) -> int:
    """Depends only on the sample name, so a re-run gives the same pool."""
    return int(hashlib.sha256(sample.encode()).hexdigest()[:7], 16)


def score_real(sample, G, opts):
    pool, scite_sec, distinct = builder().make_pool(G, opts, sample_seed(sample))
    cfg = LikelihoodConfig(max_event_configs=opts["max_event_configs"])
    t0 = time.time()
    structure = build_pool_structure(pool, models=tuple(opts["models"]), config=cfg)
    ln, le = pool_components(G, structure, cfg)
    return sample, {"trees": np.stack(pool).astype(np.int16), "ll_null": ln, "ll_event": le,
                    "scite_seconds": scite_sec, "score_seconds": time.time() - t0, "scite_distinct": distinct}


def verify(cache, opts):
    """Case 0 of the first cache: its stored pool, re-scored here, must reproduce the stored values."""
    trees, ln, le = case_slice(cache, 0)
    cfg = LikelihoodConfig(max_event_configs=opts["max_event_configs"])
    structure = build_pool_structure(list(trees), models=tuple(opts["models"]), config=cfg)
    a, b = pool_components(np.asarray(cache["G"][0], dtype=np.int8), structure, cfg)
    n, e = engine_agreement(a, ln), engine_agreement(b, le)
    return {"null": n, "event": e, "ok": bool(n["ok"] and e["ok"])}


def real_files(items):
    out = []
    for item in items:
        p = Path(item)
        out.extend(sorted(p.glob("*.npz")) if p.is_dir() else [p])
    if not out:
        raise SystemExit("no real .npz files found")
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real", nargs="+", required=True, help=".npz files or directories holding them")
    p.add_argument("--cal", action="append", required=True, metavar="NAME=PATH", help="pool_cache.npz; repeat for several environments")
    p.add_argument("--rule", default=FROZEN["rule"])
    p.add_argument("--lambda", dest="lam", type=float, default=FROZEN["lambda"])
    p.add_argument("--top-k", default=FROZEN["top_k"])
    p.add_argument("--alpha", type=float, default=FROZEN["alpha"])
    p.add_argument("--margin-decimals", type=int, default=FROZEN["margin_decimals"])
    p.add_argument("--scite-bin", default=None, help="default: the path recorded in the caches")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--allow-code-mismatch", action="store_true")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    out = Path(a.out_dir)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    rule, lam, alpha, decimals = canonical_rule(a.rule), float(a.lam), float(a.alpha), int(a.margin_decimals)
    ks = sorted({FULL if t.strip() == "full" else int(t) for t in a.top_k.split(",") if t.strip()})

    caches, manifests = load_cal(a.cal)
    first = next(iter(caches))
    sim, opts = manifests[first]["simulation_args"], dict(manifests[first]["pool"])
    if a.scite_bin:
        opts["scite_bin"] = a.scite_bin
    n, m = int(sim["n"]), int(sim["m"])

    bad = code_mismatch(manifests)
    if bad:
        msg = f"code differs from the code that built the caches: {bad}"
        if not a.allow_code_mismatch:
            raise SystemExit("CODE_MISMATCH " + msg + " (use --allow-code-mismatch to override)")
        print("WARNING " + msg, flush=True)

    real = []
    for f in real_files(a.real):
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
    q_by_k, thr_rows, fit = thresholds(caches, ks, lam, rule, alpha, decimals)
    print("calibration: " + " ".join(f"K={'full' if k == FULL else k}:q={q_by_k[k]:.4g}" for k in ks) + f" ({time.time() - t0:.1f}s)", flush=True)
    for k in ks:
        if q_by_k[k] >= lam:
            print(f"NOTE K={'full' if k == FULL else k}: q >= lambda, so no assertion at the event penalty can be made", flush=True)

    check = verify(caches[first], opts)
    print(f"verify: stored pool of case 0 re-scored, max|diff| null={check['null']['max_abs_diff']:.2e} "
          f"event={check['event']['max_abs_diff']:.2e} -> {'OK' if check['ok'] else 'MISMATCH'}", flush=True)
    if not check["ok"]:
        raise SystemExit("VERIFY_MISMATCH: the scoring path does not reproduce the cache")

    def path_of(sample):
        return out / "scores" / f"{sample}.npz"

    def save(sample, res):
        tmp = out / "scores" / f"{sample}.tmp.npz"
        np.savez(tmp, **res)
        tmp.replace(path_of(sample))
        print(f"scored {sample}: pool {len(res['ll_null'])} trees, {res['score_seconds']:.1f}s", flush=True)

    todo = [r for r in real if not path_of(r["sample"]).exists()]
    print(f"real cases: {len(real)} ({len(todo)} to score, workers={a.workers})", flush=True)
    if a.workers <= 1 or len(todo) <= 1:
        for r in todo:
            save(*score_real(r["sample"], r["G"], opts))
    elif todo:
        with ProcessPoolExecutor(max_workers=min(a.workers, len(todo))) as ex:
            futs = [ex.submit(score_real, r["sample"], r["G"], opts) for r in todo]
            for fut in as_completed(futs):
                save(*fut.result())

    summary, relations = [], []
    off = ~np.eye(n, dtype=bool)
    for r in real:
        with np.load(path_of(r["sample"])) as d:
            trees, ln, le = d["trees"].astype(np.int64), d["ll_null"], d["ll_event"]
        s = np.maximum(ln, le - lam)
        pe = prefix_evidence(s, ancestors(trees))
        names = r["mutations"]
        best = trees[pe.order[0]]
        edges = "; ".join(f"{'ROOT' if int(best[c]) == n else names[int(best[c])]} -> {names[c]}" for c in range(n))
        per_entry = float(pe.sorted_scores[0]) / max(1, int(np.sum(r["G"] >= 0)))
        fits = {f"fit_pct_{name}": float(np.mean(v <= per_entry)) for name, v in fit.items()}
        for k in ks:
            M, E = margins_at(pe, k, len(s), rule, decimals)
            q = q_by_k[k]
            raw = state_at_threshold(M, E, q)
            state = coherent_relation_state(raw, M) if math.isfinite(q) else raw
            asserted = (state != 0) & off
            am = np.abs(np.nan_to_num(M, posinf=0.0, neginf=0.0))
            at = asserted & np.isclose(am, lam, atol=1e-6)
            above = asserted & (am > lam + 1e-6)
            summary.append({"sample": r["sample"], "top_k": k, "pool_size": len(s), "q": q,
                            "resolved_fraction": float(asserted.sum() / off.sum()),
                            "ancestral_assertions": int(((state == 1) & off).sum()),
                            "non_ancestral_assertions": int(((state == -1) & off).sum()),
                            "at_lambda": int(at.sum()), "above_lambda": int(above.sum()),
                            "below_lambda": int((asserted & ~at & ~above).sum()), "best_tree": edges,
                            "best_score": float(pe.sorted_scores[0]), "missing": round(r["missing"], 4), **fits})
            for i in range(n):
                for j in range(n):
                    if i != j:
                        relations.append({"sample": r["sample"], "top_k": k, "i": names[i], "j": names[j],
                                          "assertion": {1: "i ancestral to j", -1: "i not ancestral to j", 0: "abstain"}[int(state[i, j])],
                                          "state": int(state[i, j]), "raw_state": int(raw[i, j]),
                                          "margin": None if not E[i, j] else float(M[i, j]), "eligible": bool(E[i, j]),
                                          "q": q, "pool_size": k_size(k, len(s))})
    write_csv(out / "thresholds.csv", thr_rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "relations.csv", relations)
    (out / "run.json").write_text(json.dumps({
        "created": _dt.datetime.now().isoformat(timespec="seconds"), "command": " ".join([Path(sys.executable).name] + sys.argv),
        "settings": {"rule": rule, "lambda": lam, "alpha": alpha, "margin_decimals": decimals, "top_k": ks, "full_code": FULL},
        "pool": opts, "deployed_threshold": {str(k): v for k, v in q_by_k.items()}, "verify": check,
        "calibration_caches": {k: v["simulation_args"] for k, v in manifests.items()},
        "real_cases": [{key: r[key] for key in ("sample", "file", "mutations", "missing")} for r in real],
        "notes": ["Deployed q = max over calibration caches.", "Post hoc application of the frozen rule to search-based pools.",
                  "Validity requires each real sample to be exchangeable with a declared simulator."]}, indent=2, default=float))
    for row in summary:
        if row["top_k"] == ks[-1]:
            print(f"{row['sample']:>14}  pool={row['pool_size']}  q={row['q']:.3g}  resolved={row['resolved_fraction']:.2f}  "
                  f"anc={row['ancestral_assertions']} non-anc={row['non_ancestral_assertions']}", flush=True)
    print(f"RELATION_POOL_REAL_OK {out}", flush=True)


if __name__ == "__main__":
    main()
