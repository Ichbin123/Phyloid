#!/usr/bin/env python3
"""Candidate-pool evidence cache for mutation counts beyond exhaustive enumeration.

For n >= 6 the tree space cannot be scored exhaustively.  Theorem 1 holds for
any candidate pool computed from G alone, so this script builds, for every
simulated case, a truth-free pool and scores it with the frozen scorer:

1. simulate cases with the frozen ``simulate_all`` of
   ``scripts/build_relation_evidence_cache.py`` (same simulator and seeds logic);
2. run SCITE on G (missing entries coded 3) and take the distinct trees among its
   MAP tree and posterior samples; optionally add every single-reattachment
   neighbour of the MAP tree (``--map-neighbors``); optionally keep only the
   ``--max-pool`` most frequently sampled trees (MAP always kept);
3. score each pool tree with ``build_pool_structure`` / ``pool_components``
   (lambda-free LL_null and LL_event, as in the exhaustive caches).

The truth is never added to a pool; whether it is present is recorded only for
reporting.  Evaluate with ``scripts/relation_pool_eval.py``.

Note: ``LikelihoodConfig.max_event_configs`` (128) subsamples single-event
configurations of a tree when it has more than 127; this happens for recurrent
gains at n >= 12.  Scoring stays deterministic and truth-free (validity is
unaffected), but twin competitors may be missed; raise it with
``--max-event-configs`` if run time allows.

Example (n = 8, one setting of the scale experiment):
  python scripts/build_pool_cache.py --n 8 --m 100 --cases 600 --environment mixture --event-prob 0.10 \
      --seed 37008 --scite-bin third_party/SCITE/scite --scite-loops 20000 --sample-every 20 --map-neighbors \
      --workers 7 --out-dir results/relation_conformal/pool/n8_m100_mix10
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import platform
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import scipy

from phyloid.likelihood import LikelihoodConfig
from phyloid.paper_utils import portable_command, portable_path, run_scite
from phyloid.relation_evidence_cache import build_pool_structure, pool_components
from phyloid.trees import reattachment_neighbors, tree_key

POOL_FORMAT_VERSION = "relation_pool_cache_v1"
SCORING_FILES = ["phyloid/relation_evidence_cache.py", "phyloid/likelihood.py", "phyloid/evolution.py",
                 "phyloid/trees.py", "amortclone/simulate.py", "amortclone/arborescence.py",
                 "scripts/build_relation_evidence_cache.py", "scripts/build_pool_cache.py", "phyloid/paper_utils.py"]


def frozen_builder():
    spec = importlib.util.spec_from_file_location("frozen_cache_builder",
                                                  REPO_ROOT / "scripts" / "build_relation_evidence_cache.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_pool(G, opts, seed):
    res = run_scite(G, binary=opts["scite_bin"], loops=opts["loops"], sample_every=opts["every"],
                    fp=opts["fp"], fn=opts["fn"], seed=seed)
    counts = Counter(tree_key(s) for s in res["samples"])
    map_key = tree_key(res["map_parent"])
    keys = [map_key] + [k for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if k != map_key]
    if opts["max_pool"] > 0:
        keys = keys[: opts["max_pool"]]
    pool = dict.fromkeys(keys)
    if opts["neighbors"]:
        for nb in reattachment_neighbors(np.asarray(map_key)):
            pool.setdefault(tree_key(nb))
    return [np.asarray(k, dtype=np.int64) for k in pool], res["runtime"], len(counts)


def score_case(index, G, truth, opts):
    pool, scite_sec, distinct = make_pool(G, opts, opts["seed"] + index)
    cfg = LikelihoodConfig(max_event_configs=opts["max_event_configs"])
    t0 = time.time()
    structure = build_pool_structure(pool, models=opts["models"], config=cfg)
    ll_null, ll_event = pool_components(G, structure, cfg)
    return index, {"trees": np.stack(pool).astype(np.int16), "ll_null": ll_null, "ll_event": ll_event,
                   "scite_seconds": scite_sec, "score_seconds": time.time() - t0, "scite_distinct": distinct,
                   "truth_in_pool": tree_key(truth) in {tree_key(t) for t in pool}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, typ, default in (("--n", int, None), ("--m", int, None), ("--cases", int, None), ("--seed", int, None)):
        p.add_argument(name, type=typ, required=True)
    p.add_argument("--environment", default="mixture")
    p.add_argument("--event-prob", type=float, default=0.10)
    p.add_argument("--alpha-obs", type=float, default=0.01)
    p.add_argument("--beta-obs", type=float, default=0.10)
    p.add_argument("--missing", type=float, default=0.05)
    p.add_argument("--scite-bin", default="third_party/SCITE/scite")
    p.add_argument("--scite-loops", type=int, default=20000)
    p.add_argument("--sample-every", type=int, default=20)
    p.add_argument("--scite-fp", type=float, default=0.01)
    p.add_argument("--scite-fn", type=float, default=0.10)
    p.add_argument("--map-neighbors", action="store_true")
    p.add_argument("--max-pool", type=int, default=0)
    p.add_argument("--max-event-configs", type=int, default=128)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    out = Path(a.out_dir)
    (out / "cases").mkdir(parents=True, exist_ok=True)

    builder = frozen_builder()
    ns = builder.build_parser().parse_args([
        "--n", str(a.n), "--m", str(a.m), "--cases", str(a.cases), "--environment", a.environment,
        "--event-prob", str(a.event_prob), "--alpha-obs", str(a.alpha_obs), "--beta-obs", str(a.beta_obs),
        "--missing", str(a.missing), "--seed", str(a.seed), "--out-dir", str(out)])
    sim = builder.simulate_all(ns, out)  # writes simulated.npz + simulation_args.json; refuses changed args
    opts = {"scite_bin": a.scite_bin, "loops": a.scite_loops, "every": a.sample_every, "fp": a.scite_fp,
            "fn": a.scite_fn, "neighbors": a.map_neighbors, "max_pool": a.max_pool, "seed": a.seed * 1000,
            "models": ("isa", "dollo1", "parallel1"), "max_event_configs": a.max_event_configs}
    todo = [c for c in range(a.cases) if not (out / "cases" / f"case_{c:05d}.npz").exists()]
    print(f"pool cache: {len(todo)} cases to build (workers={a.workers})", flush=True)
    t0 = time.time()

    def save(index, res):
        tmp = out / "cases" / f"case_{index:05d}.tmp.npz"
        np.savez(tmp, **res)
        tmp.replace(out / "cases" / f"case_{index:05d}.npz")

    if a.workers <= 1:
        for k, c in enumerate(todo, 1):
            save(*score_case(c, sim["G"][c], sim["truth"][c], opts))
            print(f"[{k}/{len(todo)}] case {c} {(time.time() - t0) / k:.1f}s/case", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(score_case, c, sim["G"][c], sim["truth"][c], opts) for c in todo]
            for k, f in enumerate(as_completed(futs), 1):
                save(*f.result())
                print(f"[{k}/{len(todo)}] {(time.time() - t0) / k:.1f}s/case", flush=True)

    parts = [np.load(out / "cases" / f"case_{c:05d}.npz") for c in range(a.cases)]
    sizes = np.array([len(x["ll_null"]) for x in parts])
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    hashes = {f: hashlib.sha256((REPO_ROOT / f).read_bytes()).hexdigest() for f in SCORING_FILES if (REPO_ROOT / f).exists()}
    manifest = {"format_version": POOL_FORMAT_VERSION, "created": _dt.datetime.now().isoformat(timespec="seconds"),
                "simulation_args": json.loads((out / "simulation_args.json").read_text()),
                "pool": {k: (portable_path(v) if k == "scite_bin" else list(v) if isinstance(v, tuple) else v)
                         for k, v in opts.items()},
                "likelihood_config": {k: v for k, v in asdict(LikelihoodConfig(max_event_configs=a.max_event_configs)).items()
                                      if k != "event_penalty"},
                "mean_pool_size": float(sizes.mean()), "truth_in_pool_rate": float(np.mean([bool(x["truth_in_pool"]) for x in parts])),
                "median_scite_seconds": float(np.median([float(x["scite_seconds"]) for x in parts])),
                "median_score_seconds": float(np.median([float(x["score_seconds"]) for x in parts])),
                "code_sha256": hashes, "python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__,
                "command": portable_command([Path(sys.executable).name] + sys.argv)}
    np.savez_compressed(out / "pool_cache.npz", format_version=np.asarray(POOL_FORMAT_VERSION),
                        G=sim["G"], truth=sim["truth"], prior=sim["prior"], event=sim["event"], case_model=sim["case_model"],
                        offsets=offsets, trees=np.concatenate([x["trees"] for x in parts]),
                        ll_null=np.concatenate([x["ll_null"] for x in parts]),
                        ll_event=np.concatenate([x["ll_event"] for x in parts]),
                        truth_in_pool=np.array([bool(x["truth_in_pool"]) for x in parts]),
                        scite_seconds=np.array([float(x["scite_seconds"]) for x in parts]),
                        score_seconds=np.array([float(x["score_seconds"]) for x in parts]),
                        manifest_json=np.asarray(json.dumps(manifest)))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"POOL_CACHE_OK {out} cases={a.cases} mean_pool={sizes.mean():.1f} "
          f"truth_in_pool={manifest['truth_in_pool_rate']:.3f}")


if __name__ == "__main__":
    main()
