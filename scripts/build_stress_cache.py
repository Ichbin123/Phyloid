#!/usr/bin/env python3
"""Exhaustive evidence caches under misspecification beyond single events (stress tests).

The frozen builder (``build_relation_evidence_cache.py``) simulates the calibration
model.  This script simulates *misspecified* data and scores it with exactly the
frozen scorer (``build_pool_structure`` / ``pool_components`` over all trees), so
the frozen thresholds can be tested on it.  Supported departures, combinable:

  --heterogeneous-noise S   per-locus log-normal multipliers (sd S) on both error rates
                            (``EvolutionConfig.heterogeneous_noise``, frozen simulator)
  --doublet-rate D          a fraction D of cells are doublets (union of two clones)
  --locus-dropout P         one locus per case, chosen uniformly, loses each observed
                            mutant call with extra probability P (locus-specific dropout,
                            the pattern suggested by MSK129/MSK130)
  --beta-obs / --alpha-obs  error rates, including values outside the scoring grid
  --missing                 missing-entry rate

Output has the frozen cache format (``relation_evidence_cache_v1``) and can be
evaluated with ``relation_variant_eval.py`` (exploratory mode) or
``relation_event_stratified_eval.py`` with calibration on the confirmatory caches.
``simulation_args`` records every stress parameter; ``code_sha256`` records the
scoring files, the frozen builder whose scoring functions are reused, and this
script under its own key.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import datetime as _dt
import importlib.util
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import scipy

from phyloid.evolution import EvolutionConfig, simulate_environment
from phyloid.likelihood import LikelihoodConfig
from phyloid.relation_evidence_cache import CACHE_FORMAT_VERSION, build_pool_structure, sha256_of_files
from phyloid.trees import enumerate_rooted_trees

HASHED = ["phyloid/relation_evidence_cache.py", "phyloid/likelihood.py", "phyloid/evolution.py",
          "phyloid/relation_conformal.py", "phyloid/trees.py", "amortclone/simulate.py", "amortclone/arborescence.py",
          "scripts/build_relation_evidence_cache.py", "scripts/build_stress_cache.py"]


def frozen_builder():
    spec = importlib.util.spec_from_file_location("frozen_cache_builder",
                                                  REPO_ROOT / "scripts" / "build_relation_evidence_cache.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def simulate(a) -> dict:
    rng = np.random.default_rng(a.seed)
    priors = tuple(a.tree_priors.split(","))
    G, truth, prior_used, events, models, loci = [], [], [], [], [], []
    for _ in range(a.cases):
        prior = str(rng.choice(priors))
        if a.environment == "mixture":
            model = str(rng.choice(("dollo1", "parallel1"))) if rng.random() < a.event_prob else "isa"
        else:
            model = a.environment
        item = simulate_environment(EvolutionConfig(model=model, n=a.n, m=a.m, alpha=a.alpha_obs, beta=a.beta_obs,
                                                    missing=0.0, tree_prior=prior, doublet_rate=a.doublet_rate,
                                                    heterogeneous_noise=a.heterogeneous_noise), rng=rng)
        g = np.asarray(item["G"], dtype=np.int8).copy()
        locus = -1
        if a.locus_dropout > 0:
            locus = int(rng.integers(a.n))
            flip = (g[:, locus] == 1) & (rng.random(a.m) < a.locus_dropout)
            g[flip, locus] = 0
        if a.missing > 0:
            g[rng.random(g.shape) < a.missing] = -1
        G.append(g)
        truth.append(np.asarray(item["parent"], dtype=np.int64))
        prior_used.append(prior)
        events.append(json.dumps(item["event"], sort_keys=True, default=int))
        models.append(model)
        loci.append(locus)
    return {"G": np.stack(G), "truth": np.stack(truth), "prior": np.asarray(prior_used),
            "event": np.asarray(events), "case_model": np.asarray(models), "dropout_locus": np.asarray(loci)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--n", "--m", "--cases", "--seed"):
        p.add_argument(name, type=int, required=True)
    p.add_argument("--environment", default="mixture")
    p.add_argument("--event-prob", type=float, default=0.10)
    p.add_argument("--tree-priors", default="uniform,chain,star,recursive")
    p.add_argument("--alpha-obs", type=float, default=0.01)
    p.add_argument("--beta-obs", type=float, default=0.10)
    p.add_argument("--missing", type=float, default=0.05)
    p.add_argument("--heterogeneous-noise", type=float, default=0.0)
    p.add_argument("--doublet-rate", type=float, default=0.0)
    p.add_argument("--locus-dropout", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    out = Path(a.out_dir)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    sim_args = {k: v for k, v in vars(a).items() if k not in ("workers", "out_dir")}
    sim_args["models"] = ["isa", "dollo1", "parallel1"]
    sim_args["stress"] = True
    meta = out / "simulation_args.json"
    if (out / "simulated.npz").exists():
        if json.loads(meta.read_text()) != sim_args:
            raise SystemExit(f"{out} holds a simulation with different arguments")
        with np.load(out / "simulated.npz") as d:
            sim = {k: d[k] for k in d.files}
    else:
        sim = simulate(a)
        np.savez_compressed(out / "simulated.npz", **sim)
        meta.write_text(json.dumps(sim_args, indent=2))

    builder = frozen_builder()
    cfg = LikelihoodConfig()
    structure = build_pool_structure(list(enumerate_rooted_trees(a.n, max_trees=20000)), config=cfg)
    todo = [i for i in range(a.cases) if not builder.case_path(out, i).exists()]
    print(f"stress cache: trees={structure.tree_count}, {len(todo)} cases to score", flush=True)

    def save(i, ln, le, sec):
        tmp = builder.case_path(out, i).with_suffix(".tmp.npz")
        np.savez(tmp, ll_null=ln, ll_event=le, seconds=np.asarray(sec))
        tmp.replace(builder.case_path(out, i))

    if a.workers <= 1:
        builder._init_worker(structure, asdict(cfg), "batched")
        for k, i in enumerate(todo, 1):
            save(*builder._score_case(i, sim["G"][i]))
            if k % 50 == 0 or k == len(todo):
                print(f"[{k}/{len(todo)}]", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers, initializer=builder._init_worker,
                                 initargs=(structure, asdict(cfg), "batched")) as ex:
            futs = [ex.submit(builder._score_case, i, sim["G"][i]) for i in todo]
            for k, f in enumerate(as_completed(futs), 1):
                save(*f.result())
                if k % 50 == 0 or k == len(todo):
                    print(f"[{k}/{len(todo)}]", flush=True)

    ll_null = np.empty((a.cases, structure.tree_count))
    ll_event = np.empty_like(ll_null)
    secs = np.empty(a.cases)
    for i in range(a.cases):
        with np.load(builder.case_path(out, i)) as d:
            ll_null[i], ll_event[i], secs[i] = d["ll_null"], d["ll_event"], float(d["seconds"])
    manifest = {"format_version": CACHE_FORMAT_VERSION, "created": _dt.datetime.now().isoformat(timespec="seconds"),
                "simulation_args": sim_args, "simulation_builder": "scripts/build_stress_cache.py",
                "likelihood_config": {k: v for k, v in asdict(cfg).items() if k != "event_penalty"},
                "tree_count": structure.tree_count, "unique_clone_matrices": structure.unique_clone_count,
                "engine": "batched", "scoring_seconds_median_per_case": float(np.median(secs)),
                "code_sha256": {k.replace(str(REPO_ROOT) + "/", ""): v
                                for k, v in sha256_of_files([REPO_ROOT / f for f in HASHED]).items()},
                "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "command": " ".join([Path(sys.executable).name] + sys.argv)}
    env_label = "stress_" + "_".join(f"{k}{sim_args[k]:g}" for k in ("heterogeneous_noise", "doublet_rate", "locus_dropout",
                                                                     "beta_obs", "missing") if isinstance(sim_args[k], float))
    np.savez_compressed(out / "evidence_cache.npz", format_version=np.asarray(CACHE_FORMAT_VERSION),
                        environment=np.asarray(env_label), trees=structure.trees, ll_null=ll_null, ll_event=ll_event,
                        truth=sim["truth"], G=sim["G"], prior=sim["prior"], event=sim["event"],
                        case_model=sim["case_model"], manifest_json=np.asarray(json.dumps(manifest)))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"STRESS_CACHE_OK {out / 'evidence_cache.npz'}")


if __name__ == "__main__":
    main()
