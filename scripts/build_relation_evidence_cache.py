#!/usr/bin/env python3
"""Build a lambda-free relation evidence cache over the exact tree space.

For every simulated case and every rooted tree the cache stores

    LL_null  = best event-free profiled log-likelihood
    LL_event = best single-event profiled log-likelihood

so that ``score(lam) = max(LL_null, LL_event - lam)`` reproduces the robust
profile score for any event penalty without re-scoring.

Design choices
--------------
* The batched engine agrees with the original scorer to within the EM
  tolerance (bitwise on some platforms, ~1e-14 apart on others); this is
  checked at start-up on random clone matrices of case 0.
* All cases are simulated first, sequentially, from one seeded RNG and saved to
  ``simulated.npz``.  Scoring cannot change the data.
* Each scored case is written atomically to ``cases/case_XXXXX.npz``.  Re-running
  the same command resumes; ``--shard-index/--num-shards`` splits work across
  machines; ``--assemble-only`` merges finished shards.
* Progress is printed per case with flush, so logs are never silent for days.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import datetime as _dt
import json
import platform
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import scipy

from phyloid.evolution import EvolutionConfig, simulate_environment
from phyloid.likelihood import LikelihoodConfig
from phyloid.relation_evidence_cache import (
    CACHE_FORMAT_VERSION,
    best_grid_loglik,
    build_pool_structure,
    engine_agreement,
    pool_components,
    sha256_of_files,
)
from phyloid.trees import enumerate_rooted_trees, number_of_rooted_trees

HASHED_FILES = [
    REPO_ROOT / "phyloid" / "relation_evidence_cache.py",
    REPO_ROOT / "phyloid" / "likelihood.py",
    REPO_ROOT / "phyloid" / "evolution.py",
    REPO_ROOT / "phyloid" / "relation_conformal.py",
    REPO_ROOT / "phyloid" / "trees.py",
    REPO_ROOT / "amortclone" / "simulate.py",
    REPO_ROOT / "amortclone" / "arborescence.py",
    Path(__file__).resolve(),
]


def csv_strings(value: str) -> tuple[str, ...]:
    out = tuple(part.strip() for part in value.split(",") if part.strip())
    if not out:
        raise argparse.ArgumentTypeError("expected a comma-separated list")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--m", type=int, required=True)
    p.add_argument("--cases", type=int, required=True)
    p.add_argument("--environment", default="isa",
                   help="isa | dollo1 | parallel1 | finite1 | mixture (see --event-prob)")
    p.add_argument("--event-prob", type=float, default=0.0,
                   help="mixture only: each case independently carries one event with this probability")
    p.add_argument("--event-models", type=csv_strings, default=("dollo1", "parallel1"),
                   help="mixture only: event model drawn uniformly from this list")
    p.add_argument("--tree-priors", type=csv_strings, default=("uniform", "chain", "star", "recursive"))
    p.add_argument("--alpha-obs", type=float, default=0.01)
    p.add_argument("--beta-obs", type=float, default=0.10)
    p.add_argument("--missing", type=float, default=0.05)
    p.add_argument("--models", type=csv_strings, default=("isa", "dollo1", "parallel1"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--engine", choices=("batched", "reference"), default="batched")
    p.add_argument("--verify-clones", type=int, default=64,
                   help="bitwise-check batched vs reference on this many clone matrices of case 0 (0 disables)")
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--assemble-only", action="store_true")
    p.add_argument("--out-dir", required=True)
    return p


def frozen_args(args: argparse.Namespace) -> dict:
    keys = ("n", "m", "cases", "environment", "event_prob", "event_models", "tree_priors",
            "alpha_obs", "beta_obs", "missing", "models", "seed")
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items() if k in keys}


def simulate_all(args: argparse.Namespace, out: Path) -> dict:
    path = out / "simulated.npz"
    meta_path = out / "simulation_args.json"
    frozen = frozen_args(args)
    if path.exists():
        saved = json.loads(meta_path.read_text())
        if saved != frozen:
            raise SystemExit(
                f"{out} already holds a simulation with different arguments:\n{saved}\nvs\n{frozen}"
            )
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}

    rng = np.random.default_rng(args.seed)
    priors = tuple(args.tree_priors)
    if args.environment == "mixture" and not 0.0 <= args.event_prob <= 1.0:
        raise SystemExit("--event-prob must lie in [0, 1]")
    G, truth, prior_used, events, case_models = [], [], [], [], []
    for _ in range(args.cases):
        prior = str(rng.choice(priors))  # i.i.d. regime draw; index is metadata only
        if args.environment == "mixture":
            model = str(rng.choice(args.event_models)) if rng.random() < args.event_prob else "isa"
        else:
            model = args.environment
        item = simulate_environment(
            EvolutionConfig(
                model=model, n=args.n, m=args.m, alpha=args.alpha_obs,
                beta=args.beta_obs, missing=args.missing, tree_prior=prior,
            ),
            rng=rng,
        )
        G.append(np.asarray(item["G"], dtype=np.int8))
        truth.append(np.asarray(item["parent"], dtype=np.int64))
        prior_used.append(prior)
        events.append(json.dumps(item["event"], sort_keys=True, default=int))
        case_models.append(model)
    sim = {
        "G": np.stack(G),
        "truth": np.stack(truth),
        "prior": np.asarray(prior_used),
        "event": np.asarray(events),
        "case_model": np.asarray(case_models),
    }
    tmp = out / "simulated.tmp.npz"
    np.savez_compressed(tmp, **sim)
    tmp.replace(path)
    meta_path.write_text(json.dumps(frozen, indent=2))
    return sim


_WORKER: dict = {}


def _init_worker(structure, cfg_dict, engine):
    _WORKER["structure"] = structure
    _WORKER["cfg"] = LikelihoodConfig(**cfg_dict)
    _WORKER["engine"] = engine


def _score_case(index: int, G: np.ndarray):
    t0 = time.time()
    ll_null, ll_event = pool_components(G, _WORKER["structure"], _WORKER["cfg"], engine=_WORKER["engine"])
    return index, ll_null, ll_event, time.time() - t0


def case_path(out: Path, index: int) -> Path:
    return out / "cases" / f"case_{index:05d}.npz"


def assemble(args, out: Path, sim: dict, structure, cfg: LikelihoodConfig) -> None:
    missing = [i for i in range(args.cases) if not case_path(out, i).exists()]
    if missing:
        raise SystemExit(f"cannot assemble: {len(missing)} cases missing (first: {missing[:5]})")
    ll_null = np.empty((args.cases, structure.tree_count))
    ll_event = np.empty((args.cases, structure.tree_count))
    seconds = np.empty(args.cases)
    for i in range(args.cases):
        with np.load(case_path(out, i)) as d:
            ll_null[i], ll_event[i], seconds[i] = d["ll_null"], d["ll_event"], float(d["seconds"])
    cfg_dict = asdict(cfg)
    manifest = {
        "format_version": CACHE_FORMAT_VERSION,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "simulation_args": frozen_args(args),
        "likelihood_config": {k: v for k, v in cfg_dict.items() if k != "event_penalty"},
        "event_penalty_note": "not stored: score(lam) = max(ll_null, ll_event - lam)",
        "tree_count": structure.tree_count,
        "unique_clone_matrices": structure.unique_clone_count,
        "engine": args.engine,
        "scoring_seconds_total": float(seconds.sum()),
        "scoring_seconds_median_per_case": float(np.median(seconds)),
        "code_sha256": sha256_of_files(HASHED_FILES),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "command": " ".join([Path(sys.executable).name] + sys.argv),
    }
    final = out / "evidence_cache.npz"
    tmp = out / "evidence_cache.tmp.npz"
    np.savez_compressed(
        tmp,
        format_version=np.asarray(CACHE_FORMAT_VERSION),
        environment=np.asarray(
            args.environment if args.environment != "mixture" else f"mixture_p{args.event_prob:g}"
        ),
        trees=structure.trees,
        ll_null=ll_null,
        ll_event=ll_event,
        truth=sim["truth"],
        G=sim["G"],
        prior=sim["prior"],
        event=sim["event"],
        case_model=sim["case_model"],
        manifest_json=np.asarray(json.dumps(manifest)),
    )
    tmp.replace(final)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"EVIDENCE_CACHE_OK {final}  cases={args.cases} trees={structure.tree_count}", flush=True)


def main() -> None:
    args = build_parser().parse_args()
    total = number_of_rooted_trees(args.n)
    if total > 20000:
        raise SystemExit(f"n={args.n} has {total:,} trees; exact cache supports n<=6")
    if not 0 <= args.shard_index < args.num_shards:
        raise SystemExit("require 0 <= shard-index < num-shards")
    out = Path(args.out_dir)
    (out / "cases").mkdir(parents=True, exist_ok=True)

    sim = simulate_all(args, out)
    cfg = LikelihoodConfig()
    t0 = time.time()
    structure = build_pool_structure(
        list(enumerate_rooted_trees(args.n, max_trees=20000)), models=args.models, config=cfg
    )
    print(f"pool structure: trees={structure.tree_count} unique_clone_matrices="
          f"{structure.unique_clone_count} ({time.time()-t0:.1f}s)", flush=True)

    if args.assemble_only:
        assemble(args, out, sim, structure, cfg)
        return

    if args.verify_clones > 0 and args.engine == "batched":
        k = min(args.verify_clones, structure.unique_clone_count)
        sub = np.random.default_rng(0).choice(structure.unique_clone_count, k, replace=False)
        bank = structure.clone_bank[np.sort(sub)]
        a = best_grid_loglik(sim["G"][0], bank, cfg, engine="batched")
        b = best_grid_loglik(sim["G"][0], bank, cfg, engine="reference")
        check = engine_agreement(a, b)
        msg = (f"engine check on {k} clone matrices: max|diff|={check['max_abs_diff']:.2e} "
               f"max rel={check['max_rel_diff']:.2e} bitwise-equal={check['bitwise_equal_fraction']:.0%}")
        if not check["ok"]:
            raise SystemExit("ENGINE_MISMATCH " + msg + "  (tolerance rtol=1e-7, atol=1e-9)")
        print(msg + "  -> OK", flush=True)

    todo = [i for i in range(args.cases)
            if i % args.num_shards == args.shard_index and not case_path(out, i).exists()]
    print(f"cases to score in this shard: {len(todo)} (workers={args.workers})", flush=True)

    done = 0
    started = time.time()

    def save(index, ll_null, ll_event, seconds):
        tmp = case_path(out, index).with_suffix(".tmp.npz")
        np.savez(tmp, ll_null=ll_null, ll_event=ll_event, seconds=np.asarray(seconds))
        tmp.replace(case_path(out, index))

    if todo:
        cfg_dict = asdict(cfg)
        if args.workers <= 1:
            _init_worker(structure, cfg_dict, args.engine)
            iterator = (_score_case(i, sim["G"][i]) for i in todo)
            for index, ll_null, ll_event, seconds in iterator:
                save(index, ll_null, ll_event, seconds)
                done += 1
                rate = (time.time() - started) / done
                print(f"[{done}/{len(todo)}] case {index} {seconds:.1f}s  eta {rate*(len(todo)-done)/60:.1f} min", flush=True)
        else:
            with ProcessPoolExecutor(
                max_workers=args.workers, initializer=_init_worker,
                initargs=(structure, cfg_dict, args.engine),
            ) as pool:
                futures = [pool.submit(_score_case, i, sim["G"][i]) for i in todo]
                for fut in as_completed(futures):
                    index, ll_null, ll_event, seconds = fut.result()
                    save(index, ll_null, ll_event, seconds)
                    done += 1
                    rate = (time.time() - started) / done
                    print(f"[{done}/{len(todo)}] case {index} {seconds:.1f}s  eta {rate*(len(todo)-done)/60:.1f} min", flush=True)

    if all(case_path(out, i).exists() for i in range(args.cases)):
        assemble(args, out, sim, structure, cfg)
    else:
        print("shard finished; run again with --assemble-only once all shards are done", flush=True)


if __name__ == "__main__":
    main()
