#!/usr/bin/env python3
"""Run SCITE on every case of an evidence cache (inputs for the SCITE rows of Table 2).

For each case the script runs one SCITE chain on the cached genotype matrix
(missing entries coded 3), with the simulated error rates, and stores
``case_XXXXX.npz`` holding the MAP parent vector, the posterior samples and the
posterior ancestry frequencies P(i ancestral to j).  Cell attachment is
marginalised (SCITE default); SCITE discards the first 25% of steps as burn-in,
so 20,000 steps sampled every 20 give 750 posterior samples per case.

Re-running resumes; ``--shard-index/--num-shards`` splits work across machines.

Example (settings of the paper):
  bash scripts/install_scite.sh
  python scripts/run_scite_on_cache.py --cache CACHE/final_n5_m100_mix10/evidence_cache.npz \
      --scite-bin third_party/SCITE/scite --loops 20000 --sample-every 20 --fp 0.01 --fn 0.10 \
      --out-dir results/relation_conformal/scite/final_n5_m100_mix10
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from amortclone.arborescence import parent_to_ancestor
from phyloid.paper_utils import portable_command, portable_path, run_scite


def one_case(index: int, G: np.ndarray, opts: dict) -> tuple[int, dict]:
    res = run_scite(G, binary=opts["bin"], loops=opts["loops"], sample_every=opts["every"], fp=opts["fp"],
                    fn=opts["fn"], seed=opts["seed"] + index, repetitions=opts["reps"])
    samples = res["samples"]
    if samples.shape[0] == 0:
        raise RuntimeError(f"case {index}: SCITE returned no posterior samples")
    anc = np.stack([parent_to_ancestor(s).astype(np.float64) for s in samples])
    return index, {"map_parent": res["map_parent"], "samples": samples.astype(np.int16),
                   "posterior_ancestry": anc.mean(axis=0), "runtime": res["runtime"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--scite-bin", default="third_party/SCITE/scite")
    p.add_argument("--loops", type=int, default=20000)
    p.add_argument("--sample-every", type=int, default=20)
    p.add_argument("--repetitions", type=int, default=1)
    p.add_argument("--fp", type=float, default=0.01, help="SCITE -fd (false-positive rate)")
    p.add_argument("--fn", type=float, default=0.10, help="SCITE -ad (dropout / false-negative rate)")
    p.add_argument("--seed", type=int, default=20261023, help="case c uses seed + c")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--max-cases", type=int, default=0, help="only the first N cases (0 = all)")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(a.cache, allow_pickle=False) as d:
        G = d["G"]
    cases = len(G) if a.max_cases <= 0 else min(a.max_cases, len(G))
    opts = {"bin": a.scite_bin, "loops": a.loops, "every": a.sample_every, "fp": a.fp, "fn": a.fn,
            "seed": a.seed, "reps": a.repetitions}
    recorded = {**opts, "bin": portable_path(opts["bin"])}
    (out / "scite_run.json").write_text(json.dumps({"cache": portable_path(a.cache), "options": recorded,
                                                    "cases": cases, "command": portable_command(sys.argv)},
                                                   indent=2))
    todo = [c for c in range(cases) if c % a.num_shards == a.shard_index and not (out / f"case_{c:05d}.npz").exists()]
    print(f"SCITE on {len(todo)} cases (workers={a.workers})", flush=True)
    t0 = time.time()

    def save(index, res):
        tmp = out / f"case_{index:05d}.tmp.npz"
        np.savez(tmp, **res)
        tmp.replace(out / f"case_{index:05d}.npz")

    if a.workers <= 1:
        for k, c in enumerate(todo, 1):
            save(*one_case(c, G[c], opts))
            if k % 25 == 0 or k == len(todo):
                print(f"[{k}/{len(todo)}] {(time.time() - t0) / k:.2f}s/case", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures = [pool.submit(one_case, c, G[c], opts) for c in todo]
            for k, fut in enumerate(as_completed(futures), 1):
                save(*fut.result())
                if k % 25 == 0 or k == len(todo):
                    print(f"[{k}/{len(todo)}] {(time.time() - t0) / k:.2f}s/case", flush=True)
    done = sum((out / f"case_{c:05d}.npz").exists() for c in range(cases))
    print(f"SCITE_OK {out} ({done}/{cases} cases)")


if __name__ == "__main__":
    main()
