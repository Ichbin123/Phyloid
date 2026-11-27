#!/usr/bin/env python3
"""Prepare the inputs of run_reproduce_all.sh without changing the frozen code.

Finished caches are checked and reused. Missing caches are built with the
published parameters; the original builder resumes its per-case checkpoints.
All selected inputs are checked before any expensive scoring starts.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
FORMAT = "relation_evidence_cache_v1"
STEPS = ("caches", "confirm", "sim", "events", "tradeoff", "scite", "baselines",
         "real", "realtables", "clones", "anonymize")
CACHE_CODE_FILES = (
    "phyloid/relation_evidence_cache.py", "phyloid/likelihood.py",
    "phyloid/evolution.py", "phyloid/relation_conformal.py", "phyloid/trees.py",
    "amortclone/simulate.py", "amortclone/arborescence.py",
    "scripts/build_relation_evidence_cache.py",
)
LIKELIHOOD_CONFIG = {
    "alpha_grid": [0.005, 0.01, 0.02], "beta_grid": [0.05, 0.1, 0.2],
    "em_steps": 60, "em_tol": 1e-7, "dirichlet_pseudocount": 0.5,
    "max_event_configs": 128,
}


@dataclass(frozen=True)
class CacheSpec:
    n: int
    m: int
    cases: int
    seed: int
    environment: str
    event_prob: float = 0.0
    beta_obs: float = 0.1
    missing: float = 0.05

    def simulation_args(self) -> dict:
        return {
            "n": self.n, "m": self.m, "cases": self.cases, "seed": self.seed,
            "environment": self.environment, "event_prob": self.event_prob,
            "event_models": ["dollo1", "parallel1"],
            "tree_priors": ["uniform", "chain", "star", "recursive"],
            "alpha_obs": 0.01, "beta_obs": self.beta_obs, "missing": self.missing,
            "models": ["isa", "dollo1", "parallel1"],
        }


# Parameters recorded in REPRODUCE.md and the released cache manifests.
CACHE_SPECS = {
    "final_n5_m100_mix10": CacheSpec(5, 100, 1000, 33004, "mixture", 0.1),
    "final_n5_m100_isa": CacheSpec(5, 100, 1000, 33001, "isa"),
    "final_n4_m30_mix10": CacheSpec(4, 30, 1000, 33204, "mixture", 0.1),
    "final_n4_m30_isa": CacheSpec(4, 30, 1000, 33201, "isa"),
    "final_n4_m30_dollo1": CacheSpec(4, 30, 600, 33202, "dollo1"),
    "final_n4_m30_parallel1": CacheSpec(4, 30, 600, 33203, "parallel1"),
    "real_n4_m300_mix10_b10": CacheSpec(4, 300, 200, 35001, "mixture", 0.1, 0.1, 0.0),
    "real_n4_m300_mix10_b20": CacheSpec(4, 300, 200, 35002, "mixture", 0.1, 0.2, 0.0),
    "real_n4_m300_dollo1_b20": CacheSpec(4, 300, 200, 35003, "dollo1", 0.0, 0.2, 0.0),
    "real_n4_m300_parallel1_b20": CacheSpec(4, 300, 200, 35004, "parallel1", 0.0, 0.2, 0.0),
}


def required_caches(steps: list[str], cache_names: list[str] | None = None) -> list[str]:
    unknown = set(steps) - set(STEPS)
    if not steps or unknown:
        raise ValueError(f"invalid STEPS: {sorted(unknown) or 'empty'}; choose from {' '.join(STEPS)}")
    if cache_names and "caches" not in steps:
        raise ValueError("CACHE_NAMES requires STEPS containing caches (or BUILD_CACHES=1)")
    if cache_names and set(cache_names) - CACHE_SPECS.keys():
        raise ValueError(f"unknown CACHE_NAMES: {sorted(set(cache_names) - CACHE_SPECS.keys())}")
    needed: set[str] = set()
    if "caches" in steps:
        needed.update(cache_names or CACHE_SPECS)
    if {"confirm", "events"} & set(steps):
        needed.update(n for n in CACHE_SPECS if n.startswith("final_"))
    if "events" in steps:
        needed.update(CACHE_SPECS)  # the event-count table includes all ten caches
    if "tradeoff" in steps:
        needed.update(n for n in CACHE_SPECS if n.startswith("final_n4_"))
    if {"scite", "baselines", "real", "realtables"} & set(steps):
        needed.add("final_n5_m100_mix10")
    if "real" in steps:
        needed.update(n for n in CACHE_SPECS if n.startswith("real_"))
    if "realtables" in steps:
        needed.add("real_n4_m300_mix10_b20")
    return [name for name in CACHE_SPECS if name in needed]


def build_command(name: str, spec: CacheSpec, cache_root: Path, workers: int) -> list[str]:
    command = [sys.executable, str(REPO / "scripts/build_relation_evidence_cache.py")]
    for key, value in spec.simulation_args().items():
        command += ["--" + key.replace("_", "-"),
                    ",".join(value) if isinstance(value, list) else str(value)]
    return command + ["--workers", str(workers), "--out-dir", str(cache_root / name)]


def check_protocol(path: Path) -> dict:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    frozen = protocol.get("code_sha256", {})
    if not frozen or any(name not in frozen for name in CACHE_CODE_FILES):
        raise ValueError(f"{path}: missing frozen code hashes")
    changed = [name for name, digest in frozen.items()
               if not (REPO / name).is_file()
               or hashlib.sha256((REPO / name).read_bytes()).hexdigest() != digest]
    if changed:
        raise ValueError(f"PROTOCOL_CODE_MISMATCH: {changed}; restore the frozen release files")
    return protocol


def check_manifest(manifest: dict, spec: CacheSpec, protocol: dict) -> None:
    expected = spec.simulation_args()
    actual = manifest.get("simulation_args", {})
    if actual != expected:
        different = {k: {"expected": expected.get(k), "found": actual.get(k)}
                     for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)}
        raise ValueError(f"simulation arguments differ: {different}")
    if manifest.get("likelihood_config") != LIKELIHOOD_CONFIG:
        raise ValueError("likelihood_config differs from the released scoring settings")
    hashes = manifest.get("code_sha256", {})
    for name in CACHE_CODE_FILES:
        values = {digest for key, digest in hashes.items()
                  if key.replace("\\", "/") == name or key.replace("\\", "/").endswith("/" + name)}
        if values != {protocol["code_sha256"][name]}:
            raise ValueError(f"cache code hash differs or is missing: {name}")


def validate_cache(path: Path, spec: CacheSpec, protocol: dict) -> None:
    try:
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
            required = {"format_version", "environment", "manifest_json", "G", "truth",
                        "trees", "ll_null", "ll_event", "prior", "event", "case_model"}
            if required - set(data.files):
                raise ValueError(f"missing arrays: {sorted(required - set(data.files))}")
            if str(data["format_version"]) != FORMAT:
                raise ValueError(f"expected format {FORMAT}")
            check_manifest(json.loads(str(data["manifest_json"])), spec, protocol)
            environment = (f"mixture_p{spec.event_prob:g}" if spec.environment == "mixture"
                           else spec.environment)
            if str(data["environment"]) != environment:
                raise ValueError(f"expected environment {environment}")
            count = (spec.n + 1) ** (spec.n - 1)
            shapes = {"G": (spec.cases, spec.m, spec.n), "truth": (spec.cases, spec.n),
                      "trees": (count, spec.n), "ll_null": (spec.cases, count),
                      "ll_event": (spec.cases, count), "prior": (spec.cases,),
                      "event": (spec.cases,), "case_model": (spec.cases,)}
            for key, shape in shapes.items():
                array = data[key]  # decompress and check ZIP CRC, including the likelihood arrays
                if array.shape != shape:
                    raise ValueError(f"{key} shape {array.shape}, expected {shape}")
                if key == "ll_null" and not np.isfinite(array).all():
                    raise ValueError("ll_null contains non-finite scores")
                if key == "ll_event" and (np.isnan(array).any() or np.isposinf(array).any()):
                    raise ValueError("ll_event contains NaN or positive infinity")
    except Exception as exc:
        raise ValueError(f"invalid cache {path}: {exc}") from exc


def check_resume(out: Path, spec: CacheSpec, protocol: dict) -> None:
    """Reject an incompatible checkpoint before any other cache is scored."""
    simulation = out / "simulated.npz"
    args_file = out / "simulation_args.json"
    # Ignore *.tmp.npz left by interrupted atomic writes; the builder replaces them.
    cases = [out / "cases" / f"case_{i:05d}.npz" for i in range(spec.cases)]
    cases = [path for path in cases if path.exists()]
    has_cases = bool(cases)
    if simulation.exists() != args_file.exists() or (has_cases and not simulation.exists()):
        raise ValueError(f"{out}: incomplete checkpoint; simulated.npz and simulation_args.json are required")
    if args_file.exists() and json.loads(args_file.read_text()) != spec.simulation_args():
        raise ValueError(f"{out}: checkpoint simulation arguments differ from the published parameters")
    manifest = out / "manifest.json"
    if manifest.exists():
        check_manifest(json.loads(manifest.read_text()), spec, protocol)
    if not simulation.exists():
        return
    try:
        import numpy as np

        with np.load(simulation, allow_pickle=False) as data:
            shapes = {"G": (spec.cases, spec.m, spec.n), "truth": (spec.cases, spec.n),
                      "prior": (spec.cases,), "event": (spec.cases,), "case_model": (spec.cases,)}
            for key, shape in shapes.items():
                if data[key].shape != shape:
                    raise ValueError(f"{simulation}: {key} shape differs from {shape}")
        count = (spec.n + 1) ** (spec.n - 1)
        for path in cases:
            with np.load(path, allow_pickle=False) as data:
                null, event, seconds = data["ll_null"], data["ll_event"], data["seconds"]
                if null.shape != (count,) or event.shape != (count,):
                    raise ValueError(f"{path}: likelihood shape differs from ({count},)")
                if not np.isfinite(null).all() or np.isnan(event).any() or np.isposinf(event).any():
                    raise ValueError(f"{path}: invalid likelihood values")
                if seconds.shape != () or not np.isfinite(seconds) or float(seconds) < 0:
                    raise ValueError(f"{path}: invalid case runtime")
    except Exception as exc:
        raise ValueError(f"invalid checkpoint in {out}: {exc}") from exc


def prepare_caches(names: list[str], cache_root: Path, workers: int, mode: str,
                   check_only: bool, protocol: dict) -> None:
    if mode not in {"auto", "0", "1"} or workers < 1:
        raise ValueError("BUILD_CACHES must be auto, 0 or 1; WORKERS must be a positive integer")
    missing, errors = [], []
    for name in names:
        path = cache_root / name / "evidence_cache.npz"
        try:
            if path.exists():
                validate_cache(path, CACHE_SPECS[name], protocol)
                print(f"CACHE_REUSE {path}", flush=True)
            else:
                check_resume(path.parent, CACHE_SPECS[name], protocol)
                missing.append(name)
                print(f"CACHE_MISSING {path}", flush=True)
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    for name in missing:
        print("CACHE_BUILD_COMMAND " + shlex.join(build_command(name, CACHE_SPECS[name], cache_root, workers)),
              flush=True)
    if errors:
        raise ValueError("\n".join(errors) + "\nExisting files were not changed; use the correct CACHE directory.")
    if missing and mode == "0":
        raise ValueError(f"{len(missing)} required cache(s) missing. Run the commands above, or rerun with "
                         "BUILD_CACHES=auto to build/resume only missing caches.")
    if check_only:
        print(f"CACHE_PLAN_OK reuse={len(names)-len(missing)} build={len(missing)} (no scoring)", flush=True)
        return
    if any(CACHE_SPECS[n].n == 5 for n in missing):
        print("N5_BUILD_NOTICE: the release records about 11 CPU-minutes per case; each n=5 cache has "
              "1000 cases. Existing case checkpoints are resumed. Interrupt and rerun to continue.", flush=True)
    for name in missing:
        command = build_command(name, CACHE_SPECS[name], cache_root, workers)
        print("CACHE_BUILD " + name, flush=True)
        subprocess.run(command, cwd=REPO, check=True)
        validate_cache(cache_root / name / "evidence_cache.npz", CACHE_SPECS[name], protocol)
    print(f"CACHES_READY {len(names)}", flush=True)


def check_inputs(steps: list[str], names: list[str], res: Path, scite_bin: Path) -> list[str]:
    """Inputs produced by an earlier selected step need not already exist."""
    errors = []
    modules = {"numpy"}
    if names or set(steps) & {"clones", "realtables", "real", "anonymize"}:
        modules.update(("scipy", "torch", "networkx", "sklearn"))
    if set(steps) & {"sim", "events", "tradeoff", "realtables", "clones", "real"}:
        modules.add("pandas")
    if set(steps) & {"tradeoff", "realtables"}:
        modules.add("matplotlib")
    if "clones" in steps:
        modules.add("rdata")
    missing = sorted(m for m in modules if importlib.util.find_spec(m) is None)
    if missing:
        errors.append(f"missing Python dependencies for {sys.executable}: {', '.join(missing)}; "
                      "install the release with python -m pip install -e '.[test,real]' "
                      "(a CPU-only torch build is sufficient)")
    executable = Path(shutil.which(str(scite_bin)) or scite_bin)
    if "scite" in steps and not (executable.is_file() and os.access(executable, os.X_OK)):
        errors.append(f"SCITE is not executable: {scite_bin}; run bash scripts/install_scite.sh "
                      "or set SCITE_BIN to the installed executable")

    def require(path: Path, producer: str) -> None:
        if not path.is_file():
            errors.append(f"missing input {path}; {producer}")

    if "sim" in steps and "confirm" not in steps:
        for group in ("n4", "n5"):
            for filename in ("variant_eval_summary.csv", "variant_eval_reps.csv", "summary.json"):
                require(res / "final" / group / filename, "include confirm in STEPS or set RES")
    if "events" in steps and "confirm" not in steps:
        for group in ("n4", "n5"):
            require(res / "final" / group / "variant_eval_summary.csv", "include confirm in STEPS or set RES")
    if "real" in steps:
        for group in ("miles_n5_m100", "miles_n4_m300"):
            if not any((REPO / "data/tapestri" / group).glob("*.npz")):
                errors.append(f"missing converted real data: data/tapestri/{group}")
    if set(steps) & {"realtables", "clones"} and "real" not in steps:
        for run in ("A_miles_n5_m100_mix10", "B_miles_n4_m300_b10b20", "B_miles_n4_m300_robust"):
            for filename in ("run.json", "relations.csv", "summary.csv"):
                if filename != "summary.csv" or "realtables" in steps:
                    require(res / "real" / run / filename, "include real in STEPS or set RES")
    if "clones" in steps:
        require(REPO / "data/tapestri_msk/final_sample_summary.rds", "restore the released clone table")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--res", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--build-caches", choices=("auto", "0", "1"), default="auto")
    parser.add_argument("--cache-names", default="")
    parser.add_argument("--scite-bin", type=Path, default=Path("third_party/SCITE/scite"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        steps = args.steps.split()
        if args.build_caches == "1" and "caches" not in steps:
            steps.insert(0, "caches")
        names = required_caches(steps, args.cache_names.split())
        if args.workers < 1:
            raise ValueError("WORKERS must be a positive integer")
        protocol = check_protocol(REPO / "protocol/relation_final_protocol.json") if names else {}
        errors = check_inputs(steps, names, args.res, args.scite_bin)
        # With missing external inputs, still print the cache plan, but never score.
        try:
            prepare_caches(names, args.cache, args.workers, args.build_caches,
                           args.check_only or bool(errors), protocol)
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
        if errors:
            raise ValueError("\n".join(errors))
    except (ValueError, OSError) as exc:
        raise SystemExit("REPRODUCE_PREFLIGHT_FAILED\n" + str(exc)) from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"CACHE_BUILD_FAILED (exit {exc.returncode}); rerun the same command to resume.") from exc
    print("REPRODUCE_CHECK_OK" if args.check_only else "REPRODUCE_INPUTS_READY", flush=True)


if __name__ == "__main__":
    main()
