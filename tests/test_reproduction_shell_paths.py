"""Exercise Bash argument forwarding with real preflight and harmless runners.

The caches below are explicitly synthetic scheduling fixtures. Every scientific
runner is replaced by an argv recorder, so these tests never score n=5 cases or
write paper results. The real preflight still validates the released parameters,
code hashes, dependency availability and cache arrays before the shell proceeds.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from phyloid.trees import enumerate_rooted_trees
from scripts import prepare_reproduction as prep


REPO = Path(__file__).resolve().parents[1]
MIX = "final_n5_m100_mix10"


@pytest.fixture(scope="module")
def shell_cache_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("shell cache fixtures with spaces")
    protocol = json.loads((REPO / "protocol/relation_final_protocol.json").read_text())
    trees_by_n = {}
    for name, spec in prep.CACHE_SPECS.items():
        if spec.n not in trees_by_n:
            trees_by_n[spec.n] = np.stack(list(enumerate_rooted_trees(spec.n)))
        trees = trees_by_n[spec.n]
        manifest = {
            "format_version": prep.FORMAT,
            "simulation_args": spec.simulation_args(),
            "likelihood_config": prep.LIKELIHOOD_CONFIG,
            "code_sha256": protocol["code_sha256"],
            "test_fixture": "synthetic shell scheduling fixture; not experimental evidence",
        }
        folder = root / name
        folder.mkdir()
        np.savez_compressed(
            folder / "evidence_cache.npz",
            format_version=np.asarray(prep.FORMAT),
            environment=np.asarray(
                f"mixture_p{spec.event_prob:g}" if spec.environment == "mixture"
                else spec.environment
            ),
            manifest_json=np.asarray(json.dumps(manifest)),
            trees=trees,
            truth=np.tile(trees[0], (spec.cases, 1)),
            G=np.zeros((spec.cases, spec.m, spec.n), dtype=np.int8),
            ll_null=np.full((spec.cases, len(trees)), -10.0),
            ll_event=np.full((spec.cases, len(trees)), -9.0),
            prior=np.asarray(["uniform"] * spec.cases),
            event=np.asarray([json.dumps({"type": "none"})] * spec.cases),
            case_model=np.asarray([
                "isa" if spec.environment == "mixture" else spec.environment
            ] * spec.cases),
        )
    return root


def _wrapper(tmp_path):
    """Run preflight for real, but only record downstream scientific commands."""
    folder = tmp_path / "python executable with spaces"
    folder.mkdir()
    recorder = folder / "record arguments.py"
    recorder.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['REPRODUCTION_ARGV_LOG'], 'a') as stream:\n"
        "    stream.write(json.dumps(args) + '\\n')\n"
        "if args[0] == 'scripts/prepare_reproduction.py':\n"
        "    os.execv(sys.executable, [sys.executable, *args])\n"
        "if '--out-dir' in args:\n"
        "    Path(args[args.index('--out-dir') + 1]).mkdir(parents=True, exist_ok=True)\n"
    )
    executable = folder / "python wrapper"
    executable.write_text('#!/bin/sh\nexec "$REPRODUCTION_REAL_PYTHON" "$REPRODUCTION_RECORDER" "$@"\n')
    executable.chmod(0o755)
    return executable, recorder


def _fake_scite(tmp_path):
    folder = tmp_path / "SCITE executable with spaces"
    folder.mkdir()
    executable = folder / "scite"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    return executable


def _run_shell(tmp_path, cache_root, *, steps, binary, path_dir=None):
    wrapper, recorder = _wrapper(tmp_path)
    log = tmp_path / "recorded arguments.jsonl"
    res = tmp_path / "result root with spaces"
    out = tmp_path / "paper output with spaces"
    env = os.environ.copy()
    env.update({
        "PYTHON": str(wrapper),
        "REPRODUCTION_REAL_PYTHON": sys.executable,
        "REPRODUCTION_RECORDER": str(recorder),
        "REPRODUCTION_ARGV_LOG": str(log),
        "CACHE": str(cache_root),
        "RES": str(res),
        "OUT": str(out),
        "STEPS": steps,
        "SCITE_BIN": str(binary),
        "WORKERS": "2",
        "BUILD_CACHES": "0",  # guarantee no real scoring if a fixture is missing
        "CHECK_ONLY": "0",
        "CACHE_NAMES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    if path_dir is not None:
        env["PATH"] = str(path_dir) + os.pathsep + env.get("PATH", "")
    proc = subprocess.run(
        ["bash", str(REPO / "scripts/run_reproduce_all.sh")],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "REPRODUCE_INPUTS_READY" in proc.stdout
    assert "REPRODUCE_ALL_OK" in proc.stdout
    assert "CACHE_BUILD " not in proc.stdout
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls[0][0] == "scripts/prepare_reproduction.py"
    return calls[1:], res, out


def _values(args, option):
    return [args[i + 1] for i, value in enumerate(args) if value == option]


def test_all_downstream_steps_keep_paths_with_spaces_in_single_arguments(
    tmp_path, shell_cache_root,
):
    binary = _fake_scite(tmp_path)
    before = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in shell_cache_root.glob("*/evidence_cache.npz")
    }
    calls, res, out = _run_shell(
        tmp_path, shell_cache_root,
        steps="confirm sim events tradeoff scite baselines real realtables clones anonymize",
        binary=binary,
    )
    assert Counter(Path(args[0]).name for args in calls) == {
        "relation_variant_eval.py": 4,
        "make_sim_tables.py": 1,
        "count_actual_events.py": 11,
        "relation_event_stratified_eval.py": 2,
        "make_tradeoff_figure.py": 1,
        "run_scite_on_cache.py": 1,
        "relation_baselines.py": 1,
        "apply_relation_to_real.py": 3,
        "check_real_with_cache.py": 2,
        "make_real_tables.py": 1,
        "compare_clone_tables.py": 1,
        "anonymize_outputs.py": 2,
    }
    # Every file-valued option in these calls must contain its complete root;
    # splitting a quoted path at a space fails this check immediately.
    options = {
        "--cal", "--test", "--fit-cache", "--cache", "--final", "--out-dir", "--out",
        "--reference", "--sweep", "--robust", "--from-csv", "--tex", "--run", "--run-dir",
        "--scite-dir", "--log",
    }
    roots = tuple(str(root) for root in (shell_cache_root, res, out))
    for args in calls:
        for option in options:
            for value in _values(args, option):
                path = value.split("=", 1)[-1]
                assert path.startswith(roots), (args[0], option, value)
    event_inputs = {
        value for args in calls if Path(args[0]).name == "count_actual_events.py"
        for value in _values(args, "--cache")
    }
    assert event_inputs == {
        f"{name}={shell_cache_root / name / 'evidence_cache.npz'}"
        for name in prep.CACHE_SPECS
    }
    baselines = next(args for args in calls if Path(args[0]).name == "relation_baselines.py")
    assert _values(baselines, "--scite-dir") == [str(res / "scite" / MIX)]
    anonymize = [args[1:] for args in calls if Path(args[0]).name == "anonymize_outputs.py"]
    assert anonymize == [
        ["--log", str(out / "ANONYMIZATION_LOG.csv"), str(res), str(out)],
        ["--check", str(res), str(out)],
    ]
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in before.items())


@pytest.mark.parametrize("lookup", ["relative", "path"])
def test_scite_executable_is_absolute_before_runner_changes_directory(
    tmp_path, shell_cache_root, lookup,
):
    executable = _fake_scite(tmp_path)
    binary = os.path.relpath(executable, REPO) if lookup == "relative" else "scite"
    calls, _, _ = _run_shell(
        tmp_path, shell_cache_root, steps="scite", binary=binary,
        path_dir=executable.parent if lookup == "path" else None,
    )
    assert len(calls) == 1
    args = calls[0]
    assert args[0] == "scripts/run_scite_on_cache.py"
    assert _values(args, "--cache") == [str(shell_cache_root / MIX / "evidence_cache.npz")]
    forwarded = Path(_values(args, "--scite-bin")[0])
    assert forwarded.is_absolute()
    assert forwarded.resolve() == executable.resolve()
    unrelated = tmp_path / "different" / "temporary working directory"
    unrelated.mkdir(parents=True)
    assert subprocess.run([str(forwarded)], cwd=unrelated, check=True).returncode == 0
