"""Regression checks for the paper reproduction cache dependency boundary.

Scheduling tests use structurally valid, explicitly synthetic caches under
pytest's temporary directories.  The final test runs the unchanged scientific
cache builder on two small cases and verifies recovery from case checkpoints.
No test writes into the paper's results directory.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from phyloid.likelihood import LikelihoodConfig
from phyloid.trees import enumerate_rooted_trees
from scripts import prepare_reproduction as prep


REPO = Path(__file__).resolve().parents[1]
ISA = "final_n5_m100_isa"
MIX = "final_n5_m100_mix10"


@pytest.fixture
def protocol():
    return json.loads((REPO / "protocol/relation_final_protocol.json").read_text())


@pytest.fixture
def tiny_specs(monkeypatch):
    """Keep released seeds/environments; make only temporary test sizes tiny."""
    specs = dict(prep.CACHE_SPECS)
    for name in (ISA, MIX):
        specs[name] = replace(specs[name], n=3, m=8, cases=2)
    monkeypatch.setattr(prep, "CACHE_SPECS", specs)
    return specs


def _synthetic_cache(path: Path, spec, protocol, *, mutation=None):
    """Create a format-valid scheduling fixture, not experimental evidence."""
    trees = np.stack(list(enumerate_rooted_trees(spec.n)))
    likelihood = asdict(LikelihoodConfig())
    likelihood.pop("event_penalty")
    manifest = {
        "format_version": "relation_evidence_cache_v1",
        "simulation_args": spec.simulation_args(),
        "likelihood_config": likelihood,
        "tree_count": len(trees),
        "code_sha256": dict(protocol["code_sha256"]),
        "test_fixture": True,
    }
    values = {
        "format_version": np.asarray("relation_evidence_cache_v1"),
        "environment": np.asarray(
            spec.environment if spec.environment != "mixture"
            else f"mixture_p{spec.event_prob:g}"
        ),
        "trees": trees,
        "ll_null": np.full((spec.cases, len(trees)), -10.0),
        "ll_event": np.full((spec.cases, len(trees)), -9.0),
        "truth": np.tile(trees[0], (spec.cases, 1)),
        "G": np.zeros((spec.cases, spec.m, spec.n), dtype=np.int8),
        "prior": np.asarray(["uniform"] * spec.cases),
        "event": np.asarray([json.dumps({"type": "none"})] * spec.cases),
        "case_model": np.asarray([
            "isa" if spec.environment == "mixture" else spec.environment
        ] * spec.cases),
    }
    if mutation is not None:
        mutation(manifest, values)
    values["manifest_json"] = np.asarray(json.dumps(manifest))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **values)
    return path


def _fake_builder(monkeypatch, specs, protocol, calls):
    def run(command, *, check, **kwargs):
        assert check is True
        assert isinstance(command, list)
        calls.append(command)
        out = Path(command[command.index("--out-dir") + 1])
        _synthetic_cache(out / "evidence_cache.npz", specs[out.name], protocol)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(prep.subprocess, "run", run)


def _forbid_build(monkeypatch):
    def run(*args, **kwargs):
        pytest.fail("a cache build was launched before all prerequisites were checked")

    monkeypatch.setattr(prep.subprocess, "run", run)


def test_builds_only_missing_isa_and_preserves_finished_mix(
    tmp_path, monkeypatch, tiny_specs, protocol
):
    cache_root = tmp_path / "cache directory with spaces"
    mix = _synthetic_cache(
        cache_root / MIX / "evidence_cache.npz", tiny_specs[MIX], protocol
    )
    before = mix.read_bytes()
    assert not (mix.parent / "cases").exists()
    calls = []
    _fake_builder(monkeypatch, tiny_specs, protocol, calls)

    prep.prepare_caches([MIX, ISA], cache_root, 2, "auto", False, protocol)

    assert len(calls) == 1
    assert calls[0][0] == sys.executable
    assert calls[0][calls[0].index("--out-dir") + 1] == str(cache_root / ISA)
    assert calls[0][calls[0].index("--seed") + 1] == "33001"
    assert calls[0][calls[0].index("--environment") + 1] == "isa"
    assert mix.read_bytes() == before
    assert not (mix.parent / "cases").exists()
    assert (cache_root / ISA / "evidence_cache.npz").is_file()


def test_sim_only_does_not_require_or_build_caches(tmp_path, monkeypatch, protocol):
    assert prep.required_caches(["sim"]) == []
    _forbid_build(monkeypatch)
    cache_root = tmp_path / "absent_cache"
    prep.prepare_caches([], cache_root, 1, "auto", False, protocol)
    assert not cache_root.exists()


def test_cache_selection_is_ordered_and_deduplicated():
    selected = prep.required_caches(["caches"], [ISA, MIX, ISA])
    assert selected == [name for name in prep.CACHE_SPECS if name in {ISA, MIX}]
    full = prep.required_caches(["caches"])
    assert full == list(prep.CACHE_SPECS)
    confirm = prep.required_caches(["confirm"])
    assert len(confirm) == 6
    assert set(confirm) == {
        ISA, MIX, "final_n4_m30_isa", "final_n4_m30_mix10",
        "final_n4_m30_dollo1", "final_n4_m30_parallel1",
    }
    assert prep.required_caches(["confirm", "confirm", "sim"]) == confirm


@pytest.mark.parametrize("mode", ["auto", "1", "0"])
def test_finished_cache_without_case_files_is_never_rebuilt(
    tmp_path, monkeypatch, tiny_specs, protocol, mode
):
    path = _synthetic_cache(
        tmp_path / ISA / "evidence_cache.npz", tiny_specs[ISA], protocol
    )
    before = path.read_bytes()
    _forbid_build(monkeypatch)
    prep.prepare_caches([ISA], tmp_path, 1, mode, False, protocol)
    assert path.read_bytes() == before
    assert not (path.parent / "cases").exists()


def test_build_disabled_lists_all_missing_caches_before_mutating(
    tmp_path, monkeypatch, tiny_specs, protocol, capsys
):
    cache_root = tmp_path / "does_not_exist"
    _forbid_build(monkeypatch)
    with pytest.raises(ValueError) as error:
        prep.prepare_caches([ISA, MIX], cache_root, 1, "0", False, protocol)
    message = capsys.readouterr().out + str(error.value)
    assert ISA in message and MIX in message
    assert not cache_root.exists()


@pytest.mark.parametrize("bad", ["seed", "code", "shape", "format", "corrupt"])
def test_invalid_existing_cache_fails_before_any_missing_cache_is_built(
    tmp_path, monkeypatch, tiny_specs, protocol, bad
):
    def mutate(manifest, values):
        if bad == "seed":
            manifest["simulation_args"]["seed"] += 1
        elif bad == "code":
            manifest["code_sha256"]["phyloid/likelihood.py"] = "0" * 64
        elif bad == "shape":
            values["ll_event"] = values["ll_event"][:, :-1]
        elif bad == "format":
            values["format_version"] = np.asarray("wrong_cache_v0")

    path = tmp_path / MIX / "evidence_cache.npz"
    if bad == "corrupt":
        path.parent.mkdir(parents=True)
        path.write_bytes(b"this is not an NPZ archive")
    else:
        _synthetic_cache(path, tiny_specs[MIX], protocol, mutation=mutate)
    _forbid_build(monkeypatch)
    # The missing cache deliberately comes first, exercising a complete preflight.
    with pytest.raises(ValueError):
        prep.prepare_caches([ISA, MIX], tmp_path, 1, "auto", False, protocol)
    assert not (tmp_path / ISA).exists()


def test_builder_success_without_valid_output_is_not_accepted(
    tmp_path, monkeypatch, tiny_specs, protocol
):
    calls = []

    def run(command, *, check, **kwargs):
        assert check
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(prep.subprocess, "run", run)
    with pytest.raises(ValueError):
        prep.prepare_caches([ISA], tmp_path, 1, "auto", False, protocol)
    assert len(calls) == 1
    assert not (tmp_path / ISA / "evidence_cache.npz").exists()


def test_check_only_prints_plan_without_building(
    tmp_path, monkeypatch, tiny_specs, protocol, capsys
):
    cache_root = tmp_path / "not_created"
    _forbid_build(monkeypatch)
    prep.prepare_caches([ISA, MIX], cache_root, 2, "auto", True, protocol)
    output = capsys.readouterr().out
    assert ISA in output and MIX in output
    assert not cache_root.exists()


def test_corrupt_case_checkpoint_is_rejected_before_building_other_caches(
    tmp_path, monkeypatch, tiny_specs, protocol
):
    out = tmp_path / ISA
    cache = _synthetic_cache(out / "evidence_cache.npz", tiny_specs[ISA], protocol)
    with np.load(cache, allow_pickle=False) as data:
        simulation = {
            key: data[key].copy()
            for key in ("G", "truth", "prior", "event", "case_model")
        }
        null = data["ll_null"][0].copy()
        event = data["ll_event"][0].copy()
    np.savez_compressed(out / "simulated.npz", **simulation)
    (out / "simulation_args.json").write_text(json.dumps(tiny_specs[ISA].simulation_args()))
    cache.unlink()
    (out / "cases").mkdir()
    shard = out / "cases/case_00000.npz"
    shard.write_bytes(b"truncated scored-case archive")
    _forbid_build(monkeypatch)

    with pytest.raises(ValueError, match="invalid checkpoint"):
        prep.prepare_caches([MIX, ISA], tmp_path, 1, "auto", False, protocol)
    assert not (tmp_path / MIX).exists()
    assert shard.read_bytes() == b"truncated scored-case archive"

    # An abandoned atomic-write temporary file is not a completed checkpoint.
    np.savez(shard, ll_null=null, ll_event=event, seconds=np.asarray(0.5))
    (out / "cases/case_00001.tmp.npz").write_bytes(b"interrupted temporary write")
    prep.check_resume(out, tiny_specs[ISA], protocol)


def test_sim_preflight_requires_repetitions_and_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(prep.importlib.util, "find_spec", lambda name: object())
    for group in ("n4", "n5"):
        folder = tmp_path / "final" / group
        folder.mkdir(parents=True)
        (folder / "variant_eval_summary.csv").write_text("test fixture\n")
    errors = prep.check_inputs(["sim"], [], tmp_path, tmp_path / "unused_scite")
    assert len(errors) == 4
    for group in ("n4", "n5"):
        for filename in ("variant_eval_reps.csv", "summary.json"):
            assert any(str(tmp_path / "final" / group / filename) in error for error in errors)
    # A selected confirm stage is the producer of all three input files.
    assert prep.check_inputs(["confirm", "sim"], [], tmp_path, tmp_path / "unused_scite") == []


@pytest.mark.parametrize("step,missing", [
    ("events", {"pandas"}),
    ("anonymize", {"scipy", "torch"}),
])
def test_standalone_stage_dependency_preflight(step, missing, monkeypatch, tmp_path):
    inspected = set()

    def find_spec(name):
        inspected.add(name)
        return None if name in missing else object()

    monkeypatch.setattr(prep.importlib.util, "find_spec", find_spec)
    errors = prep.check_inputs(
        [step], prep.required_caches([step]), REPO / "results/relation_conformal",
        tmp_path / "unused_scite",
    )
    assert missing <= inspected
    assert len(errors) == 1
    assert "missing Python dependencies" in errors[0]
    assert ", ".join(sorted(missing)) in errors[0]


def test_build_command_preserves_paths_and_released_settings(tmp_path, tiny_specs):
    cache_root = tmp_path / "directory with spaces"
    command = prep.build_command(ISA, tiny_specs[ISA], cache_root, 3)
    assert command[0] == sys.executable
    assert Path(command[1]).name == "build_relation_evidence_cache.py"
    assert command[command.index("--out-dir") + 1] == str(cache_root / ISA)
    assert command[command.index("--workers") + 1] == "3"
    for option, expected in (
        ("--n", "3"), ("--m", "8"), ("--cases", "2"),
        ("--seed", "33001"), ("--environment", "isa"),
    ):
        assert command[command.index(option) + 1] == expected


def test_all_frozen_scientific_files_are_unchanged(protocol):
    assert len(protocol["code_sha256"]) == 11
    for relative_path, expected in protocol["code_sha256"].items():
        actual = hashlib.sha256((REPO / relative_path).read_bytes()).hexdigest()
        assert actual == expected, relative_path


def _shell_environment(tmp_path, steps):
    return {
        **os.environ,
        "STEPS": steps,
        "PYTHON": sys.executable,
        "CACHE": str(tmp_path / "missing cache directory"),
        "RES": str(REPO / "results/relation_conformal"),
        "OUT": str(tmp_path / "paper outputs with spaces"),
        "BUILD_CACHES": "auto",
        "CHECK_ONLY": "0",
        "CACHE_NAMES": "",
        "WORKERS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


def test_shell_sim_only_reproduces_tables_without_cache(tmp_path):
    env = _shell_environment(tmp_path, "sim")
    result = subprocess.run(
        ["bash", str(REPO / "scripts/run_reproduce_all.sh")],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "REPRODUCE_ALL_OK (steps: sim)" in result.stdout
    assert (Path(env["OUT"]) / "tables/table1.tex").is_file()
    assert not Path(env["CACHE"]).exists()


def test_shell_missing_scite_fails_before_any_cache_build(tmp_path):
    env = _shell_environment(tmp_path, "scite")
    env["SCITE_BIN"] = str(tmp_path / "uninstalled SCITE/scite")
    result = subprocess.run(
        ["bash", str(REPO / "scripts/run_reproduce_all.sh")],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 0
    assert "SCITE is not executable" in result.stdout + result.stderr
    assert MIX in result.stdout
    assert not any(line.startswith("CACHE_BUILD ") for line in result.stdout.splitlines())
    assert not Path(env["CACHE"]).exists()
    assert not Path(env["OUT"]).exists()



def test_shell_explicit_cache_step_respects_build_disabled(tmp_path):
    env = _shell_environment(tmp_path, "caches")
    env["CACHE_NAMES"] = ISA
    env["BUILD_CACHES"] = "0"
    result = subprocess.run(
        ["bash", str(REPO / "scripts/run_reproduce_all.sh")],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 0
    assert "1 required cache(s) missing" in result.stdout + result.stderr
    assert ISA in result.stdout
    assert not any(line.startswith("CACHE_BUILD ") for line in result.stdout.splitlines())
    assert not Path(env["CACHE"]).exists()
    assert not Path(env["OUT"]).exists()

def test_real_small_cache_build_and_checkpoint_resume(tmp_path, tiny_specs, protocol):
    """Execute the genuine builder twice; the second pass only reassembles."""
    cache_root = tmp_path / "real builder cache with spaces"
    prep.prepare_caches([ISA], cache_root, 1, "auto", False, protocol)
    out = cache_root / ISA
    cache = out / "evidence_cache.npz"
    prep.validate_cache(cache, tiny_specs[ISA], protocol)
    with np.load(cache, allow_pickle=False) as data:
        before = {key: data[key].copy() for key in ("G", "truth", "ll_null", "ll_event")}
    cases = sorted((out / "cases").glob("case_*.npz"))
    assert len(cases) == 2
    fingerprints = {case.name: (case.stat().st_mtime_ns, case.read_bytes()) for case in cases}

    cache.unlink()
    prep.prepare_caches([ISA], cache_root, 1, "auto", False, protocol)

    prep.validate_cache(cache, tiny_specs[ISA], protocol)
    assert fingerprints == {
        case.name: (case.stat().st_mtime_ns, case.read_bytes()) for case in cases
    }
    with np.load(cache, allow_pickle=False) as data:
        for key, expected in before.items():
            np.testing.assert_array_equal(data[key], expected)
