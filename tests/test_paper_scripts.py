"""End-to-end tests of the paper scripts on tiny exhaustive caches (n = 3).

The key checks are consistency with the frozen evaluator ``relation_variant_eval.py``:
* ``relation_event_stratified_eval.py`` reproduces its FWER and resolution exactly;
* the floor-margin row of ``relation_baselines.py`` equals its full-K floor4 row;
* ``relation_pool_eval.py`` on pools that contain every tree equals its full-K rows.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args, cwd=REPO):
    proc = subprocess.run([PY, *map(str, args)], cwd=cwd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    return proc.stdout


@pytest.fixture(scope="module")
def caches(tmp_path_factory):
    root = tmp_path_factory.mktemp("caches")
    out = {}
    for name, extra in (("mix", ["--environment", "mixture", "--event-prob", "0.4", "--seed", "9101"]),
                        ("isa", ["--environment", "isa", "--seed", "9102"]),
                        ("loss", ["--environment", "dollo1", "--seed", "9103"])):
        d = root / name
        run("scripts/build_relation_evidence_cache.py", "--n", 3, "--m", 20, "--cases", 60, "--workers", 1,
            "--out-dir", d, *extra)
        out[name] = d / "evidence_cache.npz"
    return out


def test_count_actual_events(caches, tmp_path):
    csv = tmp_path / "ev.csv"
    run("scripts/count_actual_events.py", "--cache", f"loss={caches['loss']}", "--cache", f"mix={caches['mix']}",
        "--out", csv)
    df = pd.read_csv(csv)
    assert (df.labelled_event_cases >= df.actual_event_cases).all()
    loss = df[df.cache == "loss"].iloc[0]
    assert loss.labelled_event_cases == 60 and loss.actual_loss == loss.actual_event_cases


def test_stratified_eval_reproduces_frozen_evaluator(caches, tmp_path):
    common = ["--lambdas", "6"] if False else []
    ref = tmp_path / "ref"
    run("scripts/relation_variant_eval.py", "--cal", f"mix={caches['mix']}", "--test", f"mix={caches['mix']}",
        "--test", f"loss={caches['loss']}", "--lambdas", "6", "--top-k", "2,5,full", "--rules", "floor4",
        "--calibration-cases", 20, "--test-cases", 30, "--reps", 6, "--seed", 5, "--out-dir", ref, *common)
    out = tmp_path / "strat"
    run("scripts/relation_event_stratified_eval.py", "--cal", f"mix={caches['mix']}", "--test", f"mix={caches['mix']}",
        "--test", f"loss={caches['loss']}", "--lam", "6", "--top-k", "2,5,full", "--rule", "floor4",
        "--calibration-cases", 20, "--test-cases", 30, "--reps", 6, "--seed", 5,
        "--reference", ref / "variant_eval_summary.csv", "--out-dir", out)
    check = json.loads((out / "stratified_run.json").read_text())["reference_check"]
    assert check["compared_values"] == 12 and check["max_abs_diff"] < 1e-12
    s = pd.read_csv(out / "stratified_summary.csv")
    assert set(s.stratum) >= {"all", "event", "event_free"}


def test_baselines_floor_row_matches_frozen_evaluator(caches, tmp_path):
    ref = tmp_path / "ref"
    run("scripts/relation_variant_eval.py", "--cal", f"mix={caches['mix']}", "--lambdas", "6", "--top-k", "full",
        "--rules", "floor4", "--calibration-cases", 20, "--test-cases", 30, "--reps", 8, "--seed", 11, "--out-dir", ref)
    out = tmp_path / "base"
    run("scripts/relation_baselines.py", "--cache", caches["mix"], "--calibration-cases", 20, "--test-cases", 30,
        "--reps", 8, "--seed", 11, "--posterior-k", "2,full", "--out-dir", out)
    b = pd.read_csv(out / "baselines_summary.csv").set_index("method")
    r = pd.read_csv(ref / "variant_eval_summary.csv")
    r = r[(r.method == "floor4")].iloc[0]
    assert abs(b.loc["floor_margin_calibrated", "fwer"] - r.calibrated_error) < 1e-12
    assert abs(b.loc["floor_margin_calibrated", "resolved"] - r.mean_resolved) < 1e-12
    assert b.loc["best_tree", "resolved"] == 1.0
    assert b.loc["per_relation_bonferroni", "resolved"] <= b.loc["per_relation_alpha", "resolved"] + 1e-12


def test_pool_eval_with_complete_pools_matches_exhaustive(caches, tmp_path):
    from phyloid.relation_evidence_cache import load_cache

    c = load_cache(caches["mix"])
    C, T = c["ll_null"].shape
    pool = tmp_path / "pool_cache.npz"
    np.savez_compressed(pool, format_version=np.asarray("relation_pool_cache_v1"), G=c["G"], truth=c["truth"],
                        prior=c["prior"], event=c["event"], case_model=c["case_model"],
                        offsets=np.arange(C + 1) * T, trees=np.tile(c["trees"], (C, 1)).astype(np.int16),
                        ll_null=c["ll_null"].ravel(), ll_event=c["ll_event"].ravel(), truth_in_pool=np.ones(C, bool),
                        scite_seconds=np.zeros(C), score_seconds=np.zeros(C),
                        manifest_json=np.asarray(json.dumps({"simulation_args": {}})))
    ref = tmp_path / "ref"
    run("scripts/relation_variant_eval.py", "--cal", f"mix={caches['mix']}", "--lambdas", "6", "--top-k", "2,full",
        "--rules", "floor4", "--calibration-cases", 20, "--test-cases", 30, "--reps", 6, "--seed", 3, "--out-dir", ref)
    out = tmp_path / "pe"
    run("scripts/relation_pool_eval.py", "--cal", f"mix={pool}", "--test", f"mix={pool}", "--top-k", "2,full",
        "--calibration-cases", 20, "--test-cases", 30, "--reps", 6, "--seed", 3, "--out-dir", out)
    pe = pd.read_csv(out / "pool_eval_summary.csv")
    r = pd.read_csv(ref / "variant_eval_summary.csv")
    for tok, k in (("2", 2), ("full", T)):
        a = pe[pe.top_k.astype(str) == tok].iloc[0]
        f = r[(r.method == "floor4") & (r.top_k == k)].iloc[0]
        t = r[(r.method == "tree") & (r.top_k == k)].iloc[0]
        assert abs(a.fwer - f.calibrated_error) < 1e-12 and abs(a.resolved - f.mean_resolved) < 1e-12
        assert abs(a.tree_resolved - t.mean_resolved) < 1e-12


def test_tradeoff_figure(caches, tmp_path):
    sweep, robust = tmp_path / "sweep", tmp_path / "robust"
    tests = ["--test", f"mix10={caches['mix']}", "--test", f"isa={caches['isa']}", "--test", f"dollo1={caches['loss']}",
             "--test", f"parallel1={caches['mix']}"]
    # parallel1 reuses the mixture cache only to exercise the code path (names must differ from paths)
    run("scripts/relation_variant_eval.py", "--cal", f"mix10={caches['mix']}", "--test", f"mix10={caches['mix']}",
        "--test", f"isa={caches['isa']}", "--test", f"dollo1={caches['loss']}", "--lambdas", "2,6,inf",
        "--top-k", "full", "--rules", "floor4", "--calibration-cases", 15, "--test-cases", 20, "--reps", 4,
        "--seed", 1, "--out-dir", sweep)
    run("scripts/relation_variant_eval.py", "--cal", f"mix10={caches['mix']}", "--cal", f"dollo1={caches['loss']}",
        "--test", f"mix10={caches['mix']}", "--test", f"isa={caches['isa']}", "--test", f"dollo1={caches['loss']}",
        "--lambdas", "6", "--top-k", "full", "--rules", "floor4", "--calibration-cases", 15, "--test-cases", 20,
        "--reps", 4, "--seed", 1, "--out-dir", robust)
    s = pd.read_csv(sweep / "variant_eval_summary.csv")
    # add a synthetic parallel1 row set so that the figure script finds all four environments
    for d in (sweep, robust):
        df = pd.read_csv(d / "variant_eval_summary.csv")
        extra = df[df.test_env == "dollo1"].copy()
        extra["test_env"] = "parallel1"
        pd.concat([df, extra]).to_csv(d / "variant_eval_summary.csv", index=False)
    out = tmp_path / "fig"
    run("scripts/make_tradeoff_figure.py", "--sweep", sweep / "variant_eval_summary.csv", "--robust",
        robust / "variant_eval_summary.csv", "--out-dir", out)
    tex = (out / "S3_tradeoff_n4.tex").read_text()
    assert r"10\% mixture" in tex and r"10\\%" not in tex
    assert (out / "fig1_tradeoff.pdf").exists() and len(s)


def test_anonymize(tmp_path):
    secret = "/Users/someone/Desktop/phyloid_relation_conformal_release/phyloid/likelihood.py"
    j = tmp_path / "summary.json"
    j.write_text(json.dumps({"code_sha256": {secret: "abc"}}))
    npz = tmp_path / "evidence_cache.npz"
    np.savez_compressed(npz, x=np.arange(3), manifest_json=np.asarray(json.dumps({"code_sha256": {secret: "abc"}})))
    proc = subprocess.run([PY, "scripts/anonymize_outputs.py", "--check", str(tmp_path)], cwd=REPO,
                          capture_output=True, text=True)
    assert proc.returncode == 1
    run("scripts/anonymize_outputs.py", "--log", tmp_path / "log.csv", tmp_path)
    assert "someone" not in j.read_text() and "<repo>/phyloid/likelihood.py" in j.read_text()
    with np.load(npz) as d:
        assert "someone" not in str(d["manifest_json"]) and d["x"].tolist() == [0, 1, 2]
    proc = subprocess.run([PY, "scripts/anonymize_outputs.py", "--check", str(tmp_path)], cwd=REPO,
                          capture_output=True, text=True)
    assert proc.returncode == 0


def test_portable_paths_hide_home_directories():
    from phyloid.paper_utils import _REPO_ROOT, portable_command, portable_path

    assert portable_path("/Users/someone/tools/scite") == "scite"
    assert portable_path(str(_REPO_ROOT / "third_party" / "SCITE" / "scite")) == "third_party/SCITE/scite"
    assert portable_path("third_party/SCITE/scite") == "third_party/SCITE/scite"
    cmd = portable_command(["python", "x.py", "--cal", "b10=/home/bob/c.npz", "/Users/a/b.npz"])
    assert "/home/" not in cmd and "/Users/" not in cmd
