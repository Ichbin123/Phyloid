"""Regression tests for SCITE paths when launched from temporary cwd / workers."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np

from phyloid.paper_utils import run_scite


def _run_scite_in_spawn_worker(binary: str):
    return run_scite(
        np.zeros((5, 3), dtype=np.int8),
        binary=binary,
        loops=10,
        sample_every=1,
        fp=0.01,
        fn=0.10,
        seed=7,
    )


def _make_fake_scite(root: Path) -> Path:
    executable = root / "third_party" / "SCITE" / "scite"
    executable.parent.mkdir(parents=True)
    executable.write_text(
        "#!/bin/sh\n"
        "cat > out_ml0.gv <<'EOF'\n"
        '4 -> 1;\n'
        '4 -> 2;\n'
        '4 -> 3;\n'
        "EOF\n"
        "printf '0\\t0\\t4 4 4\\n' > out.samples\n"
    )
    executable.chmod(0o755)
    return executable


def test_run_scite_resolves_relative_binary_before_changing_cwd(tmp_path, monkeypatch):
    _make_fake_scite(tmp_path)
    monkeypatch.chdir(tmp_path)

    result = _run_scite_in_spawn_worker("third_party/SCITE/scite")

    assert result["map_parent"].tolist() == [3, 3, 3]
    assert result["samples"].shape == (1, 3)
    assert Path(result["command"].split()[0]).is_absolute()


def test_run_scite_resolves_relative_binary_in_spawn_process_pool(tmp_path, monkeypatch):
    _make_fake_scite(tmp_path)
    monkeypatch.chdir(tmp_path)

    # macOS uses spawn by default; test that exact worker model on every OS.
    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        result = pool.submit(
            _run_scite_in_spawn_worker, "third_party/SCITE/scite"
        ).result(timeout=30)

    assert result["map_parent"].tolist() == [3, 3, 3]
    assert result["samples"].shape == (1, 3)
    assert Path(result["command"].split()[0]).is_absolute()
