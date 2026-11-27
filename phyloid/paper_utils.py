"""Shared helpers for the paper's analysis scripts (not part of the frozen protocol).

Everything that decides an assertion is delegated to the frozen modules
(``relation_evidence_cache``, ``relation_variants``, ``relation_conformal``), so
the scripts built on these helpers apply exactly the frozen rule.  This module
only adds bookkeeping: split generation identical to ``relation_variant_eval.py``,
per-case reductions, posterior relation frequencies, SCITE I/O, mutation-name
handling and path anonymisation.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.special import logsumexp

from .relation_conformal import coherent_relation_state
from .relation_evidence_cache import (
    ancestor_tensor,
    load_cache,
    prefix_evidence,
    scores_at_lambda,
    truth_tree_indices,
)
from .relation_variants import conformal_rank, pool_margin, state_at_threshold, wrong_signed_score

# --------------------------------------------------------------------------
# Conformal quantile and splits (bit-identical to scripts/relation_variant_eval.py)
# --------------------------------------------------------------------------


def q_conformal(values: Sequence[float], alpha: float) -> float:
    v = np.sort(np.asarray(values, dtype=np.float64))
    rank = conformal_rank(len(v), alpha)
    if rank > len(v):
        return math.inf
    return float(v[max(rank, 1) - 1])


def make_splits(counts: dict[str, int], cal_envs: Sequence[str], test_envs: Sequence[str],
                n_cal: int, n_test: int, reps: int, seed: int):
    """Same RNG consumption as relation_variant_eval.py.

    ``counts`` must be ordered like the evaluator's cache registry: calibration
    environments first, then test environments that are not calibration ones.
    """
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(reps):
        cal_idx, test_idx = {}, {}
        for name in counts:
            perm = rng.permutation(counts[name])
            if name in cal_envs:
                cal_idx[name] = perm[:n_cal]
                perm = perm[n_cal:]
            if name in test_envs:
                test_idx[name] = perm[:n_test]
        splits.append((cal_idx, test_idx))
    return splits


def registry_order(cal: Sequence[str], test: Sequence[str]) -> list[str]:
    out: list[str] = []
    for name in list(cal) + list(test):
        if name not in out:
            out.append(name)
    return out


def parse_named(values: Iterable[str]) -> list[tuple[str, str]]:
    out = []
    for value in values:
        if "=" not in value:
            raise SystemExit(f"expected NAME=PATH, got {value!r}")
        name, path = value.split("=", 1)
        out.append((name.strip(), path.strip()))
    return out


# --------------------------------------------------------------------------
# Per-case reductions
# --------------------------------------------------------------------------


@dataclass
class CaseReduction:
    """Margins/eligibility/score per K for one case under one rule at one lambda."""

    margins: dict[int, np.ndarray]
    eligible: dict[int, np.ndarray]
    R: dict[int, float]
    order: np.ndarray
    sorted_scores: np.ndarray
    truth_pos: int


def reduce_case(scores: np.ndarray, anc: np.ndarray, truth_index: int, ks: Sequence[int], rule: str,
                decimals: int | None, truth_anc: np.ndarray | None = None) -> CaseReduction:
    pe = prefix_evidence(scores, anc)
    margins, eligible, R = {}, {}, {}
    for k in ks:
        m, e = pool_margin(pe.cum_plus[k - 1], pe.cum_minus[k - 1], pe.sorted_scores[k - 1], rule, decimals)
        margins[k], eligible[k] = m, e
        R[k] = wrong_signed_score(m, e, truth_anc) if truth_anc is not None else math.nan
    pos = int(np.flatnonzero(pe.order == truth_index)[0]) if truth_index >= 0 else -1
    return CaseReduction(margins, eligible, R, pe.order, pe.sorted_scores, pos)


def deployed_state(margin: np.ndarray, eligible: np.ndarray, q: float, project: bool = True) -> np.ndarray:
    raw = state_at_threshold(margin, eligible, q)
    if project and math.isfinite(q):
        return coherent_relation_state(raw, margin)
    return raw


def familywise_error(state: np.ndarray, truth_anc: np.ndarray) -> bool:
    n = state.shape[0]
    off = ~np.eye(n, dtype=bool)
    return bool(np.any((state == 1) & ~truth_anc & off) or np.any((state == -1) & truth_anc & off))


def resolved(state: np.ndarray) -> float:
    n = state.shape[0]
    off = ~np.eye(n, dtype=bool)
    return float(np.mean(state[off] != 0))


def load_cache_bundle(path: str, lam: float):
    """Load a cache and return (cache, scores at lambda, ancestor tensor, truth indices, truth ancestry)."""

    cache = load_cache(path)
    scores = scores_at_lambda(cache["ll_null"], cache["ll_event"], lam)
    anc = ancestor_tensor(cache["trees"])
    tidx = truth_tree_indices(cache["trees"], cache["truth"])
    if np.any(tidx < 0):
        raise SystemExit(f"{path}: some truths are missing from the tree enumeration")
    return cache, scores, anc, tidx, anc[tidx]


def actual_event_types(cache) -> np.ndarray:
    return np.asarray([json.loads(str(e)).get("type", "none") for e in cache["event"]])


def parse_k_list(text: str, total: int) -> list[int]:
    ks = sorted({total if t.strip() == "full" else int(t) for t in str(text).split(",") if t.strip()})
    if ks[0] < 1 or ks[-1] > total:
        raise SystemExit(f"top-k must lie in [1, {total}]")
    return ks


# --------------------------------------------------------------------------
# Posterior relation frequencies
# --------------------------------------------------------------------------


def posterior_ancestry(scores: np.ndarray, anc: np.ndarray, top_k: int | None = None,
                       decimals: int = 12) -> np.ndarray:
    """P(i ancestral to j) under weights exp(score) over all trees or the top-K trees."""

    s = np.asarray(scores, dtype=np.float64)
    if top_k is not None and top_k < len(s):
        idx = np.argsort(-s, kind="stable")[:top_k]
        s, A = s[idx], anc[idx]
    else:
        A = anc
    w = np.exp(s - logsumexp(s))
    p = np.tensordot(w, A.astype(np.float64), axes=(0, 0))
    np.fill_diagonal(p, 0.0)
    return np.round(p, decimals)


def posterior_wrong_mass(p: np.ndarray, truth_anc: np.ndarray) -> float:
    n = p.shape[0]
    off = ~np.eye(n, dtype=bool)
    wrong = np.where(truth_anc, 1.0 - p, p)
    return float(np.max(wrong[off])) if n > 1 else 0.0


def posterior_state(p: np.ndarray, threshold: float, project: bool = True) -> np.ndarray:
    """Assert +1 when p > t, -1 when 1 - p > t, with t floored at 0.5 (never both sides)."""

    n = p.shape[0]
    state = np.zeros((n, n), dtype=np.int8)
    if math.isinf(threshold):
        return state
    t = max(float(threshold), 0.5)
    state[p > t] = 1
    state[(1.0 - p) > t] = -1
    np.fill_diagonal(state, 0)
    if project:
        state = coherent_relation_state(state, p - 0.5)
    return state


def fixed_cutoff_state(p: np.ndarray, cutoff: float, project: bool = True) -> np.ndarray:
    n = p.shape[0]
    state = np.zeros((n, n), dtype=np.int8)
    state[p >= cutoff] = 1
    state[p <= 1.0 - cutoff] = -1
    np.fill_diagonal(state, 0)
    if project:
        state = coherent_relation_state(state, p - 0.5)
    return state


def tree_state(anc_matrix: np.ndarray) -> np.ndarray:
    A = np.asarray(anc_matrix, dtype=bool)
    state = np.where(A, 1, -1).astype(np.int8)
    np.fill_diagonal(state, 0)
    return state


# --------------------------------------------------------------------------
# SCITE
# --------------------------------------------------------------------------


def write_scite_matrix(G: np.ndarray, path: Path) -> None:
    with open(path, "w") as fh:
        for row in np.asarray(G).T:
            fh.write(" ".join("3" if int(v) < 0 else str(int(v)) for v in row) + "\n")


def parse_scite_gv(path: Path, n: int) -> np.ndarray:
    parent = np.full(n, n, dtype=np.int64)
    for line in Path(path).read_text().splitlines():
        if "->" not in line:
            continue
        left, right = line.split("->", 1)
        left = left.strip().strip('"')
        right = right.split(";")[0].strip().strip('"')
        try:
            child = int(right.split()[0]) - 1
            par = int(left.split()[0]) - 1  # SCITE labels the root n+1 -> index n
        except ValueError:
            if left.lower().startswith("root"):
                par = n
            else:
                continue
        if 0 <= child < n:
            parent[child] = par
    return parent


def parse_scite_samples(path: Path, n: int) -> np.ndarray:
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        vec = [int(x) for x in parts[2].split()]
        if len(vec) == n:
            rows.append(vec)
    return np.asarray(rows, dtype=np.int64).reshape(-1, n)


def _resolve_executable(binary: str | Path) -> Path:
    """Resolve an executable before changing cwd for a subprocess.

    ``subprocess.run(..., cwd=tmp)`` resolves relative executable paths from
    ``tmp``, not from the caller's working directory.  Resolve both explicit
    relative paths (for example ``third_party/SCITE/scite``) and PATH entries
    to an absolute path while still in the caller's directory.
    """
    requested = str(binary)
    located = shutil.which(requested)
    if located is not None:
        executable = Path(located).expanduser().resolve()
    else:
        candidate = Path(requested).expanduser()
        if not candidate.is_absolute():
            candidate = Path.cwd() / candidate
        executable = candidate.resolve()

    if not executable.is_file():
        raise FileNotFoundError(
            f"SCITE binary {requested!r} not found from {Path.cwd()} "
            "(see scripts/install_scite.sh or set --scite-bin)"
        )
    if not os.access(executable, os.X_OK):
        raise PermissionError(f"SCITE binary {str(executable)!r} is not executable")
    return executable


def run_scite(G: np.ndarray, *, binary: str, loops: int, sample_every: int, fp: float, fn: float,
              seed: int, repetitions: int = 1, keep_dir: Path | None = None) -> dict:
    """Run SCITE once; return MAP parent, posterior parent samples and runtime."""

    # Resolve before setting cwd=tmp below.  Otherwise a relative path such as
    # third_party/SCITE/scite is looked up inside the temporary SCITE directory.
    binary_path = _resolve_executable(binary)
    m, n = np.asarray(G).shape
    tmp = Path(tempfile.mkdtemp(prefix="scite_")) if keep_dir is None else Path(keep_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    write_scite_matrix(G, tmp / "matrix.txt")
    cmd = [str(binary_path), "-i", "matrix.txt", "-n", str(n), "-m", str(m), "-r", str(repetitions),
           "-l", str(loops), "-fd", str(fp), "-ad", str(fn), "-p", str(sample_every),
           "-seed", str(seed), "-max_treelist_size", "1", "-o", "out"]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=tmp, text=True, capture_output=True)
    runtime = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"SCITE failed ({proc.returncode}): {proc.stderr[-1000:]}")
    gv = sorted(tmp.glob("out_ml*.gv"))
    if not gv:
        raise RuntimeError("SCITE wrote no MAP tree")
    out = {
        "map_parent": parse_scite_gv(gv[0], n),
        "samples": parse_scite_samples(tmp / "out.samples", n),
        "runtime": runtime,
        "command": " ".join(cmd),
    }
    if keep_dir is None:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


# --------------------------------------------------------------------------
# Mutation names
# --------------------------------------------------------------------------

_R_NAME = re.compile(r"[^A-Za-z0-9._]")


def r_name(name: str) -> str:
    """Normalise a variant name the way R's make.names does for these tables."""

    return _R_NAME.sub(".", str(name))


def gene_of(name: str) -> str:
    return re.split(r"[:_.]", str(name), maxsplit=1)[0]


def insertion_site(name: str) -> str | None:
    m = re.match(r"^([A-Za-z0-9]+)_INS_(chr[0-9XY]+:[0-9]+)", str(name))
    return f"{m.group(1)}@{m.group(2)}" if m else None


# --------------------------------------------------------------------------
# Anonymisation
# --------------------------------------------------------------------------

_HOME = re.compile(r"(/Users/[^/\"']+|/home/[^/\"']+|[A-Za-z]:\\\\Users\\\\[^\\\\\"']+)")


def anonymise_text(text: str, repo_names: Sequence[str] = ("phyloid_relation_conformal_release",)) -> str:
    """Replace absolute home paths by repository-relative ones (``<repo>/...``)."""

    for repo in repo_names:
        text = re.sub(r"(/Users/[^\"']*?|/home/[^\"']*?)/" + re.escape(repo) + r"/", "<repo>/", text)
    return _HOME.sub("<home>", text)


_REPO_ROOT = Path(__file__).resolve().parents[1]


def portable_path(path) -> str:
    """Path for provenance records: relative to the repository if inside it, else the file name only.

    Absolute paths can contain the user's home directory, which identifies the author in a
    double-blind submission.  Execution still uses the real path; only what is *recorded* changes.
    """

    text = str(path)
    p = Path(text)
    if not p.is_absolute():
        return text
    try:
        return str(p.resolve().relative_to(_REPO_ROOT))
    except (ValueError, OSError):
        return p.name


def portable_command(argv: Sequence[str]) -> str:
    """Command line for provenance records, with absolute paths made portable (see ``portable_path``)."""

    tokens = []
    for token in argv:
        if "=" in token and not token.startswith("-"):
            name, value = token.split("=", 1)
            tokens.append(f"{name}={portable_path(value)}" if value.startswith("/") else token)
        else:
            tokens.append(portable_path(token) if token.startswith("/") else token)
    return anonymise_text(" ".join(tokens))
