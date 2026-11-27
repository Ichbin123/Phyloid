"""State-conditioned dense value ranking for Phyloid v0.6.4.

v0.6.4 replaces sparse corridor classification with a dense synthetic teacher.
For every development candidate we can compute

    progress = d_min(current_state, truth) - d(candidate, truth)

where positive values improve the current best truth distance, zero ties it,
and negative values move away.  ``progress`` and every quantity derived from
truth are development-only supervision.  Deployment receives only pre-exact
candidate observables plus truth-free state summaries and the known exact
budget.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .candidate_mil_ranker import CANDIDATE_FEATURE_NAMES

Array = np.ndarray

STATE_CONTEXT_FEATURE_NAMES = (
    "state_depth_log",
    "state_candidate_count_log",
    "state_source_count_log",
    "state_exact_budget_log",
    "state_log_budget_fraction",
    "state_neural_mean",
    "state_neural_std",
    "state_neural_q10",
    "state_neural_q50",
    "state_neural_q90",
    "state_cheap_mean",
    "state_cheap_std",
    "state_cheap_q10",
    "state_cheap_q50",
    "state_cheap_q90",
    "state_mean_provenance_log",
)

STATE_VALUE_FEATURE_NAMES = (*CANDIDATE_FEATURE_NAMES, *STATE_CONTEXT_FEATURE_NAMES)


def _safe_quantiles(values: Array) -> tuple[float, float, float]:
    x = np.asarray(values, dtype=np.float64)
    if len(x) == 0:
        return 0.0, 0.0, 0.0
    q = np.quantile(x[np.isfinite(x)] if np.any(np.isfinite(x)) else np.asarray([0.0]), [0.1, 0.5, 0.9])
    return float(q[0]), float(q[1]), float(q[2])


def build_state_context(
    *,
    candidate_features: Array,
    neural_scores: Array,
    cheap_scores: Array,
    depth: int,
    source_count: int,
    exact_budget: int,
) -> Array:
    """Return one truth-free state context vector.

    All inputs are known before exact scoring.  The context intentionally uses
    only aggregate score statistics and budget/search-size descriptors; no
    truth distance or exact ISA score is consumed.
    """
    cf = np.asarray(candidate_features, dtype=np.float32)
    neural = np.asarray(neural_scores, dtype=np.float64)
    cheap = np.asarray(cheap_scores, dtype=np.float64)
    n = int(len(cf))
    if cf.ndim != 2 or cf.shape[1] != len(CANDIDATE_FEATURE_NAMES):
        raise ValueError("candidate feature matrix shape mismatch for v0.6.4")
    if len(neural) != n or len(cheap) != n:
        raise ValueError("state score arrays must match candidate count")
    nq10, nq50, nq90 = _safe_quantiles(neural)
    cq10, cq50, cq90 = _safe_quantiles(cheap)
    neural_finite = neural[np.isfinite(neural)]
    cheap_finite = cheap[np.isfinite(cheap)]
    if not len(neural_finite): neural_finite = np.asarray([0.0])
    if not len(cheap_finite): cheap_finite = np.asarray([0.0])
    prov_col = CANDIDATE_FEATURE_NAMES.index("provenance_log")
    budget = max(0, int(exact_budget))
    frac = (budget + 1.0) / (n + 1.0)
    return np.asarray((
        np.log1p(max(0, int(depth))),
        np.log1p(max(0, n)),
        np.log1p(max(0, int(source_count))),
        np.log1p(budget),
        np.log(max(frac, 1e-12)),
        float(np.mean(neural_finite)) if n else 0.0,
        float(np.std(neural_finite)) if n else 0.0,
        nq10, nq50, nq90,
        float(np.mean(cheap_finite)) if n else 0.0,
        float(np.std(cheap_finite)) if n else 0.0,
        cq10, cq50, cq90,
        float(np.mean(cf[:, prov_col])) if n else 0.0,
    ), dtype=np.float32)


def build_state_conditioned_features(
    candidate_features: Array,
    state_context: Array,
) -> Array:
    cf = np.asarray(candidate_features, dtype=np.float32)
    sc = np.asarray(state_context, dtype=np.float32)
    if cf.ndim != 2 or cf.shape[1] != len(CANDIDATE_FEATURE_NAMES):
        raise ValueError("candidate feature matrix shape mismatch")
    if sc.shape != (len(STATE_CONTEXT_FEATURE_NAMES),):
        raise ValueError("state context shape mismatch")
    if len(cf) == 0:
        return np.empty((0, len(STATE_VALUE_FEATURE_NAMES)), dtype=np.float32)
    return np.concatenate((cf, np.broadcast_to(sc[None, :], (len(cf), len(sc)))), axis=1).astype(np.float32, copy=False)


def truth_progress_targets(*, candidate_distance: Array, source_distance: Array) -> tuple[Array, int]:
    """Dense development teacher: d_min(state)-d(candidate)."""
    cd = np.asarray(candidate_distance, dtype=np.int16)
    sd = np.asarray(source_distance, dtype=np.int16)
    if len(sd) == 0:
        return np.zeros(len(cd), dtype=np.int16), -1
    dmin = int(np.min(sd))
    return (dmin - cd).astype(np.int16, copy=False), dmin


def signed_log_progress(progress: Array) -> Array:
    p = np.asarray(progress, dtype=np.float32)
    return (np.sign(p) * np.log1p(np.abs(p))).astype(np.float32, copy=False)


def _unique_stable(items: list[int], limit: int) -> Array:
    seen: set[int] = set()
    out: list[int] = []
    for item in items:
        item = int(item)
        if item in seen:
            continue
        seen.add(item); out.append(item)
        if len(out) >= int(limit):
            break
    return np.asarray(out, dtype=np.int64)


def dense_value_sample_indices(
    *,
    progress: Array,
    neural_rank: Array,
    cheap_rank: Array,
    max_count: int = 4096,
) -> tuple[Array, dict]:
    """Deterministically sample a dense range of teacher values.

    This is not a positive/negative sampler.  It mixes value-stratified rows,
    baseline-hard rows, hidden high-value rows, and a uniform spread so that
    every retained row carries a signed continuous progress target.
    """
    p = np.asarray(progress, dtype=np.int16)
    nr = np.asarray(neural_rank, dtype=np.int64)
    cr = np.asarray(cheap_rank, dtype=np.int64)
    n = len(p); limit = min(max(0, int(max_count)), n)
    if limit == 0:
        return np.empty(0, dtype=np.int64), {"selected": 0, "unique_progress_levels": 0}
    if n <= limit:
        idx = np.arange(n, dtype=np.int64)
    else:
        picked: list[int] = []
        # 35%: balance across discrete progress levels, preferring neural-tail
        # members inside each level so the model sees baseline misses.
        levels = sorted(set(int(v) for v in p.tolist()), reverse=True)
        level_budget = max(1, int(round(limit * 0.35 / max(1, len(levels)))))
        for value in levels:
            pool = np.flatnonzero(p == value)
            order = pool[np.argsort(-nr[pool], kind="stable")]
            if len(order) <= level_budget:
                picked.extend(int(x) for x in order.tolist())
            else:
                positions = np.linspace(0, len(order) - 1, num=level_budget, dtype=np.int64)
                picked.extend(int(order[int(pos)]) for pos in positions.tolist())
        # 20%: best teacher values, with hard neural-tail ties first.
        teacher_order = np.lexsort((-nr, -p))
        picked.extend(int(x) for x in teacher_order[: max(1, int(limit * 0.20))].tolist())
        # 15% each: candidates baseline neural / cheap would actually spend on.
        picked.extend(int(x) for x in np.argsort(nr, kind="stable")[: max(1, int(limit * 0.15))].tolist())
        picked.extend(int(x) for x in np.argsort(cr, kind="stable")[: max(1, int(limit * 0.15))].tolist())
        # Remainder: deterministic full-pool spread.
        spread = np.linspace(0, n - 1, num=min(n, limit), dtype=np.int64)
        picked.extend(int(x) for x in spread.tolist())
        idx = _unique_stable(picked, limit)
        if len(idx) < limit:
            remainder = [i for i in range(n) if i not in set(idx.tolist())]
            idx = np.concatenate((idx, np.asarray(remainder[: limit-len(idx)], dtype=np.int64)))
    vals = p[idx]
    return idx, {
        "selected": int(len(idx)),
        "unique_progress_levels": int(len(np.unique(vals))),
        "positive_progress": int(np.sum(vals > 0)),
        "zero_progress": int(np.sum(vals == 0)),
        "negative_progress": int(np.sum(vals < 0)),
        "max_progress": int(np.max(vals)) if len(vals) else None,
        "min_progress": int(np.min(vals)) if len(vals) else None,
    }


def mined_value_indices(
    *,
    progress: Array,
    predicted_score: Array,
    neural_rank: Array,
    max_count: int = 4096,
) -> tuple[Array, dict]:
    """Mine full-pool ordering errors after a stage-1 model.

    We retain: high-scoring low-value false attractions, under-scored high-value
    candidates, oracle-best candidates, and neural-head controls.  Truth is
    used only to choose development examples; deployment never consumes it.
    """
    p = np.asarray(progress, dtype=np.float64)
    s = np.asarray(predicted_score, dtype=np.float64)
    nr = np.asarray(neural_rank, dtype=np.int64)
    n = len(p); limit = min(max(0, int(max_count)), n)
    if limit == 0:
        return np.empty(0, dtype=np.int64), {"selected": 0}
    # Convert teacher progress to within-state percentile ranks before residual
    # mining so score and teacher need not share a calibrated scale.
    teacher_order = np.argsort(-p, kind="stable")
    teacher_rank = np.empty(n, dtype=np.float64); teacher_rank[teacher_order] = np.arange(n, dtype=np.float64)
    score_order = np.argsort(-s, kind="stable")
    score_rank = np.empty(n, dtype=np.float64); score_rank[score_order] = np.arange(n, dtype=np.float64)
    over = teacher_rank - score_rank       # model ranks worse-value rows too high
    under = score_rank - teacher_rank      # model misses high-value rows
    q = max(1, limit // 4)
    picked = []
    picked.extend(int(x) for x in np.argsort(-over, kind="stable")[:q].tolist())
    picked.extend(int(x) for x in np.argsort(-under, kind="stable")[:q].tolist())
    picked.extend(int(x) for x in teacher_order[:q].tolist())
    picked.extend(int(x) for x in np.argsort(nr, kind="stable")[:q].tolist())
    idx = _unique_stable(picked, limit)
    return idx, {
        "selected": int(len(idx)),
        "max_progress": int(np.max(p[idx])) if len(idx) else None,
        "positive_progress": int(np.sum(p[idx] > 0)),
        "mean_abs_rank_error": float(np.mean(np.abs(score_rank[idx] - teacher_rank[idx]))) if len(idx) else None,
    }


class _StateValueNet(nn.Module):
    def __init__(self, input_dim: int, hidden: tuple[int, ...], dropout: float = 0.0):
        super().__init__()
        dims = (int(input_dim),) + tuple(int(v) for v in hidden)
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers.extend((nn.Linear(a, b), nn.GELU()))
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
        self.trunk = nn.Sequential(*layers) if layers else nn.Identity()
        self.value_head = nn.Linear(dims[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.trunk(x)).squeeze(-1)


@dataclass
class StateValueRanker:
    feature_names: tuple[str, ...]
    mean: Array
    scale: Array
    target_mean: float
    target_scale: float
    hidden: tuple[int, ...]
    dropout: float
    state_dict: dict[str, torch.Tensor]
    metadata: dict

    def _network(self, device: str | torch.device = "cpu") -> _StateValueNet:
        net = _StateValueNet(len(self.feature_names), self.hidden, self.dropout)
        net.load_state_dict(self.state_dict); net.to(device); net.eval()
        return net

    def score_candidates(
        self,
        features: Array,
        *,
        device: str | torch.device = "cpu",
        batch_size: int = 131072,
    ) -> tuple[Array, dict[str, Array]]:
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError("state-value feature matrix shape does not match v0.6.4 ranker")
        scale = np.where(np.asarray(self.scale) < 1e-8, 1.0, self.scale)
        z = ((x - self.mean) / scale).astype(np.float32, copy=False)
        net = self._network(device)
        pred_z: list[Array] = []
        with torch.no_grad():
            for start in range(0, len(z), max(1, int(batch_size))):
                pred_z.append(net(torch.from_numpy(z[start:start+int(batch_size)]).to(device)).cpu().numpy())
        if not pred_z:
            empty = np.empty(0, dtype=np.float64)
            return empty, {"predicted_signed_log_progress": empty}
        zhat = np.concatenate(pred_z).astype(np.float64, copy=False)
        raw = zhat * float(self.target_scale) + float(self.target_mean)
        # raw signed-log progress is monotone in progress and is therefore the
        # deployment allocation score; inverse-transform is diagnostic only.
        progress_hat = np.sign(raw) * np.expm1(np.abs(raw))
        return raw, {"predicted_signed_log_progress": raw, "predicted_progress": progress_hat}

    def checkpoint_dict(self) -> dict:
        return {
            "schema_version": 1,
            "model_type": "v0.6.4-state-conditioned-dense-value",
            "feature_names": list(self.feature_names),
            "mean": np.asarray(self.mean, dtype=np.float32),
            "scale": np.asarray(self.scale, dtype=np.float32),
            "target_mean": float(self.target_mean),
            "target_scale": float(self.target_scale),
            "hidden": list(self.hidden),
            "dropout": float(self.dropout),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict.items()},
            "metadata": dict(self.metadata),
        }

    def save(self, path: str | Path) -> str:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint_dict(), path)
        return file_sha256(path)

    @classmethod
    def load(cls, path: str | Path) -> "StateValueRanker":
        try:
            obj = torch.load(Path(path), map_location="cpu", weights_only=False)
        except TypeError:
            obj = torch.load(Path(path), map_location="cpu")
        names = tuple(str(x) for x in obj["feature_names"])
        if names != STATE_VALUE_FEATURE_NAMES:
            raise ValueError(f"v0.6.4 feature schema mismatch: expected {STATE_VALUE_FEATURE_NAMES}, got {names}")
        return cls(
            feature_names=names,
            mean=np.asarray(obj["mean"], dtype=np.float32),
            scale=np.asarray(obj["scale"], dtype=np.float32),
            target_mean=float(obj["target_mean"]),
            target_scale=float(obj["target_scale"]),
            hidden=tuple(int(x) for x in obj["hidden"]),
            dropout=float(obj.get("dropout", 0.0)),
            state_dict=dict(obj["state_dict"]),
            metadata=dict(obj.get("metadata", {})),
        )


def file_sha256(path: str | Path) -> str:
    h = sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=8)
def load_state_value_ranker_cached(path: str, expected_sha256: str = "") -> StateValueRanker:
    if expected_sha256:
        actual = file_sha256(path)
        if actual != expected_sha256:
            raise ValueError(f"v0.6.4 state-value ranker SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    return StateValueRanker.load(path)


def merge_fixed_budget_state_value_allocation(
    *, baseline_indices, baseline_sources, learned_scores: Array, exact_budget: int, coverage_slots: int,
):
    scores = np.asarray(learned_scores, dtype=np.float64)
    budget = min(max(0, int(exact_budget)), len(scores))
    if budget == 0:
        return [], [], {"requested_budget": int(exact_budget), "selected_count": 0, "coverage_slots": 0, "learned_slots": 0, "fixed_budget_holds": True}
    coverage = min(max(0, int(coverage_slots)), budget, len(baseline_indices))
    selected = [int(x) for x in baseline_indices[:coverage]]
    sources = [str(x) for x in baseline_sources[:coverage]]
    seen = set(selected); learned_added = 0
    for idx in np.argsort(-scores, kind="stable"):
        idx = int(idx)
        if idx in seen or not np.isfinite(scores[idx]):
            continue
        selected.append(idx); sources.append("v064_state_value"); seen.add(idx); learned_added += 1
        if len(selected) >= budget:
            break
    return selected, sources, {
        "requested_budget": int(exact_budget), "selected_count": int(len(selected)),
        "coverage_slots": int(coverage), "learned_slots": int(learned_added),
        "fixed_budget_holds": bool(len(selected) <= budget),
    }


StateValueNet = _StateValueNet
