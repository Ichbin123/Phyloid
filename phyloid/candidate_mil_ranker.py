"""Candidate-level multiple-instance retrieval ranking for Phyloid v0.6.2.

v0.6.2 fixes the route-to-candidate objective mismatch exposed by v0.6.1.
Deployment still uses only pre-exact observable features.  Provenance routes are
pooled into one candidate representation before scoring; truth and exact ISA
values are permitted only as development supervision/audit labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import nn

from .route_value_ranker import ROUTE_FEATURE_NAMES

Array = np.ndarray

# Route dimensions that vary across provenance routes and therefore carry the
# multiple-instance context.  The other selected dimensions are candidate
# invariants repeated on every route.
_CONTEXT_ROUTE_INDICES = (5, 6, 7, 8, 10, 11, 12)
_CONTEXT_ROUTE_NAMES = tuple(ROUTE_FEATURE_NAMES[i] for i in _CONTEXT_ROUTE_INDICES)
_INVARIANT_ROUTE_INDICES = (0, 1, 2, 3, 4, 9, 13)
_INVARIANT_NAMES = tuple(ROUTE_FEATURE_NAMES[i] for i in _INVARIANT_ROUTE_INDICES)

CANDIDATE_FEATURE_NAMES = (
    *_INVARIANT_NAMES,
    *tuple(f"{name}_min" for name in _CONTEXT_ROUTE_NAMES),
    *tuple(f"{name}_mean" for name in _CONTEXT_ROUTE_NAMES),
    *tuple(f"{name}_max" for name in _CONTEXT_ROUTE_NAMES),
    *tuple(f"{name}_std" for name in _CONTEXT_ROUTE_NAMES),
)


def build_candidate_mil_features(
    route_features: Array,
    route_candidates: Array,
    candidate_count: int,
) -> tuple[Array, dict[str, Array]]:
    """Pool provenance-route instances into one observable vector per candidate.

    Pooling is permutation invariant and does not use exact ISA or truth.  For
    each route-context feature we retain min/mean/max/std; candidate-invariant
    features are copied from the first provenance route.  Candidates without a
    provenance route receive zeros and are marked in diagnostics.
    """
    x = np.asarray(route_features, dtype=np.float32)
    rc = np.asarray(route_candidates, dtype=np.int64)
    n = int(candidate_count)
    if x.ndim != 2 or x.shape[1] != len(ROUTE_FEATURE_NAMES):
        raise ValueError("route feature matrix shape mismatch")
    if len(x) != len(rc):
        raise ValueError("route_features and route_candidates length mismatch")
    if len(rc) and (int(np.min(rc)) < 0 or int(np.max(rc)) >= n):
        raise ValueError("route candidate index out of range")

    counts = np.bincount(rc, minlength=n).astype(np.int32) if len(rc) else np.zeros(n, dtype=np.int32)
    out = np.zeros((n, len(CANDIDATE_FEATURE_NAMES)), dtype=np.float32)
    if not len(rc) or n == 0:
        return out, {"candidate_route_count": counts, "candidate_has_route": counts > 0}

    first = np.full(n, -1, dtype=np.int64)
    # Stable first route per candidate.
    for idx, candidate in enumerate(rc.tolist()):
        candidate = int(candidate)
        if first[candidate] < 0:
            first[candidate] = idx
    has = first >= 0
    for col, route_col in enumerate(_INVARIANT_ROUTE_INDICES):
        out[has, col] = x[first[has], route_col]

    start = len(_INVARIANT_ROUTE_INDICES)
    denom = np.maximum(counts.astype(np.float64), 1.0)
    for j, route_col in enumerate(_CONTEXT_ROUTE_INDICES):
        values = x[:, route_col].astype(np.float64)
        sums = np.zeros(n, dtype=np.float64)
        sumsq = np.zeros(n, dtype=np.float64)
        mins = np.full(n, np.inf, dtype=np.float64)
        maxs = np.full(n, -np.inf, dtype=np.float64)
        np.add.at(sums, rc, values)
        np.add.at(sumsq, rc, values * values)
        np.minimum.at(mins, rc, values)
        np.maximum.at(maxs, rc, values)
        means = sums / denom
        var = np.maximum(0.0, sumsq / denom - means * means)
        std = np.sqrt(var)
        mins[~has] = 0.0
        maxs[~has] = 0.0
        means[~has] = 0.0
        std[~has] = 0.0
        out[:, start + j] = mins.astype(np.float32)
        out[:, start + len(_CONTEXT_ROUTE_INDICES) + j] = means.astype(np.float32)
        out[:, start + 2 * len(_CONTEXT_ROUTE_INDICES) + j] = maxs.astype(np.float32)
        out[:, start + 3 * len(_CONTEXT_ROUTE_INDICES) + j] = std.astype(np.float32)

    return out, {
        "candidate_route_count": counts,
        "candidate_has_route": has,
    }


class _CandidateMILNet(nn.Module):
    def __init__(self, input_dim: int, hidden: tuple[int, ...], dropout: float = 0.0):
        super().__init__()
        dims = (int(input_dim),) + tuple(int(v) for v in hidden)
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers.extend((nn.Linear(a, b), nn.GELU()))
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
        self.trunk = nn.Sequential(*layers) if layers else nn.Identity()
        last = dims[-1]
        self.utility_head = nn.Linear(last, 1)
        self.isa_head = nn.Linear(last, 1)
        self.isa_mix_logit = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        utility = self.utility_head(h).squeeze(-1)
        isa = self.isa_head(h).squeeze(-1)
        mix = torch.sigmoid(self.isa_mix_logit)
        score = utility + mix * torch.tanh(isa)
        return score, utility, isa


@dataclass
class CandidateMILRanker:
    feature_names: tuple[str, ...]
    mean: Array
    scale: Array
    hidden: tuple[int, ...]
    dropout: float
    state_dict: dict[str, torch.Tensor]
    metadata: dict

    def _network(self, device: str | torch.device = "cpu") -> _CandidateMILNet:
        net = _CandidateMILNet(len(self.feature_names), self.hidden, self.dropout)
        net.load_state_dict(self.state_dict)
        net.to(device)
        net.eval()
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
            raise ValueError("candidate feature matrix shape does not match ranker")
        scale = np.where(np.asarray(self.scale) < 1e-8, 1.0, self.scale)
        z = ((x - self.mean) / scale).astype(np.float32, copy=False)
        net = self._network(device)
        scores: list[Array] = []
        utility: list[Array] = []
        isa: list[Array] = []
        with torch.no_grad():
            for start in range(0, len(z), max(1, int(batch_size))):
                xb = torch.from_numpy(z[start:start + int(batch_size)]).to(device)
                s, u, p = net(xb)
                scores.append(s.detach().cpu().numpy())
                utility.append(u.detach().cpu().numpy())
                isa.append(p.detach().cpu().numpy())
        if not scores:
            empty = np.empty(0, dtype=np.float64)
            return empty, {"candidate_utility": empty, "candidate_predicted_isa": empty}
        return (
            np.concatenate(scores).astype(np.float64, copy=False),
            {
                "candidate_utility": np.concatenate(utility).astype(np.float64, copy=False),
                "candidate_predicted_isa": np.concatenate(isa).astype(np.float64, copy=False),
            },
        )

    def checkpoint_dict(self) -> dict:
        return {
            "schema_version": 1,
            "model_type": "v0.6.2-candidate-mil-retrieval",
            "feature_names": list(self.feature_names),
            "mean": np.asarray(self.mean, dtype=np.float32),
            "scale": np.asarray(self.scale, dtype=np.float32),
            "hidden": list(self.hidden),
            "dropout": float(self.dropout),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict.items()},
            "metadata": dict(self.metadata),
        }

    def save(self, path: str | Path) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint_dict(), path)
        return file_sha256(path)

    @classmethod
    def load(cls, path: str | Path) -> "CandidateMILRanker":
        try:
            obj = torch.load(Path(path), map_location="cpu", weights_only=False)
        except TypeError:
            obj = torch.load(Path(path), map_location="cpu")
        names = tuple(str(x) for x in obj["feature_names"])
        if names != CANDIDATE_FEATURE_NAMES:
            raise ValueError(
                "v0.6.2 candidate-ranker feature schema mismatch: "
                f"expected {CANDIDATE_FEATURE_NAMES}, got {names}"
            )
        return cls(
            feature_names=names,
            mean=np.asarray(obj["mean"], dtype=np.float32),
            scale=np.asarray(obj["scale"], dtype=np.float32),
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
def load_candidate_ranker_cached(path: str, expected_sha256: str = "") -> CandidateMILRanker:
    if expected_sha256:
        actual = file_sha256(path)
        if actual != expected_sha256:
            raise ValueError(
                f"candidate MIL ranker SHA-256 mismatch: expected {expected_sha256}, got {actual}"
            )
    return CandidateMILRanker.load(path)


def _quartile_name(rank: int, candidate_count: int) -> str:
    frac = float(rank) / max(1, int(candidate_count))
    if frac <= 0.25:
        return "easy"
    if frac <= 0.50:
        return "medium"
    if frac <= 0.75:
        return "hard"
    return "very_hard"


def stratified_positive_candidate_indices(
    *,
    candidate_labels: Array,
    candidate_neural_rank: Array,
    candidate_count: int,
    max_count: int,
) -> tuple[Array, dict[str, int]]:
    y = np.asarray(candidate_labels, dtype=np.int8)
    nr = np.asarray(candidate_neural_rank, dtype=np.int64)
    pos = np.flatnonzero(y == 1)
    max_count = max(0, int(max_count))
    if max_count == 0:
        chosen = np.empty(0, dtype=np.int64)
    elif len(pos) <= max_count:
        chosen = pos
    else:
        bins = {name: [] for name in ("easy", "medium", "hard", "very_hard")}
        for idx in pos.tolist():
            bins[_quartile_name(int(nr[idx]), candidate_count)].append(int(idx))
        weights = {"easy": 0.15, "medium": 0.20, "hard": 0.30, "very_hard": 0.35}
        picked: list[int] = []
        seen: set[int] = set()
        for name in ("easy", "medium", "hard", "very_hard"):
            quota = int(round(max_count * weights[name]))
            order = sorted(bins[name], key=lambda i: int(nr[i]))
            if len(order) <= quota:
                take = order
            elif quota > 0:
                positions = np.linspace(0, len(order) - 1, num=quota, dtype=np.int64)
                take = [order[int(p)] for p in positions.tolist()]
            else:
                take = []
            for idx in take:
                if idx not in seen:
                    seen.add(idx); picked.append(idx)
        if len(picked) < max_count:
            remaining = [int(i) for i in pos.tolist() if int(i) not in seen]
            remaining.sort(key=lambda i: int(nr[i]), reverse=True)
            picked.extend(remaining[: max_count - len(picked)])
        chosen = np.asarray(picked[:max_count], dtype=np.int64)
    summary = {name: 0 for name in ("easy", "medium", "hard", "very_hard")}
    for idx in chosen.tolist():
        summary[_quartile_name(int(nr[int(idx)]), candidate_count)] += 1
    return chosen, summary


def hard_negative_candidate_indices(
    *,
    candidate_labels: Array,
    candidate_neural_rank: Array,
    candidate_cheap_rank: Array,
    candidate_features: Array,
    max_count: int,
) -> Array:
    """Baseline-hard negatives for pass-1 candidate training."""
    y = np.asarray(candidate_labels, dtype=np.int8)
    nr = np.asarray(candidate_neural_rank, dtype=np.int64)
    cr = np.asarray(candidate_cheap_rank, dtype=np.int64)
    neg = np.flatnonzero(y == 0)
    max_count = max(0, int(max_count))
    if max_count == 0:
        return np.empty(0, dtype=np.int64)
    if len(neg) <= max_count:
        return neg
    # parent_neural_rank_log_min is the first pooled-context minimum after
    # invariant features + source_archive/selected_child slots.
    try:
        parent_col = CANDIDATE_FEATURE_NAMES.index("parent_neural_rank_log_min")
        parent_hard = np.asarray(candidate_features[:, parent_col], dtype=np.float64)
    except ValueError:
        parent_hard = np.zeros(len(y), dtype=np.float64)
    each = max(1, max_count // 3)
    orders = (
        neg[np.argsort(nr[neg], kind="stable")],
        neg[np.argsort(cr[neg], kind="stable")],
        neg[np.argsort(parent_hard[neg], kind="stable")],
    )
    picked: list[int] = []
    seen: set[int] = set()
    for order in orders:
        for idx in order[:each].tolist():
            idx = int(idx)
            if idx not in seen:
                seen.add(idx); picked.append(idx)
                if len(picked) >= max_count:
                    return np.asarray(picked, dtype=np.int64)
    for idx in orders[0].tolist():
        idx = int(idx)
        if idx not in seen:
            picked.append(idx); seen.add(idx)
            if len(picked) >= max_count:
                break
    return np.asarray(picked, dtype=np.int64)


def merge_fixed_budget_candidate_allocation(
    *,
    baseline_indices,
    baseline_sources,
    learned_scores: Array,
    exact_budget: int,
    coverage_slots: int,
):
    scores = np.asarray(learned_scores, dtype=np.float64)
    budget = min(max(0, int(exact_budget)), len(scores))
    if budget == 0:
        return [], [], {
            "requested_budget": int(exact_budget), "selected_count": 0,
            "coverage_slots": 0, "learned_slots": 0, "fixed_budget_holds": True,
        }
    coverage = min(max(0, int(coverage_slots)), budget, len(baseline_indices))
    selected = [int(x) for x in baseline_indices[:coverage]]
    sources = [str(x) for x in baseline_sources[:coverage]]
    seen = set(selected)
    learned_added = 0
    for idx in np.argsort(-scores, kind="stable"):
        idx = int(idx)
        if idx in seen or not np.isfinite(scores[idx]):
            continue
        selected.append(idx)
        sources.append("v062_candidate_mil_rank")
        seen.add(idx); learned_added += 1
        if len(selected) >= budget:
            break
    return selected, sources, {
        "requested_budget": int(exact_budget),
        "selected_count": int(len(selected)),
        "coverage_slots": int(coverage),
        "learned_slots": int(learned_added),
        "fixed_budget_holds": bool(len(selected) <= budget),
    }


CandidateMILNet = _CandidateMILNet
