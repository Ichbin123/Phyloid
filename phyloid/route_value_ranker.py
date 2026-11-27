"""Route-conditional value-of-exact-evaluation ranking for Phyloid v0.6.1.

All features in this module are available *before* ISA/exact evaluation. Truth
and exact ISA values may be used only as development supervision/audit labels.
At deployment, the ranker consumes observable route context and predicts a
route utility plus the expected value of exact evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import nn

Array = np.ndarray
_BIG = np.iinfo(np.int32).max // 4

ROUTE_FEATURE_NAMES = (
    "neural_z",
    "cheap_z",
    "neural_rank_log",
    "cheap_rank_log",
    "provenance_log",
    "source_archive_log",
    "selected_child_rank_log",
    "parent_neural_rank_log",
    "parent_cheap_rank_log",
    "selected_route_fraction",
    "route_selected_child_flag",
    "neural_archive_interaction",
    "parent_child_interaction",
    "neural_cheap_disagreement",
)


def _zscore(values: Array) -> Array:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return values
    std = float(np.std(values))
    if not np.isfinite(std) or std < 1e-12:
        std = 1.0
    return (values - float(np.mean(values))) / std


def _descending_rank(values: Array) -> Array:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(values), dtype=np.int32)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.int32)
    return ranks


def _log_rank(rank: Array, denominator: int) -> Array:
    rank = np.asarray(rank, dtype=np.float64)
    denom = np.log1p(max(1, int(denominator)))
    return np.log1p(np.maximum(rank, 1.0)) / max(denom, 1e-12)


def _route_local_rank(
    *,
    candidate_count: int,
    scores: Array,
    route_candidates: Array,
    route_parents: Array,
) -> Array:
    """Within-source-parent rank for every provenance route.

    A candidate can have multiple provenance parents, so the same candidate may
    have a different local rank on each route. This is the key distinction from
    the v0.6.0 candidate-level minimum-parent summary.
    """
    rc = np.asarray(route_candidates, dtype=np.int64)
    rp = np.asarray(route_parents, dtype=np.int64)
    if len(rc) == 0:
        return np.empty(0, dtype=np.int32)
    out = np.full(len(rc), _BIG, dtype=np.int32)
    order = np.argsort(rp, kind="stable")
    parents = rp[order]
    boundaries = np.concatenate((
        np.asarray([0], dtype=np.int64),
        np.flatnonzero(np.diff(parents)) + 1,
        np.asarray([len(parents)], dtype=np.int64),
    ))
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        positions = order[int(start):int(stop)]
        members = np.unique(rc[positions])
        if len(members) == 0:
            continue
        ranked = members[np.argsort(-np.asarray(scores)[members], kind="stable")]
        rank_values = np.arange(1, len(ranked) + 1, dtype=np.int32)
        # Avoid allocating an O(candidate_count) rank map for every source
        # parent.  Parents can number in the thousands at n=16.
        by_candidate = np.argsort(ranked, kind="stable")
        candidate_keys = ranked[by_candidate]
        candidate_ranks = rank_values[by_candidate]
        loc = np.searchsorted(candidate_keys, rc[positions])
        out[positions] = candidate_ranks[loc]
    return out


def build_route_preexact_features(
    *,
    neural_scores: Array,
    cheap_scores: Array,
    provenance_candidates: Array,
    provenance_parents: Array,
    provenance_children: Array,
    source_archive_ranks: Array,
    selected_child_rank_by_group: Mapping[tuple[int, int], int],
) -> tuple[Array, dict[str, Array]]:
    """Build one observable feature vector per ``(source parent -> candidate)`` route."""
    neural = np.asarray(neural_scores, dtype=np.float64)
    cheap = np.asarray(cheap_scores, dtype=np.float64)
    rc = np.asarray(provenance_candidates, dtype=np.int64)
    rp = np.asarray(provenance_parents, dtype=np.int64)
    child = np.asarray(provenance_children, dtype=np.int64)
    archive = np.asarray(source_archive_ranks, dtype=np.int64)
    n = len(neural)
    if len(cheap) != n:
        raise ValueError("neural_scores and cheap_scores must have equal length")
    if not (len(rc) == len(rp) == len(child)):
        raise ValueError("provenance arrays must have equal length")
    if len(rc) == 0:
        return np.empty((0, len(ROUTE_FEATURE_NAMES)), dtype=np.float32), {
            "route_candidate": rc,
            "route_parent": rp,
            "route_child": child,
        }
    if int(np.max(rc)) >= n:
        raise ValueError("route candidate index is out of bounds")
    if int(np.max(rp)) >= len(archive):
        raise ValueError("route parent index is out of bounds")

    neural_rank = _descending_rank(neural)
    cheap_rank = _descending_rank(cheap)
    neural_z = _zscore(neural)
    cheap_z = _zscore(cheap)
    counts = np.bincount(rc, minlength=n).astype(np.int32)

    parent_neural_rank = _route_local_rank(
        candidate_count=n, scores=neural,
        route_candidates=rc, route_parents=rp,
    )
    parent_cheap_rank = _route_local_rank(
        candidate_count=n, scores=cheap,
        route_candidates=rc, route_parents=rp,
    )

    # Route-specific selected-child rank. Missing groups are represented as one
    # rank beyond the largest observed selected rank, never as an oracle flag.
    max_child_rank = max(
        1, max((int(v) for v in selected_child_rank_by_group.values()), default=1)
    )
    parent_count = max(len(archive), int(np.max(rp)) + 1)
    child_count = max(1, int(np.max(child)) + 1)
    group_rank = np.full(
        (parent_count, child_count), max_child_rank + 1, dtype=np.int32
    )
    for (p, c), rank in selected_child_rank_by_group.items():
        p = int(p); c = int(c)
        if 0 <= p < parent_count and 0 <= c < child_count:
            group_rank[p, c] = int(rank)
    route_child_rank = group_rank[rp, child]
    selected_flag = (route_child_rank <= max_child_rank).astype(np.float64)
    selected_route_count = np.zeros(n, dtype=np.int32)
    np.add.at(selected_route_count, rc, selected_flag.astype(np.int32))
    selected_fraction = selected_route_count[rc].astype(np.float64) / np.maximum(counts[rc], 1)

    max_archive = max(1, int(np.max(archive)) if len(archive) else 1)
    max_parent_local = max(1, n)
    neural_rank_log = _log_rank(neural_rank[rc], n)
    cheap_rank_log = _log_rank(cheap_rank[rc], n)
    provenance_log = (
        np.log1p(counts[rc].astype(np.float64))
        / max(np.log1p(max(1, int(np.max(counts)))), 1e-12)
    )
    source_archive_log = _log_rank(archive[rp], max_archive + 1)
    selected_child_log = _log_rank(route_child_rank, max_child_rank + 1)
    parent_neural_log = _log_rank(parent_neural_rank, max_parent_local + 1)
    parent_cheap_log = _log_rank(parent_cheap_rank, max_parent_local + 1)

    matrix = np.column_stack((
        neural_z[rc],
        cheap_z[rc],
        neural_rank_log,
        cheap_rank_log,
        provenance_log,
        source_archive_log,
        selected_child_log,
        parent_neural_log,
        parent_cheap_log,
        selected_fraction,
        selected_flag,
        neural_rank_log * source_archive_log,
        parent_neural_log * selected_child_log,
        neural_z[rc] - cheap_z[rc],
    )).astype(np.float32, copy=False)

    diag = {
        "route_candidate": rc,
        "route_parent": rp,
        "route_child": child,
        "candidate_neural_rank": neural_rank,
        "candidate_cheap_rank": cheap_rank,
        "route_parent_neural_rank": parent_neural_rank,
        "route_parent_cheap_rank": parent_cheap_rank,
        "route_selected_child_rank": route_child_rank,
        "candidate_provenance_count": counts,
        "candidate_selected_route_count": selected_route_count,
    }
    return matrix, diag


class _RouteValueNet(nn.Module):
    def __init__(self, input_dim: int, hidden: tuple[int, ...], dropout: float = 0.0):
        super().__init__()
        dims = (input_dim,) + tuple(int(v) for v in hidden)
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
class RouteValueRanker:
    feature_names: tuple[str, ...]
    mean: Array
    scale: Array
    hidden: tuple[int, ...]
    dropout: float
    state_dict: dict[str, torch.Tensor]
    metadata: dict

    def _network(self, device: str | torch.device = "cpu") -> _RouteValueNet:
        net = _RouteValueNet(len(self.feature_names), self.hidden, self.dropout)
        net.load_state_dict(self.state_dict)
        net.to(device)
        net.eval()
        return net

    def score_routes(
        self,
        features: Array,
        *,
        device: str | torch.device = "cpu",
        batch_size: int = 131072,
    ) -> tuple[Array, Array]:
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError("route feature matrix shape does not match ranker")
        scale = np.where(np.asarray(self.scale) < 1e-8, 1.0, self.scale)
        z = ((x - self.mean) / scale).astype(np.float32, copy=False)
        net = self._network(device)
        scores: list[Array] = []
        isa_pred: list[Array] = []
        with torch.no_grad():
            for start in range(0, len(z), max(1, int(batch_size))):
                xb = torch.from_numpy(z[start:start + int(batch_size)]).to(device)
                score, _, isa = net(xb)
                scores.append(score.detach().cpu().numpy())
                isa_pred.append(isa.detach().cpu().numpy())
        if not scores:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        return (
            np.concatenate(scores).astype(np.float64, copy=False),
            np.concatenate(isa_pred).astype(np.float64, copy=False),
        )

    def score_candidates(
        self,
        features: Array,
        route_candidates: Array,
        candidate_count: int,
        *,
        device: str | torch.device = "cpu",
        batch_size: int = 131072,
    ) -> tuple[Array, dict[str, Array]]:
        route_scores, isa_pred = self.score_routes(
            features, device=device, batch_size=batch_size
        )
        rc = np.asarray(route_candidates, dtype=np.int64)
        candidate_scores = np.full(int(candidate_count), -np.inf, dtype=np.float64)
        candidate_isa = np.full(int(candidate_count), -np.inf, dtype=np.float64)
        if len(rc):
            np.maximum.at(candidate_scores, rc, route_scores)
            np.maximum.at(candidate_isa, rc, isa_pred)
        return candidate_scores, {
            "route_scores": route_scores,
            "route_predicted_isa": isa_pred,
            "candidate_predicted_isa": candidate_isa,
        }

    def checkpoint_dict(self) -> dict:
        return {
            "schema_version": 1,
            "model_type": "v0.6.1-route-value-mlp",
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
    def load(cls, path: str | Path) -> "RouteValueRanker":
        try:
            obj = torch.load(Path(path), map_location="cpu", weights_only=False)
        except TypeError:  # PyTorch versions before the weights_only keyword.
            obj = torch.load(Path(path), map_location="cpu")
        names = tuple(str(x) for x in obj["feature_names"])
        if names != ROUTE_FEATURE_NAMES:
            raise ValueError(
                "v0.6.1 route-ranker feature schema mismatch: "
                f"expected {ROUTE_FEATURE_NAMES}, got {names}"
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
def load_route_ranker_cached(path: str, expected_sha256: str = "") -> RouteValueRanker:
    if expected_sha256:
        actual = file_sha256(path)
        if actual != expected_sha256:
            raise ValueError(
                f"route ranker SHA-256 mismatch: expected {expected_sha256}, got {actual}"
            )
    return RouteValueRanker.load(path)


def _evenly_spaced(values: Array, count: int) -> Array:
    values = np.asarray(values, dtype=np.int64)
    if count <= 0 or len(values) == 0:
        return np.empty(0, dtype=np.int64)
    if len(values) <= count:
        return values
    pos = np.linspace(0, len(values) - 1, num=int(count), dtype=np.int64)
    return values[pos]


def stratified_positive_route_indices(
    *,
    route_labels: Array,
    route_candidates: Array,
    candidate_neural_rank: Array,
    candidate_count: int,
    max_count: int,
) -> tuple[Array, dict[str, int]]:
    """Deterministically retain easy/medium/hard/very-hard positive routes.

    v0.6.0 selected the neural-best positives only.  v0.6.1 deliberately
    over-samples the baseline tail because those are exactly the candidates the
    allocator must recover.  Quotas are 15/20/30/35 percent by neural-rank
    quartile; unused quota is filled from the hardest remaining positives.
    """
    y = np.asarray(route_labels, dtype=np.int8)
    rc = np.asarray(route_candidates, dtype=np.int64)
    nr = np.asarray(candidate_neural_rank, dtype=np.int64)
    positive = np.flatnonzero(y == 1)
    max_count = max(0, int(max_count))
    if len(positive) <= max_count or max_count == 0:
        chosen = positive if max_count != 0 else np.empty(0, dtype=np.int64)
    else:
        frac = nr[rc[positive]].astype(np.float64) / max(1, int(candidate_count))
        bins = (
            positive[frac <= 0.25],
            positive[(frac > 0.25) & (frac <= 0.50)],
            positive[(frac > 0.50) & (frac <= 0.75)],
            positive[frac > 0.75],
        )
        weights = np.asarray([0.15, 0.20, 0.30, 0.35], dtype=np.float64)
        quotas = np.floor(weights * max_count).astype(int)
        while int(np.sum(quotas)) < max_count:
            quotas[int(np.argmax(weights - quotas / max(1, max_count)))] += 1
        picked: list[int] = []
        picked_set: set[int] = set()
        for bucket, quota in zip(bins, quotas.tolist()):
            # Within a quartile, span the entire rank range rather than taking
            # one edge of the bucket.
            order = bucket[np.argsort(nr[rc[bucket]], kind="stable")]
            for idx in _evenly_spaced(order, quota).tolist():
                idx = int(idx)
                if idx not in picked_set:
                    picked.append(idx); picked_set.add(idx)
        if len(picked) < max_count:
            remaining = np.asarray(
                [int(i) for i in positive.tolist() if int(i) not in picked_set],
                dtype=np.int64,
            )
            # Fill from hardest baseline ranks first.
            remaining = remaining[
                np.argsort(-nr[rc[remaining]], kind="stable")
            ]
            picked.extend(int(i) for i in remaining[: max_count - len(picked)].tolist())
        chosen = np.asarray(picked[:max_count], dtype=np.int64)

    denom = max(1, int(candidate_count))
    frac = nr[rc[chosen]].astype(np.float64) / denom if len(chosen) else np.empty(0)
    summary = {
        "easy": int(np.count_nonzero(frac <= 0.25)),
        "medium": int(np.count_nonzero((frac > 0.25) & (frac <= 0.50))),
        "hard": int(np.count_nonzero((frac > 0.50) & (frac <= 0.75))),
        "very_hard": int(np.count_nonzero(frac > 0.75)),
    }
    return chosen, summary


def hard_negative_route_indices(
    *,
    route_labels: Array,
    route_candidates: Array,
    candidate_neural_rank: Array,
    candidate_cheap_rank: Array,
    route_parent_neural_rank: Array,
    max_count: int,
) -> Array:
    """Select hard negatives by global and within-parent baseline ranks."""
    y = np.asarray(route_labels, dtype=np.int8)
    rc = np.asarray(route_candidates, dtype=np.int64)
    nr = np.asarray(candidate_neural_rank, dtype=np.int64)
    cr = np.asarray(candidate_cheap_rank, dtype=np.int64)
    pr = np.asarray(route_parent_neural_rank, dtype=np.int64)
    neg = np.flatnonzero(y == 0)
    max_count = max(0, int(max_count))
    if len(neg) <= max_count:
        return neg
    if max_count == 0:
        return np.empty(0, dtype=np.int64)
    each = max(1, max_count // 3)
    orders = (
        neg[np.argsort(nr[rc[neg]], kind="stable")],
        neg[np.argsort(cr[rc[neg]], kind="stable")],
        neg[np.argsort(pr[neg], kind="stable")],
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
    if len(picked) < max_count:
        fallback = neg[np.argsort(nr[rc[neg]], kind="stable")]
        for idx in fallback.tolist():
            idx = int(idx)
            if idx not in seen:
                seen.add(idx); picked.append(idx)
                if len(picked) >= max_count:
                    break
    return np.asarray(picked, dtype=np.int64)

# Public alias used by the training script; inference should normally go through
# ``RouteValueRanker`` so checkpoint schema validation is enforced.
RouteValueNet = _RouteValueNet


def merge_fixed_budget_allocation(
    *,
    baseline_indices,
    baseline_sources,
    learned_scores: Array,
    exact_budget: int,
    coverage_slots: int,
):
    """Retain a bounded baseline prefix, then fill the same exact budget by score."""
    scores = np.asarray(learned_scores, dtype=np.float64)
    budget = min(max(0, int(exact_budget)), len(scores))
    if budget == 0:
        return [], [], {
            "requested_budget": int(exact_budget),
            "selected_count": 0,
            "coverage_slots": 0,
            "learned_slots": 0,
            "fixed_budget_holds": True,
        }
    coverage = min(max(0, int(coverage_slots)), budget, len(baseline_indices))
    selected = [int(x) for x in baseline_indices[:coverage]]
    sources = [str(x) for x in baseline_sources[:coverage]]
    seen = set(selected)
    learned_added = 0
    for idx in np.argsort(-scores, kind="stable"):
        idx = int(idx)
        if idx in seen:
            continue
        selected.append(idx)
        sources.append("v061_route_value_rank")
        seen.add(idx)
        learned_added += 1
        if len(selected) >= budget:
            break
    return selected, sources, {
        "requested_budget": int(exact_budget),
        "selected_count": int(len(selected)),
        "coverage_slots": int(coverage),
        "learned_slots": int(learned_added),
        "fixed_budget_holds": bool(len(selected) <= budget),
    }
