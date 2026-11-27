"""Corridor-conditional candidate retrieval for Phyloid v0.6.3.

The deployment feature vector is exactly the pre-exact candidate MIL feature
schema from v0.6.2.  What changes is the supervision and ranking objective:

* class 2: global corridor positive -- a candidate generated from a current
  minimum-distance source and improving the current global minimum distance;
* class 1: local-descent distractor -- improves at least one worse provenance
  source but does not improve the current global minimum;
* class 0: non-descent.

Truth distances and exact ISA values are development-only labels/teachers and
never appear in the deployment feature vector.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .candidate_mil_ranker import CANDIDATE_FEATURE_NAMES, build_candidate_mil_features

Array = np.ndarray


class _CorridorCandidateNet(nn.Module):
    """Small nonlinear candidate scorer with auxiliary local/ISA heads."""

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
        self.corridor_head = nn.Linear(last, 1)
        self.local_head = nn.Linear(last, 1)
        self.isa_head = nn.Linear(last, 1)
        # Auxiliary heads may help representation learning, but deployment
        # scoring is corridor-first.  Mixing weights are bounded and learned.
        self.local_mix_logit = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
        self.isa_mix_logit = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        corridor = self.corridor_head(h).squeeze(-1)
        local = self.local_head(h).squeeze(-1)
        isa = self.isa_head(h).squeeze(-1)
        local_mix = torch.sigmoid(self.local_mix_logit)
        isa_mix = torch.sigmoid(self.isa_mix_logit)
        # The bounded tanh prevents an auxiliary head from dominating an
        # otherwise strong corridor logit on the extreme retrieval tail.
        score = corridor + local_mix * torch.tanh(local) + isa_mix * torch.tanh(isa)
        return score, corridor, local, isa


@dataclass
class CorridorCandidateRanker:
    feature_names: tuple[str, ...]
    mean: Array
    scale: Array
    hidden: tuple[int, ...]
    dropout: float
    state_dict: dict[str, torch.Tensor]
    metadata: dict

    def _network(self, device: str | torch.device = "cpu") -> _CorridorCandidateNet:
        net = _CorridorCandidateNet(len(self.feature_names), self.hidden, self.dropout)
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
            raise ValueError("candidate feature matrix shape does not match v0.6.3 ranker")
        scale = np.where(np.asarray(self.scale) < 1e-8, 1.0, self.scale)
        z = ((x - self.mean) / scale).astype(np.float32, copy=False)
        net = self._network(device)
        scores: list[Array] = []
        corridor: list[Array] = []
        local: list[Array] = []
        isa: list[Array] = []
        with torch.no_grad():
            for start in range(0, len(z), max(1, int(batch_size))):
                xb = torch.from_numpy(z[start:start + int(batch_size)]).to(device)
                s, c, l, p = net(xb)
                scores.append(s.detach().cpu().numpy())
                corridor.append(c.detach().cpu().numpy())
                local.append(l.detach().cpu().numpy())
                isa.append(p.detach().cpu().numpy())
        if not scores:
            empty = np.empty(0, dtype=np.float64)
            return empty, {
                "candidate_corridor_logit": empty,
                "candidate_local_logit": empty,
                "candidate_predicted_isa": empty,
            }
        return (
            np.concatenate(scores).astype(np.float64, copy=False),
            {
                "candidate_corridor_logit": np.concatenate(corridor).astype(np.float64, copy=False),
                "candidate_local_logit": np.concatenate(local).astype(np.float64, copy=False),
                "candidate_predicted_isa": np.concatenate(isa).astype(np.float64, copy=False),
            },
        )

    def checkpoint_dict(self) -> dict:
        return {
            "schema_version": 1,
            "model_type": "v0.6.3-corridor-conditional-candidate-retrieval",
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
    def load(cls, path: str | Path) -> "CorridorCandidateRanker":
        try:
            obj = torch.load(Path(path), map_location="cpu", weights_only=False)
        except TypeError:
            obj = torch.load(Path(path), map_location="cpu")
        names = tuple(str(x) for x in obj["feature_names"])
        if names != CANDIDATE_FEATURE_NAMES:
            raise ValueError(
                "v0.6.3 corridor-ranker feature schema mismatch: "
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
def load_corridor_ranker_cached(path: str, expected_sha256: str = "") -> CorridorCandidateRanker:
    if expected_sha256:
        actual = file_sha256(path)
        if actual != expected_sha256:
            raise ValueError(
                f"v0.6.3 corridor ranker SHA-256 mismatch: expected {expected_sha256}, got {actual}"
            )
    return CorridorCandidateRanker.load(path)


def corridor_candidate_classes(
    *,
    candidate_distance: Array,
    source_distance: Array,
    route_candidate: Array,
    route_parent: Array,
) -> tuple[Array, dict[str, Array | int]]:
    """Return ordinal classes C=0, B=1, A=2 for one search layer.

    A/global-corridor positive requires a provenance route from a current
    minimum-distance source and a candidate that improves that global minimum.
    B/local distractor is any local parent->candidate descent that is not A.
    """
    cd = np.asarray(candidate_distance, dtype=np.int16)
    sd = np.asarray(source_distance, dtype=np.int16)
    rc = np.asarray(route_candidate, dtype=np.int64)
    rp = np.asarray(route_parent, dtype=np.int64)
    n = len(cd)
    classes = np.zeros(n, dtype=np.int8)
    if not len(sd) or not len(rc):
        return classes, {
            "global_min_source_distance": -1,
            "local_descent": np.zeros(n, dtype=bool),
            "corridor_positive": np.zeros(n, dtype=bool),
        }
    dmin = int(np.min(sd))
    route_local = cd[rc] < sd[rp]
    route_corridor = (sd[rp] == dmin) & (cd[rc] < dmin)
    local = np.zeros(n, dtype=bool)
    corridor = np.zeros(n, dtype=bool)
    np.logical_or.at(local, rc, route_local)
    np.logical_or.at(corridor, rc, route_corridor)
    classes[local] = 1
    classes[corridor] = 2
    return classes, {
        "global_min_source_distance": dmin,
        "local_descent": local,
        "corridor_positive": corridor,
    }


def _quartile_name(rank: int, candidate_count: int) -> str:
    frac = float(rank) / max(1, int(candidate_count))
    if frac <= 0.25:
        return "easy"
    if frac <= 0.50:
        return "medium"
    if frac <= 0.75:
        return "hard"
    return "very_hard"


def stratified_corridor_positive_indices(
    *, classes: Array, candidate_neural_rank: Array, candidate_count: int, max_count: int,
) -> tuple[Array, dict[str, int]]:
    cls = np.asarray(classes, dtype=np.int8)
    nr = np.asarray(candidate_neural_rank, dtype=np.int64)
    pos = np.flatnonzero(cls == 2)
    max_count = max(0, int(max_count))
    if len(pos) <= max_count:
        chosen = pos
    elif max_count == 0:
        chosen = np.empty(0, dtype=np.int64)
    else:
        bins = {name: [] for name in ("easy", "medium", "hard", "very_hard")}
        for idx in pos.tolist():
            bins[_quartile_name(int(nr[idx]), candidate_count)].append(int(idx))
        # Strongly retain baseline-tail positives: these are the actual rescue
        # targets rather than easy candidates already captured by neural rank.
        weights = {"easy": 0.10, "medium": 0.15, "hard": 0.30, "very_hard": 0.45}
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


def hard_distractor_indices(
    *, classes: Array, candidate_neural_rank: Array, candidate_cheap_rank: Array,
    candidate_features: Array, max_count: int,
) -> Array:
    """Sample class-B local-descent distractors that look deceptively strong."""
    cls = np.asarray(classes, dtype=np.int8)
    nr = np.asarray(candidate_neural_rank, dtype=np.int64)
    cr = np.asarray(candidate_cheap_rank, dtype=np.int64)
    idx = np.flatnonzero(cls == 1)
    if len(idx) <= max_count:
        return idx
    max_count = max(0, int(max_count))
    if max_count == 0:
        return np.empty(0, dtype=np.int64)
    parent_col = CANDIDATE_FEATURE_NAMES.index("parent_neural_rank_log_min")
    parent = np.asarray(candidate_features[:, parent_col], dtype=np.float64)
    each = max(1, max_count // 3)
    orders = (
        idx[np.argsort(nr[idx], kind="stable")],
        idx[np.argsort(cr[idx], kind="stable")],
        idx[np.argsort(parent[idx], kind="stable")],
    )
    picked: list[int] = []
    seen: set[int] = set()
    for order in orders:
        for item in order[:each].tolist():
            item = int(item)
            if item not in seen:
                seen.add(item); picked.append(item)
                if len(picked) >= max_count:
                    return np.asarray(picked, dtype=np.int64)
    for item in orders[0].tolist():
        item = int(item)
        if item not in seen:
            seen.add(item); picked.append(item)
            if len(picked) >= max_count:
                break
    return np.asarray(picked, dtype=np.int64)


def hard_non_descent_indices(
    *, classes: Array, candidate_neural_rank: Array, candidate_cheap_rank: Array,
    candidate_features: Array, max_count: int,
) -> Array:
    cls = np.asarray(classes, dtype=np.int8)
    nr = np.asarray(candidate_neural_rank, dtype=np.int64)
    cr = np.asarray(candidate_cheap_rank, dtype=np.int64)
    idx = np.flatnonzero(cls == 0)
    if len(idx) <= max_count:
        return idx
    max_count = max(0, int(max_count))
    if max_count == 0:
        return np.empty(0, dtype=np.int64)
    parent_col = CANDIDATE_FEATURE_NAMES.index("parent_neural_rank_log_min")
    parent = np.asarray(candidate_features[:, parent_col], dtype=np.float64)
    each = max(1, max_count // 3)
    orders = (
        idx[np.argsort(nr[idx], kind="stable")],
        idx[np.argsort(cr[idx], kind="stable")],
        idx[np.argsort(parent[idx], kind="stable")],
    )
    picked: list[int] = []
    seen: set[int] = set()
    for order in orders:
        for item in order[:each].tolist():
            item = int(item)
            if item not in seen:
                seen.add(item); picked.append(item)
                if len(picked) >= max_count:
                    return np.asarray(picked, dtype=np.int64)
    for item in orders[0].tolist():
        item = int(item)
        if item not in seen:
            seen.add(item); picked.append(item)
            if len(picked) >= max_count:
                break
    return np.asarray(picked, dtype=np.int64)


def merge_fixed_budget_corridor_allocation(
    *, baseline_indices, baseline_sources, learned_scores: Array, exact_budget: int, coverage_slots: int,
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
        sources.append("v063_corridor_rank")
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


CorridorCandidateNet = _CorridorCandidateNet
