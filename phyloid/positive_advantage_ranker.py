"""Positive-anchored, tie-aware advantage ranking for Phyloid v0.6.6.

v0.6.6 keeps the truth-free candidate/state feature representation from
v0.6.5, but fixes two training-path pathologies exposed by the v0.6.5
health-gate run:

1. progress>0 candidates are extremely rare and are therefore preserved
   explicitly in both pass-1 sampling and stage-2 mining;
2. stage-2 mining is level-aware. Candidates with the same truth progress
   are tied by construction and are never treated as teacher-order errors
   solely because stable row order differs.

Truth-derived progress/advantage remains development-only supervision.
Deployment uses only pre-exact observable features and the frozen exact budget.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .advantage_ranker import state_normalized_advantage
from .state_value_ranker import STATE_VALUE_FEATURE_NAMES

Array = np.ndarray
POSITIVE_ADVANTAGE_FEATURE_NAMES = STATE_VALUE_FEATURE_NAMES


def _unique_stable(items: list[int], limit: int) -> Array:
    seen: set[int] = set()
    out: list[int] = []
    for item in items:
        item = int(item)
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
        if len(out) >= int(limit):
            break
    return np.asarray(out, dtype=np.int64)


def progress_level_rank(progress: Array) -> Array:
    """Return a tie-aware ordinal rank for each progress value (0 is best).

    All candidates with the same progress receive exactly the same teacher
    rank. This is deliberately *not* a row rank.
    """
    p = np.asarray(progress, dtype=np.int16)
    if p.ndim != 1:
        raise ValueError("progress must be a 1-D array")
    if len(p) == 0:
        return np.empty(0, dtype=np.int16)
    levels = sorted((int(x) for x in np.unique(p).tolist()), reverse=True)
    lookup = {value: rank for rank, value in enumerate(levels)}
    return np.asarray([lookup[int(x)] for x in p.tolist()], dtype=np.int16)


def positive_anchored_sample_indices(
    *,
    progress: Array,
    neural_rank: Array,
    cheap_rank: Array,
    max_count: int = 4096,
) -> tuple[Array, dict]:
    """Pass-1 state sampler that never silently dilutes rare improvements.

    Selection priority is: all progress>0 rows, progress-level coverage,
    zero/boundary rows, neural/cheap deployment controls, then a deterministic
    whole-pool spread. Within a progress level, score heads and tails are both
    represented so the teacher is invariant to arbitrary row order.
    """
    p = np.asarray(progress, dtype=np.int16)
    nr = np.asarray(neural_rank, dtype=np.int64)
    cr = np.asarray(cheap_rank, dtype=np.int64)
    n = len(p)
    limit = min(max(0, int(max_count)), n)
    if len(nr) != n or len(cr) != n:
        raise ValueError("rank arrays must match progress length")
    if limit == 0:
        return np.empty(0, dtype=np.int64), {"selected": 0, "positive_progress": 0}
    if n <= limit:
        idx = np.arange(n, dtype=np.int64)
    else:
        picked: list[int] = []

        # Primary contract: preserve every rare improving candidate whenever
        # the configured sample budget can hold them (the normal regime).
        pos = np.flatnonzero(p > 0)
        levels = sorted((int(v) for v in np.unique(p).tolist()), reverse=True)
        if len(pos):
            pos_order = pos[np.lexsort((nr[pos], -p[pos]))]
            # In the intended regime positives are far rarer than the sample
            # budget, so every one is retained. In a pathological positive-
            # saturated state reserve one slot per truth level so the dense
            # auxiliary teacher is still identifiable.
            pos_cap = max(1, limit - min(len(levels), limit - 1))
            picked.extend(int(x) for x in pos_order[:pos_cap].tolist())

        # Guarantee at least one representative from every progress level
        # before spending the remaining budget on within-level coverage.
        for value in levels:
            pool = np.flatnonzero(p == value)
            if len(pool):
                best = pool[np.argmin(nr[pool])]
                picked.append(int(best))

        # Progress-level coverage. No arbitrary within-level teacher ordering.
        remaining_hint = max(1, limit - min(limit, len(set(picked))))
        per_level = max(2, int(round(remaining_hint * 0.35 / max(1, len(levels)))))
        for value in levels:
            pool = np.flatnonzero(p == value)
            if not len(pool):
                continue
            order = pool[np.argsort(nr[pool], kind="stable")]
            take = min(per_level, len(order))
            if take <= 1:
                picked.append(int(order[0]))
            else:
                # Endpoint-inclusive spread over neural rank inside the tie.
                loc = np.linspace(0, len(order) - 1, num=take, dtype=np.int64)
                picked.extend(int(order[int(j)]) for j in loc.tolist())

        # Boundary negatives are the most relevant competitors to progress>0.
        zero = np.flatnonzero(p == 0)
        if len(zero):
            zorder = zero[np.argsort(nr[zero], kind="stable")]
            picked.extend(int(x) for x in zorder[: max(1, int(limit * 0.10))].tolist())
        neg_levels = [v for v in levels if v < 0]
        if neg_levels:
            boundary = np.flatnonzero(p == max(neg_levels))
            border = boundary[np.argsort(nr[boundary], kind="stable")]
            picked.extend(int(x) for x in border[: max(1, int(limit * 0.10))].tolist())

        # Deployment controls and deterministic fill.
        picked.extend(int(x) for x in np.argsort(nr, kind="stable")[: max(1, int(limit * 0.10))].tolist())
        picked.extend(int(x) for x in np.argsort(cr, kind="stable")[: max(1, int(limit * 0.05))].tolist())
        picked.extend(int(x) for x in np.linspace(0, n - 1, num=min(n, limit), dtype=np.int64).tolist())
        idx = _unique_stable(picked, limit)
        if len(idx) < limit:
            used = set(idx.tolist())
            rest = [i for i in range(n) if i not in used]
            idx = np.concatenate((idx, np.asarray(rest[: limit - len(idx)], dtype=np.int64)))

    vals = p[idx]
    adv = state_normalized_advantage(vals)
    all_pos = int(np.sum(p > 0))
    selected_pos = int(np.sum(vals > 0))
    return idx, {
        "selected": int(len(idx)),
        "unique_progress_levels": int(len(np.unique(vals))),
        "positive_progress": selected_pos,
        "all_positive_progress": all_pos,
        "positive_recall": float(selected_pos / all_pos) if all_pos else None,
        "zero_progress": int(np.sum(vals == 0)),
        "negative_progress": int(np.sum(vals < 0)),
        "advantage_min": float(np.min(adv)) if len(adv) else None,
        "advantage_max": float(np.max(adv)) if len(adv) else None,
    }


def positive_anchored_mining_indices(
    *,
    progress: Array,
    predicted_score: Array,
    neural_rank: Array,
    max_count: int = 4096,
) -> tuple[Array, dict]:
    """Tie-aware full-pool mining anchored on all progress>0 candidates.

    The miner never interprets arbitrary ordering inside an equal-progress tie
    as teacher error. After retaining all positives it focuses the remaining
    capacity on high-scoring non-positives, boundary levels, cross-level score
    overlap, and a small neural-head control set.
    """
    p = np.asarray(progress, dtype=np.int16)
    s = np.asarray(predicted_score, dtype=np.float64)
    nr = np.asarray(neural_rank, dtype=np.int64)
    n = len(p)
    limit = min(max(0, int(max_count)), n)
    if len(s) != n or len(nr) != n:
        raise ValueError("score/rank arrays must match progress length")
    if limit == 0:
        return np.empty(0, dtype=np.int64), {"selected": 0, "positive_progress": 0}

    picked: list[int] = []
    pos = np.flatnonzero(p > 0)
    if len(pos):
        # Hardest missed positives first, but retain all positives if possible.
        pos_order = pos[np.argsort(s[pos], kind="stable")]
        picked.extend(int(x) for x in pos_order.tolist())

    remaining = max(0, limit - len(set(picked)))
    if remaining:
        nonpos = np.flatnonzero(p <= 0)
        hard_n = max(1, int(round(remaining * 0.40)))
        if len(nonpos):
            hard = nonpos[np.argsort(-s[nonpos], kind="stable")]
            picked.extend(int(x) for x in hard[:hard_n].tolist())

        # Boundary competitors: zero first, then the best negative level.
        boundary_budget = max(1, int(round(remaining * 0.25)))
        boundary: list[int] = []
        zero = np.flatnonzero(p == 0)
        if len(zero):
            z = zero[np.argsort(-s[zero], kind="stable")]
            boundary.extend(int(x) for x in z.tolist())
        neg = p[p < 0]
        if len(neg):
            best_neg = int(np.max(neg))
            pool = np.flatnonzero(p == best_neg)
            b = pool[np.argsort(-s[pool], kind="stable")]
            boundary.extend(int(x) for x in b.tolist())
        picked.extend(boundary[:boundary_budget])

        # Cross-level overlap: take score heads/tails from each truth level.
        # This is tie-aware because no ordering within a level is privileged.
        overlap_budget = max(1, int(round(remaining * 0.25)))
        levels = sorted((int(v) for v in np.unique(p).tolist()), reverse=True)
        per = max(1, overlap_budget // max(1, 2 * len(levels)))
        overlap: list[int] = []
        for value in levels:
            pool = np.flatnonzero(p == value)
            if not len(pool):
                continue
            order = pool[np.argsort(s[pool], kind="stable")]
            overlap.extend(int(x) for x in order[:per].tolist())
            overlap.extend(int(x) for x in order[-per:].tolist())
        picked.extend(overlap[:overlap_budget])

        neural_budget = max(1, remaining - hard_n - boundary_budget - overlap_budget)
        picked.extend(int(x) for x in np.argsort(nr, kind="stable")[:neural_budget].tolist())

    idx = _unique_stable(picked, limit)
    if len(idx) < limit:
        # Deterministic score-ordered fill, not arbitrary teacher row order.
        used = set(idx.tolist())
        for cand in np.argsort(-s, kind="stable").tolist():
            if int(cand) not in used:
                idx = np.append(idx, np.int64(cand))
                used.add(int(cand))
                if len(idx) >= limit:
                    break

    level_rank = progress_level_rank(p)
    score_order = np.argsort(-s, kind="stable")
    score_rank = np.empty(n, dtype=np.int64)
    score_rank[score_order] = np.arange(n, dtype=np.int64)
    all_pos = int(np.sum(p > 0))
    selected_pos = int(np.sum(p[idx] > 0))
    return idx, {
        "selected": int(len(idx)),
        "positive_progress": selected_pos,
        "all_positive_progress": all_pos,
        "positive_recall": float(selected_pos / all_pos) if all_pos else None,
        "zero_progress": int(np.sum(p[idx] == 0)),
        "negative_progress": int(np.sum(p[idx] < 0)),
        "unique_progress_levels": int(len(np.unique(p[idx]))),
        "mean_level_rank": float(np.mean(level_rank[idx])) if len(idx) else None,
        "mean_score_rank": float(np.mean(score_rank[idx])) if len(idx) else None,
    }


class _PositiveAdvantageNet(nn.Module):
    def __init__(self, input_dim: int, hidden: tuple[int, ...], dropout: float = 0.0):
        super().__init__()
        dims = (int(input_dim),) + tuple(int(v) for v in hidden)
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers.extend((nn.Linear(a, b), nn.GELU()))
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
        self.trunk = nn.Sequential(*layers) if layers else nn.Identity()
        self.score_head = nn.Linear(dims[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.score_head(self.trunk(x)).squeeze(-1)


@dataclass
class PositiveAdvantageRanker:
    feature_names: tuple[str, ...]
    mean: Array
    scale: Array
    hidden: tuple[int, ...]
    dropout: float
    state_dict: dict[str, torch.Tensor]
    metadata: dict

    def _network(self, device: str | torch.device = "cpu") -> _PositiveAdvantageNet:
        net = _PositiveAdvantageNet(len(self.feature_names), self.hidden, self.dropout)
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
            raise ValueError("positive-advantage feature matrix shape does not match v0.6.6 ranker")
        scale = np.where(np.asarray(self.scale) < 1e-8, 1.0, self.scale)
        z = ((x - self.mean) / scale).astype(np.float32, copy=False)
        net = self._network(device)
        chunks: list[Array] = []
        with torch.no_grad():
            for start in range(0, len(z), max(1, int(batch_size))):
                chunks.append(net(torch.from_numpy(z[start:start + int(batch_size)]).to(device)).cpu().numpy())
        if not chunks:
            empty = np.empty(0, dtype=np.float64)
            return empty, {"predicted_advantage": empty, "predicted_positive_score": empty}
        raw = np.concatenate(chunks).astype(np.float64, copy=False)
        prob = 1.0 / (1.0 + np.exp(-np.clip(raw, -40.0, 40.0)))
        return raw, {"predicted_advantage": prob, "predicted_positive_score": prob}

    def checkpoint_dict(self) -> dict:
        return {
            "schema_version": 1,
            "model_type": "v0.6.6-positive-anchored-advantage",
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
    def load(cls, path: str | Path) -> "PositiveAdvantageRanker":
        try:
            obj = torch.load(Path(path), map_location="cpu", weights_only=False)
        except TypeError:
            obj = torch.load(Path(path), map_location="cpu")
        names = tuple(str(x) for x in obj["feature_names"])
        if names != POSITIVE_ADVANTAGE_FEATURE_NAMES:
            raise ValueError(
                f"v0.6.6 feature schema mismatch: expected {POSITIVE_ADVANTAGE_FEATURE_NAMES}, got {names}"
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
def load_positive_advantage_ranker_cached(
    path: str, expected_sha256: str = ""
) -> PositiveAdvantageRanker:
    if expected_sha256:
        actual = file_sha256(path)
        if actual != expected_sha256:
            raise ValueError(
                f"v0.6.6 positive-advantage ranker SHA-256 mismatch: expected {expected_sha256}, got {actual}"
            )
    return PositiveAdvantageRanker.load(path)


def merge_fixed_budget_positive_advantage_allocation(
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
        if idx in seen or not np.isfinite(scores[idx]):
            continue
        selected.append(idx)
        sources.append("v066_positive_advantage")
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


PositiveAdvantageNet = _PositiveAdvantageNet
