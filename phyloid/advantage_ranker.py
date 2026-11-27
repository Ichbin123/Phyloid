"""State-normalized advantage ranking for Phyloid v0.6.5.

v0.6.5 keeps the truth-free candidate MIL + state context used by v0.6.4,
but changes the synthetic teacher from absolute distance progress to a
within-state advantage target.  For a development state, each distinct truth
progress level is mapped monotonically to [0, 1], so the best level is 1 and
the worst is 0 regardless of the state's absolute distance range.

Truth-derived progress/advantage is development-only supervision. Deployment
uses only pre-exact candidate observables, truth-free state summaries, and the
known exact budget.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .state_value_ranker import (
    STATE_CONTEXT_FEATURE_NAMES,
    STATE_VALUE_FEATURE_NAMES,
    build_state_context,
    build_state_conditioned_features,
    truth_progress_targets,
)

Array = np.ndarray
ADVANTAGE_FEATURE_NAMES = STATE_VALUE_FEATURE_NAMES


def state_normalized_advantage(progress: Array) -> Array:
    """Map discrete progress levels to an equal-spaced within-state [0,1] scale.

    Ties receive the same target.  Equal spacing across *levels* rather than
    rows prevents a state with many duplicated easy negatives from defining
    the teacher distribution.  If only one level exists, all rows receive 0.5.
    """
    p = np.asarray(progress)
    if p.ndim != 1:
        raise ValueError("progress must be a 1-D array")
    if len(p) == 0:
        return np.empty(0, dtype=np.float32)
    levels = np.unique(p)
    if len(levels) == 1:
        return np.full(len(p), 0.5, dtype=np.float32)
    # np.unique is ascending: worst progress -> 0, best progress -> 1.
    lookup = {int(v): float(i / (len(levels) - 1)) for i, v in enumerate(levels.tolist())}
    return np.asarray([lookup[int(v)] for v in p.tolist()], dtype=np.float32)


def _unique_stable(items: list[int], limit: int) -> Array:
    seen: set[int] = set(); out: list[int] = []
    for item in items:
        item = int(item)
        if item in seen:
            continue
        seen.add(item); out.append(item)
        if len(out) >= int(limit):
            break
    return np.asarray(out, dtype=np.int64)


def advantage_sample_indices(
    *,
    progress: Array,
    neural_rank: Array,
    cheap_rank: Array,
    max_count: int = 4096,
) -> tuple[Array, dict]:
    """v0.6.6 compatibility entry point for positive-anchored pass-1 sampling."""
    from .positive_advantage_ranker import positive_anchored_sample_indices
    return positive_anchored_sample_indices(
        progress=progress, neural_rank=neural_rank, cheap_rank=cheap_rank, max_count=max_count
    )


def mined_advantage_indices(
    *,
    progress: Array,
    predicted_score: Array,
    neural_rank: Array,
    max_count: int = 4096,
) -> tuple[Array, dict]:
    """v0.6.6 compatibility entry point for tie-aware positive-anchored mining."""
    from .positive_advantage_ranker import positive_anchored_mining_indices
    return positive_anchored_mining_indices(
        progress=progress, predicted_score=predicted_score, neural_rank=neural_rank, max_count=max_count
    )


class _AdvantageNet(nn.Module):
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
class AdvantageRanker:
    feature_names: tuple[str, ...]
    mean: Array
    scale: Array
    hidden: tuple[int, ...]
    dropout: float
    state_dict: dict[str, torch.Tensor]
    metadata: dict

    def _network(self, device: str | torch.device = "cpu") -> _AdvantageNet:
        net = _AdvantageNet(len(self.feature_names), self.hidden, self.dropout)
        net.load_state_dict(self.state_dict); net.to(device); net.eval()
        return net

    def score_candidates(
        self, features: Array, *, device: str | torch.device = "cpu", batch_size: int = 131072,
    ) -> tuple[Array, dict[str, Array]]:
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError("advantage feature matrix shape does not match v0.6.5 ranker")
        scale = np.where(np.asarray(self.scale) < 1e-8, 1.0, self.scale)
        z = ((x - self.mean) / scale).astype(np.float32, copy=False)
        net = self._network(device); chunks: list[Array] = []
        with torch.no_grad():
            for start in range(0, len(z), max(1, int(batch_size))):
                chunks.append(net(torch.from_numpy(z[start:start+int(batch_size)]).to(device)).cpu().numpy())
        if not chunks:
            empty = np.empty(0, dtype=np.float64)
            return empty, {"predicted_advantage": empty}
        raw = np.concatenate(chunks).astype(np.float64, copy=False)
        # Raw logit is the allocation score; sigmoid is a diagnostic 0..1 view.
        pred_adv = 1.0 / (1.0 + np.exp(-np.clip(raw, -40.0, 40.0)))
        return raw, {"predicted_advantage": pred_adv}

    def checkpoint_dict(self) -> dict:
        return {
            "schema_version": 1,
            "model_type": "v0.6.5-state-normalized-advantage",
            "feature_names": list(self.feature_names),
            "mean": np.asarray(self.mean, dtype=np.float32),
            "scale": np.asarray(self.scale, dtype=np.float32),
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
    def load(cls, path: str | Path) -> "AdvantageRanker":
        try:
            obj = torch.load(Path(path), map_location="cpu", weights_only=False)
        except TypeError:
            obj = torch.load(Path(path), map_location="cpu")
        names = tuple(str(x) for x in obj["feature_names"])
        if names != ADVANTAGE_FEATURE_NAMES:
            raise ValueError(f"v0.6.5 feature schema mismatch: expected {ADVANTAGE_FEATURE_NAMES}, got {names}")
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
def load_advantage_ranker_cached(path: str, expected_sha256: str = "") -> AdvantageRanker:
    if expected_sha256:
        actual = file_sha256(path)
        if actual != expected_sha256:
            raise ValueError(f"v0.6.5 advantage ranker SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    return AdvantageRanker.load(path)


def merge_fixed_budget_advantage_allocation(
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
        selected.append(idx); sources.append("v065_advantage"); seen.add(idx); learned_added += 1
        if len(selected) >= budget:
            break
    return selected, sources, {
        "requested_budget": int(exact_budget), "selected_count": int(len(selected)),
        "coverage_slots": int(coverage), "learned_slots": int(learned_added),
        "fixed_budget_holds": bool(len(selected) <= budget),
    }


AdvantageNet = _AdvantageNet
