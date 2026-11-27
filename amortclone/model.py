"""Permutation-equivariant neural arborescence posterior."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from . import arborescence as arb
from .features import NODE_F, PAIR_F, featurize


@dataclass
class ModelConfig:
    hidden: int = 96
    d_model: int = 96
    depth: int = 3
    heads: int = 4
    dropout: float = 0.0
    score_bound: float = 10.0


def _mlp(sizes: list[int], dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.GELU())
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class ArborescencePosterior(nn.Module):
    """Conditional CRF over the full space of rooted mutation trees.

    The network scores every possible parent->child edge. The directed
    Matrix-Tree theorem gives an exact normalizer, so training maximizes the
    complete tree likelihood without masking unsupported truth trees.
    """

    def __init__(self, config: ModelConfig | None = None, device: Optional[str] = None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        if c.d_model % c.heads:
            raise ValueError("d_model must be divisible by heads")
        self.node_embed = nn.Linear(NODE_F, c.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.heads,
            dim_feedforward=4 * c.d_model,
            dropout=c.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=c.depth)
        self.root_embedding = nn.Parameter(torch.zeros(c.d_model))
        self.edge_head = _mlp([2 * c.d_model + PAIR_F, c.hidden, c.hidden, 1], c.dropout)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.to(self.device)

    def scores(self, pair_feat: torch.Tensor, node_feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return edge scores with shape (B,n+1,n)."""
        h = self.encoder(self.node_embed(node_feat))
        B, n, d = h.shape
        child = h.unsqueeze(1).expand(B, n + 1, n, d)
        parent_nodes = h.unsqueeze(2).expand(B, n, n, d)
        root = self.root_embedding.view(1, 1, 1, d).expand(B, 1, n, d)
        parent = torch.cat([parent_nodes, root], dim=1)
        edge_input = torch.cat([parent, child, pair_feat], dim=-1)
        raw = self.edge_head(edge_input).squeeze(-1)
        s = self.config.score_bound * torch.tanh(raw / self.config.score_bound)
        return s.masked_fill(~mask, -1e9)

    def nll(self, pair_feat, node_feat, mask, parent):
        return arb.nll(self.scores(pair_feat, node_feat, mask), parent, mask)

    def _prepare(self, G, alpha=0.01, beta=0.10, missing=None):
        f = featurize(G, alpha=alpha, beta=beta, missing=missing)
        pair = torch.as_tensor(f["pair_feat"][None], dtype=torch.float32, device=self.device)
        node = torch.as_tensor(f["node_feat"][None], dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(f["mask"][None], dtype=torch.bool, device=self.device)
        return f, pair, node, mask

    @torch.no_grad()
    def edge_scores(self, G, alpha=0.01, beta=0.10, missing=None) -> tuple[np.ndarray, dict]:
        self.eval()
        f, pair, node, mask = self._prepare(G, alpha, beta, missing)
        return self.scores(pair, node, mask)[0].cpu().numpy(), f

    def edge_marginals(self, G, alpha=0.01, beta=0.10, missing=None) -> tuple[np.ndarray, dict]:
        self.eval()
        f, pair, node, mask = self._prepare(G, alpha, beta, missing)
        with torch.no_grad():
            scores = self.scores(pair, node, mask)
        marg = arb.edge_marginals(scores, mask)[0].cpu().numpy()
        return marg, f

    def sample_trees(
        self,
        G,
        n_samples=500,
        alpha=0.01,
        beta=0.10,
        missing=None,
        rng=None,
        *,
        sampler="gibbs",
        chains=1,
        burn=None,
        thin=1,
        initialization="map",
        wilson_max_steps=1_000_000,
    ):
        """Sample trees from the neural CRF posterior.

        ``sampler='gibbs'`` preserves the historical implementation and now
        supports multiple chains and diverse initial states. ``sampler='wilson'``
        uses independent loop-erased Wilson draws and is the preferred reference
        when its runtime is acceptable.
        """
        scores, f = self.edge_scores(G, alpha, beta, missing)
        sampler = str(sampler).lower().replace("-", "_")
        if sampler in {"gibbs", "mcmc"}:
            if int(chains) <= 1:
                initial = None
                if initialization == "random":
                    local_rng = np.random.default_rng() if rng is None else rng
                    initial = arb.random_valid_parent(scores.shape[1], local_rng)
                samples = arb.sample_parents(
                    scores,
                    n_samples=n_samples,
                    rng=rng,
                    burn=burn,
                    thin=thin,
                    initial_parent=initial,
                )
            else:
                samples = arb.sample_parents_multichain(
                    scores,
                    n_samples=n_samples,
                    rng=rng,
                    chains=chains,
                    burn=burn,
                    thin=thin,
                    initialization=initialization,
                )
        elif sampler in {"wilson", "cycle_popping", "cyclepopping"}:
            samples = arb.sample_parents_wilson(
                scores,
                n_samples=n_samples,
                rng=rng,
                max_steps=wilson_max_steps,
            )
        else:
            raise ValueError("sampler must be gibbs or wilson")
        return samples, f

    def sample_trees_with_diagnostics(
        self,
        G,
        n_samples=500,
        alpha=0.01,
        beta=0.10,
        missing=None,
        rng=None,
        *,
        sampler="gibbs",
        chains=1,
        burn=None,
        thin=1,
        initialization="map",
        wilson_max_steps=1_000_000,
        compare_exact_marginals=True,
    ):
        trees, f = self.sample_trees(
            G,
            n_samples=n_samples,
            alpha=alpha,
            beta=beta,
            missing=missing,
            rng=rng,
            sampler=sampler,
            chains=chains,
            burn=burn,
            thin=thin,
            initialization=initialization,
            wilson_max_steps=wilson_max_steps,
        )
        diagnostics = {
            "sampler": str(sampler),
            "samples": int(len(trees)),
            "unique_trees": int(len({tuple(map(int, row)) for row in trees})),
            "chains": int(chains),
            "burn": None if burn is None else int(burn),
            "thin": int(thin),
            "initialization": str(initialization),
        }
        if compare_exact_marginals and len(trees):
            empirical = arb.empirical_edge_marginals(trees)
            exact, _ = self.edge_marginals(G, alpha, beta, missing)
            difference = np.abs(empirical - exact)
            valid = np.isfinite(exact)
            diagnostics.update({
                "edge_marginal_mae": float(difference[valid].mean()),
                "edge_marginal_max_error": float(difference[valid].max()),
            })
        return trees, f, diagnostics

    def ancestry_probs(self, G, n_samples=500, alpha=0.01, beta=0.10, missing=None, rng=None, **sample_kwargs):
        trees, f = self.sample_trees(
            G, n_samples, alpha, beta, missing, rng, **sample_kwargs
        )
        n = trees.shape[1]
        A = np.zeros((n, n), dtype=np.float64)
        for parent in trees:
            A += arb.parent_to_ancestor(parent)
        return A / n_samples, f

    def map_tree(self, G, alpha=0.01, beta=0.10, missing=None):
        scores, f = self.edge_scores(G, alpha, beta, missing)
        parent = arb.map_parent(scores)
        return parent, arb.parent_to_ancestor(parent), f

    def log_prob_parent(self, G, parent, alpha=0.01, beta=0.10, missing=None) -> float:
        self.eval()
        f, pair, node, mask = self._prepare(G, alpha, beta, missing)
        par = torch.as_tensor(parent[None], dtype=torch.long, device=self.device)
        with torch.no_grad():
            scores = self.scores(pair, node, mask)
            lp = arb.tree_score(scores, par) - arb.log_partition(scores, mask)
        return float(lp.item())

    def save(self, path, training_metadata: dict | None = None):
        payload = {
            "format_version": 2,
            "model_config": asdict(self.config),
            "state_dict": self.state_dict(),
            "training_metadata": training_metadata or {},
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def load(cls, path, device=None):
        payload = torch.load(path, map_location=device or "cpu", weights_only=False)
        model = cls(ModelConfig(**payload["model_config"]), device=device)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        model.training_metadata = payload.get("training_metadata", {})
        return model
