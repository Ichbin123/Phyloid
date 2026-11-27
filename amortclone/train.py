"""Training loop for exact arborescence neural posterior estimation."""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .features import featurize
from .model import ArborescencePosterior, ModelConfig
from .simulate import sample_batch


@dataclass
class TrainConfig:
    n: int = 8
    m: int = 150
    steps: int = 1200
    batch_size: int = 24
    lr: float = 2e-3
    weight_decay: float = 1e-5
    seed: int = 0
    alpha_low: float = 0.001
    alpha_high: float = 0.03
    beta_low: float = 0.02
    beta_high: float = 0.25
    missing_low: float = 0.0
    missing_high: float = 0.15
    gamma_low: float = 0.3
    gamma_high: float = 1.5
    tree_prior: str = "uniform"
    attach_mode: str = "dirichlet"
    grad_clip: float = 5.0
    log_every: int = 100


def set_seed(seed: int):
    # Small Matrix-Tree/Transformer batches are much faster and more stable without
    # OpenMP oversubscription. Override with AC_TORCH_THREADS when useful.
    threads = int(os.environ.get("AC_TORCH_THREADS", "1"))
    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(max(1, min(threads, 4)))
    except RuntimeError:
        pass
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _tensorize(batch, device):
    pair, node, mask, parent = [], [], [], []
    for item in batch:
        f = featurize(item["G"], item["alpha"], item["beta"], item["missing"])
        pair.append(f["pair_feat"])
        node.append(f["node_feat"])
        mask.append(f["mask"])
        parent.append(item["parent"])
    return (
        torch.as_tensor(np.stack(pair), dtype=torch.float32, device=device),
        torch.as_tensor(np.stack(node), dtype=torch.float32, device=device),
        torch.as_tensor(np.stack(mask), dtype=torch.bool, device=device),
        torch.as_tensor(np.stack(parent), dtype=torch.long, device=device),
    )


def train(
    train_config: TrainConfig | None = None,
    model_config: ModelConfig | None = None,
    device: str | None = None,
    verbose: bool = True,
):
    cfg = train_config or TrainConfig()
    set_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = ArborescencePosterior(model_config, device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    history = []
    t0 = time.time()
    model.train()
    for step in range(1, cfg.steps + 1):
        batch = sample_batch(
            cfg.batch_size,
            n=cfg.n,
            m=cfg.m,
            alpha_range=(cfg.alpha_low, cfg.alpha_high),
            beta_range=(cfg.beta_low, cfg.beta_high),
            missing_range=(cfg.missing_low, cfg.missing_high),
            gamma_range=(cfg.gamma_low, cfg.gamma_high),
            tree_prior=cfg.tree_prior,
            attach_mode=cfg.attach_mode,
            rng=rng,
        )
        pair, node, mask, parent = _tensorize(batch, model.device)
        loss = model.nll(pair, node, mask, parent)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}: {loss.item()}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        history.append(float(loss.item()))
        if verbose and (step == 1 or step % cfg.log_every == 0 or step == cfg.steps):
            print(f"step={step:5d} nll={loss.item():.4f} elapsed={time.time()-t0:.1f}s device={model.device}")
    model.eval()
    metadata = {
        "train_config": asdict(cfg),
        "model_config": asdict(model.config),
        "history": history,
        "elapsed_seconds": time.time() - t0,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }
    return model, metadata


def load_json_config(path: str | Path) -> tuple[TrainConfig, ModelConfig]:
    raw = json.loads(Path(path).read_text())
    return TrainConfig(**raw.get("train", {})), ModelConfig(**raw.get("model", {}))
