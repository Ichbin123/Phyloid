"""Class-imbalance-aware and posterior-aware evaluation metrics."""
from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, precision_recall_fscore_support


def _offdiag(n):
    return ~np.eye(n, dtype=bool)


def relation_metrics(A_prob, A_true, threshold=0.5):
    A_prob = np.asarray(A_prob, dtype=float)
    A_true = np.asarray(A_true, dtype=int)
    mask = _offdiag(A_true.shape[0])
    p = np.clip(A_prob[mask], 1e-8, 1 - 1e-8)
    y = A_true[mask]
    pred = (p >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    return {
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else float("nan"),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "average_precision": float(average_precision_score(y, p)) if np.any(y == 1) else float("nan"),
        "brier": float(np.mean((p - y) ** 2)),
        "log_score": float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "positive_rate": float(y.mean()),
    }


def ece(prob_list, true_list, n_bins=15, adaptive=True):
    ps, ys = [], []
    for P, T in zip(prob_list, true_list):
        mask = _offdiag(T.shape[0])
        ps.append(np.asarray(P)[mask])
        ys.append(np.asarray(T)[mask])
    p = np.clip(np.concatenate(ps), 0, 1)
    y = np.concatenate(ys).astype(float)
    if adaptive:
        edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
        edges = np.maximum.accumulate(edges)
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    bins = []
    for i in range(n_bins):
        if i == n_bins - 1:
            take = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            take = (p >= edges[i]) & (p < edges[i + 1])
        if not np.any(take):
            continue
        conf = float(p[take].mean())
        freq = float(y[take].mean())
        frac = float(take.mean())
        total += frac * abs(conf - freq)
        bins.append({"low": float(edges[i]), "high": float(edges[i + 1]), "count": int(take.sum()), "confidence": conf, "frequency": freq})
    return float(total), bins


def parent_accuracy(parent_pred, parent_true):
    return float(np.mean(np.asarray(parent_pred) == np.asarray(parent_true)))


def ancestor_hamming(A_pred, A_true):
    mask = _offdiag(A_true.shape[0])
    return float(np.mean(np.asarray(A_pred)[mask] != np.asarray(A_true)[mask]))


def posterior_entropy(A_prob):
    n = A_prob.shape[0]
    p = np.clip(np.asarray(A_prob)[_offdiag(n)], 1e-9, 1 - 1e-9)
    return float(np.mean(-(p * np.log2(p) + (1 - p) * np.log2(1 - p))))


def credible_set_stats(samples, true_parent, levels=(0.5, 0.9, 0.95)):
    keys = [tuple(map(int, row)) for row in np.asarray(samples)]
    counts = Counter(keys)
    total = sum(counts.values())
    ranked = counts.most_common()
    true_key = tuple(map(int, true_parent))
    true_mass = counts.get(true_key, 0) / total
    result = {"sample_true_tree_mass": float(true_mass), "unique_trees": len(counts)}
    for level in levels:
        mass = 0.0
        included = set()
        for key, count in ranked:
            included.add(key)
            mass += count / total
            if mass >= level:
                break
        result[f"covered_{int(level*100)}"] = float(true_key in included)
        result[f"size_{int(level*100)}"] = len(included)
    return result


def summarize_dicts(rows):
    keys = sorted(set().union(*(r.keys() for r in rows)))
    out = {}
    for key in keys:
        vals = [r[key] for r in rows if key in r and isinstance(r[key], (int, float, np.integer, np.floating, bool))]
        if vals:
            arr = np.asarray(vals, dtype=float)
            out[key] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1) if len(arr) > 1 else 0.0), "n": len(arr)}
    return out
