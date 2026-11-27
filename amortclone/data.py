"""Robust genotype-matrix and label I/O."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np


def _tokens(line: str, sep="auto"):
    if sep == "auto":
        return [x for x in re.split(r"[\s,;]+", line.strip()) if x]
    return line.strip().split(sep)


def load_genotype_matrix(path, cells_are="rows", missing_tokens=("3", "?", "NA", "-1", "."), sep="auto"):
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = []
            for token in _tokens(line, sep):
                if token in missing_tokens:
                    row.append(-1)
                else:
                    value = int(float(token))
                    row.append(1 if value in (1, 2) else 0)
            rows.append(row)
    if not rows or len({len(r) for r in rows}) != 1:
        raise ValueError(f"ragged or empty matrix: {path}")
    G = np.asarray(rows, dtype=np.int8)
    if cells_are == "cols":
        G = G.T
    elif cells_are != "rows":
        raise ValueError("cells_are must be rows or cols")
    return G


def load_labels(path):
    labels = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith("#"):
                labels.append(line.split()[0])
    return labels


def write_scite(G, path, missing_token="3"):
    M = np.asarray(G).T
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        for row in M:
            handle.write(" ".join(missing_token if int(v) < 0 else str(int(v)) for v in row) + "\n")


def summarize(G):
    G = np.asarray(G)
    return {
        "cells": int(G.shape[0]),
        "mutations": int(G.shape[1]),
        "missing_fraction": float((G < 0).mean()),
        "present_fraction_observed": float((G == 1).sum() / max((G >= 0).sum(), 1)),
    }
