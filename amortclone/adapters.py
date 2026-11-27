"""External-tool adapters. SCITE is implemented; other tools are CLI-managed."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .arborescence import parent_to_ancestor
from .data import write_scite


def tool_available(name):
    return shutil.which(name) is not None


def _parse_scite_gv(path, n):
    parent = np.full(n, n, dtype=np.int64)
    for line in Path(path).read_text().splitlines():
        if "->" not in line:
            continue
        left, right = line.split("->", 1)
        left = left.strip().strip('"')
        right = right.split(";")[0].strip().strip('"')
        try:
            child = int(right.split()[0]) - 1
            par = n if left.lower().startswith("root") else int(left.split()[0]) - 1
        except ValueError:
            continue
        if 0 <= child < n:
            parent[child] = par
    return parent, parent_to_ancestor(parent)


def run_scite(G, alpha=0.01, beta=0.10, loops=500000, repetitions=3, binary="scite", workdir=None):
    if not tool_available(binary):
        raise FileNotFoundError(f"{binary!r} is not on PATH; run scripts/install_scite.sh")
    m, n = G.shape
    temp = Path(workdir or tempfile.mkdtemp(prefix="amortclone_scite_"))
    matrix = temp / "matrix.txt"
    write_scite(G, matrix)
    cmd = [binary, "-i", str(matrix), "-n", str(n), "-m", str(m), "-r", str(repetitions), "-l", str(loops), "-fd", str(alpha), "-ad", str(beta), "-max_treelist_size", "1"]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=temp, text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(f"SCITE failed ({proc.returncode}):\n{proc.stderr[-2000:]}")
    candidates = sorted(temp.glob("*.gv"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise RuntimeError("SCITE created no Graphviz tree")
    parent, A = _parse_scite_gv(candidates[-1], n)
    return {"parent": parent, "ancestor": A, "runtime": time.time() - t0, "command": cmd, "stdout": proc.stdout}
