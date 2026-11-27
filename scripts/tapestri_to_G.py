#!/usr/bin/env python3
"""Convert public Tapestri myeloid genotype tables into phyloid G matrices.

G has shape (cells, mutations), int8: 1 = mutated (HET or HOM), 0 = wild type,
-1 = missing (Tapestri NGT 3 / NA).  This is the coding used by
phyloid.likelihood.observation_loglik_matrix and by the simulator.

Sources
  miles    data/final_NGTs.rds from github.com/bowmanr/scDNA_myeloid (Miles et al. 2020)
  compass  data/preprocessed_data_AML_Morita2020/*_variants.csv from
           github.com/cbg-ethz/COMPASS (Morita et al. 2020; cells hold REF:ALT:GT)

Every choice below (mutation subset, cell subsample, extra masking) is truth-free
and seeded; fix it before looking at any relation-conformal output.
"""
from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

import numpy as np
import pandas as pd


def load_miles(path):
    import rdata  # pip install rdata

    for sample, df in rdata.read_rds(path, default_encoding="utf8").items():
        yield str(sample), [str(c) for c in df.columns], df.to_numpy(dtype=float)


def load_compass(pattern):
    for f in sorted(glob.glob(pattern)):
        d = pd.read_csv(f)
        som = d[d["FREQ"] == 0]  # FREQ = 1000 Genomes frequency; >0 rows are germline SNPs
        gt = som.iloc[:, 7:].apply(lambda c: c.str.split(":").str[2].astype(float))
        yield Path(f).name.replace("_variants.csv", ""), som["NAME"].tolist(), gt.to_numpy().T


def to_G(ngt):
    G = np.full(ngt.shape, -1, dtype=np.int8)  # NGT 3 and NaN stay -1
    G[ngt == 0] = 0
    G[(ngt == 1) | (ngt == 2)] = 1
    return G


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=("miles", "compass"), required=True)
    p.add_argument("--input", required=True, help="final_NGTs.rds, or a glob of *_variants.csv")
    p.add_argument("--n", type=int, required=True, help="mutations per case (4 or 5)")
    p.add_argument("--allow-larger", action="store_true",
                   help="for samples with more than n mutations keep the n most often mutated")
    p.add_argument("--m", type=int, default=0, help="subsample exactly m cells (0 = keep all)")
    p.add_argument("--target-missing", type=float, default=None,
                   help="mask observed entries at random until this missing rate is reached")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()

    loader = load_miles if a.source == "miles" else load_compass
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, (sample, names, ngt) in enumerate(loader(a.input)):
        G = to_G(ngt)
        if G.shape[1] < a.n or (G.shape[1] > a.n and not a.allow_larger):
            continue
        if G.shape[1] > a.n:
            keep = np.sort(np.argsort(-(G == 1).mean(axis=0), kind="stable")[: a.n])
            G, names = G[:, keep], [names[i] for i in keep]
        rng = np.random.default_rng([a.seed, k])
        m_total = G.shape[0]
        if a.m:
            if m_total < a.m:
                continue
            G = G[np.sort(rng.choice(m_total, a.m, replace=False))]
        if a.target_missing is not None:
            extra = a.target_missing - float(np.mean(G == -1))
            observed = np.flatnonzero(G.ravel() >= 0)
            if extra > 0:
                G.ravel()[rng.choice(observed, int(round(extra * G.size)), replace=False)] = -1
        np.savez(out / f"{sample}.npz", G=G, mutations=np.asarray(names), sample=sample, source=a.source)
        rows.append({"sample": sample, "n": G.shape[1], "m_total": m_total, "m_used": G.shape[0],
                     "missing": round(float(np.mean(G == -1)), 4),
                     "mutated_frac": " ".join(f"{x:.3f}" for x in (G == 1).mean(axis=0)),
                     "mutations": " | ".join(names)})
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["sample"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} cases with n={a.n} to {out}")


if __name__ == "__main__":
    main()
