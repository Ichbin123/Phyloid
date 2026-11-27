<div align="center">

<img src="assets/phyloid-mark.svg" width="104" alt="PhyloID project mark" />

# PhyloID

**Relation-level conformal calibration for single-cell tumor phylogenies**

*From candidate mutation trees to statistically calibrated statements of mutation order.*

![Python](https://img.shields.io/badge/Python-3.11-32689B?logo=python&logoColor=white&style=flat-square)
![Version](https://img.shields.io/badge/Version-0.10.0.dev0-52627A?style=flat-square)
![Conformal calibration](https://img.shields.io/badge/Method-Conformal%20calibration-167D83?style=flat-square)
![FWER](https://img.shields.io/badge/Target%20FWER-0.10-6750A4?style=flat-square)
![Single-cell genomics](https://img.shields.io/badge/Domain-Single--cell%20genomics-48786C?style=flat-square)

[Overview](#overview) · [Method](#method) · [Results](#results) · [Installation](#installation) · [Reproducibility](#reproducibility) · [Citation](#citation)

</div>

---

## Overview

**PhyloID** is a research framework for quantifying uncertainty in mutation order inferred from single-cell DNA sequencing (scDNA-seq). Instead of committing to a single estimated tumor phylogeny, it makes calibrated assertions about individual ordered pairs of mutations and abstains when the evidence is insufficient.

The statistical target is the **familywise error rate (FWER)**: the probability that *at least one* relation reported for a sample is incorrect. PhyloID controls this risk in finite samples under exchangeability between the target and the declared calibration simulator. The guarantee applies to a fixed, data-only candidate-tree generator, including truncated pools obtained by stochastic tree search; the true tree need not be present in the pool.

This repository accompanies the manuscript:

> **Familywise Error Control for Mutation Order in Single-Cell Tumor Phylogenies, with Application to Myeloid Malignancies**  
> Jili Xu · Manuscript

### What PhyloID offers

| Capability | Description |
| :--- | :--- |
| **Relation-level inference** | Resolve ancestral and non-ancestral relations directly, rather than calibrating an entire mutation tree. |
| **Joint error control** | Calibrate one sample-level threshold for all ordered mutation pairs. |
| **Flexible candidate pools** | Support exhaustive enumeration for small mutation panels and search-based pools for larger panels. |
| **Event-aware scoring** | Model an event-free tree and configurations with a single mutation loss or recurrent gain. |
| **Identifiability analysis** | Characterize single-event twins that produce indistinguishable clone genotypes. |
| **Sensitivity analysis** | Examine the effect of changing the declared calibration environment and assumed single-event rate. |

## Method

### 01 · Input and output

The input is an $m \times n$ cell-by-mutation genotype matrix $G$: `0` denotes an absent mutation, `1` a present mutation, and `-1` a missing call (the implementation encoding).

For every ordered pair $(i,j)$, PhyloID returns a relation state:

| State | Interpretation |
| :---: | :--- |
| **+1** | Mutation $i$ is a proper ancestor of mutation $j$. |
| **−1** | Mutation $i$ is not a proper ancestor of mutation $j$. |
| **0** | Abstain: the evidence does not support an assertion. |

A non-ancestral statement includes both reverse order and placement on different branches. Establishing that two mutations lie on different branches requires negative assertions in **both** directions.

### 02 · End-to-end workflow

The two branches below use the same candidate-pool generator, tree score and relation-margin rule. Known true trees are used only to compute calibration scores, never to construct target candidate pools.

```mermaid
flowchart TD
    subgraph CAL["A · Offline calibration"]
        direction TB
        A["Simulated scDNA-seq samples<br/>with known true trees"]
        B["Candidate tree pools<br/>enumeration or search"]
        C["Event-aware tree scoring"]
        D["Signed relation margins<br/>with floor rule"]
        E["Maximum wrongly signed<br/>margin per sample"]
        F["Conformal quantile per<br/>declared environment"]
        A --> B --> C --> D --> E --> F
    end
    subgraph TARGET["B · Target-sample inference"]
        direction TB
        G["Observed scDNA-seq<br/>genotype matrix"]
        H["Candidate tree pool<br/>same generator"]
        I["Event-aware tree scoring"]
        J["Signed relation margins<br/>same floor rule"]
        G --> H --> I --> J
    end
    F --> Q["Deploy threshold<br/>q = maximum across environments"]
    Q --> K{"Absolute margin<br/>exceeds q?"}
    J --> K
    K -->|Yes| L["Assert the sign<br/>ancestral or non-ancestral"]
    K -->|No| M["Abstain"]
    L --> N["Coherence projection"]
    M --> N
    N --> O["Calibrated relation matrix<br/>+1 / -1 / 0"]
    N --> P["Sensitivity analysis<br/>across calibration environments"]
    classDef calibration fill:#E9F0FF,stroke:#476EBD,color:#173363,stroke-width:1.4px;
    classDef target fill:#E3F3EF,stroke:#31877E,color:#154A43,stroke-width:1.4px;
    classDef threshold fill:#F0E9FA,stroke:#7752B1,color:#402370,stroke-width:2px;
    classDef outcome fill:#F1F5F9,stroke:#64748B,color:#24354B,stroke-width:1.4px;
    classDef output fill:#DDEFE9,stroke:#267A62,color:#164B3D,stroke-width:2px;
    class A,B,C,D,E,F calibration;
    class G,H,I,J target;
    class Q,K threshold;
    class L,M,N outcome;
    class O,P output;
    style CAL fill:transparent,stroke:#7390BE,stroke-dasharray: 4 4
    style TARGET fill:transparent,stroke:#5D9B8F,stroke-dasharray: 4 4
```

### 03 · Statistical core

**Event-aware tree scoring.** For a candidate mutation tree $T$, compare its event-free profile log-likelihood $\ell_0(T)$ with the best single-event configuration $\ell_1(T)$, penalized by $\lambda$:

$$
s_\lambda(T) = \max\{\ell_0(T),\ \ell_1(T)-\lambda\}.
$$

**Signed relation margins.** For candidate pool $\mathcal{P}(G)$, compare the strongest tree supporting ancestry with the strongest tree opposing it:

$$
M_{ij} = \max_{T\in\mathcal{P}:\, i\prec_T j}s_\lambda(T) - \max_{T\in\mathcal{P}:\, i\not\prec_T j}s_\lambda(T).
$$

When one side is absent from the pool, the floor rule substitutes the minimum pool score minus a fixed offset $d$. This makes the margin informative even for unanimous truncated pools. The frozen configuration in the manuscript uses $d=4$ and $\lambda=6$.

**Split conformal calibration.** For calibration sample $k$, let $Y_{ij}^{(k)}$ equal $+1$ for true ancestry and $-1$ otherwise. Its calibration score is

$$
R_k=\max\left(0,\ \max_{i\ne j}\{-Y_{ij}^{(k)}M_{ij}^{(k)}\}\right),
$$

where the inner maximum is over defined margins. For $N$ exchangeable calibration cases, take the $r$-th smallest calibration score, where $r=\lceil(N+1)(1-\alpha)\rceil$, or $q=\infty$ when $r>N$. The raw relation state is

$$
S_{ij}=\begin{cases}
\operatorname{sign}(M_{ij}) & |M_{ij}|>q,\\
0 & \text{otherwise}.
\end{cases}
$$

For multiple declared environments, deploy the largest environment-specific threshold. A coherence projection removes the weakest positive assertion on each directed cycle, adds transitive closure and reverse negatives, and drops explicit negatives contradicting the closure. It preserves the familywise guarantee, but the resulting strict partial order is not necessarily realizable by a single tree.

> [!IMPORTANT]
> Under the exchangeability and fixed data-only scoring assumptions, the probability of any incorrect assertion for a target sample is at most $\alpha$, marginally over calibration and target draws. This is **not** an unconditional patient-specific guarantee, a posterior probability for each edge, or a guarantee that the true tree is recovered. Real-data validity depends on the adequacy of the calibration simulator.

### 04 · Single-event twins

Mutation losses and recurrent gains can produce exactly the same set of clone genotypes as an event-free tree with a different mutation order. This creates a fundamental identifiability limit. With exhaustive scoring, an event-free best ancestral tree has a relation margin capped by the event penalty $\lambda$. The cap need not hold for a truncated pool if its twin competitor is absent.

The manuscript also studies thresholds indexed by an assumed single-event rate $\rho$, so assertions can be accompanied by their tolerated event rate. The rate itself is not estimated by the method. The supplied scripts implement environment-specific and robust calibration; a standalone tolerated-rate reproduction entry point has not been verified in this snapshot.

## Results

The following are results reported in the revised manuscript, not independently rerun benchmarks. The nominal FWER is $\alpha=0.10$.

| Evaluation | Setting | Empirical FWER in calibration environment | Resolved relations |
| :--- | :--- | :---: | :---: |
| Confirmatory simulation | 4 mutations · 125 trees | 0.0994–0.1015¹ | **72.6%**² |
| Confirmatory simulation | 5 mutations · 1,296 trees | 0.0994–0.1015¹ | **83.5%**² |
| Search-based extension | 8 mutations · SCITE-derived pools | 0.098–0.101 | **80.2%**² |
| Search-based extension | 12 mutations · SCITE-derived pools | 0.096–0.100 | Varies with pool size³ |

<sub>¹ Joint range over both exhaustive panel sizes and evaluated pool sizes. ² Full evaluated pool. ³ At 12 mutations, ancestral recall fell as pools widened; see Section 3.6. Search-based extensions were post hoc, unlike the frozen confirmatory simulations.</sub>

### Myeloid malignancies

The manuscript applies the method to **76 distinct samples** from Miles et al. (2020), using several overlapping analyses. In the event-robust variant of the four-mutation analysis, 256 assertions remained, of which 254 were non-ancestral. The study also examines consistency across disjoint cell subsets and agreement with published clone genotypes.

These analyses illustrate the difference between claims about mutation ancestry and claims that one mutation does not precede another. They do not establish a ground-truth error rate in patients.

## Installation

> [!NOTE]
> This is a lightweight source release candidate: both original Python packages and all 11 frozen source files are present. Large simulation caches, original confirmatory result summaries, and patient data are not bundled. See [release status](RELEASE_STATUS.md) for the validation scope and remaining prerequisites.

Use Python 3.11. A CPU build of PyTorch is sufficient; SCITE is only required for the SCITE-dependent experiments.

```bash
conda create -n phyloid311 python=3.11 -y
conda activate phyloid311
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test,real]"
```

Alternatively, `conda env create -f environment.yml` installs the declared Conda environment, including the editable package. Python 3.11 is the recommended reproduction environment; the original package metadata declares Python ≥3.10.

### Quick start · Calibrate and infer

From the repository root, the bundled JSON example supplies already-scored candidate trees (not raw genotype matrices). With four calibration cases, $\alpha=0.25$ is used for a non-vacuous demonstration; it is **not** the paper's confirmatory $\alpha=0.10$ experiment. At $\alpha=0.10$, four cases yield an infinite threshold.

```bash
python scripts/relation_cli.py calibrate \
  --input examples/relation_calibration_cases.json \
  --alpha 0.25 --one-sided floor4 --margin-decimals 9 \
  --output results/demo/calibration.json

python scripts/relation_cli.py infer \
  --input examples/relation_inference_cases.json \
  --calibration results/demo/calibration.json \
  --output results/demo/relations.json
```

The calibration artifact records the one-sided rule and threshold; inference uses the stored settings. `relations.json` contains the resulting partial relation state and related diagnostics. Run `python scripts/relation_smoke.py` for the bundled smoke test. Both CLI commands and the smoke test ran successfully during the packaging audit (see [validation details](RELEASE_STATUS.md)). In this toy example the calibrated threshold is `0.0`, both ordered pairs are resolved as non-ancestral, and the resolved fraction is `1.0`. These are demonstration outputs, not paper results.

## Reproducibility

| Frozen setting | Value |
| :--- | :--- |
| Event penalty | $\lambda=6$ |
| One-sided margin rule | Floor, $d=4$ |
| Target FWER | $\alpha=0.10$ |
| Candidate budgets | 2, 5, 10, 20, 50, full |
| Confirmatory splits | 200 calibration / 400 test cases, 200 repetitions |
| Margin rounding | 9 decimal places |

The [frozen protocol](protocol/relation_final_protocol.json) records the settings, seeds and hashes. Preserve the source bytes; never disable hash checks to make a mismatched run appear reproducible.

### Verify the installation

```bash
python -m pytest -q tests/test_relation_conformal.py tests/test_relation_variants.py \
  tests/test_relation_evidence_cache.py tests/test_calibration.py tests/test_single_event_twins.py \
  tests/test_relation_pipeline.py tests/test_paper_scripts.py
CHECK_ONLY=1 STEPS=confirm bash scripts/run_reproduce_all.sh
```

The repository includes a GitHub Actions workflow for Python 3.11, CPU dependencies, the smoke test, frozen-protocol preflight, and retained tests. Its hosted status is unknown until GitHub runs it; it does not reproduce the full paper. Three original integration checks require non-bundled paper inputs. A source-only test configuration explicitly skips those checks only when the required artifacts or optional dependency are absent; see [validation details](RELEASE_STATUS.md).

### Rebuild the confirmatory experiments

```bash
# Run after the frozen-code checks and dependency installation succeed.
STEPS="confirm sim" WORKERS=7 bash scripts/run_reproduce_all.sh
```

The driver validates and reuses existing caches; missing ones are built or resumed from case checkpoints. The original five-mutation builds took about 11 CPU-minutes per case, with 1,000 cases per cache. Full runs are computationally substantial.

The original confirmatory summaries are **not included**. After restoring them to `results/relation_conformal/final/` (or generating them via `confirm`), the simulation tables can be regenerated without scoring any trees:

```bash
STEPS=sim bash scripts/run_reproduce_all.sh
```

For SCITE comparisons and candidate-pool extensions, install the pinned external tool with `bash scripts/install_scite.sh`. For real-data analysis, prepare the inputs described in the [data guide](data/README.md); for clone comparisons, restore the clone-summary RDS as well. Then follow [COMMANDS.md](COMMANDS.md) and [REPRODUCE.md](REPRODUCE.md) for individual steps, exact parameters and provenance. The default full run requires both SCITE and the real-data inputs.

### Repository layout

```text
PhyloID/
├── phyloid/               # Core method and required support modules
├── amortclone/            # Original simulation and tree support package
├── scripts/               # CLI, cache builders, evaluations, tables
├── configs/               # Small experiment configurations
├── assets/                # README project mark
├── .github/workflows/     # Core CI validation (no patient data or full caches)
├── protocol/              # Frozen protocol and source hashes
├── examples/              # Synthetic scored-tree inputs
├── tests/                 # Paper-focused unit and integration tests
├── data/README.md         # Data provenance and preparation
├── pyproject.toml         # Original packaging metadata
├── environment.yml        # Conda environment
├── requirements.txt       # Python dependencies
├── COMMANDS.md            # Command reference
├── REPRODUCE.md           # Reproduction details and checksums
├── CITATION.cff           # Software citation metadata
├── RELEASE_STATUS.md      # Validation scope and release checklist
└── README.md              # Project overview
```

Further reading: [method notes](README_RELATION_CONFORMAL.md) and [mathematical specification and proofs](RELATION_CONFORMAL_SPEC.md).

## Data

The myeloid malignancy application uses publicly available single-cell genotype calls and clone summaries associated with:

Miles, L. A., Bowman, R. L., Merlinsky, T. R., et al. (2020). *Single-cell mutation analysis of clonal evolution in myeloid malignancies*. **Nature**, 587, 477–482.

- Original scripts and processed data: [bowmanr/scDNA_myeloid](https://github.com/bowmanr/scDNA_myeloid).
- Data preparation, sample selection and simulation assumptions are described in Section 4 and Supplementary Section S4 of the manuscript.

See the [data preparation guide](data/README.md) for the required source paths and conversion commands. Refer to the original dataset's access and redistribution terms. Public availability does not by itself imply permission to redistribute all files.

## Scope and limitations

PhyloID is intended for methodological research. The current manuscript models at most one mutation loss or recurrent gain per case; copy-number changes are not simulated. Calibration can be affected by unmodeled locus-specific noise, event-rate shift and candidate-pool composition. Split-sample checks cannot detect errors shared by both subsets. Search-based calibration controls relation-level risk under the stated assumptions, but does not eliminate identifiability limitations.

The software is not a validated clinical decision-making tool.

## Citation

If you use PhyloID in your research, please cite the accompanying manuscript:

```bibtex
@unpublished{xu_phyloid,
  author = {Xu, Jili},
  title  = {Familywise Error Control for Mutation Order in Single-Cell
            Tumor Phylogenies, with Application to Myeloid Malignancies},
  note   = {Manuscript}
}
```

GitHub-compatible software citation metadata is provided in [CITATION.cff](CITATION.cff). Confirm the author and publication metadata and choose an appropriate software license before public release; no license has been assigned to this snapshot. The repository is not prepared for anonymous review; remove author-identifying metadata if needed for a double-blind submission.

## Acknowledgements

We thank the authors of Miles et al. (2020) for making their single-cell genotype calls and clone summaries publicly available. PhyloID's search-based experiments build on SCITE (Jahn, Kuipers and Beerenwinkel, 2016).

---

<div align="center">

**PhyloID** · Statistical uncertainty for mutation-order inference

*Calibrate the relations. Quantify the risk. Abstain when necessary.*

</div>
