# Dimensional Collapse Under Adversarial Alignment: A Spectral Geometry Analysis of Domain-Adaptive Feature Representations

Official PyTorch implementation, spectral diagnostic suite, and statistical analysis scripts for the paper:

> **Dimensional Collapse Under Adversarial Alignment: A Spectral Geometry Analysis of Domain-Adaptive Feature Representations**  
> Candelaria Elizabeth Sansores-Pérez, Antonio Neme, Mirbella Gallareta-Negrón  
> *Preprint submitted to Neural Networks (Elsevier)*

---

## Overview

Domain-adversarial alignment methods such as **DANN** and **CDAN** implicitly treat feature alignment as a geometrically neutral process. Across **18 transfer tasks** on **Office-31** (6 tasks, 31 classes) and **Office-Home** (12 tasks, 65 classes) evaluated over **$n = 10$ deterministic seeds**, we show that adversarial alignment systematically compresses the source-domain feature manifold ($d = 256$).

### Key Contributions
1. **Feature Flattening Index (FFI):** A strictly source-side composite metric combining normalized effective rank ($\overline{\mathrm{erank}} = \mathrm{erank}(Z^s)/d$) and normalized Fisher discriminative ratio ($\widetilde{\mathrm{DR}} = \mathrm{DR}/(1 + \mathrm{DR})$) via their harmonic mean—requiring **zero target-domain samples or labels**.
2. **Four-Class Diagnostic Taxonomy (`Algorithm 3`):** Classifies per-seed geometric changes into `FULL_FLATTENING`, `DIMENSIONAL_COLLAPSE`, `SEPARABILITY_LOSS`, or `NONE` using $\tau = 0.01$.
3. **Two-Regime Structural Bifurcation:**
   - **Regime I (Diffuse Source Domains: Amazon, Art, Clipart):** DANN triggers severe dimensional collapse; multilinear conditioning (CDAN) acts as a statistically critical rescue mechanism (Wilcoxon $W = 603.5, p < 0.001$).
   - **Regime II (Compact Source Domains: DSLR, Webcam, Product, Real World):** Alignment yields a quasi-neutral reorganisation with no statistically significant difference between CDAN and DANN ($W = 2168.0, p = 0.220$).
4. **Accuracy–Geometry Decoupling & Entropy Selection Failure:** $\Delta\mathrm{FFI}$ does not monotonically predict $\Delta\mathrm{Acc}$ ($\rho = 0.415, p = 0.087$ for DANN; $\rho = -0.177, p = 0.484$ for CDAN), but severe flattening exposes sliding target-entropy curves and large oracle gaps ($> 3\,\mathrm{pp}$).

---

## Repository Structure

```text
dcollapse_adversarial_alignment/
├── configs/
│   └── experiment_config.yaml          # Shared hyperparameters (Table 4) & regime definitions
├── src/
│   ├── __init__.py
│   ├── data_loader.py                  # Office-31 & Office-Home deterministic DataLoaders
│   ├── models.py                       # ResNet-50 (d=256 bottleneck), GRL, DANN, and base CDAN
│   ├── metrics.py                      # Algorithm 1 (erank), Algorithm 2 (DR), FFI, Algorithm 3 (Taxonomy)
│   ├── trainer.py                      # Training loops, target entropy selection (Eq. 11), oracle tracking
│   ├── main.py                         # CLI entry point for single task/method/seed runs
│   ├── analysis.py                     # Statistical diagnostics, Spearman, Wilcoxon & Tables 5–12
│   └── plotting.py                     # Publication-grade figure generator (Figs. 1–10)
├── results/
│   ├── office31_results_10seeds.csv    # Per-seed metrics across 6 Office-31 tasks (180 runs)
│   ├── office_home_results_10seeds.csv # Per-seed metrics across 12 Office-Home tasks (360 runs)
│   ├── history_boundary/               # Epoch-by-epoch CSVs for boundary convergence plots (Figs. 6 & 7)
│   ├── features_office31_npy/          # Boundary feature arrays (d=256) for Figs. 2, 4, 5
│   └── features_office_home_npy/       # Boundary feature arrays (d=256) for Figs. 8, 9, 10
├── scripts/
│   ├── run_experiments.sh              # Full 18-task x 3-method x 10-seed benchmark orchestrator
│   └── run_ablation.sh                 # Threshold sensitivity (tau in {0.005, 0.01, 0.02}) & oracle-gap audit
├── data/
│   └── .gitkeep                        # Place office31/ and office_home/ folders here
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/sansorescandy/dcollapse_adversarial_alignment.git
cd dcollapse_adversarial_alignment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Dataset Preparation
Download **Office-31** and **Office-Home** from their official repositories and organize them as:
```text
data/
├── office31/
│   ├── amazon/
│   ├── dslr/
│   └── webcam/
└── office_home/
    ├── Art/
    ├── Clipart/
    ├── Product/
    └── Real World/
```

---

## Running Experiments & Reproducing Results

### 1. Single Experiment Run
```bash
python -m src.main \
    --dataset office31 \
    --data_dir ./data/office31 \
    --source amazon \
    --target webcam \
    --method CDAN \
    --seed 42 \
    --epochs 50 \
    --batch_size 32
```

### 2. Full Benchmark Suite (540 Runs: 18 Tasks × 3 Methods × 10 Seeds)
```bash
bash scripts/run_experiments.sh
```

### 3. Statistical Analysis & Figures (Tables 5–12 & Figs. 1–10)
```bash
python -m src.analysis --results_dir ./results
python -m src.plotting --results_dir ./results --output_dir ./figures
```

---

## Citation

If you find this code or diagnostic framework useful in your research, please cite:

```bibtex
@article{sansores2026dimensional,
  title   = {Dimensional Collapse Under Adversarial Alignment: A Spectral Geometry Analysis of Domain-Adaptive Feature Representations},
  author  = {Sansores-P{\'e}rez, Candelaria Elizabeth and Neme, Antonio and Gallareta-Negr{\'o}n, Mirbella},
  journal = {Neural Networks},
  year    = {2026},
  note    = {Preprint}
}
```