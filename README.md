# Shared-Frequency Multi-Modal Gaussian Process Inference for Super-Slowly Rotating Magnetic Ap Stars

This repository contains the reproducibility code, synthetic validation suite, automated unit tests, plotting scripts, and derived machine-readable results accompanying the *Astronomy & Computing* manuscript:

> **Shared-Frequency Multi-Modal Gaussian Process Inference for Super-Slowly Rotating Magnetic Ap Stars: Double-Wave Aliasing, Chromatic Anti-Phase Variability, and Outlier Diagnostics**
>
> Krishna Kumar Behera (Independent Researcher, India)

## 1. Overview of the Scientific Model

The core engine (`src/run_gp.py`) implements a **shared-frequency multi-modal Gaussian Process (GP)** framework in FP64 on PyTorch/CUDA:
- Heterogeneous photometric and magnetometric modalities share a single rotational frequency $\omega = 2\pi / P_{\rm rot}$ without cross-output covariance.
- Each modality is standardized in centered time $\tau_{n,m} = t_{n,m} - t_{0,m}$ and modeled with $K_m = 2$ harmonics plus an independent Matérn-1/2 red-noise GP marginalized over a $G=12$ grid $(\rho_g, \tau_g) \in \{0.05, 0.30, 0.75\} \times \{15, 75, 300, 1200\}$ d.
- Linear harmonic weights $\boldsymbol{\beta}_m$ are analytically marginalized via the Woodbury identity using a tightened photometric second-harmonic prior $\sigma_2 = 0.30$ (calibrated on `seed=1001` and evaluated on `seed=2002`).
- Generalized power posteriors $p_\alpha(P \mid \mathbf{y}) \propto \exp[\alpha \ln\mathcal{B}_{10}(P)]\,p(P)$ ($\alpha = 0.50$) are used strictly for model-conditional interval quantiles, separate from ordinary Bayesian evidence ($\alpha = 1.0$).

## 2. Verified Hardware & Software Environment

Tested and verified on:
- **OS:** Windows 11 (x64)
- **GPU / CUDA:** NVIDIA GeForce RTX 5060 Laptop GPU, CUDA `12.8`
- **Python:** `3.12.10`
- **Core Packages:** `torch==2.11.0+cu128`, `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `astropy==8.0.3`, `matplotlib==3.11.2`, `pyarrow==26.0.1`, `requests==2.34.2`, `astroquery==0.4.12`

Install dependencies into a fresh virtual environment:
```bash
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

## 3. Repository Structure

```text
├── src/                                  # Core GP engine & archival retrieval/analysis pipelines
├── experiments/
│   ├── synthetic/                        # Calibration, evaluation, fair LS, tempering & Fig. 1–2 scripts
│   ├── observational/                    # Fig. 3–4 plotting scripts
│   └── statistical_comparisons/          # Robust-likelihood (MAD-6, Huber, Student-t) & Fig. 5 script
├── tests/                                # Automated mathematical & non-leakage unit tests
├── results/                              # Derived machine-readable CSVs (Tables 1–4 & Figures 1–3)
├── figures/                              # All 5 manuscript figures (PNGs)
├── DATA_AVAILABILITY.md                  # Archive identifiers & retrieval guide (no raw data redistributed)
├── AI_DISCLOSURE.md                      # AI-use audit & manuscript declarations
├── CITATION.cff                          # Software & manuscript citation metadata
├── LICENSE-CODE                          # MIT License (original code in src/, experiments/, tests/)
├── LICENSE-DOCS-DATA                     # CC BY 4.0 (original docs, derived results/, figures/)
└── CHANGELOG.md                          # Release notes (v1.0.0)
```

## 4. Verification Status & Reproduction Instructions

### A. Directly Verified Inside This Release Package
1. **Automated Unit Tests (`7/7` passed):**
   ```bash
   python -m unittest tests/test_gp_math.py -v
   ```
   Verifies design matrices, Cholesky positive-definiteness, Woodbury vs. naive marginal likelihood ($< 1.1 \times 10^{-12}$), CPU/GPU agreement, period-grid integration, synthetic recovery, and chronological train/test non-leakage.
2. **Figures Regenerated Directly from `results/` CSVs:**
   ```bash
   python experiments/synthetic/plot_synthetic_validation_summary.py      # Figure 1
   python experiments/synthetic/plot_task1_task2_calibration.py           # Figure 2
   python experiments/observational/plot_h24_dphi_distribution.py         # Figure 3
   ```

### B. Full Archival & GPU Reruns (Documented Pipeline; Requires External Data Retrieval)
Full archival downloads and observational/synthetic GPU reruns have **not** been independently re-executed inside this release directory because third-party raw archival `.parquet` files are excluded. To reproduce Figures 4–5 and all derived CSVs from scratch (requires internet access to VizieR, Gaia, and IRSA ZTF plus an NVIDIA CUDA GPU):
1. Retrieve archival datasets (see `DATA_AVAILABILITY.md`):
   ```bash
   python src/fetch_tier_a.py
   python src/run_tier_b_hummerich.py
   python src/run_tier_c_discovery.py
   ```
2. Rerun all observational analyses under $\sigma_2 = 0.30$ and regenerate Figures 4–5:
   ```bash
   python src/rerun_all_observational_sigma2_030.py
   python experiments/observational/plot_h24_revisions_6panel.py          # Figure 4
   python experiments/statistical_comparisons/run_task3_robust_outliers.py
   python experiments/statistical_comparisons/plot_rm09_10208_forensic.py # Figure 5
   ```
3. Rerun synthetic calibration, evaluation, fair Lomb–Scargle, and tempering suites:
   ```bash
   python experiments/synthetic/run_task1_sigma2_study.py
   python experiments/synthetic/run_task2_calibration.py
   python experiments/synthetic/run_fair_ls_comparison.py
   python experiments/synthetic/run_independent_tempering_eval.py
   python experiments/synthetic/run_targeted_corrections.py
   ```

## 5. Licensing & Third-Party Data Notice

This repository applies two distinct licenses to different classes of original material:
- **Original Python Code (`src/`, `experiments/`, `tests/`):** Licensed under the **MIT License** (`LICENSE-CODE`).
- **Original Documentation, Derived Result Tables, and Original Figures (`README.md`, `*.md`, `results/*.csv`, `figures/*.png`):** Licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)** (`LICENSE-DOCS-DATA`).
- **Third-Party Archival Observations:** Raw ZTF, Gaia DR3, VizieR, and AAVSO VSX observations are **excluded** from this repository and from both licenses above; users retrieving them must comply with each archive's original terms and attribution requirements.

**Copyright & Attribution:** Copyright © 2026 Krishna Kumar Behera. If you use this code, derived tables, or figures, please cite the accompanying *Astronomy & Computing* manuscript and software metadata in `CITATION.cff`.

## 6. Code Availability Statements (Manuscript Options)

- **Option A (If published to GitHub & Zenodo before submission):**
  *All inference code, synthetic validation suites, unit tests, and derived machine-readable tables are publicly available on GitHub (`<GITHUB_URL>`) and permanently archived on Zenodo (`<ZENODO_DOI>`).* *(Insert actual URL and DOI only after creating the release.)*
- **Option B (If released upon acceptance — matches current manuscript):**
  *Reproducibility scripts, unit tests, and machine-readable tables are prepared in the accompanying reproducibility package for public release upon acceptance.*
