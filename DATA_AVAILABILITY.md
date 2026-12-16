# Data Availability and Archival Retrieval Guide

This repository **does not redistribute raw archival photometric or magnetometric time series**. All observational analyses in the accompanying manuscript rely exclusively on publicly accessible astronomical archives and can be retrieved directly from their authoritative sources using the scripts in `src/`.

## 1. Archival Sources & Catalog Identifiers

| Tier | Catalog / Survey | Archive / Identifier | Retrieval Script |
| :--- | :--- | :--- | :--- |
| **Tier A** | Bright magnetic Ap stars | VizieR `J/A+A/601/A14` (Mathys 2017) | `src/fetch_tier_a.py` |
| **Tier A** | Longitudinal & modulus magnetic fields | VizieR `J/A+AS/123/353` (Mathys et al. 1997), `J/MNRAS/514/3485` (Giarrusso et al. 2022) | `src/fetch_tier_a.py` |
| **Tier A** | Hipparcos / Gaia DR3 epoch photometry | VizieR `I/239/hip_main`, ESA Gaia Archive (`gaiadr3.gaia_source` epoch photometry) | `src/fetch_tier_a.py` |
| **Tier B** | Hümmerich et al. (2024) ssrAp sample ($N=70$) | VizieR `J/A+A/692/A231` (Table 1) | `src/run_tier_b_hummerich.py` |
| **Tier B & C** | ZTF $g, r, i$ light curves | IRSA ZTF Lightcurve API (`https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves`) | `src/run_tier_b_hummerich.py`, `src/run_tier_c_discovery.py` |
| **Tier C** | Faint northern CP stars ($V \ge 12.0$, $\delta > -25^\circ$) | VizieR `III/260` (Renson & Manfroid 2009) | `src/run_tier_c_discovery.py` |
| **Vetting** | Variable star cross-match | VizieR `B/vsx/vsx` (AAVSO VSX) | `src/step8_vet_and_polish.py` |

*Note:* `J/A+A/703/A102` (Mathys et al. 2025) supplies spectroscopic metadata rather than epoch-resolved magnetic time series. VizieR queries in the retrieval scripts are pinned to the Harvard CfA mirror (`vizier.cfa.harvard.edu`).

## 2. Derived Results Included in `results/`

The `results/` directory contains **derived summary tables** (periods, log-Bayes factors, phase differences, holdout RMSEs, and outlier flags) produced by the pipeline and supporting Tables 1–4 of the manuscript. No raw survey light curves or credentials are included.
