# Changelog

## [1.0.0] - 2026-12-16
### Added
- Initial public reproducibility release accompanying the *Astronomy & Computing* manuscript.
- Core vectorized FP64 GPU multi-modal Gaussian Process engine (`src/run_gp.py`) with Matérn-1/2 red-noise marginalization and analytical harmonic-weight marginalization.
- Archival data retrieval and Tier A/B/C observational pipelines (`src/fetch_data.py`, `src/fetch_tier_a.py`, `src/run_tier_a_gp.py`, `src/run_tier_b_hummerich.py`, `src/run_tier_c_discovery.py`, `src/step8_vet_and_polish.py`, `src/rerun_all_observational_sigma2_030.py`).
- Synthetic calibration (`seed=1001`, `seed=4004`), independent evaluation (`seed=2002`, `seed=5005`), misspecified-waveform (`seed=6006`), harmonic-specific ridge Lomb–Scargle, and robust-likelihood scripts (`experiments/`).
- Automated unit-test suite (`tests/test_gp_math.py`, 7/7 passing).
- Machine-readable derived result tables (`results/`) and plotting scripts for Figures 1–5.
