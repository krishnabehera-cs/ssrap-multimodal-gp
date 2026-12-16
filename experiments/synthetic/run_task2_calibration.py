"""
run_task2_calibration.py
Task 2: Investigates posterior under-calibration (45% resolved 90% CI, 26% incomplete P_min05)
by testing:
  1. Baseline log-BF posterior (sigma_2=0.85, tau_grid=[15..1200], un-tempered)
  2. Tighter second-harmonic prior (sigma_2=0.30, reducing 2P mode-switching)
  3. Effective-sample-size / correlation tempering (alpha = 0.25 and alpha = 0.50)
Reports empirical coverage with Wilson 95% confidence intervals on N=60 resolved
and N=60 incomplete-cycle synthetic stars (seed=4004).
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "publication_revision" / "experiments" / "synthetic_injection_recovery"))

import run_gp
from run_synthetic_suite import load_ztf_templates, make_synthetic_df

OUT_DIR = ROOT / "publication_revision" / "experiments" / "synthetic_injection_recovery"


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return max(0.0, center - half) * 100, min(1.0, center + half) * 100


def eval_post_variants(df_syn: pd.DataFrame, sigma2: float) -> dict:
    orig_spec = run_gp.harmonic_prior_spec

    def custom_spec(kind: str):
        if kind == "phot":
            return 2, [5.0, 1.5, 1.5, sigma2, sigma2]
        return orig_spec(kind)

    run_gp.harmonic_prior_spec = custom_spec
    try:
        mods = [run_gp.standardize_modality(grp) for _, grp in df_syn.groupby("modality")]
        ln_bf = np.zeros(len(run_gp.PERIOD_GRID))
        for m in mods:
            ln_bf += run_gp.eval_modality_log_bf(m, run_gp.OMEGA_GRID, run_gp.NOISE_GRID_FULL)
    finally:
        run_gp.harmonic_prior_spec = orig_spec

    dlnp = np.gradient(np.log(run_gp.PERIOD_GRID))
    out = {}
    for alpha in (1.0, 0.50, 0.25):
        lp = alpha * (ln_bf - np.max(ln_bf))
        w = np.exp(lp) * dlnp
        w /= np.sum(w)
        cdf = np.cumsum(w)
        p05 = float(run_gp.PERIOD_GRID[np.searchsorted(cdf, 0.05)])
        p95 = float(run_gp.PERIOD_GRID[np.searchsorted(cdf, 0.95)])
        out[f"p05_a{alpha}"] = p05
        out[f"p95_a{alpha}"] = p95
    return out


def main():
    rng = np.random.default_rng(4004)
    templates = load_ztf_templates(10)
    rows = []

    for regime, n_sim, p_lo, p_hi in [("resolved", 60, 40.0, 600.0), ("incomplete", 60, 3000.0, 12000.0)]:
        for i in range(n_sim):
            tmpl = templates[i % len(templates)]
            p_true = float(np.exp(rng.uniform(np.log(p_lo), np.log(p_hi))))
            is_double = (regime == "resolved" and i % 2 == 1)
            amp1 = float(rng.uniform(0.020, 0.055))
            amp2 = float(amp1 * rng.uniform(0.45, 1.05)) if is_double else 0.0
            dphi = float(rng.choice([0.0, 180.0]))
            rho_mag = float(rng.choice([0.0, 0.008, 0.015]))
            df_syn = make_synthetic_df(rng, tmpl, p_true, amp1, amp2, dphi, rho_mag, 150.0)

            for s2 in (0.85, 0.30):
                res = eval_post_variants(df_syn, s2)
                res.update({"regime": regime, "sim_id": i, "p_true": p_true, "sigma2": s2})
                rows.append(res)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "task2_posterior_calibration.csv", index=False)

    print("=== Task 2 Posterior Calibration Results (with 95% Wilson CIs) ===")
    for regime in ("resolved", "incomplete"):
        print(f"\n--- {regime.upper()} (N=60) ---")
        for s2 in (0.85, 0.30):
            sub = df[(df["regime"] == regime) & (df["sigma2"] == s2)]
            for alpha in (1.0, 0.50, 0.25):
                p05 = sub[f"p05_a{alpha}"]
                p95 = sub[f"p95_a{alpha}"]
                k90 = int(((sub["p_true"] >= p05) & (sub["p_true"] <= p95)).sum())
                kp05 = int((sub["p_true"] >= p05).sum())
                lo90, hi90 = wilson_ci(k90, len(sub))
                lo05, hi05 = wilson_ci(kp05, len(sub))
                print(f"  sigma2={s2:.2f}, alpha={alpha:.2f} | 90% CI: {k90:2d}/60 ({100*k90/60:5.1f}%, [{lo90:4.1f}, {hi90:4.1f}]%) "
                      f"| P>=P05: {kp05:2d}/60 ({100*kp05/60:5.1f}%, [{lo05:4.1f}, {hi05:4.1f}]%)")


if __name__ == "__main__":
    main()
