"""
run_task1_sigma2_study.py
Task 1: Separate calibration (seed=1001, N=60) and evaluation (seed=2002, N=90)
synthetic experiments testing second-harmonic prior sigma2 in {0.30, 0.50, 0.85}
on single-wave recovery, double-wave recovery, P vs 2P ambiguity, chromatic phase,
false-positive rate, and SNR sensitivity.
"""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "publication_revision" / "experiments" / "synthetic_injection_recovery"))

import run_gp
from run_synthetic_suite import load_ztf_templates, make_synthetic_df

OUT_DIR = ROOT / "publication_revision" / "experiments" / "synthetic_injection_recovery"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def eval_with_sigma2(df_syn: pd.DataFrame, sigma2: float) -> dict:
    """Evaluate GP with a specified second-harmonic prior std sigma2."""
    orig_spec = run_gp.harmonic_prior_spec

    def custom_spec(kind: str):
        if kind == "Bz":
            return 2, [5.0, 1.5, 1.5, 0.30, 0.30]
        elif kind == "Bmod":
            return 2, [5.0, 1.5, 1.5, 0.75, 0.75]
        return 2, [5.0, 1.5, 1.5, sigma2, sigma2]

    run_gp.harmonic_prior_spec = custom_spec
    try:
        mods = [run_gp.standardize_modality(grp) for _, grp in df_syn.groupby("modality")]
        ln_bf = np.zeros(len(run_gp.PERIOD_GRID))
        for m in mods:
            ln_bf += run_gp.eval_modality_log_bf(m, run_gp.OMEGA_GRID, run_gp.NOISE_GRID_FULL)
        idx = int(np.argmax(ln_bf))
        p_gp = float(run_gp.PERIOD_GRID[idx])
        max_lnb = float(ln_bf[idx])

        phi_g = run_gp.fit_posterior_phase(mods[0], p_gp, run_gp.NOISE_GRID_FULL)
        phi_r = run_gp.fit_posterior_phase(mods[1], p_gp, run_gp.NOISE_GRID_FULL)
        diff = (phi_r - phi_g + np.pi) % (2 * np.pi) - np.pi
        dphi = float(np.degrees(np.arctan2(np.mean(np.sin(diff)), np.mean(np.cos(diff)))))
        return {"p_gp": p_gp, "max_lnb": max_lnb, "dphi_est": dphi}
    finally:
        run_gp.harmonic_prior_spec = orig_spec


def run_split(seed: int, n_single: int, n_double: int, n_null: int, label: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    templates = load_ztf_templates(10)
    rows = []
    # Single-wave + Double-wave
    for i in range(n_single + n_double):
        is_double = (i >= n_single)
        tmpl = templates[i % len(templates)]
        p_true = float(np.exp(rng.uniform(np.log(40.0), np.log(600.0))))
        is_anti = (i % 2 == 1)
        amp1 = float(rng.uniform(0.015, 0.055))
        amp2 = float(amp1 * rng.uniform(0.45, 1.10)) if is_double else 0.0
        dphi_true = float((180.0 if is_anti else 0.0) + rng.normal(0.0, 10.0))
        dphi_true = (dphi_true + 180.0) % 360.0 - 180.0
        rho_mag = float(rng.choice([0.0, 0.008, 0.015]))
        tau = float(rng.choice([30.0, 150.0, 500.0]))
        df_syn = make_synthetic_df(rng, tmpl, p_true, amp1, amp2, dphi_true, rho_mag, tau)

        for s2 in (0.30, 0.50, 0.85):
            out = eval_with_sigma2(df_syn, s2)
            out.update({
                "split": label, "sim_id": i, "kind": "double" if is_double else "single",
                "sigma2": s2, "p_true": p_true, "amp1": amp1, "amp2": amp2,
                "dphi_true": dphi_true, "rho_mag": rho_mag,
            })
            rows.append(out)

    # Pure red-noise null
    for j in range(n_null):
        tmpl = templates[j % len(templates)]
        rho_mag = float(rng.choice([0.005, 0.015, 0.030]))
        tau = float(rng.choice([30.0, 150.0, 600.0]))
        df_syn = make_synthetic_df(rng, tmpl, 100.0, 0.0, 0.0, 0.0, rho_mag, tau, is_null=True)
        for s2 in (0.30, 0.50, 0.85):
            out = eval_with_sigma2(df_syn, s2)
            out.update({
                "split": label, "sim_id": 1000 + j, "kind": "null",
                "sigma2": s2, "p_true": np.nan, "amp1": 0.0, "amp2": 0.0,
                "dphi_true": np.nan, "rho_mag": rho_mag,
            })
            rows.append(out)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, title: str):
    print(f"\n=== {title} ===")
    for s2 in (0.30, 0.50, 0.85):
        sub = df[df["sigma2"] == s2]
        sw = sub[sub["kind"] == "single"]
        dw = sub[sub["kind"] == "double"]
        nl = sub[sub["kind"] == "null"]
        sw_p = ((np.abs(sw["p_gp"] - sw["p_true"]) / sw["p_true"]) <= 0.10).mean() * 100
        sw_2p = ((np.abs(sw["p_gp"] - 2 * sw["p_true"]) / (2 * sw["p_true"])) <= 0.10).mean() * 100
        dw_p = ((np.abs(dw["p_gp"] - dw["p_true"]) / dw["p_true"]) <= 0.10).mean() * 100
        fp25 = (nl["max_lnb"] >= 25.0).mean() * 100
        sig = sub[sub["kind"] != "null"]
        dphi_err = np.median(np.abs((sig["dphi_est"] - sig["dphi_true"] + 180) % 360 - 180))
        low_snr = sig[sig["amp1"] < 0.030]
        high_snr = sig[sig["amp1"] >= 0.030]
        low_rec = ((np.abs(low_snr["p_gp"] - low_snr["p_true"]) / low_snr["p_true"]) <= 0.10).mean() * 100
        high_rec = ((np.abs(high_snr["p_gp"] - high_snr["p_true"]) / high_snr["p_true"]) <= 0.10).mean() * 100
        print(f"  sigma2={s2:.2f} | SW@P={sw_p:5.1f}% (SW@2P={sw_2p:5.1f}%) | DW@P={dw_p:5.1f}% | "
              f"LowSNR={low_rec:5.1f}% HighSNR={high_rec:5.1f}% | med|dPhi|={dphi_err:5.1f}d | FP(>=25)={fp25:4.1f}%")


def main():
    t0 = time.perf_counter()
    df_cal = run_split(seed=1001, n_single=25, n_double=25, n_null=20, label="calibration")
    df_cal.to_csv(OUT_DIR / "task1_calibration.csv", index=False)
    summarize(df_cal, "Task 1 Calibration Split (seed=1001, 25 SW + 25 DW + 20 Null)")

    df_eval = run_split(seed=2002, n_single=30, n_double=30, n_null=30, label="evaluation")
    df_eval.to_csv(OUT_DIR / "task1_evaluation.csv", index=False)
    summarize(df_eval, "Task 1 Evaluation Split (seed=2002, 30 SW + 30 DW + 30 Null)")
    print(f"\nTask 1 finished in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
