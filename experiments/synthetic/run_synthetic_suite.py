"""
run_synthetic_suite.py
Systematic synthetic injection-and-recovery experiments using real ZTF timestamps
from H24 stars (fixed seed=20261216):
  1. Resolved periodicities (N=100): single-wave & double-wave, in-phase & anti-phase,
     red noise, comparing Full GP vs White-Noise GP vs Multiband LS vs Positive-locked.
  2. Incomplete-cycle posterior calibration (N=50): P_true in [3000, 12000] d > T_obs.
  3. Pure red-noise null false-positive rate (N=50): Full GP vs White-Noise GP.
"""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.timeseries import LombScargle, LombScargleMultiband

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
from run_gp import (
    standardize_modality,
    eval_modality_log_bf,
    fit_posterior_phase,
    eval_positive_cophased_ablation,
    integrate_window_evidence,
    PERIOD_GRID,
    OMEGA_GRID,
    NOISE_GRID_FULL,
    NOISE_GRID_WHITE,
)

OUT_DIR = ROOT / "publication_revision" / "experiments" / "synthetic_injection_recovery"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sample_matern12_noise(rng: np.random.Generator, t: np.ndarray, rho_mag: float, tau: float) -> np.ndarray:
    if rho_mag <= 0:
        return np.zeros_like(t)
    dt = np.abs(t[:, None] - t[None, :])
    K = (rho_mag ** 2) * np.exp(-dt / tau) + 1e-10 * np.eye(len(t))
    L = np.linalg.cholesky(K)
    return L @ rng.standard_normal(len(t))


def load_ztf_templates(n_templates: int = 10) -> list[dict]:
    files = sorted((ROOT / "data_tier_b_h24").glob("*.parquet"))[:n_templates]
    templates = []
    for f in files:
        df = pd.read_parquet(f)
        sub = {}
        for band in ["ZTF_zg", "ZTF_zr"]:
            g = df[df["modality"] == band].sort_values("t")
            if len(g) >= 100:
                sub[band] = (g["t"].to_numpy(dtype=float), g["sigma"].to_numpy(dtype=float))
        if len(sub) == 2:
            templates.append(sub)
    return templates


def eval_synthetic_star(df_syn: pd.DataFrame) -> dict:
    mods = [standardize_modality(grp) for _, grp in df_syn.groupby("modality")]
    ln_bf_full = np.zeros(len(PERIOD_GRID))
    ln_bf_white = np.zeros(len(PERIOD_GRID))
    for m in mods:
        ln_bf_full += eval_modality_log_bf(m, OMEGA_GRID, NOISE_GRID_FULL)
        ln_bf_white += eval_modality_log_bf(m, OMEGA_GRID, NOISE_GRID_WHITE)

    dlnp = np.gradient(np.log(PERIOD_GRID))
    w_post = np.exp(ln_bf_full - np.max(ln_bf_full)) * dlnp
    w_post /= np.sum(w_post)
    cdf = np.cumsum(w_post)

    idx_map = int(np.argmax(ln_bf_full))
    p_gp = float(PERIOD_GRID[idx_map])
    p_min_05 = float(PERIOD_GRID[np.searchsorted(cdf, 0.05)])
    p_max_95 = float(PERIOD_GRID[np.searchsorted(cdf, 0.95)])
    p_white = float(PERIOD_GRID[int(np.argmax(ln_bf_white))])

    t_mb = np.concatenate([m["t"] for m in mods])
    y_mb = np.concatenate([m["y_std"] for m in mods])
    s_mb = np.concatenate([m["sig_std"] for m in mods])
    b_mb = np.concatenate([[m["modality"]] * len(m["t"]) for m in mods])
    ls_mb = LombScargleMultiband(t_mb, y_mb, b_mb, s_mb, nterms_base=1, nterms_band=1).power(1.0 / PERIOD_GRID)
    p_ls_mb = float(PERIOD_GRID[int(np.argmax(ls_mb))])
    p_pos_ab = float(PERIOD_GRID[int(np.argmax(eval_positive_cophased_ablation(mods, PERIOD_GRID)))])

    phi_g = fit_posterior_phase(mods[0], p_gp, NOISE_GRID_FULL)
    phi_r = fit_posterior_phase(mods[1], p_gp, NOISE_GRID_FULL)
    diff = (phi_r - phi_g + np.pi) % (2 * np.pi) - np.pi
    dphi_deg = float(np.degrees(np.arctan2(np.mean(np.sin(diff)), np.mean(np.cos(diff)))))

    return {
        "p_gp": p_gp,
        "p_min_05": p_min_05,
        "p_max_95": p_max_95,
        "max_ln_bf_full": float(ln_bf_full[idx_map]),
        "max_ln_bf_white": float(np.max(ln_bf_white)),
        "p_white": p_white,
        "p_ls_mb": p_ls_mb,
        "p_pos_ab": p_pos_ab,
        "dphi_est": dphi_deg,
    }


def make_synthetic_df(rng, tmpl, p_true, amp1, amp2, dphi_true_deg, rho_mag, tau, is_null=False):
    frames = []
    phi0_g = rng.uniform(-np.pi, np.pi)
    phi2_off = rng.uniform(-np.pi, np.pi)
    for band_idx, (band, (t, sig)) in enumerate(tmpl.items()):
        if is_null:
            signal = np.zeros_like(t)
        else:
            phase = 2.0 * np.pi * t / p_true + phi0_g + (np.radians(dphi_true_deg) if band_idx == 1 else 0.0)
            signal = amp1 * np.cos(phase) + amp2 * np.cos(2.0 * phase + phi2_off)
        red = sample_matern12_noise(rng, t, rho_mag, tau)
        white = sig * rng.standard_normal(len(t))
        frames.append(pd.DataFrame({
            "t": t,
            "y": 14.5 + signal + red + white,
            "sigma": sig,
            "modality": band,
            "kind": "phot",
        }))
    return pd.concat(frames, ignore_index=True)


def main():
    rng = np.random.default_rng(20261216)
    templates = load_ztf_templates(10)
    t0 = time.perf_counter()

    # 1. Resolved periodicities (N=100)
    res_rows = []
    for i in range(100):
        tmpl = templates[i % len(templates)]
        p_true = float(np.exp(rng.uniform(np.log(40.0), np.log(800.0))))
        is_double = (i % 2 == 1)
        is_anti = ((i // 2) % 2 == 1)
        amp1 = float(rng.uniform(0.015, 0.055))
        amp2 = float(amp1 * rng.uniform(0.45, 1.15)) if is_double else 0.0
        dphi_true = float((180.0 if is_anti else 0.0) + rng.normal(0.0, 10.0))
        dphi_true = (dphi_true + 180.0) % 360.0 - 180.0
        rho_mag = float(rng.choice([0.0, 0.008, 0.015]))
        tau = float(rng.choice([30.0, 150.0, 500.0]))

        df_syn = make_synthetic_df(rng, tmpl, p_true, amp1, amp2, dphi_true, rho_mag, tau)
        out = eval_synthetic_star(df_syn)
        out.update({"sim_id": i, "p_true": p_true, "is_double": is_double, "is_anti": is_anti,
                    "amp1": amp1, "amp2": amp2, "dphi_true": dphi_true, "rho_mag": rho_mag, "tau": tau})
        res_rows.append(out)
    df_res = pd.DataFrame(res_rows)
    df_res.to_csv(OUT_DIR / "synthetic_resolved.csv", index=False)

    # 2. Incomplete-cycle posterior calibration (N=50)
    inc_rows = []
    for i in range(50):
        tmpl = templates[i % len(templates)]
        p_true = float(np.exp(rng.uniform(np.log(3000.0), np.log(12000.0))))
        amp1 = float(rng.uniform(0.025, 0.060))
        dphi_true = float(rng.choice([0.0, 180.0]))
        rho_mag = float(rng.choice([0.0, 0.010]))
        tau = 150.0
        df_syn = make_synthetic_df(rng, tmpl, p_true, amp1, 0.0, dphi_true, rho_mag, tau)
        out = eval_synthetic_star(df_syn)
        out.update({"sim_id": i, "p_true": p_true, "covered_90": (out["p_min_05"] <= p_true <= out["p_max_95"]),
                    "covered_pmin05": (p_true >= out["p_min_05"])})
        inc_rows.append(out)
    df_inc = pd.DataFrame(inc_rows)
    df_inc.to_csv(OUT_DIR / "synthetic_incomplete.csv", index=False)

    # 3. Pure red-noise null false positives (N=50)
    null_rows = []
    for i in range(50):
        tmpl = templates[i % len(templates)]
        rho_mag = float(rng.choice([0.005, 0.015, 0.030]))
        tau = float(rng.choice([30.0, 150.0, 600.0]))
        df_syn = make_synthetic_df(rng, tmpl, 100.0, 0.0, 0.0, 0.0, rho_mag, tau, is_null=True)
        out = eval_synthetic_star(df_syn)
        out.update({"sim_id": i, "rho_mag": rho_mag, "tau": tau})
        null_rows.append(out)
    df_null = pd.DataFrame(null_rows)
    df_null.to_csv(OUT_DIR / "synthetic_null_rednoise.csv", index=False)

    # Print summary
    def rec(df, col):
        return (np.abs(df[col] - df["p_true"]) / df["p_true"]) <= 0.10

    print(f"Synthetic suite finished in {time.perf_counter()-t0:.1f}s")
    print(f"\n=== 1. Resolved (N={len(df_res)}) ===")
    for lbl, sub in [("All", df_res), ("Anti-phase", df_res[df_res["is_anti"]]), ("Double-wave", df_res[df_res["is_double"]])]:
        print(f"  {lbl:12s} (N={len(sub):3d}): FullGP={100*rec(sub,'p_gp').mean():5.1f}% | WhiteGP={100*rec(sub,'p_white').mean():5.1f}% | LS_mb={100*rec(sub,'p_ls_mb').mean():5.1f}% | PosAb={100*rec(sub,'p_pos_ab').mean():5.1f}%")
    in_90 = ((df_res["p_true"] >= df_res["p_min_05"]) & (df_res["p_true"] <= df_res["p_max_95"])).mean()
    dphi_err = np.abs((df_res["dphi_est"] - df_res["dphi_true"] + 180) % 360 - 180)
    print(f"  Resolved 90% CI coverage: {100*in_90:.1f}% | Median |dPhi err|: {np.median(dphi_err):.2f} deg")

    print(f"\n=== 2. Incomplete-Cycle (N={len(df_inc)}, P_true in [3000, 12000] d) ===")
    print(f"  P_true >= P_min_05 coverage: {100*df_inc['covered_pmin05'].mean():.1f}% ({df_inc['covered_pmin05'].sum()}/{len(df_inc)})")
    print(f"  90% CI [P_min_05, P_max_95] coverage: {100*df_inc['covered_90'].mean():.1f}% ({df_inc['covered_90'].sum()}/{len(df_inc)})")

    print(f"\n=== 3. Pure Red-Noise Null (N={len(df_null)}) ===")
    print(f"  Full GP FP (lnB>=10): {(df_null['max_ln_bf_full']>=10).sum()}/{len(df_null)} | (lnB>=25): {(df_null['max_ln_bf_full']>=25).sum()}/{len(df_null)}")
    print(f"  White GP FP (lnB>=10): {(df_null['max_ln_bf_white']>=10).sum()}/{len(df_null)} | (lnB>=25): {(df_null['max_ln_bf_white']>=25).sum()}/{len(df_null)}")


if __name__ == "__main__":
    main()
