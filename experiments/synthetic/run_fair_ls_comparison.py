"""
run_fair_ls_comparison.py
Final Audit Item 2: Fair benchmark comparing:
  - Multiband LS (nterms=1)
  - Multiband LS (nterms=2, matching K=2 harmonic order of GP)
  - Baseline GP (sigma2=0.85)
  - Final Adopted GP (sigma2=0.30)
on the exact same independent evaluation signals (seed=2002: 30 SW + 30 DW + 30 Null).
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargleMultiband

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


def main():
    rng = np.random.default_rng(2002)
    templates = load_ztf_templates(10)
    eval_csv = pd.read_csv(OUT_DIR / "task1_evaluation.csv")

    rows = []
    # Reconstruct exact seed=2002 signals (30 SW + 30 DW + 30 Null)
    for i in range(60):
        is_double = (i >= 30)
        tmpl = templates[i % len(templates)]
        p_true = float(np.exp(rng.uniform(np.log(40.0), np.log(600.0))))
        is_anti = (i % 2 == 1)
        amp1 = float(rng.uniform(0.015, 0.055))
        amp2 = float(amp1 * rng.uniform(0.45, 1.10)) if is_double else 0.0
        dphi_true = (float((180.0 if is_anti else 0.0) + rng.normal(0.0, 10.0)) + 180.0) % 360.0 - 180.0
        rho_mag = float(rng.choice([0.0, 0.008, 0.015]))
        tau = float(rng.choice([30.0, 150.0, 500.0]))
        df_syn = make_synthetic_df(rng, tmpl, p_true, amp1, amp2, dphi_true, rho_mag, tau)

        mods = [run_gp.standardize_modality(grp) for _, grp in df_syn.groupby("modality")]
        t_mb = np.concatenate([m["t"] for m in mods])
        y_mb = np.concatenate([m["y_std"] for m in mods])
        s_mb = np.concatenate([m["sig_std"] for m in mods])
        b_mb = np.concatenate([[m["modality"]] * len(m["t"]) for m in mods])

        ls1 = LombScargleMultiband(t_mb, y_mb, b_mb, s_mb, nterms_base=1, nterms_band=1).power(1.0 / run_gp.PERIOD_GRID)
        ls2 = LombScargleMultiband(t_mb, y_mb, b_mb, s_mb, nterms_base=2, nterms_band=2).power(1.0 / run_gp.PERIOD_GRID)
        p_ls1 = float(run_gp.PERIOD_GRID[int(np.argmax(ls1))])
        p_ls2 = float(run_gp.PERIOD_GRID[int(np.argmax(ls2))])

        gp_030 = eval_csv[(eval_csv["sim_id"] == i) & (eval_csv["sigma2"] == 0.30)].iloc[0]
        gp_085 = eval_csv[(eval_csv["sim_id"] == i) & (eval_csv["sigma2"] == 0.85)].iloc[0]
        rows.append({
            "sim_id": i, "kind": "double" if is_double else "single", "p_true": p_true,
            "p_gp030": float(gp_030["p_gp"]), "p_gp085": float(gp_085["p_gp"]),
            "p_ls1": p_ls1, "p_ls2": p_ls2,
            "dphi_gp030": float(gp_030["dphi_est"]), "dphi_true": dphi_true,
        })

    # Also evaluate LS_mb (nterms=1 and nterms=2) on the 30 Null stars
    null_rows = []
    for j in range(30):
        tmpl = templates[j % len(templates)]
        rho_mag = float(rng.choice([0.005, 0.015, 0.030]))
        tau = float(rng.choice([30.0, 150.0, 600.0]))
        df_syn = make_synthetic_df(rng, tmpl, 100.0, 0.0, 0.0, 0.0, rho_mag, tau, is_null=True)
        mods = [run_gp.standardize_modality(grp) for _, grp in df_syn.groupby("modality")]
        t_mb = np.concatenate([m["t"] for m in mods])
        y_mb = np.concatenate([m["y_std"] for m in mods])
        s_mb = np.concatenate([m["sig_std"] for m in mods])
        b_mb = np.concatenate([[m["modality"]] * len(m["t"]) for m in mods])
        ls1_obj = LombScargleMultiband(t_mb, y_mb, b_mb, s_mb, nterms_base=1, nterms_band=1)
        ls2_obj = LombScargleMultiband(t_mb, y_mb, b_mb, s_mb, nterms_base=2, nterms_band=2)
        p1 = ls1_obj.power(1.0 / run_gp.PERIOD_GRID)
        p2 = ls2_obj.power(1.0 / run_gp.PERIOD_GRID)
        null_rows.append({"sim_id": 1000 + j, "max_ls1": float(np.max(p1)), "max_ls2": float(np.max(p2))})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "task1_fair_ls_eval.csv", index=False)
    pd.DataFrame(null_rows).to_csv(OUT_DIR / "task1_fair_ls_null.csv", index=False)

    print("=== Fair Benchmark on Evaluation Split (seed=2002, N=30 SW + 30 DW) ===")
    for lbl, sub in [("Single-Wave (N=30)", df[df.kind == "single"]),
                     ("Double-Wave (N=30)", df[df.kind == "double"]),
                     ("Overall (N=60)", df)]:
        print(f"\n--- {lbl} ---")
        for mname, col in [("GP (sigma2=0.30)", "p_gp030"), ("GP (sigma2=0.85)", "p_gp085"),
                           ("LS_mb (nterms=1)", "p_ls1"), ("LS_mb (nterms=2)", "p_ls2")]:
            k_p = int(((np.abs(sub[col] - sub["p_true"]) / sub["p_true"]) <= 0.10).sum())
            k_2p = int(((np.abs(sub[col] - 2 * sub["p_true"]) / (2 * sub["p_true"])) <= 0.10).sum())
            k_h = int(((np.abs(sub[col] - 0.5 * sub["p_true"]) / (0.5 * sub["p_true"])) <= 0.10).sum())
            lo, hi = wilson_ci(k_p, len(sub))
            print(f"  {mname:18s}: @P={k_p:2d}/{len(sub)} ({100*k_p/len(sub):5.1f}%, [{lo:4.1f},{hi:4.1f}]%) | @2P={k_2p:2d} | @P/2={k_h:2d}")


if __name__ == "__main__":
    main()
