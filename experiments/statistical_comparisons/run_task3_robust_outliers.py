"""
run_task3_robust_outliers.py
Task 3: Compares 4 outlier treatments:
  1. Original Gaussian likelihood
  2. Documented per-band MAD outlier flagging (|y - med| > 6*s0)
  3. Huber-style variance inflation (c = 2.5)
  4. Student-t (nu = 4) IRLS variance inflation
Evaluates on:
  - RM09_10208 + 3 Tier C outlier artifacts + all 6 Hummerich et al. (2024) revisions
  - Controlled synthetic stars (N=30: 15 flat + 78-sigma outlier, 15 periodic + 78-sigma outlier)
Saves machine-readable outlier flags and comparison tables without altering original data.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "publication_revision" / "experiments" / "synthetic_injection_recovery"))

from run_gp import standardize_modality, eval_modality_log_bf, PERIOD_GRID, OMEGA_GRID, NOISE_GRID_FULL
from run_synthetic_suite import load_ztf_templates, make_synthetic_df

OUT_DIR = ROOT / "publication_revision" / "experiments" / "statistical_comparisons"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def apply_outlier_method(df_m: pd.DataFrame, method: str) -> tuple[pd.DataFrame, int]:
    """Returns (transformed_df_m, n_flagged) without mutating input."""
    g = df_m.copy()
    y = g["y"].to_numpy(dtype=float)
    sig = g["sigma"].to_numpy(dtype=float)
    med = np.median(y)
    mad = 1.4826 * np.median(np.abs(y - med))
    s0 = max(mad, float(np.median(sig)), 1e-4)
    r = np.abs(y - med) / np.maximum(s0, 1e-4)
    n_flag = int(np.sum(r > 6.0))

    if method == "gaussian":
        return g, n_flag
    elif method == "mad6_flag":
        kept = g[r <= 6.0].copy()
        return (kept if len(kept) >= 4 else g), n_flag
    elif method == "huber_c2.5":
        c = 2.5
        w = np.where(r <= c, 1.0, c / np.maximum(r, 1e-6))
        g["sigma"] = sig / np.sqrt(w)
        return g, n_flag
    elif method == "student_t_nu4":
        nu = 4.0
        w = (nu + 1.0) / (nu + r ** 2)
        g["sigma"] = sig / np.sqrt(w)
        return g, n_flag
    raise ValueError(method)


def eval_df_with_method(df: pd.DataFrame, method: str) -> dict:
    ln_bf = np.zeros(len(PERIOD_GRID))
    per_band = {}
    total_flagged = 0
    for mod_name, grp in df.groupby("modality"):
        if len(grp) < 4:
            continue
        g_m, n_fl = apply_outlier_method(grp, method)
        total_flagged += n_fl
        m = standardize_modality(g_m)
        bf_m = eval_modality_log_bf(m, OMEGA_GRID, NOISE_GRID_FULL)
        ln_bf += bf_m
        per_band[mod_name] = bf_m
    idx = int(np.argmax(ln_bf))
    p_gp = float(PERIOD_GRID[idx])
    out = {"p_gp": p_gp, "max_lnb": float(ln_bf[idx]), "n_flagged": total_flagged}
    for k, arr in per_band.items():
        out[f"lnb_{k}"] = float(arr[idx])
    return out


def main():
    methods = ["gaussian", "mad6_flag", "huber_c2.5", "student_t_nu4"]
    flag_rows = []
    obs_rows = []

    # 1. Tier C RM09_10208 + 3 outlier artifacts
    man_c = pd.read_csv(ROOT / "tier_c_rm09_manifest.csv").set_index("name")
    for name in ["RM09_10208", "RM09_49672", "RM09_60494", "RM09_59404"]:
        df = pd.read_parquet(man_c.loc[name, "file"])
        # Record machine-readable outlier flags
        for mod_name, grp in df.groupby("modality"):
            y = grp["y"].to_numpy(dtype=float)
            s0 = max(1.4826 * np.median(np.abs(y - np.median(y))), float(np.median(grp["sigma"])), 1e-4)
            z = np.abs(y - np.median(y)) / s0
            for _, rr in grp[z > 6.0].iterrows():
                flag_rows.append({"star": name, "modality": mod_name, "t": rr["t"], "y": rr["y"], "sigma": rr["sigma"], "z_mad": round(float(abs(rr["y"] - np.median(y)) / s0), 2)})

        for meth in methods:
            res = eval_df_with_method(df, meth)
            obs_rows.append({"group": "TierC", "name": name, "method": meth, "p_gp": round(res["p_gp"], 2),
                             "max_lnb": round(res["max_lnb"], 2), "n_flagged": res["n_flagged"],
                             "lnb_zg": round(res.get("lnb_ZTF_zg", np.nan), 2),
                             "lnb_zr": round(res.get("lnb_ZTF_zr", np.nan), 2),
                             "lnb_zi": round(res.get("lnb_ZTF_zi", np.nan), 2)})

    # 2. All 6 Hummerich et al. (2024) revisions
    tb = pd.read_csv(ROOT / "results" / "tier_b_hummerich_summary.csv")
    ratio = tb["p_gp_map"] / tb["p_lit"]
    revs = tb[(ratio > 1.85) & (ratio < 2.15) & (tb["d_lnz_p2"] > 10.0)]
    man_b = pd.read_csv(ROOT / "tier_b_h24_manifest.csv").set_index("name")
    for _, r in revs.iterrows():
        name = r["name"]
        df = pd.read_parquet(man_b.loc[name, "file"])
        for meth in methods:
            res = eval_df_with_method(df, meth)
            obs_rows.append({"group": "H24_Rev", "name": name, "method": meth, "p_gp": round(res["p_gp"], 2),
                             "max_lnb": round(res["max_lnb"], 2), "n_flagged": res["n_flagged"],
                             "lnb_zg": round(res.get("lnb_ZTF_zg", np.nan), 2),
                             "lnb_zr": round(res.get("lnb_ZTF_zr", np.nan), 2),
                             "lnb_zi": round(res.get("lnb_ZTF_zi", np.nan), 2)})

    pd.DataFrame(flag_rows).to_csv(OUT_DIR / "tier_c_outlier_flags.csv", index=False)
    obs_df = pd.DataFrame(obs_rows)
    obs_df.to_csv(OUT_DIR / "task3_observational_outliers.csv", index=False)

    print("=== Task 3 Observational Comparison (Tier C + H24 Revisions) ===")
    print(obs_df.to_string(index=False))

    # 3. Controlled synthetic outlier test (N=30: 15 flat+78sigma, 15 periodic+78sigma)
    rng = np.random.default_rng(3003)
    templates = load_ztf_templates(10)
    syn_rows = []
    for i in range(30):
        is_sig = (i >= 15)
        tmpl = templates[i % len(templates)]
        p_true = float(rng.uniform(60.0, 250.0)) if is_sig else np.nan
        df_s = make_synthetic_df(rng, tmpl, p_true if is_sig else 100.0, 0.035 if is_sig else 0.0,
                                 0.018 if is_sig else 0.0, 180.0, 0.008, 150.0, is_null=(not is_sig))
        # Inject one +78-sigma outlier into ZTF_zr
        zr_idx = df_s.index[df_s["modality"] == "ZTF_zr"]
        hit = rng.choice(zr_idx)
        df_s.loc[hit, "y"] += 78.0 * float(df_s.loc[hit, "sigma"])
        for meth in methods:
            res = eval_df_with_method(df_s, meth)
            syn_rows.append({"sim_id": i, "is_sig": is_sig, "p_true": p_true, "method": meth,
                             "p_gp": res["p_gp"], "max_lnb": res["max_lnb"]})
    syn_df = pd.DataFrame(syn_rows)
    syn_df.to_csv(OUT_DIR / "task3_synthetic_outliers.csv", index=False)

    print("\n=== Task 3 Synthetic +78-sigma Outlier Test (N=15 Flat + N=15 Periodic) ===")
    for meth in methods:
        sub = syn_df[syn_df["method"] == meth]
        fl = sub[~sub["is_sig"]]
        sg = sub[sub["is_sig"]]
        fp = (fl["max_lnb"] >= 25.0).mean() * 100
        tp = (((np.abs(sg["p_gp"] - sg["p_true"]) / sg["p_true"]) <= 0.10) & (sg["max_lnb"] >= 25.0)).mean() * 100
        print(f"  {meth:14s} | Flat+78sig FP(>=25): {fp:5.1f}% | Periodic+78sig Recovery: {tp:5.1f}%")


if __name__ == "__main__":
    main()
