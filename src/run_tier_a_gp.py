"""
run_tier_a_gp.py
Runs the vectorized FP64 GPU Multi-Output GP across the full Tier A benchmark
(tier_a_manifest.csv) and prints the Ablation (a) & incomplete-cycle summary.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from run_gp import run_star, DEVICE, DTYPE, N_PERIODS, PERIOD_GRID

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print(f"Tier A GPU Benchmark on {DEVICE} ({DTYPE}) | Grid: {N_PERIODS} periods [{PERIOD_GRID[0]:.0f}, {PERIOD_GRID[-1]:.0f}] d")
    manifest = pd.read_csv(ROOT / "tier_a_manifest.csv")
    rows = []
    for _, row in manifest.iterrows():
        res = run_star(row)
        if res:
            res["n_bz"] = int(row.get("n_bz", 0))
            res["n_bmod"] = int(row.get("n_bmod", 0))
            res["n_phot"] = int(row.get("n_phot", 0))
            rows.append(res)

    out_df = pd.DataFrame(rows)
    out_csv = RES_DIR / "tier_a_summary.csv"
    out_df.to_csv(out_csv, index=False)

    # Quick benchmark & Ablation (a) breakdown
    has_lit = out_df[np.isfinite(out_df["p_lit"]) & (out_df["p_lit"] >= 20.0)].copy()
    joint = has_lit[(has_lit["n_phot"] > 0) & ((has_lit["n_bz"] > 0) | (has_lit["n_bmod"] > 0))].copy()

    def frac_recovered(df, col, tol=0.10):
        valid = df[np.isfinite(df[col])]
        if len(valid) == 0:
            return np.nan, 0
        hits = (np.abs(valid[col] - valid["p_lit"]) / valid["p_lit"]) <= tol
        return 100.0 * hits.mean(), int(hits.sum())

    print(f"\n=== Tier A Benchmark Complete ({len(out_df)} stars saved to {out_csv.name}) ===")
    print(f"Stars with P_lit >= 20 d: {len(has_lit)} | Joint (Mag + Gaia Phot): {len(joint)}")

    for label, subset in [("All Tier A (P_lit >= 20 d)", has_lit), ("Joint Mag + Phot Subset", joint)]:
        if len(subset) == 0:
            continue
        print(f"\n--- {label} (N={len(subset)}) ---")
        for name, col in [
            ("Full Multi-Output GP", "p_gp_map"),
            ("Ablation (a): Phot only", "p_phot"),
            ("Ablation (c): White noise", "p_white"),
            ("Multiband LS", "p_ls_mb"),
        ]:
            pct, n_hit = frac_recovered(subset, col)
            print(f"  {name:26s}: {n_hit:2d}/{len(subset):2d} ({pct:5.1f}%) within 10% of P_lit")

    cols = ["name", "p_lit", "p_gp_map", "p_min_05", "max_ln_bf", "d_lnz_p2", "p_phot", "p_ls_mb", "n_bz", "n_bmod", "n_phot"]
    print("\n=== Full Tier A Table ===")
    print(out_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
