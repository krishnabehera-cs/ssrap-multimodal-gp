"""
plot_synthetic_validation_summary.py
Regenerates Figure 1 (synthetic_validation_summary.png) from the machine-readable
baseline synthetic CSVs with valid Matplotlib mathtext labels.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter

SYN_DIR = Path(__file__).resolve().parent.parent.parent / "results"
FIG_OUT = Path(__file__).resolve().parent.parent.parent / "figures" / "synthetic_validation_summary.png"
FIG_OUT.parent.mkdir(parents=True, exist_ok=True)


def main():
    res = pd.read_csv(SYN_DIR / "synthetic_resolved.csv")
    null = pd.read_csv(SYN_DIR / "synthetic_null_rednoise.csv")
    inc = pd.read_csv(SYN_DIR / "synthetic_incomplete.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0), dpi=220)

    # Panel A: Synthetic Period Recovery (Real ZTF Cadence)
    ax = axes[0, 0]
    subsets = [
        ("All (N=100)", res),
        ("Double-wave (N=50)", res[res["is_double"] == True]),
        ("Anti-phase (N=50)", res[res["is_anti"] == True]),
    ]
    x = np.arange(len(subsets))
    w = 0.25
    gp_rec = [100.0 * ((np.abs(s["p_gp"] - s["p_true"]) / s["p_true"]) <= 0.10).mean() for _, s in subsets]
    ls_rec = [100.0 * ((np.abs(s["p_ls_mb"] - s["p_true"]) / s["p_true"]) <= 0.10).mean() for _, s in subsets]
    pos_rec = [100.0 * ((np.abs(s["p_pos_ab"] - s["p_true"]) / s["p_true"]) <= 0.10).mean() for _, s in subsets]

    ax.bar(x - w, gp_rec, width=w, color="#0b3d91", label="Full GP")
    ax.bar(x, ls_rec, width=w, color="#9467bd", label="Multiband LS")
    ax.bar(x + w, pos_rec, width=w, color="#8c564b", label="Pos Co-phased")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in subsets])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Recovery within 10% [%]")
    ax.set_title("A. Synthetic Period Recovery (Real ZTF Cadence)")
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Recovered vs. True Period
    ax = axes[0, 1]
    dw = res[res["is_double"] == True]
    sw = res[res["is_double"] == False]
    p_grid = np.geomspace(20.0, 1000.0, 100)
    ax.loglog(dw["p_true"], dw["p_gp"], "o", ms=4.0, color="#2ca02c", alpha=0.85, label="Double-wave")
    ax.loglog(sw["p_true"], sw["p_gp"], "o", ms=4.0, color="#0b3d91", alpha=0.85, label="Single-wave")
    ax.loglog(p_grid, p_grid, "k--", lw=1.0, label="1:1")
    ax.loglog(p_grid, 2.0 * p_grid, "r:", lw=1.1, label=r"2:1 ($2P_{\rm true}$)")
    ax.set_xlim(20, 1000)
    ax.set_ylim(20, 1500)
    ax.set_xticks([20, 50, 100, 200, 500, 1000])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$P_{\rm true}$ [d]")
    ax.set_ylabel(r"$P_{\rm GP}$ [d]")
    ax.set_title("B. Recovered vs. True Period (Note 2P Alias on Single-Wave)")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Pure Red-Noise Null False-Positive Test
    ax = axes[1, 0]
    bins = np.linspace(0, 200, 41)
    fp_full = int((null["max_ln_bf_full"] >= 25.0).sum())
    fp_white = int((null["max_ln_bf_white"] >= 25.0).sum())
    ax.hist(np.clip(null["max_ln_bf_full"], 0, 200), bins=bins, color="#0b3d91", alpha=0.75, label=f"Full GP (FP>=25: {fp_full}/50)")
    ax.hist(np.clip(null["max_ln_bf_white"], 0, 200), bins=bins, color="#7f7f7f", alpha=0.55, label=f"White GP (FP>=25: {fp_white}/50)")
    ax.axvline(25.0, color="#d62728", ls="--", lw=1.2, label="Threshold lnB=25")
    ax.set_xlabel(r"Max $\ln \mathcal{B}_{10}$ (clipped at 200)")
    ax.set_ylabel("Count")
    ax.set_title("C. Pure Red-Noise Null False-Positive Test (N=50)")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel D: Incomplete-Cycle Calibration
    ax = axes[1, 1]
    cov_pct = 100.0 * float(inc["covered_pmin05"].mean())
    ax.loglog(inc["p_true"], inc["p_min_05"], "o", ms=4.5, color="#8b0000", alpha=0.85)
    p_inc = np.geomspace(2200.0, 15000.0, 100)
    ax.loglog(p_inc, p_inc, "k--", lw=1.1, label=r"$P_{\min,05} = P_{\rm true}$")
    ax.set_xlim(2200, 15000)
    ax.set_ylim(2000, 15000)
    ax.set_xlabel(r"$P_{\rm true}$ [d]")
    ax.set_ylabel(r"$P_{\min,05}$ [d]")
    ax.set_title(f"D. Incomplete-Cycle Calibration (Coverage={cov_pct:.0f}%)")
    ax.legend(fontsize=8.5, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_OUT, bbox_inches="tight")
    print(f"Saved {FIG_OUT}")


if __name__ == "__main__":
    main()
