"""
plot_h24_dphi_distribution.py
Regenerates Figure 3 (h24_dphi_distribution.png) from results/tier_b_hummerich_sigma2_030.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES_CSV = ROOT / "results" / "tier_b_hummerich_sigma2_030.csv"
FIG_OUT = ROOT / "figures" / "h24_dphi_distribution.png"
FIG_OUT.parent.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(RES_CSV)
    valid = df[np.isfinite(df["dphi_deg"])].copy()
    dphi = valid["dphi_deg"].to_numpy()
    pf_all = (np.abs(valid["p_pos_ab"] - valid["p_lit"]) / valid["p_lit"]) > 0.10

    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=200)
    bins = np.linspace(-180, 180, 25)
    ax.hist(dphi, bins=bins, color="#0b3d91", alpha=0.75, edgecolor="white", label=f"All H24 ZTF targets ($N={len(valid)}$)")
    ax.hist(dphi[pf_all], bins=bins, color="#d62728", alpha=0.80, edgecolor="white", label=f"Positive co-phased Ablation (b) failed ($N={pf_all.sum()}$)")
    ax.axvline(0, color="black", ls="--", lw=1.0, alpha=0.6)
    ax.axvline(-180, color="#2ca02c", ls=":", lw=1.2)
    ax.axvline(180, color="#2ca02c", ls=":", lw=1.2, label=r"Anti-phase ($\pm 180^\circ$)")
    ax.set_xlabel(r"Chromatic Phase Shift $\Delta\phi_{g,r}$ [degrees]")
    ax.set_ylabel("Number of ssrAp Stars")
    ax.set_title(r"Bimodal Chromatic Flux Redistribution Across 70 H\"ummerich et al. (2024) Stars ($\sigma_2=0.30$)" if False else "Bimodal Chromatic Flux Redistribution Across 70 Hümmerich et al. (2024) Stars ($\\sigma_2=0.30$)")
    ax.legend(fontsize=8.5, loc="upper center", frameon=True)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_OUT)
    plt.close(fig)
    print(f"Saved {FIG_OUT}")


if __name__ == "__main__":
    main()
