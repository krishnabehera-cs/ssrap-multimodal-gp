"""
plot_h24_revisions_6panel.py
Regenerates Figure 4 (h24_revisions_6panel.png) from results/tier_b_hummerich_sigma2_030.csv
and retrieved ZTF light curves in data_tier_b_h24/ (see DATA_AVAILABILITY.md).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES_CSV = ROOT / "results" / "tier_b_hummerich_sigma2_030.csv"
DATA_DIR = ROOT / "data_tier_b_h24"
FIG_OUT = ROOT / "figures" / "h24_revisions_6panel.png"
FIG_OUT.parent.mkdir(parents=True, exist_ok=True)


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Archival ZTF light curves not found at {DATA_DIR}. "
            "Retrieve Tier B data first via `python src/run_tier_b_hummerich.py` (see DATA_AVAILABILITY.md)."
        )
    df = pd.read_csv(RES_CSV)
    revs = df[df["d_lnz_p2"] > 10.0].sort_values("d_lnz_p2", ascending=False).copy()

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), dpi=180)
    axes = axes.ravel()
    for ax, (_, r) in zip(axes, revs.head(6).iterrows()):
        lc = pd.read_parquet(DATA_DIR / f"{r['name']}.parquet")
        t_min = lc["t"].min()
        for mod_name, col in [("ZTF_zg", "#1f77b4"), ("ZTF_zr", "#2ca02c")]:
            grp = lc[lc["modality"] == mod_name]
            if grp.empty:
                continue
            ph = ((grp["t"].to_numpy() - t_min) / float(r["p_gp_map"])) % 1.0
            ymm = (grp["y"].to_numpy() - np.median(grp["y"])) * 1000.0
            ax.errorbar(ph, ymm, yerr=grp["sigma"].to_numpy() * 1000.0, fmt="o", ms=2.2, lw=0.4, alpha=0.6, color=col, label=mod_name)
        ax.invert_yaxis()
        flag = " [1-YR CHECK]" if 350.0 <= r["p_gp_map"] <= 380.0 else ""
        ax.set_title(
            f"{r['name'].replace('H24_', '')}{flag}\n$P_{{\\rm lit}}={r['p_lit']:.1f}\\to P_{{\\rm GP}}={r['p_gp_map']:.2f}$ d | $\\Delta\\ln\\mathcal{{Z}}={r['d_lnz_p2']:+.1f}$",
            fontsize=8.5,
            fontweight="bold",
        )
        ax.set_xlabel("Rotational Phase ($P_{\\rm GP}$)")
        ax.set_ylabel(r"$\Delta\mathrm{mag}$ [mmag]")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)
    for ax in axes[len(revs):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(FIG_OUT)
    plt.close(fig)
    print(f"Saved {FIG_OUT}")


if __name__ == "__main__":
    main()
