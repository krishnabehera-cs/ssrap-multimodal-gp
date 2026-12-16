"""
plot_rm09_10208_forensic.py
Regenerates Figure 5 (rm09_10208_forensic.png) under adopted sigma2=0.30
with valid Matplotlib mathtext labels.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
import run_gp

run_gp.harmonic_prior_spec = lambda kind: (
    (2, [5.0, 1.5, 1.5, 0.30, 0.30]) if kind == "Bz"
    else (2, [5.0, 1.5, 1.5, 0.75, 0.75]) if kind == "Bmod"
    else (2, [5.0, 1.5, 1.5, 0.30, 0.30])
)

DATA_PATH = Path(__file__).resolve().parent.parent.parent / "data_tier_c_rm09" / "RM09_10208.parquet"
FIG_OUT = Path(__file__).resolve().parent.parent.parent / "figures" / "rm09_10208_forensic.png"
FIG_OUT.parent.mkdir(parents=True, exist_ok=True)


def eval_per_band(df_sub: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for band, grp in df_sub.groupby("modality"):
        mod = run_gp.standardize_modality(grp)
        out[str(band)] = run_gp.eval_modality_log_bf(mod, run_gp.OMEGA_GRID, run_gp.NOISE_GRID_FULL)
    return out


def main():
    df = pd.read_parquet(DATA_PATH)
    colors = {"ZTF_zg": "#1f77b4", "ZTF_zr": "#2ca02c", "ZTF_zi": "#d62728"}

    # Unclipped vs clipped (>100 mmag from band median)
    df_clip = df.copy()
    keep = np.ones(len(df_clip), dtype=bool)
    for band, grp in df_clip.groupby("modality"):
        med = float(np.median(grp["y"]))
        idx = grp.index[np.abs(grp["y"] - med) > 0.15]
        keep[idx] = False
    df_clip = df_clip[keep].copy()

    raw_bf = eval_per_band(df)
    clip_bf = eval_per_band(df_clip)
    P = run_gp.PERIOD_GRID

    tot_raw = sum(raw_bf.values())
    p_raw = float(P[int(np.argmax(tot_raw))])
    max_raw = float(np.max(tot_raw))

    tot_clip = sum(clip_bf.values())
    max_clip = float(np.max(tot_clip))
    gr_only = clip_bf["ZTF_zg"] + clip_bf["ZTF_zr"]

    # Spectral window
    t_all = df["t"].to_numpy(dtype=float)
    w_pow = np.abs(np.mean(np.exp(-1j * (2.0 * np.pi / P[:, None]) * t_all[None, :]), axis=1)) ** 2

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), dpi=220)

    # Panel A: Raw ZTF Light Curves
    ax = axes[0, 0]
    for band in ["ZTF_zg", "ZTF_zr", "ZTF_zi"]:
        g = df[df["modality"] == band]
        dmag = (g["y"] - np.median(g["y"])) * 1000.0
        ax.errorbar(g["t"], dmag, yerr=g["sigma"] * 1000.0, fmt=".", ms=3.5, elinewidth=0.6, alpha=0.75, color=colors[band], label=f"{band} (N={len(g)})")
    ax.invert_yaxis()
    ax.set_xlabel("JD - 2450000 [d]")
    ax.set_ylabel(r"$\Delta$mag [mmag]")
    ax.set_title("A. Raw ZTF Light Curves (+664 mmag ZTF_zi Outlier)")
    ax.legend(fontsize=8.0, loc="lower left", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Zoomed Light Curve (Outlier Clipped)
    ax = axes[0, 1]
    for band in ["ZTF_zg", "ZTF_zr", "ZTF_zi"]:
        g = df_clip[df_clip["modality"] == band]
        dmag = (g["y"] - np.median(g["y"])) * 1000.0
        lbl = f"{band} (clipped)" if band == "ZTF_zi" else band
        ax.errorbar(g["t"], dmag, yerr=g["sigma"] * 1000.0, fmt=".", ms=3.5, elinewidth=0.6, alpha=0.7, color=colors[band], label=lbl)
    ax.invert_yaxis()
    ax.set_xlabel("JD - 2450000 [d]")
    ax.set_ylabel(r"$\Delta$mag [mmag]")
    ax.set_title("B. Zoomed Light Curve (Outlier Clipped): Flat Noise")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: GP Evidence After Clipping
    ax = axes[1, 0]
    ax.semilogx(P, tot_clip, color="#0b3d91", lw=1.4, label="All 3 bands (ZTF_zi outlier clipped)")
    ax.semilogx(P, gr_only, color="#2ca02c", lw=1.0, ls="--", alpha=0.85, label="ZTF_zg + ZTF_zr only")
    ax.axvline(p_raw, color="#d62728", ls="-.", lw=1.2, label=f"Unclipped peak ({p_raw:.1f} d, lnB={max_raw:.1f})")
    ax.set_xlabel("Period P [d]")
    ax.set_ylabel(r"$\ln \mathcal{B}_{10}(P)$")
    ax.set_title(f"C. GP Evidence ($\\sigma_2 = 0.30$) After Clipping (Max lnB10 = {max_clip:.2f})")
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel D: ZTF Spectral Window Function
    ax = axes[1, 1]
    ax.semilogx(P, w_pow, color="#9467bd", lw=1.4)
    ax.axvline(365.25, color="#ff7f0e", ls="--", lw=1.1, label="1 yr (365.25 d)")
    ax.set_xlabel("Period P [d]")
    ax.set_ylabel(r"Window Power $|W(f)|^2$")
    ax.set_title("D. ZTF Spectral Window Function")
    ax.legend(fontsize=8.5, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_OUT, bbox_inches="tight")
    print(f"Saved {FIG_OUT} | raw={p_raw:.1f} d ({max_raw:.1f}), clipped={max_clip:.2f}")


if __name__ == "__main__":
    main()
