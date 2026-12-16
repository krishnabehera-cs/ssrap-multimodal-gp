"""
step8_vet_and_polish.py
Step 8:
  1. Cross-matches strong Tier C detections (ln B_10 >= 25) against AAVSO VSX (B/vsx/vsx).
  2. Generates raw + phase-folded vetting figure (figures/tier_c_vetting.png).
  3. Fixes d vs. yr period units in Tier A (J/A+A/601/A14) and prints final Tier A metrics.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.vizier import Vizier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_vizier(row_limit: int = -1) -> Vizier:
    v = Vizier(columns=["*"], row_limit=row_limit)
    v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
    return v


def vet_tier_c():
    df = pd.read_csv(RES_DIR / "tier_c_rm09_summary.csv")
    man = pd.read_csv(ROOT / "tier_c_rm09_manifest.csv").set_index("name")

    strong = df[df["max_ln_bf"] >= 25.0].sort_values("max_ln_bf", ascending=False).copy()
    viz = make_vizier(row_limit=5)

    vsx_names, vsx_types, vsx_pers, status_list = [], [], [], []
    for _, row in strong.iterrows():
        name = row["name"]
        ra = float(man.loc[name, "ra"])
        dec = float(man.loc[name, "dec"])
        coord = SkyCoord(ra * u.deg, dec * u.deg)

        v_name, v_type, v_per, status = "", "", np.nan, "NEW"
        try:
            res = viz.query_region(coord, radius=15 * u.arcsec, catalog="B/vsx/vsx")
            if res and len(res[0]) > 0:
                t = res[0].to_pandas()
                v_name = str(t["Name"].iloc[0]).strip() if "Name" in t.columns else ""
                v_type = str(t["Type"].iloc[0]).strip() if "Type" in t.columns else ""
                if "Period" in t.columns:
                    p_val = pd.to_numeric(t["Period"].iloc[0], errors="coerce")
                    v_per = float(p_val) if np.isfinite(p_val) else np.nan
                status = "KNOWN_PER" if np.isfinite(v_per) else "VSX_NO_PER"
        except Exception:
            status = "VSX_ERR"

        vsx_names.append(v_name)
        vsx_types.append(v_type)
        vsx_pers.append(v_per)
        status_list.append(status)

    strong["vsx_name"] = vsx_names
    strong["vsx_type"] = vsx_types
    strong["vsx_period"] = vsx_pers
    strong["vsx_status"] = status_list

    out_csv = RES_DIR / "tier_c_vetted.csv"
    strong.to_csv(out_csv, index=False)

    print(f"=== Tier C Vetted Detections (ln B_10 >= 25, N={len(strong)}) ===")
    cols = ["name", "vmag", "sptype", "p_gp_map", "p_min_05", "max_ln_bf", "dphi_deg", "vsx_status", "vsx_type", "vsx_period"]
    print(strong[cols].to_string(index=False))

    # Plot raw time series + phase-folded curve for up to 6 top detections
    top = strong.head(6)
    n = len(top)
    if n > 0:
        fig, axes = plt.subplots(n, 2, figsize=(12.5, 3.0 * n), dpi=160)
        if n == 1:
            axes = np.array([axes])

        for i, (_, row) in enumerate(top.iterrows()):
            name = row["name"]
            p_gp = float(row["p_gp_map"])
            lc = pd.read_parquet(man.loc[name, "file"])
            t_min = lc["t"].min()

            # Left: Raw time series
            ax_raw, ax_ph = axes[i, 0], axes[i, 1]
            for mod_name, color in [("ZTF_zg", "#1f77b4"), ("ZTF_zr", "#2ca02c")]:
                grp = lc[lc["modality"] == mod_name]
                if grp.empty:
                    continue
                y_mmag = (grp["y"].to_numpy() - np.median(grp["y"])) * 1000.0
                ax_raw.errorbar(grp["t"].to_numpy(), y_mmag, yerr=grp["sigma"].to_numpy() * 1000.0,
                                fmt="o", ms=2.0, lw=0.4, alpha=0.6, color=color, label=mod_name)
                phase = ((grp["t"].to_numpy() - t_min) / p_gp) % 1.0
                ax_ph.errorbar(phase, y_mmag, yerr=grp["sigma"].to_numpy() * 1000.0,
                               fmt="o", ms=2.0, lw=0.4, alpha=0.6, color=color, label=mod_name)

            ax_raw.invert_yaxis()
            ax_ph.invert_yaxis()
            ax_raw.set_title(f"{name} (V={row['vmag']:.1f}, {row['sptype']}) | VSX: {row['vsx_status']} {row['vsx_type']}", fontsize=9, fontweight="bold")
            ax_ph.set_title(f"$P_{{\\rm GP}}={p_gp:.2f}$ d | $\\ln\\mathcal{{B}}_{{10}}={row['max_ln_bf']:.1f}$ | $\\Delta\\phi={row['dphi_deg']:.1f}^\\circ$", fontsize=9)
            ax_raw.set_ylabel(r"$\Delta\mathrm{mag}$ [mmag]")
            ax_raw.set_xlabel("JD - 2450000 [d]")
            ax_ph.set_xlabel("Rotational Phase")
            ax_raw.legend(fontsize=7, loc="best")
            ax_raw.grid(alpha=0.25)
            ax_ph.grid(alpha=0.25)

        plt.tight_layout()
        out_png = FIG_DIR / "tier_c_vetting.png"
        plt.savefig(out_png)
        plt.close(fig)
        print(f"\nSaved {out_png}")


def polish_tier_a_units():
    df = pd.read_csv(RES_DIR / "tier_a_summary.csv")
    viz = make_vizier()
    tables = viz.get_catalogs("J/A+A/601/A14")

    unit_map = {}
    for t in tables:
        tdf = t.to_pandas()
        cols = {c.lower(): c for c in tdf.columns}
        if any(k in cols for k in ["hd/hde", "hd", "name", "star"]) and any(k in cols for k in ["x_per", "u_per", "n_per", "per"]):
            name_c = next(cols[k] for k in ["hd/hde", "hd", "name", "star"] if k in cols)
            u_c = next((cols[k] for k in ["x_per", "u_per"] if k in cols), None)
            if u_c is not None:
                for _, r in tdf.iterrows():
                    raw = str(r[name_c]).strip()
                    key = f"HD_{raw}" if raw.isdigit() else raw.replace(" ", "_")
                    unit_map[key] = str(r[u_c]).strip().lower()
                break

    # Fallback known year-unit stars in Mathys (2017) if VizieR unit column is absent
    known_yr = {"HD_965", "HD_29578", "HD_50169", "HD_55719", "HD_150562", "HD_165474", "HD_166473", "HD_177765", "HD_201601", "HD_216018"}
    # HD_208217 has a known unit typo (x_Per='y') in VizieR J/A+A/601/A14; its true period is 8.44475 d
    known_day_override = {"HD_208217"}
    p_lit_days = []
    units = []
    for _, r in df.iterrows():
        u_str = "d" if r["name"] in known_day_override else unit_map.get(r["name"], "yr" if r["name"] in known_yr else "d")
        val = float(r["p_lit"]) if np.isfinite(r["p_lit"]) else np.nan
        if np.isfinite(val) and ("y" in u_str or "a" == u_str):
            p_lit_days.append(val * 365.25)
            units.append("yr")
        else:
            p_lit_days.append(val)
            units.append("d")

    df["p_lit_unit"] = units
    df["p_lit_days"] = p_lit_days
    out_csv = RES_DIR / "tier_a_summary_clean.csv"
    df.to_csv(out_csv, index=False)

    # Evaluate recovery on resolved periods (20 d <= P_lit_days <= 4000 d)
    resolved = df[(df["p_lit_days"] >= 20.0) & (df["p_lit_days"] <= 4000.0)].copy()
    joint = resolved[(resolved["n_phot"] > 0) & ((resolved["n_bz"] > 0) | (resolved["n_bmod"] > 0))].copy()

    print(f"\n=== Cleaned Tier A Benchmark (Saved to {out_csv.name}) ===")
    print(f"Resolved stars (20 <= P_lit <= 4000 d): {len(resolved)} | Joint Mag+Phot: {len(joint)}")
    for label, sub in [("All Resolved Tier A", resolved), ("Joint Mag + Phot", joint)]:
        if len(sub) == 0:
            continue
        print(f"\n--- {label} (N={len(sub)}) ---")
        for m_name, col in [
            ("Full Multi-Output GP", "p_gp_map"),
            ("Ablation (a): Phot only", "p_phot"),
            ("Ablation (c): White noise", "p_white"),
            ("Multiband LS", "p_ls_mb"),
        ]:
            valid = sub[np.isfinite(sub[col])]
            hits = ((np.abs(valid[col] - valid["p_lit_days"]) / valid["p_lit_days"]) <= 0.10).sum()
            print(f"  {m_name:26s}: {hits:2d}/{len(valid):2d} ({100.0*hits/max(len(valid),1):5.1f}%) within 10%")


if __name__ == "__main__":
    vet_tier_c()
    polish_tier_a_units()
