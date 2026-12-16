"""
rerun_all_observational_sigma2_030.py
Final Audit Step 1: Reruns ALL observational experiments (Tier A, Tier B H24 + 70/30 holdout,
Tier C RM09) with the adopted final photometric second-harmonic prior sigma2 = 0.30,
saving all outputs into publication_revision/ without modifying original results/.
"""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from astropy.timeseries import LombScargleMultiband

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import run_gp
import validate_h24

PUB = ROOT / "publication_revision"
TAB_OUT = PUB / "tables" / "machine_readable_results"
FIG_OUT = PUB / "figures" / "revised_figures"
TAB_OUT.mkdir(parents=True, exist_ok=True)
FIG_OUT.mkdir(parents=True, exist_ok=True)

# Override harmonic_prior_spec to adopted sigma2 = 0.30 for photometry
def harmonic_prior_spec_030(kind: str) -> tuple[int, list[float]]:
    if kind == "Bz":
        return 2, [5.0, 1.5, 1.5, 0.30, 0.30]
    elif kind == "Bmod":
        return 2, [5.0, 1.5, 1.5, 0.75, 0.75]
    else:
        return 2, [5.0, 1.5, 1.5, 0.30, 0.30]

run_gp.harmonic_prior_spec = harmonic_prior_spec_030
validate_h24.harmonic_prior_spec = harmonic_prior_spec_030


def rerun_tier_a():
    man = pd.read_csv(ROOT / "tier_a_manifest.csv")
    clean_orig = pd.read_csv(ROOT / "results" / "tier_a_summary_clean.csv").set_index("name")
    rows = []
    for _, row in man.iterrows():
        res = run_gp.run_star(row)
        if res:
            res["n_bz"] = int(row.get("n_bz", 0))
            res["n_bmod"] = int(row.get("n_bmod", 0))
            res["n_phot"] = int(row.get("n_phot", 0))
            res["p_lit_unit"] = clean_orig.loc[res["name"], "p_lit_unit"]
            res["p_lit_days"] = clean_orig.loc[res["name"], "p_lit_days"]
            rows.append(res)
    df = pd.DataFrame(rows)
    df.to_csv(TAB_OUT / "tier_a_summary_sigma2_030.csv", index=False)

    joint = df[(df["p_lit_days"] >= 20.0) & (df["p_lit_days"] <= 4000.0) & (df["n_phot"] > 0) & ((df["n_bz"] > 0) | (df["n_bmod"] > 0))]
    print(f"\n=== Tier A (sigma2=0.30) Joint N={len(joint)} ===")
    for lbl, col in [("Full GP", "p_gp_map"), ("Phot-only", "p_phot"), ("White GP", "p_white"), ("LS_mb", "p_ls_mb")]:
        hits = ((np.abs(joint[col] - joint["p_lit_days"]) / joint["p_lit_days"]) <= 0.10).sum()
        print(f"  {lbl:12s}: {hits}/{len(joint)} ({100*hits/len(joint):.1f}%)")
    return df


def rerun_tier_b_and_holdout():
    man = pd.read_csv(ROOT / "tier_b_h24_manifest.csv")
    rows = [r for _, row in man.iterrows() if (r := run_gp.run_star(row))]
    df = pd.DataFrame(rows)
    df.to_csv(TAB_OUT / "tier_b_hummerich_sigma2_030.csv", index=False)

    anti = df[df["dphi_deg"].abs() > 135.0]
    pos_fail = (np.abs(anti["p_pos_ab"] - anti["p_lit"]) / anti["p_lit"]) > 0.10
    gp_ok = (
        ((np.abs(anti["p_gp_map"] - anti["p_lit"]) / anti["p_lit"]) <= 0.10)
        | ((np.abs(anti["p_gp_map"] - 2 * anti["p_lit"]) / (2 * anti["p_lit"])) <= 0.10)
    )
    ratio = df["p_gp_map"] / df["p_lit"]
    revs = df[(ratio > 1.85) & (ratio < 2.15) & (df["d_lnz_p2"] > 10.0)].sort_values("d_lnz_p2", ascending=False)
    print(f"\n=== Tier B (sigma2=0.30, N={len(df)}) ===")
    print(f"  Anti-phase (|dPhi|>135): {len(anti)}/{len(df)} ({100*len(anti)/len(df):.1f}%)")
    print(f"  Full GP coherent on anti-phase: {gp_ok.sum()}/{len(anti)} | Pos-locked failed: {pos_fail.sum()}/{len(anti)}")
    print(f"  Revisions (dZ>10): {len(revs)}")
    print(revs[["name", "p_lit", "p_gp_map", "max_ln_bf", "d_lnz_p2", "p_ls_mb", "dphi_deg"]].to_string(index=False))

    # Regenerate dPhi histogram & 6-panel revisions figure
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
    ax.set_title(r"Bimodal Chromatic Flux Redistribution Across 70 Hümmerich et al. (2024) Stars ($\sigma_2=0.30$)")
    ax.legend(fontsize=8.5, loc="upper center", frameon=True)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_OUT / "h24_dphi_distribution.png")
    plt.close(fig)

    # 6-panel revisions figure
    man_idx = man.set_index("name")
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), dpi=180)
    axes = axes.ravel()
    for ax, (_, r) in zip(axes, revs.head(6).iterrows()):
        lc = pd.read_parquet(man_idx.loc[r["name"], "file"])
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
        ax.set_title(f"{r['name'].replace('H24_','')}{flag}\n$P_{{\\rm lit}}={r['p_lit']:.1f}\\to P_{{\\rm GP}}={r['p_gp_map']:.2f}$ d | $\\Delta\\ln\\mathcal{{Z}}={r['d_lnz_p2']:+.1f}$", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Rotational Phase ($P_{\\rm GP}$)"); ax.set_ylabel(r"$\Delta\mathrm{mag}$ [mmag]")
        ax.legend(fontsize=7); ax.grid(alpha=0.25)
    for ax in axes[len(revs):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(FIG_OUT / "h24_revisions_6panel.png")
    plt.close(fig)

    # 70/30 Holdout under sigma2 = 0.30
    ho_rows = []
    for _, row in man.iterrows():
        df_s = pd.read_parquet(row["file"]).sort_values("t")
        t_cut = np.quantile(df_s["t"], 0.70)
        df_tr, df_te = df_s[df_s["t"] <= t_cut], df_s[df_s["t"] > t_cut]
        mods_tr = {mn: run_gp.standardize_modality(grp) for mn, grp in df_tr.groupby("modality") if len(grp) >= 15}
        if not mods_tr:
            continue
        bf_full = np.zeros(len(run_gp.PERIOD_GRID))
        bf_white = np.zeros(len(run_gp.PERIOD_GRID))
        for m in mods_tr.values():
            bf_full += run_gp.eval_modality_log_bf(m, run_gp.OMEGA_GRID, run_gp.NOISE_GRID_FULL)
            bf_white += run_gp.eval_modality_log_bf(m, run_gp.OMEGA_GRID, run_gp.NOISE_GRID_WHITE)
        p_full = float(run_gp.PERIOD_GRID[int(np.argmax(bf_full))])
        p_white = float(run_gp.PERIOD_GRID[int(np.argmax(bf_white))])

        t_mb = np.concatenate([m["t"] for m in mods_tr.values()])
        y_mb = np.concatenate([m["y_std"] for m in mods_tr.values()])
        s_mb = np.concatenate([m["sig_std"] for m in mods_tr.values()])
        b_mb = np.concatenate([[k] * len(m["t"]) for k, m in mods_tr.items()])
        ub = np.unique(b_mb).tolist()
        ls_mb = LombScargleMultiband(t_mb, y_mb, b_mb, s_mb, nterms_base=1, nterms_band=1)
        p_ls = float(run_gp.PERIOD_GRID[int(np.argmax(ls_mb.power(1.0 / run_gp.PERIOD_GRID)))])

        ef, ew, el = [], [], []
        for mn, m_tr in mods_tr.items():
            sub_te = df_te[df_te["modality"] == mn]
            if len(sub_te) < 5:
                continue
            t_te, y_te = sub_te["t"].to_numpy(dtype=float), sub_te["y"].to_numpy(dtype=float)
            pf = validate_h24.predict_modality_gp(m_tr, t_te, p_full, run_gp.NOISE_GRID_FULL)
            pw = validate_h24.predict_modality_gp(m_tr, t_te, p_white, run_gp.NOISE_GRID_WHITE)
            pls = ls_mb.model(t_te, 1.0 / p_ls)[ub.index(mn)] * m_tr["s0"] + m_tr["y_med"]
            ef.append((y_te - pf) * 1000.0); ew.append((y_te - pw) * 1000.0); el.append((y_te - pls) * 1000.0)
        if not ef:
            continue
        ho_rows.append({
            "name": row["name"],
            "rmse_full_mmag": round(float(np.sqrt(np.mean(np.concatenate(ef) ** 2))), 2),
            "rmse_white_mmag": round(float(np.sqrt(np.mean(np.concatenate(ew) ** 2))), 2),
            "rmse_ls_mmag": round(float(np.sqrt(np.mean(np.concatenate(el) ** 2))), 2),
        })
    ho_df = pd.DataFrame(ho_rows)
    ho_df.to_csv(TAB_OUT / "h24_holdout_sigma2_030.csv", index=False)
    g, w, l = ho_df["rmse_full_mmag"].to_numpy(), ho_df["rmse_white_mmag"].to_numpy(), ho_df["rmse_ls_mmag"].to_numpy()
    print(f"\n=== 70/30 Holdout (sigma2=0.30, N={len(ho_df)}) ===")
    print(f"  Medians: Full={np.median(g):.2f}, White={np.median(w):.2f}, LS={np.median(l):.2f} mmag")
    print(f"  Means:   Full={np.mean(g):.2f}, White={np.mean(w):.2f}, LS={np.mean(l):.2f} mmag")
    for lbl, b in [("White GP", w), ("Multiband LS", l)]:
        d = g - b
        st, pv = stats.wilcoxon(d)
        print(f"  vs {lbl:12s}: win={(d<0).sum()}/{len(d)} ({100*(d<0).mean():.1f}%), med_diff={np.median(d):+.3f}, mean_diff={np.mean(d):+.3f}, p={pv:.3e}")


def rerun_tier_c():
    man = pd.read_csv(ROOT / "tier_c_rm09_manifest.csv")
    rows = [r for _, row in man.iterrows() if (r := run_gp.run_star(row))]
    df = pd.DataFrame(rows)
    df.to_csv(TAB_OUT / "tier_c_summary_sigma2_030.csv", index=False)
    strong = df[df["max_ln_bf"] >= 25.0].sort_values("max_ln_bf", ascending=False)
    print(f"\n=== Tier C (sigma2=0.30, N={len(df)}) | max_ln_bf >= 25: {len(strong)} ===")
    print(strong[["name", "p_gp_map", "p_min_05", "max_ln_bf", "dphi_deg"]].to_string(index=False))


if __name__ == "__main__":
    t0 = time.perf_counter()
    rerun_tier_a()
    rerun_tier_b_and_holdout()
    rerun_tier_c()
    print(f"\nAll observational reruns under sigma2=0.30 finished in {time.perf_counter()-t0:.1f}s")
