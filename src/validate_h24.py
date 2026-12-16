"""
validate_h24.py
Step 6:
  1. Generates publication figure: chromatic phase-shift distribution (Delta phi_{g,r}).
  2. Generates 6-panel phase-folded audit figure for the 6 P/2 -> 2*P_lit candidates.
  3. Runs a 70/30 chronological holdout across all 70 H24 stars comparing out-of-sample
     RMSE (mmag) of Full GP (Matern-1/2) vs. White-Noise GP vs. Multiband Lomb-Scargle.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from astropy.timeseries import LombScargleMultiband
from run_gp import (
    standardize_modality,
    eval_modality_log_bf,
    harmonic_prior_spec,
    OMEGA_GRID,
    PERIOD_GRID,
    NOISE_GRID_FULL,
    NOISE_GRID_WHITE,
    DEVICE,
    DTYPE,
)

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_dphi_distribution(df: pd.DataFrame):
    valid = df[np.isfinite(df["dphi_deg"])].copy()
    dphi = valid["dphi_deg"].to_numpy()
    pos_fail = (np.abs(valid["p_pos_ab"] - valid["p_lit"]) / valid["p_lit"]) > 0.10

    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=200)
    bins = np.linspace(-180, 180, 25)
    ax.hist(dphi, bins=bins, color="#0b3d91", alpha=0.75, edgecolor="white", label=f"All H24 ZTF targets ($N={len(valid)}$)")
    ax.hist(dphi[pos_fail], bins=bins, color="#d62728", alpha=0.80, edgecolor="white", label=f"Positive co-phased Ablation (b) failed ($N={pos_fail.sum()}$)")
    ax.axvline(0, color="black", ls="--", lw=1.0, alpha=0.6)
    ax.axvline(-180, color="#2ca02c", ls=":", lw=1.2)
    ax.axvline(180, color="#2ca02c", ls=":", lw=1.2, label=r"Anti-phase ($\pm 180^\circ$)")
    ax.set_xlabel(r"Chromatic Phase Shift $\Delta\phi_{g,r}$ [degrees]")
    ax.set_ylabel("Number of ssrAp Stars")
    ax.set_title("Bimodal Chromatic Flux Redistribution Across 70 Hümmerich et al. (2024) ssrAp Stars")
    ax.legend(fontsize=8.5, loc="upper center", frameon=True)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    out = FIG_DIR / "h24_dphi_distribution.png"
    plt.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_six_revisions(df: pd.DataFrame, man: pd.DataFrame):
    ratio = df["p_gp_map"] / df["p_lit"]
    revs = df[(ratio > 1.85) & (ratio < 2.15) & (df["d_lnz_p2"] > 10.0)].sort_values("d_lnz_p2", ascending=False)
    man_idx = man.set_index("name")

    n = len(revs)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), dpi=180)
    axes = axes.ravel()

    for ax, (_, row) in zip(axes, revs.iterrows()):
        name = row["name"]
        p_gp = float(row["p_gp_map"])
        p_lit = float(row["p_lit"])
        lc = pd.read_parquet(man_idx.loc[name, "file"])
        t_min = lc["t"].min()

        for mod_name, color in [("ZTF_zg", "#1f77b4"), ("ZTF_zr", "#2ca02c")]:
            grp = lc[lc["modality"] == mod_name]
            if grp.empty:
                continue
            phase = ((grp["t"].to_numpy() - t_min) / p_gp) % 1.0
            y_mmag = (grp["y"].to_numpy() - np.median(grp["y"])) * 1000.0
            ax.errorbar(
                phase, y_mmag, yerr=grp["sigma"].to_numpy() * 1000.0,
                fmt="o", ms=2.2, lw=0.4, alpha=0.6, color=color, label=mod_name
            )
        ax.invert_yaxis()
        flag = " [1-YR CHECK]" if 350.0 <= p_gp <= 380.0 else ""
        ax.set_title(
            f"{name.replace('H24_', '')}{flag}\n"
            f"$P_{{\\rm lit}}={p_lit:.1f}\\to P_{{\\rm GP}}={p_gp:.2f}$ d | "
            f"$\\Delta\\ln\\mathcal{{Z}}={row['d_lnz_p2']:+.1f}$ | $\\Delta\\phi={row['dphi_deg']:.0f}^\\circ$",
            fontsize=8.5, fontweight="bold",
        )
        ax.set_xlabel("Rotational Phase ($P_{\\rm GP}$)")
        ax.set_ylabel(r"$\Delta\mathrm{mag}$ [mmag]")
        ax.legend(fontsize=7, loc="best")
        ax.grid(alpha=0.25)

    for ax in axes[n:]:
        ax.axis("off")

    plt.tight_layout()
    out = FIG_DIR / "h24_revisions_6panel.png"
    plt.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


@torch.no_grad()
def predict_modality_gp(mod_tr: dict, t_te: np.ndarray, period: float, noise_grid: list[tuple[float, float]], jitter: float = 0.10) -> np.ndarray:
    """Predicts standardized y on held-out timestamps t_te using the GP posterior at period."""
    t_tr = torch.tensor(mod_tr["t_centered"], dtype=DTYPE, device=DEVICE)
    y_tr = torch.tensor(mod_tr["y_std"], dtype=DTYPE, device=DEVICE)
    s_tr = torch.tensor(mod_tr["sig_std"], dtype=DTYPE, device=DEVICE)
    t_te_c = torch.tensor(t_te - mod_tr["t0"], dtype=DTYPE, device=DEVICE)

    omega = 2.0 * np.pi / period
    K, prior_stds = harmonic_prior_spec(mod_tr["kind"])
    lam_inv = torch.diag(torch.tensor([1.0 / (s ** 2) for s in prior_stds], dtype=DTYPE, device=DEVICE))

    def build_phi(tv):
        cols = [torch.ones_like(tv)]
        for k in range(1, K + 1):
            cols.extend([torch.cos(k * omega * tv), torch.sin(k * omega * tv)])
        return torch.stack(cols, dim=-1)

    Phi_tr = build_phi(t_tr)
    Phi_te = build_phi(t_te_c)
    dt_tr = torch.abs(t_tr[:, None] - t_tr[None, :])
    diag_var = s_tr ** 2 + jitter ** 2

    best_ev = -np.inf
    best_pred = None
    for rho, tau in noise_grid:
        K_mat = (rho ** 2) * torch.exp(-dt_tr / tau) + torch.diag(diag_var)
        L = torch.linalg.cholesky(K_mat)
        U = torch.linalg.solve_triangular(L, Phi_tr, upper=False)
        z = torch.linalg.solve_triangular(L, y_tr.unsqueeze(-1), upper=False).squeeze(-1)
        A = lam_inv + U.T @ U
        w_vec = U.T @ z
        L_A = torch.linalg.cholesky(A)
        beta = torch.cholesky_solve(w_vec.unsqueeze(-1), L_A).squeeze(-1)
        ev = -0.5 * (torch.dot(z, z) + 2.0 * torch.sum(torch.log(torch.diag(L)))) + 0.5 * (
            torch.dot(w_vec, beta) - 2.0 * torch.sum(torch.log(torch.diag(L_A)))
        )
        if float(ev) > best_ev:
            best_ev = float(ev)
            # Periodic mean + conditional Matern-1/2 red-noise extrapolation
            resid = y_tr - Phi_tr @ beta
            alpha = torch.cholesky_solve(resid.unsqueeze(-1), L).squeeze(-1)
            dt_cross = torch.abs(t_te_c[:, None] - t_tr[None, :])
            K_cross = (rho ** 2) * torch.exp(-dt_cross / tau)
            best_pred = (Phi_te @ beta + K_cross @ alpha).cpu().numpy()

    return best_pred * mod_tr["s0"] + mod_tr["y_med"]


def run_chronological_holdout(man: pd.DataFrame):
    rows = []
    for idx, row in man.iterrows():
        name = row["name"]
        df = pd.read_parquet(row["file"]).sort_values("t")
        t_cut = np.quantile(df["t"], 0.70)
        df_tr = df[df["t"] <= t_cut]
        df_te = df[df["t"] > t_cut]

        mods_tr = {}
        for mod_name, grp in df_tr.groupby("modality"):
            if len(grp) >= 15:
                mods_tr[mod_name] = standardize_modality(grp)
        if not mods_tr:
            continue

        # 1. Fit periods purely on the 70% training split
        bf_full = np.zeros(len(PERIOD_GRID))
        bf_white = np.zeros(len(PERIOD_GRID))
        for m in mods_tr.values():
            bf_full += eval_modality_log_bf(m, OMEGA_GRID, NOISE_GRID_FULL)
            bf_white += eval_modality_log_bf(m, OMEGA_GRID, NOISE_GRID_WHITE)

        p_tr_full = float(PERIOD_GRID[int(np.argmax(bf_full))])
        p_tr_white = float(PERIOD_GRID[int(np.argmax(bf_white))])

        # Multiband LS on 70% training split
        t_mb = np.concatenate([m["t"] for m in mods_tr.values()])
        y_mb = np.concatenate([m["y_std"] for m in mods_tr.values()])
        s_mb = np.concatenate([m["sig_std"] for m in mods_tr.values()])
        b_mb = np.concatenate([[k] * len(m["t"]) for k, m in mods_tr.items()])
        unique_bands = np.unique(b_mb).tolist()
        ls_mb = LombScargleMultiband(t_mb, y_mb, b_mb, s_mb, nterms_base=1, nterms_band=1)
        p_tr_ls = float(PERIOD_GRID[int(np.argmax(ls_mb.power(1.0 / PERIOD_GRID)))])

        # 2. Evaluate out-of-sample RMSE (mmag) on the held-out 30% split
        err_full, err_white, err_ls = [], [], []
        for mod_name, m_tr in mods_tr.items():
            sub_te = df_te[df_te["modality"] == mod_name]
            if len(sub_te) < 5:
                continue
            t_te = sub_te["t"].to_numpy(dtype=float)
            y_te = sub_te["y"].to_numpy(dtype=float)

            pred_full = predict_modality_gp(m_tr, t_te, p_tr_full, NOISE_GRID_FULL)
            pred_white = predict_modality_gp(m_tr, t_te, p_tr_white, NOISE_GRID_WHITE)
            pred_ls_all = ls_mb.model(t_te, 1.0 / p_tr_ls)
            pred_ls_std = pred_ls_all[unique_bands.index(mod_name)]
            pred_ls = pred_ls_std * m_tr["s0"] + m_tr["y_med"]

            err_full.append((y_te - pred_full) * 1000.0)
            err_white.append((y_te - pred_white) * 1000.0)
            err_ls.append((y_te - pred_ls) * 1000.0)

        if not err_full:
            continue

        rmse_full = float(np.sqrt(np.mean(np.concatenate(err_full) ** 2)))
        rmse_white = float(np.sqrt(np.mean(np.concatenate(err_white) ** 2)))
        rmse_ls = float(np.sqrt(np.mean(np.concatenate(err_ls) ** 2)))

        rows.append({
            "name": name,
            "p_lit": row["p_lit"],
            "p_tr_full": round(p_tr_full, 2),
            "p_tr_white": round(p_tr_white, 2),
            "p_tr_ls": round(p_tr_ls, 2),
            "rmse_full_mmag": round(rmse_full, 2),
            "rmse_white_mmag": round(rmse_white, 2),
            "rmse_ls_mmag": round(rmse_ls, 2),
        })
        if (idx + 1) % 10 == 0 or (idx + 1) == len(man):
            print(f"  Holdout {idx+1}/{len(man)} | {name}: GP={rmse_full:.1f} vs White={rmse_white:.1f} vs LS_mb={rmse_ls:.1f} mmag")

    out_df = pd.DataFrame(rows)
    out_csv = RES_DIR / "h24_holdout_validation.csv"
    out_df.to_csv(out_csv, index=False)

    print(f"\n=== 70/30 Chronological Holdout Summary (N={len(out_df)} stars -> {out_csv.name}) ===")
    print(f"Median OOS RMSE | Full GP: {out_df['rmse_full_mmag'].median():.2f} mmag | White GP: {out_df['rmse_white_mmag'].median():.2f} mmag | Multiband LS: {out_df['rmse_ls_mmag'].median():.2f} mmag")
    print(f"Mean   OOS RMSE | Full GP: {out_df['rmse_full_mmag'].mean():.2f} mmag | White GP: {out_df['rmse_white_mmag'].mean():.2f} mmag | Multiband LS: {out_df['rmse_ls_mmag'].mean():.2f} mmag")
    print(f"Full GP beats White GP:     {(out_df['rmse_full_mmag'] < out_df['rmse_white_mmag']).sum()}/{len(out_df)} ({100*(out_df['rmse_full_mmag'] < out_df['rmse_white_mmag']).mean():.1f}%)")
    print(f"Full GP beats Multiband LS: {(out_df['rmse_full_mmag'] < out_df['rmse_ls_mmag']).sum()}/{len(out_df)} ({100*(out_df['rmse_full_mmag'] < out_df['rmse_ls_mmag']).mean():.1f}%)")


def main():
    df = pd.read_csv(RES_DIR / "tier_b_hummerich_summary.csv")
    man = pd.read_csv(ROOT / "tier_b_h24_manifest.csv")
    plot_dphi_distribution(df)
    plot_six_revisions(df, man)
    run_chronological_holdout(man)


if __name__ == "__main__":
    main()
