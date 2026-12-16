"""
run_gp.py
Vectorized FP64 PyTorch Shared-Frequency Multi-Output Chromatic GP.
Computes:
  - Exact noise-marginalized ln B_10(P) (Full GP, Phot-only, White-noise)
  - Integrated P vs. P/2 log-Bayes factor (Delta ln Z_{P, P/2})
  - Incomplete-cycle posterior lower bound P_min (5th percentile)
  - Chromatic phase shift Delta phi_{g,r} (or BP,RP) with circular uncertainty
  - Single-band LS, Multiband LS, and Positive Co-Phased (Ablation b) baselines
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from astropy.timeseries import LombScargle, LombScargleMultiband

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64

# Log-spaced period grid: 20 d to 15,000 d
N_PERIODS = 4500
PERIOD_GRID = np.geomspace(20.0, 15000.0, N_PERIODS)
OMEGA_GRID = torch.tensor(2.0 * np.pi / PERIOD_GRID, dtype=DTYPE, device=DEVICE)

# Discrete prior grid over standardized red-noise (rho = sigma_red / s0, tau in days)
NOISE_GRID_FULL = [
    (rho, tau)
    for rho in (0.05, 0.30, 0.75)
    for tau in (15.0, 75.0, 300.0, 1200.0)
]
NOISE_GRID_WHITE = [(1e-6, 100.0)]  # Ablation (c): white noise only


def standardize_modality(df_m: pd.DataFrame) -> dict:
    """Robust scale-invariant standardization; inverse-variance bins if N > 1500."""
    df_m = df_m.sort_values("t").copy()
    t = df_m["t"].to_numpy(dtype=np.float64)
    y = df_m["y"].to_numpy(dtype=np.float64)
    sig = df_m["sigma"].to_numpy(dtype=np.float64)

    if len(t) > 1500:
        bins = np.floor(t * 2.0) / 2.0  # 0.5-day bins
        w = 1.0 / np.maximum(sig, 1e-4) ** 2
        g = pd.DataFrame({"b": bins, "wy": w * y, "w": w}).groupby("b", as_index=False).sum()
        t = g["b"].to_numpy()
        y = (g["wy"] / g["w"]).to_numpy()
        sig = (1.0 / np.sqrt(g["w"])).to_numpy()

    y_med = np.median(y)
    mad = 1.4826 * np.median(np.abs(y - y_med))
    s0 = max(mad, float(np.median(sig)), 1e-4)
    t0 = float(np.median(t))

    return {
        "modality": str(df_m["modality"].iloc[0]),
        "kind": str(df_m["kind"].iloc[0]),
        "t": t,
        "t_centered": t - t0,
        "t0": t0,
        "y_med": float(y_med),
        "s0": float(s0),
        "y_std": (y - y_med) / s0,
        "sig_std": np.clip(sig / s0, 0.02, 10.0),
    }


def harmonic_prior_spec(kind: str) -> tuple[int, list[float]]:
    """Returns (K_m, prior_stds) for [mu, cos1, sin1, cos2, sin2]."""
    if kind == "Bz":
        return 2, [5.0, 1.5, 1.5, 0.30, 0.30]  # Dipolar-dominant Bz breaks P/2
    elif kind == "Bmod":
        return 2, [5.0, 1.5, 1.5, 0.75, 0.75]  # Unsigned <B> can double-wave
    else:
        return 2, [5.0, 1.5, 1.5, 0.85, 0.85]  # Photometry


@torch.no_grad()
def eval_modality_log_bf(
    mod: dict,
    omegas: torch.Tensor,
    noise_grid: list[tuple[float, float]],
    jitter: float = 0.10,
    chunk_size: int = 512,
) -> np.ndarray:
    """Computes exact noise-marginalized ln B_10(omega) for one modality on GPU."""
    t = torch.tensor(mod["t_centered"], dtype=DTYPE, device=DEVICE)
    y = torch.tensor(mod["y_std"], dtype=DTYPE, device=DEVICE)
    sig = torch.tensor(mod["sig_std"], dtype=DTYPE, device=DEVICE)
    N = t.shape[0]
    K, prior_stds = harmonic_prior_spec(mod["kind"])

    lam_diag = torch.tensor([s ** 2 for s in prior_stds], dtype=DTYPE, device=DEVICE)
    lam_inv = torch.diag(1.0 / lam_diag)
    logdet_lam = torch.sum(torch.log(lam_diag))

    lam_null_inv = 1.0 / (prior_stds[0] ** 2)
    logdet_lam_null = np.log(prior_stds[0] ** 2)

    dt = torch.abs(t[:, None] - t[None, :])
    diag_var = sig ** 2 + jitter ** 2
    eye_N = torch.eye(N, dtype=DTYPE, device=DEVICE)
    ones = torch.ones((N, 1), dtype=DTYPE, device=DEVICE)

    G = len(noise_grid)
    n_w = omegas.shape[0]
    log_ev_1 = torch.empty((G, n_w), dtype=DTYPE, device=DEVICE)
    log_ev_0 = torch.empty((G,), dtype=DTYPE, device=DEVICE)

    for g_idx, (rho, tau) in enumerate(noise_grid):
        K_mat = (rho ** 2) * torch.exp(-dt / tau) + torch.diag(diag_var)
        L = torch.linalg.cholesky(K_mat)
        L_inv = torch.linalg.solve_triangular(L, eye_N, upper=False)
        logdet_K = 2.0 * torch.sum(torch.log(torch.diag(L)))
        z = L_inv @ y
        base_ll = -0.5 * (torch.dot(z, z) + logdet_K + N * np.log(2.0 * np.pi))

        # Exact marginalized null model (constant mu + red noise)
        u0 = L_inv @ ones
        a0 = lam_null_inv + torch.sum(u0 * u0)
        w0 = torch.sum(u0[:, 0] * z)
        log_ev_0[g_idx] = base_ll + 0.5 * ((w0 * w0) / a0 - torch.log(a0) - logdet_lam_null)

        # Evaluate frequencies in chunks
        for start in range(0, n_w, chunk_size):
            end = min(start + chunk_size, n_w)
            w_chunk = omegas[start:end]
            phase = w_chunk[:, None] * t[None, :]

            cols = [torch.ones_like(phase)]
            for k in range(1, K + 1):
                cols.append(torch.cos(k * phase))
                cols.append(torch.sin(k * phase))
            Phi = torch.stack(cols, dim=-1)  # [B, N, D]

            U = torch.einsum("ij,bjd->bid", L_inv, Phi)
            A = lam_inv[None, :, :] + torch.einsum("bni,bnj->bij", U, U)
            w_vec = torch.einsum("bnd,n->bd", U, z)

            L_A = torch.linalg.cholesky(A)
            sol = torch.cholesky_solve(w_vec.unsqueeze(-1), L_A).squeeze(-1)
            quad = torch.sum(w_vec * sol, dim=-1)
            logdet_A = 2.0 * torch.sum(torch.log(torch.diagonal(L_A, dim1=-2, dim2=-1)), dim=-1)
            log_ev_1[g_idx, start:end] = base_ll + 0.5 * (quad - logdet_A - logdet_lam)

    ln_p1 = torch.logsumexp(log_ev_1, dim=0) - np.log(G)
    ln_p0 = torch.logsumexp(log_ev_0, dim=0) - np.log(G)
    return (ln_p1 - ln_p0).cpu().numpy()


@torch.no_grad()
def fit_posterior_phase(
    mod: dict,
    period: float,
    noise_grid: list[tuple[float, float]],
    jitter: float = 0.10,
    n_draws: int = 2000,
) -> np.ndarray:
    """Draws posterior samples of fundamental phase phi_1 referenced to JD 2450000."""
    t = torch.tensor(mod["t_centered"], dtype=DTYPE, device=DEVICE)
    y = torch.tensor(mod["y_std"], dtype=DTYPE, device=DEVICE)
    sig = torch.tensor(mod["sig_std"], dtype=DTYPE, device=DEVICE)
    omega = 2.0 * np.pi / period
    K, prior_stds = harmonic_prior_spec(mod["kind"])
    lam_inv = torch.diag(torch.tensor([1.0 / (s ** 2) for s in prior_stds], dtype=DTYPE, device=DEVICE))

    cols = [torch.ones_like(t)]
    for k in range(1, K + 1):
        cols.extend([torch.cos(k * omega * t), torch.sin(k * omega * t)])
    Phi = torch.stack(cols, dim=-1)
    dt = torch.abs(t[:, None] - t[None, :])
    diag_var = sig ** 2 + jitter ** 2

    best_ev = -np.inf
    best_mean, best_cov = None, None
    for rho, tau in noise_grid:
        K_mat = (rho ** 2) * torch.exp(-dt / tau) + torch.diag(diag_var)
        L = torch.linalg.cholesky(K_mat)
        U = torch.linalg.solve_triangular(L, Phi, upper=False)
        z = torch.linalg.solve_triangular(L, y.unsqueeze(-1), upper=False).squeeze(-1)
        A = lam_inv + U.T @ U
        w_vec = U.T @ z
        L_A = torch.linalg.cholesky(A)
        beta_mean = torch.cholesky_solve(w_vec.unsqueeze(-1), L_A).squeeze(-1)
        ev = -0.5 * (torch.dot(z, z) + 2.0 * torch.sum(torch.log(torch.diag(L)))) + 0.5 * (
            torch.dot(w_vec, beta_mean) - 2.0 * torch.sum(torch.log(torch.diag(L_A)))
        )
        if float(ev) > best_ev:
            best_ev = float(ev)
            best_mean = beta_mean.cpu().numpy()
            best_cov = torch.cholesky_inverse(L_A).cpu().numpy()

    rng = np.random.default_rng(42)
    draws = rng.multivariate_normal(best_mean, best_cov, size=n_draws)
    phi1 = np.arctan2(draws[:, 2], draws[:, 1]) + omega * mod["t0"]
    return (phi1 + np.pi) % (2 * np.pi) - np.pi


def eval_positive_cophased_ablation(mods_phot: list[dict], period_grid: np.ndarray) -> np.ndarray:
    """Ablation (b): Positive-only co-phased photometric coupling (fails on anti-phase g/r)."""
    if not mods_phot:
        return np.zeros_like(period_grid)
    t_all = np.concatenate([m["t"] for m in mods_phot])
    y_all = np.concatenate([m["y_std"] for m in mods_phot])
    s_all = np.concatenate([m["sig_std"] for m in mods_phot])
    return LombScargle(t_all, y_all, s_all, nterms=2).power(1.0 / period_grid)


def integrate_window_evidence(log_bf: np.ndarray, periods: np.ndarray, p_center: float, frac: float = 0.08) -> float:
    mask = (periods >= p_center * (1.0 - frac)) & (periods <= p_center * (1.0 + frac))
    if not np.any(mask):
        return -np.inf
    ln_p = np.log(periods[mask])
    vals = log_bf[mask]
    m = np.max(vals)
    dlnp = np.gradient(ln_p)
    return float(m + np.log(np.sum(np.exp(vals - m) * dlnp)))


def run_star(row: pd.Series) -> dict:
    name = row["name"]
    df = pd.read_parquet(row["file"])
    if df.empty:
        print(f"[SKIP] {name}: empty data")
        return {}

    mods = [standardize_modality(grp) for _, grp in df.groupby("modality") if len(grp) >= 4]
    t_span = float(df["t"].max() - df["t"].min())

    ln_bf_full = np.zeros(N_PERIODS)
    ln_bf_phot = np.zeros(N_PERIODS)
    ln_bf_white = np.zeros(N_PERIODS)

    t_start = time.perf_counter()
    for m in mods:
        bf_m = eval_modality_log_bf(m, OMEGA_GRID, NOISE_GRID_FULL)
        bf_w = eval_modality_log_bf(m, OMEGA_GRID, NOISE_GRID_WHITE)
        ln_bf_full += bf_m
        ln_bf_white += bf_w
        if m["kind"] == "phot":
            ln_bf_phot += bf_m
    elapsed = time.perf_counter() - t_start

    # Posterior under log-uniform prior on P in [20, 15000] d
    log_post = ln_bf_full - np.max(ln_bf_full)
    dlnp = np.gradient(np.log(PERIOD_GRID))
    w_post = np.exp(log_post) * dlnp
    w_post /= np.sum(w_post)
    cdf = np.cumsum(w_post)

    idx_map = int(np.argmax(ln_bf_full))
    p_map = float(PERIOD_GRID[idx_map])
    p_min_05 = float(PERIOD_GRID[np.searchsorted(cdf, 0.05)])
    p_med = float(PERIOD_GRID[np.searchsorted(cdf, 0.50)])
    p_max_95 = float(PERIOD_GRID[np.searchsorted(cdf, 0.95)])

    ln_z_p = integrate_window_evidence(ln_bf_full, PERIOD_GRID, p_map)
    ln_z_half = integrate_window_evidence(ln_bf_full, PERIOD_GRID, p_map / 2.0)
    delta_lnz_p_half = ln_z_p - ln_z_half

    p_phot_map = float(PERIOD_GRID[int(np.argmax(ln_bf_phot))]) if np.any(ln_bf_phot != 0) else np.nan
    p_white_map = float(PERIOD_GRID[int(np.argmax(ln_bf_white))])

    # Baselines: Single-band LS, Multiband LS, Positive Co-Phased Ablation (b)
    phot_mods = [m for m in mods if m["kind"] == "phot"]
    if phot_mods:
        main_m = max(phot_mods, key=lambda x: len(x["t"]))
        ls_single = LombScargle(main_m["t"], main_m["y_std"], main_m["sig_std"], nterms=1).power(1.0 / PERIOD_GRID)
        p_ls_single = float(PERIOD_GRID[int(np.argmax(ls_single))])

        if len(phot_mods) >= 2:
            t_mb = np.concatenate([m["t"] for m in phot_mods])
            y_mb = np.concatenate([m["y_std"] for m in phot_mods])
            s_mb = np.concatenate([m["sig_std"] for m in phot_mods])
            b_mb = np.concatenate([[m["modality"]] * len(m["t"]) for m in phot_mods])
            ls_mb = LombScargleMultiband(t_mb, y_mb, b_mb, s_mb, nterms_base=1, nterms_band=1).power(1.0 / PERIOD_GRID)
            p_ls_multi = float(PERIOD_GRID[int(np.argmax(ls_mb))])
        else:
            ls_mb, p_ls_multi = ls_single, p_ls_single

        ls_pos_cophased = eval_positive_cophased_ablation(phot_mods, PERIOD_GRID)
        p_pos_cophased = float(PERIOD_GRID[int(np.argmax(ls_pos_cophased))])
    else:
        ls_single = ls_mb = ls_pos_cophased = np.zeros(N_PERIODS)
        p_ls_single = p_ls_multi = p_pos_cophased = np.nan

    # Chromatic phase shift Delta phi (ZTF g vs r, or Gaia BP vs RP)
    phi_by_mod = {m["modality"]: fit_posterior_phase(m, p_map, NOISE_GRID_FULL) for m in mods}
    delta_phi_deg, delta_phi_err = np.nan, np.nan
    for b_blue, b_red in [("ZTF_zg", "ZTF_zr"), ("Gaia_BP", "Gaia_RP"), ("ASASSN_g", "ASASSN_V")]:
        if b_blue in phi_by_mod and b_red in phi_by_mod:
            diff = phi_by_mod[b_red] - phi_by_mod[b_blue]
            diff = (diff + np.pi) % (2 * np.pi) - np.pi
            c_mean = np.arctan2(np.mean(np.sin(diff)), np.mean(np.cos(diff)))
            R = np.hypot(np.mean(np.sin(diff)), np.mean(np.cos(diff)))
            c_std = np.sqrt(max(0.0, -2.0 * np.log(max(R, 1e-12))))
            delta_phi_deg = float(np.degrees(c_mean))
            delta_phi_err = float(np.degrees(c_std))
            break

    np.savez_compressed(
        RES_DIR / f"{name.replace(' ', '_')}_gp.npz",
        periods=PERIOD_GRID,
        ln_bf_full=ln_bf_full,
        ln_bf_phot=ln_bf_phot,
        ln_bf_white=ln_bf_white,
        w_post=w_post,
        ls_single=ls_single,
        ls_mb=ls_mb,
        ls_pos_cophased=ls_pos_cophased,
    )

    summary = {
        "name": name,
        "tier": row["tier"],
        "p_lit": float(row["p_lit"]),
        "t_span_d": round(t_span, 1),
        "n_mod": len(mods),
        "p_gp_map": round(p_map, 2),
        "p_min_05": round(p_min_05, 2),
        "p_med": round(p_med, 2),
        "p_max_95": round(p_max_95, 2),
        "max_ln_bf": round(float(ln_bf_full[idx_map]), 2),
        "d_lnz_p2": round(delta_lnz_p_half, 2),
        "p_phot": round(p_phot_map, 2) if np.isfinite(p_phot_map) else np.nan,
        "p_white": round(p_white_map, 2),
        "p_pos_ab": round(p_pos_cophased, 2) if np.isfinite(p_pos_cophased) else np.nan,
        "p_ls_1": round(p_ls_single, 2) if np.isfinite(p_ls_single) else np.nan,
        "p_ls_mb": round(p_ls_multi, 2) if np.isfinite(p_ls_multi) else np.nan,
        "dphi_deg": round(delta_phi_deg, 1) if np.isfinite(delta_phi_deg) else np.nan,
        "dphi_err": round(delta_phi_err, 1) if np.isfinite(delta_phi_err) else np.nan,
        "gpu_sec": round(elapsed, 2),
    }
    print(
        f"[{row['tier']}] {name:32s} | Lit={summary['p_lit']:7.1f} | "
        f"GP={summary['p_gp_map']:7.1f} (lnB={summary['max_ln_bf']:6.1f}, dZ={summary['d_lnz_p2']:+6.1f}) | "
        f"LS_mb={summary['p_ls_mb']:7.1f} | Pos={summary['p_pos_ab']:7.1f} | dPhi={summary['dphi_deg']:6.1f} | {elapsed:.2f}s"
    )
    return summary


def main():
    print(f"Running on {DEVICE} ({DTYPE}) | Grid: {N_PERIODS} periods [{PERIOD_GRID[0]:.0f}, {PERIOD_GRID[-1]:.0f}] d")
    manifest = pd.read_csv(ROOT / "pilot_manifest.csv")
    rows = [r for _, row in manifest.iterrows() if (r := run_star(row))]
    out_df = pd.DataFrame(rows)
    out_df.to_csv(RES_DIR / "pilot_summary.csv", index=False)
    print("\n=== Pilot Summary ===")
    cols = ["name", "tier", "p_lit", "p_gp_map", "p_min_05", "max_ln_bf", "d_lnz_p2", "p_white", "p_pos_ab", "p_ls_mb", "dphi_deg", "gpu_sec"]
    print(out_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
