"""
run_targeted_corrections.py
Targeted Corrections 1 & 2:
  1. Deliberately misspecified synthetic waveforms (skewed 3-harmonic spot + sawtooth/eclipse-dip)
     on 20 additional ZTF observation schedules (indices 10..29, seed=6006, N=40) comparing
     GP (sigma2=0.30) vs GP (sigma2=0.85) vs LS_mb (nterms=1).
  2. Ridge-regularized nterms=2 Multiband LS baseline:
     - Select lambda_ridge in {0.1, 1.0, 5.0, 20.0, 100.0} on calibration split (seed=1001) ONLY.
     - Evaluate on independent evaluation split (seed=2002) against GP (sigma2=0.30),
       GP (sigma2=0.85), LS_mb (nterms=1), and unregularized LS_mb (nterms=2).
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from astropy.timeseries import LombScargleMultiband

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "publication_revision" / "experiments" / "synthetic_injection_recovery"))

import run_gp
from run_synthetic_suite import load_ztf_templates, sample_matern12_noise

OUT_DIR = ROOT / "publication_revision" / "experiments" / "synthetic_injection_recovery"
DEV = run_gp.DEVICE
DTYPE = run_gp.DTYPE


@torch.no_grad()
def eval_ridge_ls_mb_gpu(mods: list[dict], lam_ridge: float) -> float:
    """Batched FP64 GPU ridge-regularized nterms=2 Multiband Lomb-Scargle."""
    t_list, y_list, s_list, b_list = [], [], [], []
    for idx, m in enumerate(mods):
        t_list.append(m["t"])
        y_list.append(m["y_std"])
        s_list.append(m["sig_std"])
        b_list.append(np.full(len(m["t"]), idx, dtype=np.int64))
    t = torch.tensor(np.concatenate(t_list), dtype=DTYPE, device=DEV)
    y = torch.tensor(np.concatenate(y_list), dtype=DTYPE, device=DEV)
    s = torch.tensor(np.concatenate(s_list), dtype=DTYPE, device=DEV)
    b = torch.tensor(np.concatenate(b_list), dtype=torch.long, device=DEV)
    w_inv = 1.0 / (s ** 2)
    t = t - torch.median(t)

    n_bands = len(mods)
    D = n_bands * 5  # per-band [1, cos1, sin1, cos2, sin2]
    R_diag = torch.zeros(D, dtype=DTYPE, device=DEV)
    for bi in range(n_bands):
        # Penalize harmonic coefficients (leave intercepts unpenalized)
        R_diag[bi * 5 + 1 : bi * 5 + 5] = lam_ridge
    R = torch.diag(R_diag)

    omegas = run_gp.OMEGA_GRID
    n_w = omegas.shape[0]
    scores = torch.empty(n_w, dtype=DTYPE, device=DEV)
    band_masks = [(b == bi).to(DTYPE) for bi in range(n_bands)]

    chunk = 512
    for start in range(0, n_w, chunk):
        end = min(start + chunk, n_w)
        wc = omegas[start:end]
        ph = wc[:, None] * t[None, :]
        c1, s1 = torch.cos(ph), torch.sin(ph)
        c2, s2 = torch.cos(2.0 * ph), torch.sin(2.0 * ph)
        ones = torch.ones_like(ph)

        cols = []
        for bi in range(n_bands):
            bm = band_masks[bi][None, :]
            cols.extend([ones * bm, c1 * bm, s1 * bm, c2 * bm, s2 * bm])
        X = torch.stack(cols, dim=-1)  # [B, N, D]
        Xw = X * w_inv[None, :, None]
        XtWX = torch.einsum("bni,bnj->bij", Xw, X) + R[None, :, :]
        XtWy = torch.einsum("bni,n->bi", Xw, y)
        sol = torch.linalg.solve(XtWX, XtWy.unsqueeze(-1)).squeeze(-1)
        scores[start:end] = torch.sum(XtWy * sol, dim=-1)

    return float(run_gp.PERIOD_GRID[int(torch.argmax(scores).item())])


def reconstruct_split_signals(seed: int, n_single: int, n_double: int):
    rng = np.random.default_rng(seed)
    templates = load_ztf_templates(10)
    from run_synthetic_suite import make_synthetic_df
    out = []
    for i in range(n_single + n_double):
        is_double = (i >= n_single)
        tmpl = templates[i % len(templates)]
        p_true = float(np.exp(rng.uniform(np.log(40.0), np.log(600.0))))
        is_anti = (i % 2 == 1)
        amp1 = float(rng.uniform(0.015, 0.055))
        amp2 = float(amp1 * rng.uniform(0.45, 1.10)) if is_double else 0.0
        dphi_true = (float((180.0 if is_anti else 0.0) + rng.normal(0.0, 10.0)) + 180.0) % 360.0 - 180.0
        rho_mag = float(rng.choice([0.0, 0.008, 0.015]))
        tau = float(rng.choice([30.0, 150.0, 500.0]))
        df_syn = make_synthetic_df(rng, tmpl, p_true, amp1, amp2, dphi_true, rho_mag, tau)
        out.append((i, "double" if is_double else "single", p_true, df_syn))
    return out


def run_ridge_ls_study():
    cal_sigs = reconstruct_split_signals(1001, 25, 25)
    lams = [0.1, 1.0, 5.0, 20.0, 100.0]
    print("=== Correction 2: Ridge-Regularized LS_mb (nterms=2) Calibration (seed=1001) ===")
    best_lam, best_score = None, -1.0
    for lam in lams:
        hits_sw, hits_dw = 0, 0
        for _, kind, p_true, df_s in cal_sigs:
            mods = [run_gp.standardize_modality(grp) for _, grp in df_s.groupby("modality")]
            p_est = eval_ridge_ls_mb_gpu(mods, lam)
            ok = abs(p_est - p_true) / p_true <= 0.10
            if kind == "single":
                hits_sw += int(ok)
            else:
                hits_dw += int(ok)
        tot = (hits_sw + hits_dw) / len(cal_sigs) * 100.0
        print(f"  lambda={lam:5.1f} | SW={hits_sw}/25 ({100*hits_sw/25:5.1f}%) | DW={hits_dw}/25 ({100*hits_dw/25:5.1f}%) | Overall={tot:5.1f}%")
        if tot > best_score:
            best_score, best_lam = tot, lam

    print(f"Selected lambda_ridge={best_lam} on calibration split -> evaluating on seed=2002...")
    eval_sigs = reconstruct_split_signals(2002, 30, 30)
    ev_rows = []
    for sim_id, kind, p_true, df_s in eval_sigs:
        mods = [run_gp.standardize_modality(grp) for _, grp in df_s.groupby("modality")]
        p_ridge = eval_ridge_ls_mb_gpu(mods, best_lam)
        ev_rows.append({"sim_id": sim_id, "kind": kind, "p_true": p_true, "p_ridge_ls2": p_ridge})
    ev_df = pd.DataFrame(ev_rows)
    ev_df.to_csv(OUT_DIR / "task1_ridge_ls2_eval.csv", index=False)
    for lbl, sub in [("Single-Wave", ev_df[ev_df.kind=="single"]), ("Double-Wave", ev_df[ev_df.kind=="double"]), ("Overall", ev_df)]:
        k = int(((np.abs(sub["p_ridge_ls2"] - sub["p_true"]) / sub["p_true"]) <= 0.10).sum())
        k2 = int(((np.abs(sub["p_ridge_ls2"] - 2*sub["p_true"]) / (2*sub["p_true"])) <= 0.10).sum())
        print(f"  Eval {lbl:12s}: @P={k}/{len(sub)} ({100*k/len(sub):5.1f}%) | @2P={k2}")


def run_misspecified_experiment():
    # Use 20 ADDITIONAL ZTF schedules (indices 10..29)
    files = sorted((ROOT / "data_tier_b_h24").glob("*.parquet"))[10:30]
    templates = []
    for f in files:
        df = pd.read_parquet(f)
        sub = {}
        for band in ["ZTF_zg", "ZTF_zr"]:
            g = df[df["modality"] == band].sort_values("t")
            if len(g) >= 100:
                sub[band] = (g["t"].to_numpy(dtype=float), g["sigma"].to_numpy(dtype=float))
        if len(sub) == 2:
            templates.append(sub)

    rng = np.random.default_rng(6006)
    rows = []
    for i in range(40):
        tmpl = templates[i % len(templates)]
        p_true = float(np.exp(rng.uniform(np.log(45.0), np.log(500.0))))
        wf_type = "skewed_k3" if i < 20 else "spot_dip_double"
        amp = float(rng.uniform(0.025, 0.060))
        dphi_deg = float(rng.choice([0.0, 180.0]))
        phi0 = rng.uniform(-np.pi, np.pi)
        frames = []
        for bi, (band, (t, sig)) in enumerate(tmpl.items()):
            ph = 2.0 * np.pi * t / p_true + phi0 + (np.radians(dphi_deg) if bi == 1 else 0.0)
            if wf_type == "skewed_k3":
                # Deliberately misspecified: 3-harmonic asymmetric sawtooth-like waveform
                sig_y = amp * (0.75 * np.cos(ph) + 0.35 * np.sin(2*ph + 0.6) + 0.25 * np.cos(3*ph - 0.4))
            else:
                # Deliberately misspecified: narrow Gaussian spot + asymmetric secondary dip
                d1 = ((ph % (2*np.pi)) - np.pi) / 0.55
                d2 = (((ph - 2.6) % (2*np.pi)) - np.pi) / 0.45
                sig_y = amp * (np.exp(-0.5 * d1**2) + 0.65 * np.exp(-0.5 * d2**2))
            red = sample_matern12_noise(rng, t, 0.010, 150.0)
            white = sig * rng.standard_normal(len(t))
            frames.append(pd.DataFrame({"t": t, "y": 14.5 + sig_y + red + white, "sigma": sig, "modality": band, "kind": "phot"}))
        df_syn = pd.concat(frames, ignore_index=True)

        mods = [run_gp.standardize_modality(grp) for _, grp in df_syn.groupby("modality")]
        # LS_mb (nterms=1)
        t_mb = np.concatenate([m["t"] for m in mods])
        y_mb = np.concatenate([m["y_std"] for m in mods])
        s_mb = np.concatenate([m["sig_std"] for m in mods])
        b_mb = np.concatenate([[m["modality"]] * len(m["t"]) for m in mods])
        p_ls1 = float(run_gp.PERIOD_GRID[int(np.argmax(LombScargleMultiband(t_mb, y_mb, b_mb, s_mb, nterms_base=1, nterms_band=1).power(1.0/run_gp.PERIOD_GRID)))])

        res_dict = {"sim_id": i, "wf_type": wf_type, "p_true": p_true, "p_ls1": p_ls1}
        for s2 in (0.30, 0.85):
            def spec_fn(kind, s2_val=s2):
                if kind == "phot": return 2, [5.0, 1.5, 1.5, s2_val, s2_val]
                return 2, [5.0, 1.5, 1.5, 0.30, 0.30]
            run_gp.harmonic_prior_spec = spec_fn
            ln_bf = np.zeros(len(run_gp.PERIOD_GRID))
            for m in mods:
                ln_bf += run_gp.eval_modality_log_bf(m, run_gp.OMEGA_GRID, run_gp.NOISE_GRID_FULL)
            res_dict[f"p_gp_{s2}"] = float(run_gp.PERIOD_GRID[int(np.argmax(ln_bf))])
        rows.append(res_dict)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "task1_misspecified_waveforms.csv", index=False)
    print("\n=== Correction 1: Misspecified Waveforms on 20 New ZTF Schedules (seed=6006, N=40) ===")
    for lbl, sub in [("Skewed K=3 (N=20)", df_out[df_out.wf_type=="skewed_k3"]),
                     ("Spot-Dip Double (N=20)", df_out[df_out.wf_type=="spot_dip_double"]),
                     ("All Misspecified (N=40)", df_out)]:
        g30 = ((np.abs(sub["p_gp_0.3"] - sub["p_true"]) / sub["p_true"]) <= 0.10).sum()
        g85 = ((np.abs(sub["p_gp_0.85"] - sub["p_true"]) / sub["p_true"]) <= 0.10).sum()
        ls1 = ((np.abs(sub["p_ls1"] - sub["p_true"]) / sub["p_true"]) <= 0.10).sum()
        print(f"  {lbl:25s} | GP(0.30)={g30}/{len(sub)} ({100*g30/len(sub):5.1f}%) | GP(0.85)={g85}/{len(sub)} ({100*g85/len(sub):5.1f}%) | LS1={ls1}/{len(sub)} ({100*ls1/len(sub):5.1f}%)")


if __name__ == "__main__":
    run_ridge_ls_study()
    run_misspecified_experiment()
