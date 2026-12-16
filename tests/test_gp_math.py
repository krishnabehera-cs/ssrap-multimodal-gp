"""
test_gp_math.py
Automated unit and mathematical verification tests for the ssrAp GP pipeline.
Run with: python -m unittest publication_revision/tests/test_gp_math.py -v
"""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from run_gp import (
    standardize_modality,
    harmonic_prior_spec,
    eval_modality_log_bf,
    integrate_window_evidence,
    PERIOD_GRID,
    NOISE_GRID_FULL,
)


class TestGPMath(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12345)
        self.t = np.sort(rng.uniform(0.0, 400.0, size=60))
        self.sig = rng.uniform(0.01, 0.03, size=60)
        self.y = 14.0 + 0.05 * np.cos(2.0 * np.pi * self.t / 85.0) + self.sig * rng.standard_normal(60)
        self.df = pd.DataFrame({
            "t": self.t,
            "y": self.y,
            "sigma": self.sig,
            "modality": "ZTF_zg",
            "kind": "phot",
        })
        self.mod = standardize_modality(self.df)

    def test_1_harmonic_design_matrix_and_priors(self):
        k_bz, p_bz = harmonic_prior_spec("Bz")
        k_ph, p_ph = harmonic_prior_spec("phot")
        self.assertEqual(k_bz, 2)
        self.assertEqual(len(p_bz), 5)
        self.assertLess(p_bz[3], p_ph[3])  # Bz suppresses k=2 more strongly than phot

    def test_2_covariance_positive_definiteness_and_cholesky(self):
        t = self.mod["t_centered"]
        dt = np.abs(t[:, None] - t[None, :])
        for rho, tau in NOISE_GRID_FULL:
            K = (rho ** 2) * np.exp(-dt / tau) + np.diag(self.mod["sig_std"] ** 2 + 0.10 ** 2)
            eigvals = np.linalg.eigvalsh(K)
            self.assertTrue(np.all(eigvals > 0.0), f"Non-PD covariance for rho={rho}, tau={tau}")
            L = np.linalg.cholesky(K)
            self.assertTrue(np.allclose(L @ L.T, K, atol=1e-12))

    def test_3_woodbury_vs_naive_marginal_likelihood(self):
        periods = np.array([42.5, 85.0, 170.0])
        omegas = torch.tensor(2.0 * np.pi / periods, dtype=torch.float64)
        # Force CPU run for naive comparison
        import run_gp
        orig_dev = run_gp.DEVICE
        run_gp.DEVICE = torch.device("cpu")
        try:
            bf_woodbury = eval_modality_log_bf(self.mod, omegas, NOISE_GRID_FULL)
        finally:
            run_gp.DEVICE = orig_dev

        t, y, sig = self.mod["t_centered"], self.mod["y_std"], self.mod["sig_std"]
        N = len(t)
        K_harm, pstds = harmonic_prior_spec(self.mod["kind"])
        Lam = np.diag([s ** 2 for s in pstds])
        dt = np.abs(t[:, None] - t[None, :])

        def naive_ev(Phi, Lam_m, rho, tau):
            K = (rho ** 2) * np.exp(-dt / tau) + np.diag(sig ** 2 + 0.10 ** 2)
            Sigma = K + Phi @ Lam_m @ Phi.T
            _, logdet = np.linalg.slogdet(Sigma)
            return -0.5 * (y @ np.linalg.solve(Sigma, y) + logdet + N * np.log(2.0 * np.pi))

        ev0 = [naive_ev(np.ones((N, 1)), np.array([[pstds[0] ** 2]]), r, tau) for r, tau in NOISE_GRID_FULL]
        ln_p0 = np.logaddexp.reduce(ev0) - np.log(len(NOISE_GRID_FULL))
        bf_naive = []
        for w in 2.0 * np.pi / periods:
            Phi = np.column_stack([np.ones(N), np.cos(w * t), np.sin(w * t), np.cos(2 * w * t), np.sin(2 * w * t)])
            ev1 = [naive_ev(Phi, Lam, r, tau) for r, tau in NOISE_GRID_FULL]
            bf_naive.append(np.logaddexp.reduce(ev1) - np.log(len(NOISE_GRID_FULL)) - ln_p0)
        self.assertTrue(np.allclose(bf_woodbury, np.array(bf_naive), atol=1e-10))

    def test_4_cpu_gpu_agreement(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        import run_gp
        periods = np.array([50.0, 85.0, 170.0])
        run_gp.DEVICE = torch.device("cuda")
        bf_gpu = eval_modality_log_bf(self.mod, torch.tensor(2.0 * np.pi / periods, dtype=torch.float64, device="cuda"), NOISE_GRID_FULL)
        run_gp.DEVICE = torch.device("cpu")
        bf_cpu = eval_modality_log_bf(self.mod, torch.tensor(2.0 * np.pi / periods, dtype=torch.float64, device="cpu"), NOISE_GRID_FULL)
        run_gp.DEVICE = torch.device("cuda")
        self.assertTrue(np.allclose(bf_gpu, bf_cpu, atol=1e-11))

    def test_5_period_grid_integration_and_p_vs_p2(self):
        log_bf = np.exp(-0.5 * ((np.log(PERIOD_GRID) - np.log(100.0)) / 0.02) ** 2) * 20.0
        z_p = integrate_window_evidence(log_bf, PERIOD_GRID, 100.0)
        z_p2 = integrate_window_evidence(log_bf, PERIOD_GRID, 50.0)
        self.assertGreater(z_p - z_p2, 10.0)

    def test_6_synthetic_recovery(self):
        omegas = torch.tensor(2.0 * np.pi / PERIOD_GRID, dtype=torch.float64, device="cuda" if torch.cuda.is_available() else "cpu")
        bf = eval_modality_log_bf(self.mod, omegas, NOISE_GRID_FULL)
        p_est = float(PERIOD_GRID[int(np.argmax(bf))])
        self.assertAlmostEqual(p_est, 85.0, delta=5.0)

    def test_7_train_test_no_leakage(self):
        t_cut = np.quantile(self.df["t"], 0.70)
        df_tr = self.df[self.df["t"] <= t_cut]
        df_te = self.df[self.df["t"] > t_cut]
        self.assertTrue((df_tr["t"].max() <= df_te["t"].min()))
        m_tr = standardize_modality(df_tr)
        self.assertNotAlmostEqual(m_tr["y_med"], self.mod["y_med"], places=6)


if __name__ == "__main__":
    unittest.main()
