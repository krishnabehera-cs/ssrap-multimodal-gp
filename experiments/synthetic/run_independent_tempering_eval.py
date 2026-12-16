"""
run_independent_tempering_eval.py
Final Audit Item 3: Independent evaluation (seed=5005, N=60 resolved + N=60 incomplete)
of the power-posterior tempering alpha=0.50 (selected on seed=4004 calibration split)
and adopted sigma2=0.30.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "publication_revision" / "experiments" / "synthetic_injection_recovery"))

import run_gp
from run_synthetic_suite import load_ztf_templates, make_synthetic_df
from run_task2_calibration import eval_post_variants, wilson_ci

OUT_DIR = ROOT / "publication_revision" / "experiments" / "synthetic_injection_recovery"


def main():
    rng = np.random.default_rng(5005)
    templates = load_ztf_templates(10)
    rows = []
    for regime, n_sim, p_lo, p_hi in [("resolved", 60, 40.0, 600.0), ("incomplete", 60, 3000.0, 12000.0)]:
        for i in range(n_sim):
            tmpl = templates[i % len(templates)]
            p_true = float(np.exp(rng.uniform(np.log(p_lo), np.log(p_hi))))
            is_double = (regime == "resolved" and i % 2 == 1)
            amp1 = float(rng.uniform(0.020, 0.055))
            amp2 = float(amp1 * rng.uniform(0.45, 1.05)) if is_double else 0.0
            dphi = float(rng.choice([0.0, 180.0]))
            rho_mag = float(rng.choice([0.0, 0.008, 0.015]))
            df_syn = make_synthetic_df(rng, tmpl, p_true, amp1, amp2, dphi, rho_mag, 150.0)
            res = eval_post_variants(df_syn, 0.30)
            res.update({"regime": regime, "sim_id": i, "p_true": p_true})
            rows.append(res)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "task2_independent_eval_seed5005.csv", index=False)
    print("=== Task 2 Independent Evaluation (seed=5005, sigma2=0.30) ===")
    for regime in ("resolved", "incomplete"):
        sub = df[df.regime == regime]
        for alpha in (1.0, 0.50):
            p05, p95 = sub[f"p05_a{alpha}"], sub[f"p95_a{alpha}"]
            k90 = int(((sub["p_true"] >= p05) & (sub["p_true"] <= p95)).sum())
            kp05 = int((sub["p_true"] >= p05).sum())
            lo90, hi90 = wilson_ci(k90, 60)
            lo05, hi05 = wilson_ci(kp05, 60)
            print(f"  {regime:10s} alpha={alpha:.2f} | 90% CI: {k90:2d}/60 ({100*k90/60:5.1f}%, [{lo90:4.1f},{hi90:4.1f}]%) | P>=P05: {kp05:2d}/60 ({100*kp05/60:5.1f}%, [{lo05:4.1f},{hi05:4.1f}]%)")


if __name__ == "__main__":
    main()
