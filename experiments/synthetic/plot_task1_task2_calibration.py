"""
plot_task1_task2_calibration.py
Regenerates Figure 2 (task1_task2_sigma2_calibration.png) with clean Matplotlib math labels
and accurate power-posterior interval terminology.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

FIG_OUT = Path(__file__).resolve().parent.parent.parent / "figures" / "task1_task2_sigma2_calibration.png"
FIG_OUT.parent.mkdir(parents=True, exist_ok=True)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=220)

    # Panel A: Task 1 Evaluation (seed=2002)
    ax = axes[0]
    labels = [r"$\sigma_2 = 0.30$", r"$\sigma_2 = 0.50$", r"$\sigma_2 = 0.85$"]
    x = np.arange(len(labels))
    w = 0.25
    sw_p = [100.0, 93.3, 50.0]
    sw_2p = [0.0, 6.7, 50.0]
    dw_p = [100.0, 100.0, 100.0]

    ax.bar(x - w, sw_p, width=w, color="#0b3d91", label=r"Single-wave @ $P_{\rm true}$")
    ax.bar(x, sw_2p, width=w, color="#d62728", label=r"Single-wave @ $2P_{\rm true}$")
    ax.bar(x + w, dw_p, width=w, color="#2ca02c", label=r"Double-wave @ $P_{\rm true}$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Recovery [%]")
    ax.set_title("A. Task 1 Evaluation (seed=2002)")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Incomplete-Cycle P_true >= P_min,05 (seed=4004)
    ax = axes[1]
    alphas = [1.0, 0.50, 0.25]
    inc_085 = [35.0, 63.3, 91.7]
    inc_030 = [83.3, 96.7, 100.0]
    ax.plot(alphas, inc_085, "o-", color="#d62728", lw=1.8, label=r"$\sigma_2 = 0.85$")
    ax.plot(alphas, inc_030, "o-", color="#0b3d91", lw=1.8, label=r"$\sigma_2 = 0.30$")
    ax.axhline(95.0, color="black", ls="--", lw=1.0, label="Nominal 95%")
    ax.invert_xaxis()
    ax.set_ylim(20, 106)
    ax.set_xlabel(r"Tempering $\alpha$")
    ax.set_ylabel("Empirical Coverage [%]")
    ax.set_title(r"B. Incomplete-Cycle $P_{\rm true} \geq P_{\min,05}$")
    ax.legend(fontsize=8.5, loc="lower right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Resolved 90% Power-Posterior Interval (seed=4004)
    ax = axes[2]
    res_085 = [50.0, 60.0, 66.7]
    res_030 = [50.0, 56.7, 71.7]
    ax.plot(alphas, res_085, "s-", color="#d62728", lw=1.8, label=r"$\sigma_2 = 0.85$")
    ax.plot(alphas, res_030, "s-", color="#0b3d91", lw=1.8, label=r"$\sigma_2 = 0.30$")
    ax.axhline(90.0, color="black", ls="--", lw=1.0, label="Nominal 90%")
    ax.invert_xaxis()
    ax.set_ylim(20, 106)
    ax.set_xlabel(r"Tempering $\alpha$")
    ax.set_ylabel("Empirical Coverage [%]")
    ax.set_title("C. Resolved 90% Power-Posterior Interval")
    ax.legend(fontsize=8.5, loc="lower left", frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_OUT, bbox_inches="tight")
    print(f"Saved {FIG_OUT}")


if __name__ == "__main__":
    main()
