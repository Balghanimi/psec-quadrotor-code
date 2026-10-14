"""Candidate replacement figures for the revised manuscript, regenerated from handoff data only (no new simulation).

usage: python make_figures_handoff.py <handoff_root>
Inputs (all inside PSEC_FINAL_HANDOFF):
  07_tables_and_data/data_exports/holdout_summary_by_design_scenario_e0.csv   (prospective holdout, H)
  07_tables_and_data/data_exports/linear_grid_S1_model_selection.csv          (87-point Linear grid, MS; S1 metrics are
                                                                              phase-invariant, see report H8)
  08_figures/data/trace_exact_PSEC_published_e0.3_phase7pi8.npz               (Step 2 diagnostic trace, exact kinematics,
                                                                              published PSEC, eta = 3.5, phase 7*pi/8; [X])
Outputs (08_figures/candidates/): fig_frontier_holdout, fig_upset_holdout, fig_mechanism_exact (.pdf and .png).
Style follows the submitted figures (matplotlib defaults, 9 pt, light grid) so that replaced figures match the kept ones.
Torque is commanded body torque, not realised actuator torque.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(sys.argv[1])
DX = ROOT / "07_tables_and_data/data_exports"
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 160, "savefig.bbox": "tight",
                     "lines.linewidth": 1.4})

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", name)

# --- fig_mechanism_exact: c_eff and lambda along the exact-kinematics run, roll axis ----------------------------------
z = np.load(ROOT / "08_figures/data/trace_exact_PSEC_published_e0.3_phase7pi8.npz")
al, be, ga, a = 8.0, 16.0, 168.0, 0.04
t, e, ed = z["t"], z["e"][:, 0], z["ed_true"][:, 0]
E = e ** 2 + a * ed ** 2
ceff = al + be / (1 + ga * E)
lam = 1 - 2 * a * be * ga * e * ed / (1 + ga * E) ** 2
m = t <= 4.0
fig, axs = plt.subplots(2, 1, figsize=(3.3, 2.9), sharex=True)
axs[0].plot(t[m], ceff[m], color="#c0392b")
for v, lab in ((al, r"$\alpha$"), (al + be, r"$\alpha+\beta$")):
    axs[0].axhline(v, color="0.4", ls="--", lw=0.7)
    axs[0].text(4.0, v, lab, ha="right", va="bottom", fontsize=7, color="0.4")
axs[0].set_ylabel(r"$c_{\mathrm{eff}}$ (s$^{-1}$)")
axs[1].plot(t[m], lam[m], color="#1f6fb2")
for v, lab in ((1.8, r"$1+\mu$"), (0.2, r"$1-\mu$")):
    axs[1].axhline(v, color="0.4", ls="--", lw=0.7)
    axs[1].text(4.0, v, lab, ha="right", va="bottom", fontsize=7, color="0.4")
axs[1].axhline(0.0, color="#c0392b", lw=0.6)
axs[1].set_ylim(-0.3, 2.1)
axs[1].set_ylabel(r"$\lambda=1+\partial h/\partial\dot e$")
axs[1].set_xlabel("time (s)")
axs[1].set_xlim(0, 4)
save(fig, "fig_mechanism_exact")
print(f"mechanism trace (roll axis, t <= 15 s): lambda in [{lam.min():.3f}, {lam.max():.3f}], c_eff in [{ceff.min():.2f}, {ceff.max():.2f}]")
