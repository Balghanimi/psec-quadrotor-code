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
OUT = ROOT / "08_figures/candidates"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 160, "savefig.bbox": "tight",
                     "lines.linewidth": 1.4})
H = {}
for r in csv.DictReader(open(DX / "holdout_summary_by_design_scenario_e0.csv")):
    H[(r["design"], r["scenario"], r["e0_rad"])] = r
GRID = list(csv.DictReader(open(DX / "linear_grid_S1_model_selection.csv")))


def hv(did, e0, key="peak_mNm_mean", sc="S1"):
    return float(H[(did, sc, e0)][key])


def rms(did, sc="S1"):
    return float(H[(did, sc, "0.3")]["rms_mrad_mean"])


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", name)


PTS = [  # design, label, marker, colour, size, label offset
    ("ref:PSEC", "PSEC (submitted)", "*", "#c0392b", 120, (6, 4)),
    ("PSEC_R:s11:1189", "PSEC-R (procedure-selected)", "s", "#e67e22", 36, (6, -10)),
    ("PSEC_U:s11:1056", "PSEC-U (procedure-selected)", "D", "#27ae60", 36, (6, 4)),
    ("ref:TSM tuned [cap]", "terminal, tuned (capped)", "s", "#1f6fb2", 36, (6, 0)),
    ("ref:TSM textbook [cap]", "terminal (capped)", "P", "#1f6fb2", 40, (6, 0)),
    ("ref:NTSM tuned [floor]", "nonsingular terminal, tuned", "^", "#555555", 36, (-6, 6)),
]
LINEAR_H = [("Linear:grid:12", "c = 8"), ("Linear:grid:24", "c = 14"), ("Linear:grid:44", "c = 24"), ("Linear:grid:80", "c = 54")]

# --- fig_frontier_holdout: two panels, e0 = 0.3 (submitted benchmark upset) and e0 = 0.1 ------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, e0 in zip(axs, ("0.3", "0.1")):
    gx = [float(g[f"peak_mNm_e0_{e0}"]) for g in GRID if float(g["c"]) >= 6]
    gy = [float(g["rms_mrad"]) for g in GRID if float(g["c"]) >= 6]
    ax.plot(gx, gy, "-", color="0.45", lw=1.2, label="constant slope c ∈ [6, 60] (frontier)", zorder=1)
    for did, lab in LINEAR_H:
        ax.plot(hv(did, e0), rms(did), "o", color="0.35", ms=3.5, zorder=2)
        off, ha = (0, 6), "center"
        ax.annotate(lab, (hv(did, e0), rms(did)), xytext=off, textcoords="offset points", fontsize=7, color="0.3", ha=ha, zorder=4)
    for did, lab, m, col, sz, off in PTS:
        ax.scatter([hv(did, e0)], [rms(did)], marker=m, s=sz, color=col, edgecolor="k" if m == "*" else col, linewidths=0.5, zorder=3,
                   label=lab)
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 500, 1000])
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(40, 1100)
    ax.set_ylim(top=2.5)
    ax.set_xlabel(f"peak commanded torque at $e_0$ = {e0} rad (mN·m)")
    ax.set_title(f"$e_0$ = {e0} rad", fontsize=9, loc="left")
axs[0].set_ylabel("steady-state RMS attitude error (mrad)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.13))
fig.tight_layout()
save(fig, "fig_frontier_holdout")

# --- fig_upset_holdout: peak commanded torque versus e0 -------------------------------------------------------------
SER = [("Linear:grid:24", "constant slope c = 14", "0.55", "o", "--"), ("Linear:grid:44", "constant slope c = 24", "0.3", "o", "-"),
       ("ref:PSEC", "PSEC (submitted)", "#c0392b", "*", ":"), ("PSEC_R:s11:1189", "PSEC-R (procedure-selected)", "#e67e22", "s", "--"),
       ("PSEC_U:s11:1056", "PSEC-U (procedure-selected)", "#27ae60", "D", "-"), ("ref:TSM tuned [cap]", "terminal, tuned (capped)", "#1f6fb2", "s", "-.")]
E0 = ("0.1", "0.2", "0.3", "0.5")
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for did, lab, col, m, ls in SER:
    ax.plot([float(e) for e in E0], [hv(did, e) for e in E0], ls=ls, marker=m, color=col, ms=6 if m == "*" else 4, label=lab)
ax.set_xlabel("initial attitude upset $e_0$ (rad)")
ax.set_ylabel("peak commanded torque (mN·m)")
ax.set_xticks([0.1, 0.2, 0.3, 0.5])
ax.legend(fontsize=7, frameon=False)
save(fig, "fig_upset_holdout")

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
axs[0].set_ylabel(r"$c_{\mathrm{eff}}$ (rad/s)")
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
