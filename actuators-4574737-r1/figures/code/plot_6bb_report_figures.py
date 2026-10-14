"""Holdout figures for the Step 6B-b report (prospective holdout, frozen holdout-6Bb-v1.0; descriptive, no selection).

usage: python plot_6bb.py <analysis.json> <out_dir>
Colour: three categorical slots validated all-pairs (blue Linear, orange PSEC, aqua modified TSM); PSEC-R / PSEC-U and the
published configurations are separated by marker shape and fill; the NTSM reference is a hollow neutral-ink marker. Every
family also carries a direct label, and the numbers are in tables H2-H5 (table view).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

A = json.loads(Path(sys.argv[1]).read_text())
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
STYLE = {
    "Linear": dict(color=BLUE, marker="o", fill=True, label="Linear"),
    "PSEC_R": dict(color=ORANGE, marker="s", fill=True, label="PSEC-R (slope ≤ 24)"),
    "PSEC_U": dict(color=ORANGE, marker="D", fill=False, label="PSEC-U (slope ≤ 60)"),
    "TSM": dict(color=AQUA, marker="^", fill=True, label="modified TSM (cap 24)"),
    "NTSM": dict(color=INK2, marker="v", fill=False, label="NTSM (reference, floor)"),
}
D = A["designs"]


def mk(ax, x, y, st, ms=6, z=3):
    ax.plot(x, y, ls="none", marker=st["marker"], ms=ms, mfc=st["color"] if st["fill"] else SURF, mec=st["color"],
            mew=1.4, zorder=z)


def style_ax(ax, title, xl, yl):
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel(xl, fontsize=8, color=INK2); ax.set_ylabel(yl, fontsize=8, color=INK2)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.tick_params(which="both", labelsize=7, colors=INK2)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.set_facecolor(SURF)


# -- Figure H-A: holdout trade-off maps (all validated designs + published references) -------------------------------
REFS = {"ref:PSEC": ("PSEC (published)", ORANGE, "*", (-8, 7), "right"), "ref:TSM tuned [cap]": ("TSM tuned (published)", AQUA, "*", (-8, 9), "right"),
        "ref:TSM textbook [cap]": ("TSM textbook", AQUA, "P", (-8, 8), "right"),
        "ref:NTSM tuned [floor]": ("NTSM tuned (published)", INK2, "*", (-8, -11), "right")}
OFF_S4 = {"ref:TSM tuned [cap]": ((-20, -26), "right"), "ref:TSM textbook [cap]": ((22, -30), "left")}
PANELS = (("S1", "0.1"), ("S1", "0.3"), ("S1", "0.5"), ("S4", "0.3"))
fig, axs = plt.subplots(2, 2, figsize=(10, 7.6), facecolor=SURF)
for ax, (sc, e0) in zip(axs.ravel(), PANELS):
    for did, o in D.items():
        s = o["scen"][sc]
        if not s.get("rms") or not s[e0]["peak"]:
            continue
        x, y = s[e0]["peak"]["mean"], s["rms"]["mean"]
        if o["role"] == "validated":
            mk(ax, [x], [y], STYLE[o["family"]])
        elif did in REFS:
            lab, col, m, off, ha = REFS[did]
            off, ha = OFF_S4.get(did, (off, ha)) if sc == "S4" else (off, ha)
            ax.plot([x], [y], ls="none", marker=m, ms=11, mfc=col, mec=INK, mew=0.8, zorder=4)
            ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", fontsize=6.5, color=INK, ha=ha, va="center",
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=0, shrinkB=5) if abs(off[1]) > 12 else None)
    if sc == "S4":
        ax.set_ylim(0.36, None)
    ax.set_xscale("log"); ax.set_yscale("log")
    style_ax(ax, f"{sc}, e0 = {e0} rad — mean over 20 holdout phases" + (" / seeds" if sc == "S4" else ""),
             "peak commanded torque (mN·m)", "true steady-state RMS error (mrad)")
h = [Line2D([], [], ls="none", marker=st["marker"], ms=7, mfc=st["color"] if st["fill"] else SURF, mec=st["color"], mew=1.4)
     for st in STYLE.values()]
h.append(Line2D([], [], ls="none", marker="*", ms=11, mfc=ORANGE, mec=INK, mew=0.8))
fig.legend(h, [st["label"] for st in STYLE.values()] + ["published configuration"], loc="lower center", ncol=6, fontsize=8,
           frameon=False)
fig.suptitle("Prospective holdout: accuracy versus peak commanded torque for the 37 validated designs (frozen; no reselection)",
             fontsize=10, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.05, 1, 0.96))
fig.savefig(OUT / "fig_6bb_holdout_tradeoff.png", dpi=150, facecolor=SURF)
plt.close(fig)

# -- Figure H-B: peak commanded torque versus upset size for the claim-relevant designs ------------------------------
SER = (("Linear:grid:24", "c = 14", BLUE, "o", "--", True, 0), ("Linear:grid:44", "c = 24", BLUE, "o", "-", True, 0),
       ("ref:PSEC", "PSEC (published)", ORANGE, "*", ":", True, 6), ("PSEC_R:s11:1189", "PSEC-R s11:1189", ORANGE, "s", "--", True, 0),
       ("PSEC_U:s11:1056", "PSEC-U s11:1056", ORANGE, "D", "-", False, 0),
       ("ref:TSM tuned [cap]", "TSM tuned (published)", AQUA, "^", "-", True, -6))
E0 = ("0.1", "0.2", "0.3", "0.5")
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), facecolor=SURF)
for ax, sc in zip(axs, ("S1", "S4")):
    for did, lab, col, m, ls, fill, dy in SER:
        if did not in D:
            continue
        s = D[did]["scen"][sc]
        xs = [float(e) for e in E0 if s[e]["peak"]]
        ys = [s[e]["peak"]["mean"] for e in E0 if s[e]["peak"]]
        wy = [s[e]["peak"]["max"] for e in E0 if s[e]["peak"]]
        ax.plot(xs, ys, color=col, ls=ls, lw=2, zorder=2)
        ax.plot(xs, ys, ls="none", marker=m, ms=9 if m == "*" else 6, mfc=col if fill else SURF, mec=col if m != "*" else INK,
                mew=1.2 if m != "*" else 0.6, zorder=3)
        ax.plot(xs, wy, ls="none", marker="_", ms=9, color=col, mew=1.5, zorder=3)
        ax.annotate(lab, (xs[-1], ys[-1]), xytext=(7, dy), textcoords="offset points", fontsize=7, color=INK2, va="center")
    ax.set_yscale("log"); ax.set_xlim(0.05, 0.8); ax.set_xticks([0.1, 0.2, 0.3, 0.5])
    style_ax(ax, {"S1": "S1 nominal (20 holdout phases)", "S4": "S4 measurement noise (20 holdout phase-seed pairs)"}[sc],
             "initial attitude upset e0 (rad)", "peak commanded torque (mN·m)")
fig.suptitle("Prospective holdout: peak commanded torque versus upset size — marker = mean, tick = worst phase "
             "(commanded, not realised, torque)", fontsize=10,
             color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(OUT / "fig_6bb_peak_vs_e0.png", dpi=150, facecolor=SURF)
plt.close(fig)
print("figures written to", OUT)
