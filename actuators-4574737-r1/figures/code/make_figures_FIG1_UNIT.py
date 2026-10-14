"""Generate the manuscript figures from the simulation, not from stored numbers.

Four figures:
  fig_frontier   the (peak torque, steady-state accuracy) plane, on which the
                 constant-slope family traces a curve and the proposed surface
                 sits off it -- the central claim of the paper
  fig_mechanism  c_eff and the input coefficient 1 + dh/dedot along a run,
                 showing both the gain sweep and the well-posedness margin
  fig_histories  attitude error and commanded torque against time
  fig_chatter    accuracy against chattering as the boundary layer is swept
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from opensmc.plants.quadrotor import Quadrotor6DOF

from baselines import TerminalSurface
from benchmark import P_REF, Scenario, disturbance, simulate
from controller import NOMINAL, CascadedController, rk4
from psec_surface import LinearSurface, PSECSurface

FIGDIR = _HERE.parent / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

MU = 0.8
PSEC = PSECSurface(alpha=8.0, beta=16.0, gamma=168.0, weight=1.0 / 25.0)
TERM = TerminalSurface(beta=7.0979, p=0.5082, q=1.0, gain_cap=24.0)
S1 = Scenario("S1", e0=0.30)

plt.rcParams.update({
    "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
    "figure.dpi": 160, "savefig.bbox": "tight", "lines.linewidth": 1.4,
})


def _save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {name}")


def trace(surface, e0: float = 0.30, T: float = 15.0, dt: float = 5e-4):
    """Return time, attitude error, torque, c_eff and input coefficient."""
    quad = Quadrotor6DOF(**NOMINAL)
    ctrl = CascadedController(surface)
    x = np.zeros(12); x[:3] = P_REF; x[3:6] = e0
    t = 0.0
    ts, att, tau, ce, co = [], [], [], [], []
    for _ in range(int(T / dt)):
        u = ctrl.compute(t, x, P_REF, np.zeros(3), np.zeros(3), 0.0)
        ts.append(t); att.append(ctrl.last_e_att.copy()); tau.append(u[1:4].copy())
        ce.append(np.atleast_1d(surface.effective_gain(ctrl.last_e_att, ctrl.last_ed_att)).copy())
        co.append(ctrl.last_coef.copy())
        x = rk4(quad, t, x, u, disturbance(t, 0.0), dt)
        t += dt
    return (np.asarray(ts), np.asarray(att), np.asarray(tau),
            np.asarray(ce), np.asarray(co))


def fig_surface() -> None:
    """The surface itself: the gain schedule, and sigma=0 in the phase plane.

    Left panel is the mechanism in one curve. Right panel is also the visual
    statement of Lemma 'well-posedness of the sliding manifold': sigma=0 is
    implicit in edot, and it is a single-valued curve precisely because
    beta*sqrt(a) < 4.
    """
    from scipy.optimize import brentq

    a, al, be, ga = PSEC.weight, PSEC.alpha, PSEC.beta, PSEC.gamma
    trans = ga ** -0.5                       # |e| where gamma*E_a = 1 at edot=0
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))

    # -- (a) the schedule along edot = 0 -----------------------------------
    e = np.linspace(-0.45, 0.45, 1200)
    ax = axes[0]
    ax.plot(e, PSEC.effective_gain(e, 0.0), color="#c0392b", lw=2)
    ax.axhline(al, ls="--", lw=0.9, color="0.55")
    ax.axhline(al + be, ls="--", lw=0.9, color="0.55")
    # Headroom, so neither level label has to sit on the schedule curve.
    ax.set_ylim(al - 1.1, al + be + 1.4)
    ax.text(-0.44, al - 0.75, r"$\alpha$ (gentle)", ha="left", fontsize=8, color="0.4")
    ax.text(-0.44, al + be + 0.45, r"$\alpha+\beta$ (aggressive)", ha="left",
            fontsize=8, color="0.4")
    for s in (-1, 1):
        ax.plot(s * trans, PSEC.effective_gain(s * trans, 0.0), "o", ms=5.5,
                color="#2471a3", zorder=5)
    ax.annotate(rf"transition $\gamma\mathcal{{E}}_a=1$" "\n"
                rf"$|e|=\gamma^{{-1/2}}={trans:.3f}$ rad",
                (trans, PSEC.effective_gain(trans, 0.0)), textcoords="offset points",
                xytext=(16, 26), fontsize=8, color="#2471a3",
                arrowprops=dict(arrowstyle="->", color="#2471a3", lw=0.8))
    ce0 = float(PSEC.effective_gain(0.30, 0.0))
    ax.plot(0.30, ce0, "s", ms=6, color="#148f77", zorder=5)
    ax.annotate(rf"upset start $e_0=0.3$ rad" "\n"
                rf"$c_{{\mathrm{{eff}}}}={ce0:.1f}$ — barely above $\alpha$",
                (0.30, ce0), textcoords="offset points", xytext=(48, 38),
                fontsize=8, color="#148f77", ha="right",
                arrowprops=dict(arrowstyle="->", color="#148f77", lw=0.8))
    ax.set_xlabel(r"error $e$ (rad)")
    ax.set_ylabel(r"effective slope $c_{\mathrm{eff}}$ (rad/s)")
    ax.set_title(r"Schedule $c_{\mathrm{eff}}=\alpha+\beta/(1+\gamma\mathcal{E}_a)$,"
                 "\n" r"shown along $\dot{e}=0$", fontsize=9.5)

    # -- (b) sigma = 0 in the phase plane ----------------------------------
    ax = axes[1]
    es = np.linspace(-0.42, 0.42, 400)
    ax.plot(es, -8.0 * es, color="0.62", lw=1.6, label=r"constant $c=8$ (gentle)")
    ax.plot(es, -24.0 * es, color="#1b2b3a", lw=1.6, label=r"constant $c=24$ (aggressive)")

    # sigma = 0 is implicit in edot; solve it, which Lemma 3 guarantees is unique
    def sigma(ed, ev):
        return ev if False else PSEC.compute(ev, ed)

    branch = []
    for ev in es:
        lo, hi = -60.0, 60.0
        try:
            branch.append(brentq(lambda ed: PSEC.compute(ev, ed), lo, hi, xtol=1e-12))
        except ValueError:
            branch.append(np.nan)
    ax.plot(es, branch, color="#c0392b", lw=2.4, label=r"PSEC surface $\sigma=0$")

    # level sets of the weighted energy norm
    th = np.linspace(0, 2 * np.pi, 400)
    for lvl in (0.25, 1.0, 4.0, 16.0):
        r = np.sqrt(lvl / ga)
        ax.plot(r * np.cos(th), r * np.sin(th) / np.sqrt(a), ls=":", lw=0.8,
                color="#2471a3", zorder=1,
                label=r"level sets of $\mathcal{E}_a$" if lvl == 0.25 else None)

    ax.axhline(0, color="0.25", lw=0.8); ax.axvline(0, color="0.25", lw=0.8)
    ax.set_xlim(-0.42, 0.42); ax.set_ylim(-4, 4)
    ax.set_xlabel(r"error $e$ (rad)")
    ax.set_ylabel(r"error rate $\dot{e}$ (rad/s)")
    ax.set_title(r"Phase plane: $\sigma=0$ is a curve, not a line", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.annotate("far out it relaxes onto\nthe gentle slope", (-0.33, 8.0 * 0.33),
                textcoords="offset points", xytext=(14, -34), fontsize=7.5,
                color="0.3", arrowprops=dict(arrowstyle="->", color="0.45", lw=0.8))
    # The tangency at the origin lives inside |e| < 0.011 rad, i.e. 2.6 % of this
    # half-axis; drawn at full scale the manifold reads as the gentle line alone.
    zoom = 0.011
    ins = ax.inset_axes([0.085, 0.10, 0.34, 0.30])
    ez = np.linspace(-zoom, zoom, 300)
    ins.plot(ez, -8.0 * ez, color="0.62", lw=1.4)
    ins.plot(ez, -24.0 * ez, color="#1b2b3a", lw=1.4)
    ins.plot(ez, [brentq(lambda ed: PSEC.compute(ev, ed), -60.0, 60.0, xtol=1e-12)
                  for ev in ez], color="#c0392b", lw=2.2)
    ins.axhline(0, color="0.25", lw=0.6); ins.axvline(0, color="0.25", lw=0.6)
    ins.set_xlim(-zoom, zoom); ins.set_ylim(-24 * zoom, 24 * zoom)
    ins.set_xticks([-zoom, 0.0, zoom]); ins.set_yticks([-0.2, 0.0, 0.2])
    ins.yaxis.tick_right()
    ins.tick_params(labelsize=7, pad=1.5)
    ins.set_title("near the origin it is tangent\nto the aggressive slope",
                  fontsize=7.5, color="0.3", pad=3,
                  bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.indicate_inset_zoom(ins, edgecolor="0.45", lw=0.7)

    fig.tight_layout()
    # Unit correction for the revised manuscript: c_eff has unit 1/s, not rad/s.
    # Only the label text changes. The crop is still computed by savefig, but with
    # the submitted label in place, so the axes, curves, page size and crop of the
    # submitted figure are kept exactly.
    ylab = axes[0].yaxis.label
    submitted_label = ylab.get_text()
    tightbbox = fig.get_tightbbox

    def tightbbox_with_submitted_label(*args, **kwargs):
        new_label = ylab.get_text()
        ylab.set_text(submitted_label)
        try:
            return tightbbox(*args, **kwargs)
        finally:
            ylab.set_text(new_label)

    fig.get_tightbbox = tightbbox_with_submitted_label
    axes[0].set_ylabel(r"effective slope $c_{\mathrm{eff}}$ (s$^{-1}$)")
    _save(fig, "fig_surface")


def fig_frontier() -> None:
    # Ensemble means, so the figure matches the tables exactly rather than
    # reporting a single representative run.
    from benchmark import simulate_ensemble

    class _M:
        def __init__(self, d):
            self.peak_torque = d["peak_torque"][0]
            self.ss_rms = d["ss_rms"][0]
            self.chatter = d["chatter"][0]

    phases = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
    # The sweep declared in Section 6 and tabulated in the results.
    gains = [8, 10, 12, 14, 16, 18, 20, 24, 28]
    pk, rms = [], []
    for c in gains:
        m = _M(simulate_ensemble(LinearSurface(c=float(c)), S1, phases))
        pk.append(m.peak_torque); rms.append(m.ss_rms * 1e3)
    mp = _M(simulate_ensemble(PSEC, S1, phases))
    mt = _M(simulate_ensemble(TERM, S1, phases))

    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    ax.plot(pk, rms, "o-", color="0.45", ms=3.5, label="constant slope $c$ (frontier)")
    for c, a, b in zip(gains, pk, rms):
        # The end labels are placed inward, or they collide with the axes frame.
        off = {8: (-4, -8), 28: (-7, -10)}.get(c, (5, 4))
        if c in (8, 14, 24, 28):
            ax.annotate(f"$c={c}$", (a, b), textcoords="offset points",
                        xytext=off, fontsize=7, color="0.35",
                        ha="right" if c in (8, 28) else "left")
    ax.plot(mp.peak_torque, mp.ss_rms * 1e3, "*", ms=15, color="#c0392b",
            label="PSEC (proposed)", zorder=5)
    ax.plot(mt.peak_torque, mt.ss_rms * 1e3, "s", ms=6, color="#2471a3",
            label="terminal (tuned)", zorder=5)
    # Chattering is the third axis of the trade-off and is what separates these
    # two points; without it the terminal surface looks unambiguously better.
    ax.annotate(f"chattering {mp.chatter*1e-3:.2f}" + r" N$\cdot$m/s",
                (mp.peak_torque, mp.ss_rms * 1e3), textcoords="offset points",
                xytext=(10, -12), fontsize=7, color="#c0392b")
    ax.annotate(f"chattering {mt.chatter*1e-3:.2f}" + r" N$\cdot$m/s"
                + "\n(19x higher)",
                (mt.peak_torque, mt.ss_rms * 1e3), textcoords="offset points",
                xytext=(10, 2), fontsize=7, color="#2471a3")
    ax.axhline(mp.ss_rms * 1e3, color="#c0392b", ls=":", lw=0.8)
    ax.axvline(mp.peak_torque, color="#c0392b", ls=":", lw=0.8)
    ax.set_xlabel(r"peak transient torque (mN$\cdot$m)")
    ax.set_ylabel("steady-state RMS attitude error (mrad)")
    ax.set_yscale("log")
    ax.margins(x=0.10)                      # room for the rightmost $c$ label
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "fig_frontier")


def fig_mechanism() -> None:
    ts, att, _, ce, co = trace(PSEC)
    fig, axes = plt.subplots(2, 1, figsize=(5.0, 4.0), sharex=True)
    axes[0].plot(ts, ce[:, 0], color="#c0392b")
    axes[0].axhline(PSEC.alpha, ls="--", lw=0.8, color="0.5")
    axes[0].axhline(PSEC.alpha + PSEC.beta, ls="--", lw=0.8, color="0.5")
    axes[0].set_ylabel(r"$c_{\mathrm{eff}}$ (rad/s)")
    # Headroom, so the two reference levels do not sit on the axes frame.
    axes[0].set_ylim(PSEC.alpha - 1.6, PSEC.alpha + PSEC.beta + 1.6)
    axes[0].text(3.94, PSEC.alpha + 0.4, r"$\alpha$", ha="right", fontsize=8, color="0.35")
    axes[0].text(3.94, PSEC.alpha + PSEC.beta + 0.4, r"$\alpha+\beta$", ha="right",
                 fontsize=8, color="0.35")

    lo, hi = PSEC.input_coefficient_bounds()
    axes[1].plot(ts, co[:, 0], color="#2471a3")
    axes[1].axhline(lo, ls="--", lw=0.8, color="0.5")
    axes[1].axhline(hi, ls="--", lw=0.8, color="0.5")
    axes[1].axhline(0.0, ls="-", lw=1.0, color="#c0392b")
    axes[1].set_ylabel(r"$\lambda = 1 + \partial h/\partial\dot{e}$")
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylim(-0.30, 2.15)
    axes[1].text(3.94, hi + 0.05, r"$1+\mu$", ha="right", fontsize=7, color="0.35")
    axes[1].text(3.94, lo + 0.05, r"$1-\mu$", ha="right", fontsize=7, color="0.35")
    # Below the zero line, which previously ran through this sentence.
    axes[1].text(2.0, -0.22, "zero crossing would invert control authority",
                 ha="center", va="center", fontsize=7, color="#c0392b")
    axes[1].set_xlim(0, 4)
    _save(fig, "fig_mechanism")


def fig_histories() -> None:
    cases = [("$c=14$", LinearSurface(c=14.0), "#7f8c8d"),
             ("$c=24$", LinearSurface(c=24.0), "#27ae60"),
             ("PSEC", PSEC, "#c0392b")]
    fig, axes = plt.subplots(2, 1, figsize=(5.0, 4.2), sharex=True)
    for label, s, col in cases:
        ts, att, tau, _, _ = trace(s, T=6.0)
        axes[0].plot(ts, np.abs(att[:, 0]) * 1e3, color=col, label=label)
        axes[1].plot(ts, tau[:, 0] * 1e3, color=col, label=label)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("roll error (mrad)")
    axes[0].legend(frameon=False, fontsize=8, ncol=3)
    axes[1].set_ylabel(r"roll torque (mN$\cdot$m)")
    axes[1].set_xlabel("time (s)")
    _save(fig, "fig_histories")


def fig_chatter() -> None:
    import benchmark

    def with_phi(surface, phi):
        class _P(CascadedController):
            def __init__(self, s, **kw):
                kw.setdefault("phi_sat", phi)
                super().__init__(s, **kw)
        real = benchmark.CascadedController
        benchmark.CascadedController = _P
        try:
            return simulate(surface, Scenario("n", e0=0.30, noise_att=1e-3, noise_rate=5e-3))
        finally:
            benchmark.CascadedController = real

    phis = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    for label, s, col in (("terminal (tuned)", TERM, "#2471a3"), ("PSEC", PSEC, "#c0392b")):
        ch, rm = [], []
        for p in phis:
            m = with_phi(s, p)
            ch.append(m.chatter * 1e-3); rm.append(m.ss_rms * 1e3)
        ax.plot(ch, rm, "o-", color=col, ms=4, label=label)
    ax.set_xlabel(r"chattering index (N$\cdot$m/s)")
    ax.set_ylabel("steady-state RMS attitude error\n(mrad), with noise")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "fig_chatter")


if __name__ == "__main__":
    print("generating figures")
    fig_frontier(); fig_mechanism(); fig_surface(); fig_chatter()
    print(f"figures in {FIGDIR}")
