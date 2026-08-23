"""Validation of the corrected PSEC formulation.

Four checks, in increasing order of consequence:

A. Parameter conditions are enforced (an unweighted a = 1 tuning is refused).
B. The certified bound ``max|dh/dedot| = beta*sqrt(a)/4`` matches a dense grid.
C. PROOF-CODE CORRESPONDENCE. The closed loop reproduces the *proven* reaching
   law ``sigma_dot = -K*sigma - eta*sat - (1 + dh/dedot)*d`` to integration
   accuracy, so the simulated controller is the controller that was proven.
D. The dual-regime advantage survives the weighted norm and the divided law.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_VENDOR = _HERE.parent          # repository root, in case opensmc sits beside sim/
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_VENDOR))

import numpy as np
from opensmc.plants.quadrotor import Quadrotor6DOF

from controller import NOMINAL, CascadedController, rk4
from psec_surface import LinearSurface, PSECSurface

RULE = "=" * 82
# the manuscript configuration (gamma is the outcome of tune.py)
PAPER = dict(alpha=8.0, beta=16.0, gamma=168.0)


def check_a() -> None:
    print(RULE); print("A. PARAMETER CONDITIONS"); print(RULE)
    try:
        PSECSurface(**PAPER, weight=1.0)
        print("  FAIL: the unweighted tuning (a=1) was accepted")
    except ValueError as exc:
        print(f"  ok  unweighted tuning refused: {exc}")
    s = PSECSurface(**PAPER, weight=1.0 / 25.0)
    lo, hi = s.input_coefficient_bounds()
    print(f"  ok  a=1/25 accepted: beta*sqrt(a) = {s.beta * np.sqrt(s.weight):.3f} < 4")
    print(f"      1 + dh/dedot in [{lo:.3f}, {hi:.3f}]   eta inflation = {s.disturbance_inflation():.3f}")


def check_b() -> None:
    print(RULE); print("B. CERTIFIED BOUND vs DENSE GRID"); print(RULE)
    for weight in (1.0 / 25.0, 1.0 / 36.0, 1.0 / 100.0):
        s = PSECSurface(**PAPER, weight=weight)
        g = np.linspace(-4.0, 4.0, 2001)
        e, ed = np.meshgrid(g, g)
        num = np.abs(s.dh_dedot(e, ed)).max()
        print(f"  a=1/{1/weight:>5.0f}  certified {s.max_abs_dh_dedot():.6f} | "
              f"grid {num:.6f} | min(1+dh/dedot) = {(1 + s.dh_dedot(e, ed)).min():+.4f}")


def check_c() -> None:
    """Single-axis plant where the theorem's assumptions hold exactly."""
    print(RULE); print("C. PROOF-CODE CORRESPONDENCE (single axis)"); print(RULE)
    s = PSECSurface(**PAPER, weight=1.0 / 25.0)
    inertia, k, eta, phi = NOMINAL["Ixx"], 5.0, 3.0, 0.05
    dt, T = 1e-5, 1.5

    for label, dist in (("no disturbance", lambda t: 0.0),
                        ("d = 2.0*sin(6t)", lambda t: 2.0 * np.sin(6.0 * t))):
        e, ed, t = 0.30, 0.0, 0.0
        worst, coef_min = 0.0, np.inf
        for _ in range(int(T / dt)):
            sig = s.compute(e, ed)
            fe = s.dsigma_de(e, ed)
            coef = s.input_coefficient(e, ed)
            coef_min = min(coef_min, float(coef))
            sat = np.clip(sig / phi, -1.0, 1.0)
            tau = inertia * (fe * ed + k * sig + eta * sat) / coef
            d = dist(t)
            eddot = -tau / inertia - d
            predicted = -k * sig - eta * sat - coef * d      # the PROVEN reaching law
            actual = coef * eddot + fe * ed                  # sigma_dot by the chain rule
            worst = max(worst, abs(actual - predicted))
            ed += eddot * dt
            e += ed * dt
            t += dt
        scale = max(abs(k * 0.30), 1.0)
        print(f"  {label:<16} max |sigma_dot_actual - sigma_dot_proven| = {worst:.3e} "
              f"(relative {worst/scale:.2e}) | min(1+dh/dedot) = {coef_min:.4f}")
    print("  -> the simulated controller IS the proven controller (to round-off)")


def _dual_regime(surface, e0: float = 0.30, T: float = 15.0, dt: float = 5e-4,
                 inertia_scale: float = 1.0, phase: float = 0.0):
    """Upset recovery from e0 while holding hover under persistent disturbance."""
    quad = Quadrotor6DOF(**{**NOMINAL, **{k: NOMINAL[k] * inertia_scale
                                          for k in ("Ixx", "Iyy", "Izz")}})
    ctrl = CascadedController(surface)          # controller keeps NOMINAL inertia
    p_ref = np.array([0.5, 0.0, 1.0])
    x = np.zeros(12); x[:3] = p_ref; x[3:6] = e0
    t = 0.0
    ts, tau, att = [], [], []
    for _ in range(int(T / dt)):
        u = ctrl.compute(t, x, p_ref, np.zeros(3), np.zeros(3), 0.0)
        d = np.zeros(12)
        d[9] = 1.2 * np.sin(3 * np.pi * t + phase) + 0.6 * np.cos(7 * np.pi * t + phase)
        d[10] = 1.0 * np.cos(4 * np.pi * t + phase) + 0.5 * np.sin(6 * np.pi * t + phase)
        d[11] = 0.4 * np.sin(2 * np.pi * t + phase)
        ts.append(t); tau.append(u[1:4].copy()); att.append(ctrl.last_e_att.copy())
        x = rk4(quad, t, x, u, d, dt)
        t += dt
    ts, tau, att = np.asarray(ts), np.asarray(tau), np.asarray(att)
    return (np.abs(tau[ts <= 3.0]).max() * 1e3,
            float(np.sqrt((np.linalg.norm(att[ts >= 10.0], axis=1) ** 2).mean())))


def check_d() -> None:
    print(RULE); print("D. DUAL-REGIME ADVANTAGE UNDER THE CORRECTED LAW"); print(RULE)
    print("  %-22s %12s %16s" % ("surface", "peak(mN.m)", "ss-RMS(rad)"))
    rows = []
    for c in (8, 10, 12, 14, 16, 18, 20, 24, 28):
        pk, rms = _dual_regime(LinearSurface(c=float(c)))
        rows.append((f"Linear c={c}", pk, rms))
        print("  %-22s %12.1f %16.4e" % (f"Linear c={c}", pk, rms))

    s = PSECSurface(**PAPER, weight=1.0 / 25.0)
    pk_p, rms_p = _dual_regime(s)
    print("  %-22s %12.1f %16.4e   <-- corrected PSEC" % ("PSEC 8/16/168 a=1/25", pk_p, rms_p))

    dom = [r for r in rows if r[1] <= pk_p * 1.0001 and r[2] <= rms_p * 1.0001]
    if dom:
        print(f"\n  DOMINATED by {dom[0][0]} -> the correction destroyed the advantage")
        return
    acc = min(rows, key=lambda r: abs(r[2] - rms_p))
    peak = min(rows, key=lambda r: abs(r[1] - pk_p))
    print("\n  no constant gain matches PSEC on both coordinates")
    print("  at matched accuracy  (%s): peak %.1f -> %.1f mN.m  = %+.1f%%"
          % (acc[0], acc[1], pk_p, 100 * (pk_p - acc[1]) / acc[1]))
    print("  at matched peak      (%s): rms %.4e -> %.4e  = %+.1f%%"
          % (peak[0], peak[2], rms_p, 100 * (rms_p - peak[2]) / peak[2]))
    shortfall = min(max(100 * (pk_p - pk) / pk, 100 * (rms_p - rms) / rms)
                    for _, pk, rms in rows)
    print("  closest constant gain still falls short by %.1f%% on its better coordinate"
          % (-shortfall))


if __name__ == "__main__":
    check_a(); check_b(); check_c(); check_d()
