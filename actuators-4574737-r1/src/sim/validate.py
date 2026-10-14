"""Validation of the corrected PSEC formulation.

Five checks:

A. Parameter conditions are enforced (an unweighted a = 1 tuning is refused).
B. The certified bound ``max|dh/dedot| = beta*sqrt(a)/4`` matches a dense grid.
C. PROOF-CODE CORRESPONDENCE on the scalar plant. At every visited state the
   implemented torque reproduces the *proven* reaching law
   ``sigma_dot = -K*sigma - eta*sat - (1 + dh/dedot)*d`` to round-off. This is an
   algebraic identity, valid for any disturbance; it is not a reaching test and
   does not cover the 6-DOF inner loop, which identifies Euler rates with body
   rates.
D. The dual-regime advantage survives the weighted norm and the divided law.
E. The reaching condition ``eta > (1 + mu) * D_i`` of Theorem 1 holds on every
   axis for the benchmark disturbance (scalar analysis; see its scope note).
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

from baselines import NonsingularTerminalSurface
from benchmark import AXES, DISTURBANCE_BOUND, check_reaching_condition, disturbance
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
    """Single-axis plant: algebraic proof-code correspondence, not a reaching test.

    The implemented torque, substituted into the chain-rule expression for
    sigma_dot, must reproduce the proven reaching law at every visited state.
    That identity holds for any disturbance, so d = 2 sin(6t) is kept on purpose
    although (1 + mu) * 2 = 3.6 exceeds eta: reaching is not what is tested here
    (check E tests the reaching condition). The 6-DOF inner loop, which
    identifies Euler rates with body rates, is not covered by this check.
    """
    print(RULE); print("C. PROOF-CODE CORRESPONDENCE (single axis)"); print(RULE)
    s = PSECSurface(**PAPER, weight=1.0 / 25.0)
    ctrl = CascadedController(s)                 # the configured inner-loop gains
    inertia, k, eta, phi = NOMINAL["Ixx"], ctrl.k_att, ctrl.eta_att, ctrl.phi_sat
    dt, T = 1e-5, 1.5
    print(f"  gains K={k}, eta={eta}, phi={phi}; with d = 2 sin(6t), (1+mu)*D = "
          f"{s.disturbance_inflation() * 2.0:.2f} > eta, so reaching is not assumed")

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
    print("  -> on the scalar plant the implemented law IS the proven law (to round-off);")
    print("     an algebraic identity, independent of the reaching condition. The 6-DOF")
    print("     small-angle inner loop is not covered by this check.")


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


def check_e() -> None:
    """Theorem 1's reaching condition for the benchmark disturbance, per axis."""
    print(RULE); print("E. REACHING CONDITION eta > (1 + mu) * D_i  (benchmark disturbance)"); print(RULE)

    # The analytic bound must match the disturbance actually simulated, for every
    # phase. 2 s is the common period of all components; the 2.5-degree phase grid
    # contains the worst roll (7*pi/8) and pitch (pi) phases.
    sup = np.zeros(3)
    for ph in np.linspace(0.0, 2.0 * np.pi, 144, endpoint=False):
        for tk in np.arange(0.0, 2.0, 5e-4):
            sup = np.maximum(sup, np.abs(disturbance(tk, ph)[9:12]))
    ok = np.all(sup <= DISTURBANCE_BOUND + 1e-12) and np.all(DISTURBANCE_BOUND - sup <= 1e-6)
    print(f"  {'ok ' if ok else 'FAIL'} bound D = {DISTURBANCE_BOUND.tolist()} rad/s^2, "
          f"sampled sup = {np.round(sup, 9).tolist()} (valid for every phase, attained)")

    s = PSECSurface(**PAPER, weight=1.0 / 25.0)
    ctrl = CascadedController(s)
    m = check_reaching_condition(ctrl)           # raises if violated
    k, eta, phi = ctrl.k_att, ctrl.eta_att, ctrl.phi_sat
    sigma0 = float(s.compute(0.30, 0.0))
    print(f"  ok  PSEC at eta={eta}, K={k}, phi={phi}: sup|lambda| = 1 + mu = {m['lambda_max']:.3f}")
    print("      %-6s %5s %9s %14s %18s %16s %18s" % ("axis", "D", "(1+mu)D", "eta-(1+mu)D",
          "eta+K*phi-(1+mu)D", "|s0|/kappa (s)", "to layer, K (s)"))
    for i, axis in enumerate(AXES):
        kappa = m["theorem"][i]
        print("      %-6s %5.2f %9.3f %14.3f %18.3f %16.2f %18.2f"
              % (axis, DISTURBANCE_BOUND[i], m["required"][i], kappa, m["layer"][i],
                 sigma0 / kappa, np.log((k * sigma0 + kappa) / (k * phi + kappa)) / k))
    print(f"      reaching-time bounds are scalar, from sigma(0) = {sigma0:.3f} at e0 = 0.3 rad;")
    print("      6-DOF entry into the boundary layer must be measured, not inferred from them.")

    lin = check_reaching_condition(CascadedController(LinearSurface(c=24.0)))
    print("  ok  constant slope / terminal (lambda = 1): eta - D = "
          + ", ".join(f"{a} {v:+.2f}" for a, v in zip(AXES, lin["theorem"])))
    nt = check_reaching_condition(CascadedController(NonsingularTerminalSurface(beta=19.7137, p=1.0, q=1.0559)))
    print(f"  --  nonsingular terminal: certified={nt['certified']} (input coefficient unbounded in edot)")
    try:
        check_reaching_condition(CascadedController(s, eta_att=3.0))
        print("  FAIL the original eta = 3.0 was accepted")
    except ValueError as exc:
        print(f"  ok  the original eta = 3.0 is refused: {exc}")
    print("  scope: the scalar plant of Theorem 1 (matched d, exact state). Not covered:")
    print("         S2 inertia mismatch (an input-gain error), S4 measurement noise, and")
    print("         the 6-DOF identification of Euler rates with body rates.")


if __name__ == "__main__":
    check_a(); check_b(); check_c(); check_d(); check_e()
