"""Dual-regime benchmark: upset recovery while holding hover under disturbance.

A scenario confined to small attitude errors never moves the energy-coupled gain
away from its near-origin value, which reduces any reported advantage to a
comparison against a lower constant gain. This benchmark therefore spans BOTH
gain regimes in a single run, the only setting in which a state-dependent
surface can outperform every constant gain:

    peak transient torque  is monotone increasing in c_eff at large error
    steady-state accuracy  is monotone improving in c_eff at small error

A constant gain ties the two together; a state-dependent gain separates them.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_VENDOR = _HERE.parent          # repository root, in case opensmc sits beside sim/
for _p in (str(_HERE), str(_VENDOR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from opensmc.plants.quadrotor import Quadrotor6DOF

from baselines import IntegralSurface, TerminalSurface
from controller import NOMINAL, CascadedController, rk4
from psec_surface import LinearSurface

P_REF = np.array([0.5, 0.0, 1.0])
TRANSIENT_END = 3.0
STEADY_START = 10.0


@dataclass(frozen=True)
class Scenario:
    """One benchmark condition."""

    name: str
    e0: float = 0.30
    inertia_scale: float = 1.0
    noise_att: float = 0.0
    noise_rate: float = 0.0
    tau_max: float | None = None
    duration: float = 15.0
    dt: float = 5e-4


@dataclass(frozen=True)
class Metrics:
    """Performance summary of one run."""

    peak_torque: float          # mN.m, max |tau| over the transient window
    ss_rms: float               # rad, RMS attitude error over the steady window
    settle: float               # s, 2% band on the attitude error norm
    chatter: float              # mN.m/s, RMS torque rate over the steady window
    energy: float               # (N.m)^2 s, integral of tau^2
    sat_fraction: float         # fraction of steps with torque saturation


def disturbance(t: float, phase: float) -> np.ndarray:
    """Bounded sinusoidal attitude disturbance, ``|d_i| <= DISTURBANCE_BOUND[i]`` (rad/s^2).

    It enters the body angular accelerations of the plant, so it is the matched
    disturbance ``d`` of Assumption 1 on each axis.
    """
    d = np.zeros(12)
    d[9] = 1.2 * np.sin(3 * np.pi * t + phase) + 0.6 * np.cos(7 * np.pi * t + phase)
    d[10] = 1.0 * np.cos(4 * np.pi * t + phase) + 0.5 * np.sin(6 * np.pi * t + phase)
    d[11] = 0.4 * np.sin(2 * np.pi * t + phase)
    return d


# Per-axis bound D_i = sup_t |d_i(t)| of `disturbance`, valid for every phase:
# the sum of each axis' sinusoid amplitudes (triangle inequality). It is attained,
# on roll at phase 7*pi/8 (t = 1.875 s) and on pitch at phase pi (t = 0.25 s), so
# it is tight rather than conservative. Roll is the binding axis.
DISTURBANCE_BOUND = np.array([1.8, 1.5, 0.4])      # 1.2 + 0.6, 1.0 + 0.5, 0.4
AXES = ("roll", "pitch", "yaw")


def input_coefficient_bound(surface) -> float | None:
    """Certified ``sup |lambda|`` of a surface's input coefficient, or ``None``.

    ``1 + beta*sqrt(a)/4`` for the proposed surface, 1 for surfaces whose input
    coefficient is identically one, and ``None`` when no finite bound exists:
    the nonsingular terminal coefficient grows without bound in ``|edot|``, so
    the reaching theorem gives no condition for it.
    """
    if hasattr(surface, "input_coefficient_bounds"):
        return float(surface.input_coefficient_bounds()[1])
    if isinstance(surface, (LinearSurface, TerminalSurface, IntegralSurface)):
        return 1.0
    return None


def reaching_margins(ctrl: CascadedController, bound: np.ndarray = DISTURBANCE_BOUND) -> dict:
    """Per-axis margins of the reaching condition at the controller's configured gains.

    ``theorem``  ``eta - sup|lambda| * D_i``: Theorem 1 (ideal switching; finite-time
                 reaching of sigma = 0) requires this to be positive.
    ``layer``    ``eta + k*phi - sup|lambda| * D_i``: entry into, and invariance of,
                 ``|sigma| <= phi`` under the boundary layer, using the ``k*sigma`` term.

    Both margins belong to the scalar analysis: a matched disturbance bounded by
    ``D_i`` and exact state measurement. They are not a guarantee for the
    benchmark scenarios beyond that: the plant inertia mismatch of S2 is an
    input-gain error, the measurement noise of S4 perturbs sigma, edot and lambda
    themselves, and the 6-DOF inner loop identifies Euler rates with body rates.
    """
    lam = input_coefficient_bound(ctrl.surface)
    out = dict(eta=ctrl.eta_att, k=ctrl.k_att, phi=ctrl.phi_sat,
               bound=np.asarray(bound, dtype=float).tolist(), lambda_max=lam)
    if lam is None:
        return dict(out, certified=False, required=None, theorem=None, layer=None)
    required = lam * np.asarray(bound, dtype=float)
    return dict(out, certified=True, required=required.tolist(),
                theorem=(ctrl.eta_att - required).tolist(),
                layer=(ctrl.eta_att + ctrl.k_att * ctrl.phi_sat - required).tolist())


def check_reaching_condition(ctrl: CascadedController,
                             bound: np.ndarray = DISTURBANCE_BOUND) -> dict:
    """Raise ``ValueError`` if Theorem 1's ``eta > sup|lambda| * D_i`` fails on any axis.

    Surfaces without a certified input-coefficient bound are reported, not refused.
    """
    m = reaching_margins(ctrl, bound)
    if m["certified"] and min(m["theorem"]) <= 0.0:
        i = int(np.argmin(m["theorem"]))
        raise ValueError(
            f"reaching condition violated on {AXES[i]}: eta={m['eta']} <= "
            f"sup|lambda|*D = {m['lambda_max']:.3f}*{m['bound'][i]:.3f} = {m['required'][i]:.3f}")
    return m


def simulate(surface, scenario: Scenario, phase: float = 0.0, seed: int = 0) -> Metrics:
    """Run one dual-regime trial and return its metrics.

    The plant carries the perturbed inertia while the controller keeps the
    nominal value, so ``inertia_scale != 1`` is a genuine model mismatch.
    """
    plant_inertia = {k: NOMINAL[k] * scenario.inertia_scale for k in ("Ixx", "Iyy", "Izz")}
    quad = Quadrotor6DOF(**{**NOMINAL, **plant_inertia})
    ctrl = CascadedController(surface, tau_max=scenario.tau_max)

    rng = np.random.default_rng(seed)
    x = np.zeros(12)
    x[:3] = P_REF
    x[3:6] = scenario.e0

    n = int(scenario.duration / scenario.dt)
    ts = np.empty(n)
    tau = np.empty((n, 3))
    att = np.empty((n, 3))
    sat_hits = 0
    t = 0.0

    for k in range(n):
        xm = x.copy()
        if scenario.noise_att > 0.0:
            xm[3:6] += rng.normal(0.0, scenario.noise_att, 3)
        if scenario.noise_rate > 0.0:
            xm[9:12] += rng.normal(0.0, scenario.noise_rate, 3)

        u = ctrl.compute(t, xm, P_REF, np.zeros(3), np.zeros(3), 0.0)
        sat_hits += int(ctrl.saturated)

        ts[k] = t
        tau[k] = u[1:4]
        att[k] = ctrl.last_e_att

        x = rk4(quad, t, x, u, disturbance(t, phase), scenario.dt)
        t += scenario.dt
        if not np.all(np.isfinite(x)):
            return Metrics(np.inf, np.inf, np.inf, np.inf, np.inf, 1.0)

    transient = ts <= TRANSIENT_END
    steady = ts >= STEADY_START
    nrm = np.linalg.norm(att, axis=1)

    above = np.where(nrm > 0.02 * nrm[0])[0]
    settle = (above[-1] + 1) * scenario.dt if len(above) else 0.0
    if len(above) and above[-1] >= n - 2:
        settle = np.inf

    dtau = np.diff(tau[steady], axis=0) / scenario.dt

    return Metrics(
        peak_torque=float(np.abs(tau[transient]).max() * 1e3),
        ss_rms=float(np.sqrt((nrm[steady] ** 2).mean())),
        settle=float(settle),
        chatter=float(np.sqrt((dtau**2).mean()) * 1e3),
        energy=float((tau**2).sum() * scenario.dt),
        sat_fraction=sat_hits / n,
    )


def simulate_ensemble(surface, scenario: Scenario, phases: np.ndarray) -> dict[str, tuple[float, float]]:
    """Mean and standard deviation of each metric over a set of disturbance phases."""
    runs = [simulate(surface, scenario, phase=float(p), seed=i)
            for i, p in enumerate(phases)]
    out: dict[str, tuple[float, float]] = {}
    for fieldname in ("peak_torque", "ss_rms", "settle", "chatter", "energy", "sat_fraction"):
        vals = np.array([getattr(r, fieldname) for r in runs], dtype=float)
        finite = vals[np.isfinite(vals)]
        out[fieldname] = ((float(finite.mean()), float(finite.std()))
                          if finite.size else (float("inf"), 0.0))
    return out
