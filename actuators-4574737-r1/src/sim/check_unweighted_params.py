"""Does the unweighted parameterisation actually go singular on this trajectory?

The manuscript argues that the weight `a` is a structural necessity, not a
tuning refinement. That argument is much stronger if the SAME dual-regime
trajectory drives lambda = 1 + dh/dedot through zero under the unweighted
parameters (beta=16, a=1, mu=4) while staying well inside the certified band
under the weighted ones (a=1/25, mu=0.8).

PSECSurface refuses a=1 by construction, so the check builds the unweighted
surface with validation bypassed -- which is exactly the point.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import numpy as np
from opensmc.plants.quadrotor import Quadrotor6DOF

from benchmark import P_REF, disturbance
from controller import NOMINAL, CascadedController, rk4
from psec_surface import PSECSurface


def unchecked(alpha: float, beta: float, gamma: float, weight: float) -> PSECSurface:
    """Build a PSECSurface bypassing __post_init__ validation."""
    s = PSECSurface.__new__(PSECSurface)
    for k, v in dict(alpha=alpha, beta=beta, gamma=gamma, weight=weight).items():
        object.__setattr__(s, k, v)
    return s


def run(surface, e0: float = 0.30, T: float = 6.0, dt: float = 5e-4):
    quad = Quadrotor6DOF(**NOMINAL)
    ctrl = CascadedController(surface)
    x = np.zeros(12); x[:3] = P_REF; x[3:6] = e0
    t = 0.0
    lam, ts = [], []
    for _ in range(int(T / dt)):
        u = ctrl.compute(t, x, P_REF, np.zeros(3), np.zeros(3), 0.0)
        lam.append(ctrl.last_coef.copy()); ts.append(t)
        x = rk4(quad, t, x, u, disturbance(t, 0.0), dt)
        t += dt
        if not np.all(np.isfinite(x)):
            return np.asarray(ts), np.asarray(lam), True
    return np.asarray(ts), np.asarray(lam), False


CASES = [
    ("repaired  a=1/25 (mu=0.8)", unchecked(8.0, 16.0, 168.0, 1.0 / 25.0)),
    ("published a=1    (mu=4.0)", unchecked(8.0, 16.0, 168.0, 1.0)),
    ("published a=1, gamma=20   ", unchecked(8.0, 16.0, 20.0, 1.0)),
]

print("=" * 88)
print("INPUT COEFFICIENT lambda = 1 + dh/dedot ALONG THE DUAL-REGIME TRAJECTORY")
print("=" * 88)
print("  %-28s %10s %10s %12s %10s" % ("configuration", "min", "max", "sign flips", "diverged"))
for name, surf in CASES:
    ts, lam, div = run(surf)
    mn, mx = lam.min(), lam.max()
    flips = int(np.sum(np.diff(np.sign(lam.min(axis=1))) != 0))
    print("  %-28s %10.3f %10.3f %12d %10s"
          % (name, mn, mx, flips, "YES" if div else "no"))
    if mn <= 0:
        first = ts[np.argmax(lam.min(axis=1) <= 0)]
        print(f"      -> lambda first reaches zero at t = {first:.3f} s; "
              f"the reaching law is sign-inverted beyond that point")
print("=" * 88)
print("mu = beta*sqrt(a)/4 is the certified bound; lambda lies in [1-mu, 1+mu].")
