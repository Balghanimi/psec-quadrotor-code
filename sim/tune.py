"""Equal-effort tuning utility for the terminal baselines and an exploratory PSEC search.

So that no baseline carries merely textbook parameters, the terminal and
nonsingular-terminal surfaces are optimised by the same differential-evolution
procedure and the same objective as each other.

This script also provides an exploratory three-parameter PSEC search for design
study purposes. Its slope bounds are deliberately wider than the common
maximum-gain cap, so its PSEC output is *not* the configuration reported in the
manuscript and is stored under the key "PSEC (exploratory)". The reported PSEC design is fixed separately at
alpha=8, beta=16, gamma=168 and a=1/25 so that the far- and near-origin slope
limits and the well-posedness margin remain explicit. Section 6 reports the
sensitivity of that design to gamma rather than calling the exploratory search a
unique optimum.

Objective: minimise steady-state attitude RMS subject to the peak transient
torque not exceeding a common budget. Exponents are tuned as continuous ratios;
only p/q (resp. q/p) enters the terminal-surface definitions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import numpy as np
from scipy.optimize import differential_evolution

from baselines import DEFAULT_GAIN_CAP, NonsingularTerminalSurface, TerminalSurface
from benchmark import Scenario, simulate
from psec_surface import PSECSurface

RESULTS = _HERE.parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

TUNE_SCENARIO = Scenario("tune", e0=0.30, dt=1e-3)
PEAK_BUDGET = 207.5          # mN.m -- common tuning budget
TARGET_EVALS = 320           # approximately identical for each problem
MU = 0.8                     # exploratory PSEC search keeps this coupling margin fixed


def _score(surface) -> float:
    try:
        m = simulate(surface, TUNE_SCENARIO, phase=0.0, seed=0)
    except (ValueError, FloatingPointError):
        return 1e3
    if not np.isfinite(m.ss_rms) or not np.isfinite(m.peak_torque):
        return 1e3
    penalty = max(0.0, m.peak_torque - PEAK_BUDGET) / PEAK_BUDGET
    return m.ss_rms * 1e3 + 10.0 * penalty          # mrad + penalty


def _psec(v):
    """Exploratory PSEC search; not the source of the headline paper parameters."""
    alpha, beta, gamma = v
    weight = (4.0 * MU / beta) ** 2                 # keeps beta*sqrt(a) = 4*MU < 4
    try:
        return _score(PSECSurface(alpha=alpha, beta=beta, gamma=gamma, weight=weight))
    except ValueError:
        return 1e3                                  # violates alpha > beta/8


def _tsm(v):
    beta, ratio = v
    return _score(TerminalSurface(beta=beta, p=float(ratio), q=1.0,
                                  gain_cap=DEFAULT_GAIN_CAP))


def _ntsm(v):
    beta, ratio = v
    return _score(NonsingularTerminalSurface(beta=beta, p=1.0, q=float(ratio),
                                             gain_cap=DEFAULT_GAIN_CAP))


PROBLEMS = {
    "PSEC (exploratory)": (_psec, [(2.0, 20.0), (2.0, 40.0), (1.0, 200.0)]),
    "Terminal": (_tsm, [(1.0, 60.0), (0.30, 0.95)]),
    "Nonsingular terminal": (_ntsm, [(1.0, 60.0), (1.05, 1.95)]),
}


def main() -> None:
    out = {}
    for name, (fn, bounds) in PROBLEMS.items():
        ndim = len(bounds)
        popsize = 12
        maxiter = max(int(round(TARGET_EVALS / (popsize * ndim))) - 1, 1)
        evals = (maxiter + 1) * popsize * ndim
        print(f"\n{name}: {ndim} parameters, popsize {popsize}, maxiter {maxiter} "
              f"-> {evals} objective evaluations")
        res = differential_evolution(
            fn, bounds, popsize=popsize, maxiter=maxiter, tol=0.0,
            seed=0, polish=False, workers=-1, updating="deferred",
        )
        print(f"  best score {res.fun:.4f}   parameters {np.round(res.x, 4).tolist()}")
        out[name] = dict(score=float(res.fun), x=res.x.tolist(), evals=evals)

    path = RESULTS / "tuning.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
