"""Full-fidelity re-evaluation of the tuned surfaces, with a common gain cap.

Two things must be checked before any conclusion is drawn from tune.py:

1. UNEQUAL CEILINGS. The exploratory PSEC search in tune.py bounds beta up to
   40, so its maximum effective gain alpha+beta can reach 51.1, while the
   terminal surfaces are capped at 24. Its output is therefore not comparable
   with the baselines and is not the reported configuration. Here every surface
   is held to the SAME ceiling.

2. The tuning objective ignored chattering, which is the proposed surface's only
   remaining advantage. It is measured here under the noise scenario.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import numpy as np

from baselines import NonsingularTerminalSurface, TerminalSurface
from benchmark import Scenario, simulate_ensemble
from psec_surface import LinearSurface, PSECSurface

PHASES = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
CAP = 24.0
MU = 0.8

S1 = Scenario("S1 nominal", e0=0.30)
S4 = Scenario("S4 noise", e0=0.30, noise_att=1e-3, noise_rate=5e-3)


def psec(alpha: float, beta: float, gamma: float) -> PSECSurface:
    return PSECSurface(alpha=alpha, beta=beta, gamma=gamma,
                       weight=(4.0 * MU / beta) ** 2)


# Proposed surface re-tuned under the common ceiling alpha+beta <= CAP:
# the free tuned optimum used beta=40 (ceiling 51.1) and is reported separately
# as an upper bound on what the proposal could achieve if uncapped.
CANDIDATES = [
    ("Linear c=14 (matched peak)", LinearSurface(c=14.0)),
    ("Linear c=24 (= cap)", LinearSurface(c=24.0)),
    ("PSEC nominal 8/16/20", psec(8.0, 16.0, 20.0)),
    ("PSEC tuned, capped 8/16/168", psec(8.0, 16.0, 168.0)),
    ("PSEC tuned, UNCAPPED 11/40/168", psec(11.1102, 39.9942, 167.992)),
    ("Terminal nominal", TerminalSurface(beta=10.0, p=5.0, q=7.0, gain_cap=CAP)),
    ("Terminal TUNED", TerminalSurface(beta=7.0979, p=0.5082, q=1.0, gain_cap=CAP)),
    ("NTSM TUNED", NonsingularTerminalSurface(beta=19.7137, p=1.0, q=1.0559, gain_cap=CAP)),
]


def main() -> None:
    print("=" * 100)
    print("FULL-FIDELITY RE-EVALUATION  (dt=5e-4, 5 phase draws, common gain cap = %.0f)" % CAP)
    print("=" * 100)
    print("  %-32s %11s %14s %13s %13s" %
          ("surface", "peak S1", "ss-RMS S1", "ss-RMS S4", "chatter S4"))
    print("  %-32s %11s %14s %13s %13s" %
          ("", "(mN.m)", "(mrad)", "(mrad)", "(N.m/s)"))
    rows = []
    for name, surf in CANDIDATES:
        a = simulate_ensemble(surf, S1, PHASES)
        b = simulate_ensemble(surf, S4, PHASES)
        rows.append((name, a["peak_torque"][0], a["ss_rms"][0] * 1e3,
                     b["ss_rms"][0] * 1e3, b["chatter"][0] * 1e-3))
        print("  %-32s %11.1f %14.4f %13.4f %13.1f" % rows[-1])

    print("\n" + "=" * 100)
    print("HEAD TO HEAD: best capped proposal vs best capped terminal")
    print("=" * 100)
    p = [r for r in rows if r[0] == "PSEC tuned, capped 8/16/168"][0]
    t = [r for r in rows if r[0] == "Terminal TUNED"][0]
    print("  peak torque S1 : PSEC %.1f  vs  Terminal %.1f   -> PSEC %+.1f%%"
          % (p[1], t[1], 100 * (p[1] - t[1]) / t[1]))
    print("  ss-RMS     S1 : PSEC %.4f vs Terminal %.4f  -> Terminal better by %.1fx"
          % (p[2], t[2], p[2] / t[2] if t[2] > 0 else float("inf")))
    print("  chatter    S4 : PSEC %.1f  vs  Terminal %.1f   -> PSEC %+.1f%%"
          % (p[4], t[4], 100 * (p[4] - t[4]) / t[4]))
    print("\n  The proposal's case rests on the chattering column. If PSEC is not")
    print("  materially lower there, the surface has no defensible advantage.")


if __name__ == "__main__":
    main()
