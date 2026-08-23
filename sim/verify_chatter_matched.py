"""The decisive test: equalise chattering, then compare accuracy.

The proposed surface's remaining claim is a lower chattering index. But
chattering is cheaply bought by widening the boundary layer. So the honest
comparison holds CHATTERING fixed and asks which surface is then more accurate.

Protocol: sweep the boundary layer phi_s of the tuned terminal surface until its
chattering index under noise matches that of the proposed surface, then compare
steady-state accuracy at that operating point. Peak torque is reported so that
neither surface is buying the match with actuator effort.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import numpy as np

from baselines import TerminalSurface
from benchmark import Scenario, simulate_ensemble
from controller import CascadedController
from psec_surface import PSECSurface

PHASES = np.linspace(0.0, 2.0 * np.pi, 3, endpoint=False)
CAP, MU = 24.0, 0.8
S1 = Scenario("S1", e0=0.30)
S4 = Scenario("S4", e0=0.30, noise_att=1e-3, noise_rate=5e-3)

_orig_init = CascadedController.__init__


def evaluate(surface, phi_s: float):
    """Evaluate a surface with a specified boundary-layer thickness."""
    import benchmark

    class _Patched(CascadedController):
        def __init__(self, s, **kw):
            kw.setdefault("phi_sat", phi_s)
            super().__init__(s, **kw)

    real = benchmark.CascadedController
    benchmark.CascadedController = _Patched
    try:
        a = simulate_ensemble(surface, S1, PHASES)
        b = simulate_ensemble(surface, S4, PHASES)
    finally:
        benchmark.CascadedController = real
    return a["peak_torque"][0], a["ss_rms"][0] * 1e3, b["ss_rms"][0] * 1e3, b["chatter"][0] * 1e-3


psec = PSECSurface(alpha=8.0, beta=16.0, gamma=168.0, weight=(4 * MU / 16.0) ** 2)
term = TerminalSurface(beta=7.0979, p=0.5082, q=1.0, gain_cap=CAP)

pk_p, rms1_p, rms4_p, ch_p = evaluate(psec, 0.05)
print("=" * 94)
print("REFERENCE: proposed surface at the nominal boundary layer phi_s = 0.05")
print("=" * 94)
print("  peak %.1f mN.m | ss-RMS(S1) %.4f mrad | ss-RMS(S4) %.4f mrad | chatter %.1f N.m/s"
      % (pk_p, rms1_p, rms4_p, ch_p))

print("\n" + "=" * 94)
print("TUNED TERMINAL SURFACE, boundary layer swept to match that chattering")
print("=" * 94)
print("  %-10s %11s %14s %14s %13s" % ("phi_s", "peak(mN.m)", "ss-RMS S1", "ss-RMS S4", "chatter S4"))
best = None
for phi in (0.05, 0.10, 0.20, 0.40, 0.80, 1.60):
    pk, r1, r4, ch = evaluate(term, phi)
    print("  %-10.2f %11.1f %14.4f %14.4f %13.1f" % (phi, pk, r1, r4, ch))
    if best is None or abs(ch - ch_p) < abs(best[4] - ch_p):
        best = (phi, pk, r1, r4, ch)

print("\n" + "=" * 94)
print("VERDICT AT MATCHED CHATTERING")
print("=" * 94)
phi, pk_t, r1_t, r4_t, ch_t = best
print("  terminal at phi_s=%.2f: chatter %.1f vs proposed %.1f  (match to %.1f%%)"
      % (phi, ch_t, ch_p, 100 * abs(ch_t - ch_p) / ch_p))
print("  ss-RMS S1 : proposed %.4f  vs  terminal %.4f  ->  %s"
      % (rms1_p, r1_t,
         ("terminal better by %.1fx" % (rms1_p / r1_t)) if r1_t < rms1_p
         else ("PROPOSED better by %.1fx" % (r1_t / rms1_p))))
print("  ss-RMS S4 : proposed %.4f  vs  terminal %.4f  ->  %s"
      % (rms4_p, r4_t,
         ("terminal better by %.2fx" % (rms4_p / r4_t)) if r4_t < rms4_p
         else ("PROPOSED better by %.2fx" % (r4_t / rms4_p))))
print("  peak      : proposed %.1f  vs  terminal %.1f" % (pk_p, pk_t))
