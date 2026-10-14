"""Step 6B-1 optimisation evaluator (pilot). One parameter vector -> one archive record.

Exact-kinematics law; K = 5, eta_att = 3.5, phi_s = 0.05, outer PD 6/4, Ts = 0.5 ms, one RK4 plant step
per sample, S1 (nominal plant, no noise). The controller only ever sees its own measured state; in S1 that
equals the true state. Objective windows are those of the Step-5 benchmark:
  peak commanded torque over [0, 3] s (samples k = 0..6000 inclusive),
  true steady-state RMS of the attitude-error norm over [10, 15) s (k >= 20000),
  settling: last sample with |e| > 2 % of |e(0)|, plus one sample.
Units: torque mN.m, error mrad, time s. Every candidate, valid or not, returns a complete record.
"""

from __future__ import annotations

import math
import time

import numpy as np
from opensmc.plants.quadrotor import Quadrotor6DOF

from baselines import NonsingularTerminalSurface, TerminalSurface
from benchmark import P_REF, disturbance
from controller import NOMINAL, rk4
from exact_kinematics import ExactKinematicsController
from psec_surface import LinearSurface, PSECSurface

E0S = (0.1, 0.2, 0.3, 0.5)
FULL_E0 = 0.3
TS = 5e-4
N_FULL = int(15.0 / TS)                       # 30000 samples, t = 0 .. 14.9995 s (as Step 5)
N_TR = int(round(3.0 / TS)) + 1               # 6001 samples, t = 0 .. 3.0 s (peak window incl. t = 3 s)
K_ST, K_ALT0, K_ALT1, K_SYNC = 20000, 12000, 20000, 22000
SETTLE_BAND = 0.02
MU_MAX = 0.8                                  # selected conservative search restriction (not a certificate)

FAMILIES = {
    "Linear": dict(names=("c",), lo=(2.0,), hi=(60.0,)),
    "PSEC_U": dict(names=("alpha", "beta", "log10_gamma", "mu"), lo=(1.0, 1.0, 0.0, 0.05), hi=(40.0, 50.0, 3.5, 0.8),
                   slope_max=60.0),
    "PSEC_R": dict(names=("alpha", "beta", "log10_gamma", "mu"), lo=(1.0, 1.0, 0.0, 0.05), hi=(24.0, 23.0, 3.5, 0.8),
                   slope_max=24.0),
    "TSM": dict(names=("log10_beta", "r"), lo=(-0.3, 0.30), hi=(2.0, 0.95)),
    "NTSM": dict(names=("log10_beta", "q_over_p"), lo=(-0.3, 1.05), hi=(2.0, 1.95)),
}


def decode(family: str, x) -> tuple[object | None, dict, list[str]]:
    """Map a raw vector to a surface; list every violated validity condition (empty list = valid)."""
    spec = FAMILIES[family]
    x = [float(v) for v in x]
    if len(x) != len(spec["names"]) or not all(math.isfinite(v) for v in x):
        return None, {}, ["non-finite or wrong-length parameter vector"]
    viol = [f"{n}={v:.6g} outside [{lo:g}, {hi:g}]" for n, v, lo, hi in zip(spec["names"], x, spec["lo"], spec["hi"])
            if not lo <= v <= hi]
    if family == "Linear":
        params = dict(c=x[0])
        surf = LinearSurface(c=x[0]) if x[0] > 0 else None
    elif family.startswith("PSEC"):
        alpha, beta, lg, mu = x
        gamma, a = 10.0 ** lg, (4.0 * mu / beta) ** 2 if beta > 0 else math.inf
        params = dict(alpha=alpha, beta=beta, gamma=gamma, a=a, mu=mu, slope_max=alpha + beta,
                      min_dsigma_de=alpha - beta / 8.0, lambda_bounds=[1.0 - mu, 1.0 + mu])
        if not alpha - beta / 8.0 > 0.0:
            viol.append("alpha > beta/8 violated: dsigma/de is not strictly positive everywhere")
        if not mu < 1.0:
            viol.append("well-posedness beta*sqrt(a) < 4 violated (mu >= 1): lambda may vanish")
        if mu > MU_MAX:
            viol.append(f"mu = {mu:.4g} exceeds the selected search restriction {MU_MAX}")
        if alpha + beta > spec["slope_max"] + 1e-12:
            viol.append(f"slope bound alpha + beta <= {spec['slope_max']:g} violated")
        surf = None
        if not viol:
            surf = PSECSurface(alpha=alpha, beta=beta, gamma=gamma, weight=a)
    elif family == "TSM":
        beta, r = 10.0 ** x[0], x[1]
        params = dict(beta=beta, r=r, implementation="dsigma/de capped at 24 in the law (published); |e| floor 1e-12")
        if not 0.0 < r < 1.0:
            viol.append("terminal exponent must satisfy 0 < r < 1")
        surf = TerminalSurface(beta=beta, p=r, q=1.0) if not viol else None
    elif family == "NTSM":
        beta, qp = 10.0 ** x[0], x[1]
        params = dict(beta=beta, q_over_p=qp, implementation="lambda floored at 1/24 (published); sigma in rad")
        if not 1.0 < qp < 2.0:
            viol.append("nonsingular exponent must satisfy 1 < q/p < 2")
        surf = NonsingularTerminalSurface(beta=beta, p=1.0, q=qp) if not viol else None
    else:
        raise KeyError(family)
    return surf, params, viol


def simulate(surface, e0: float, n: int, phase: float, Ts: float = TS):
    quad = Quadrotor6DOF(**NOMINAL)
    ctl = ExactKinematicsController(surface)
    x = np.zeros(12); x[:3] = P_REF; x[3:6] = e0
    zero = np.zeros(3)
    tau, err, ed, lam = (np.empty((n, 3)) for _ in range(4))
    t = 0.0
    for k in range(n):
        u = ctl.compute(t, x, P_REF, zero, zero, 0.0)
        tau[k], err[k], ed[k], lam[k] = u[1:4], ctl.last_e_att, ctl.last_ed_att, ctl.last_coef
        x = rk4(quad, t, x, u, disturbance(t, phase), Ts)
        t += Ts
        if not np.all(np.isfinite(x)):
            raise FloatingPointError(f"non-finite state at t = {t:.4f} s")
    return tau, err, ed, lam


def _settle(err: np.ndarray, Ts: float) -> float:
    nrm = np.linalg.norm(err, axis=1)
    above = np.flatnonzero(nrm > SETTLE_BAND * nrm[0])
    if not len(above):
        return 0.0
    if above[-1] >= len(nrm) - 2:
        return math.inf
    return float((above[-1] + 1) * Ts)


def _hf(tau: np.ndarray, Ts: float) -> tuple[float, float]:
    y = tau - tau.mean(axis=0)
    N = y.shape[0]
    P = np.abs(np.fft.rfft(y, axis=0)) ** 2 / N ** 2
    P[1:(N + 1) // 2] *= 2.0
    f = np.fft.rfftfreq(N, Ts)
    band = lambda lo: float(np.sqrt(P[f > lo].sum(axis=0).mean()) * 1e3)
    return band(10.0), band(50.0)


def _modified_fraction(surface, e: np.ndarray, ed: np.ndarray) -> float | None:
    """Fraction of steady samples where the implemented law differs from the ideal surface law (cap / floor)."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        if isinstance(surface, TerminalSurface):
            r = surface.p / surface.q
            return float((surface.beta * r * np.abs(e) ** (r - 1.0) > surface.gain_cap).mean())
        if isinstance(surface, NonsingularTerminalSurface):
            r = surface.q / surface.p
            return float(((r / surface.beta) * np.abs(ed) ** (r - 1.0) < 1.0 / surface.gain_cap).mean())
    return 0.0


def evaluate(family: str, x, phase: float, Ts: float = TS) -> dict:
    t0 = time.perf_counter()
    surf, params, viol = decode(family, x)
    rec = dict(family=family, x=[float(v) for v in x], params=params, valid=not viol, violations=viol,
               scenario="S1", phase=float(phase), Ts=Ts, runs={}, rms_true_mrad=None, rms_true_alt_mrad=None,
               hf10_mNm=None, hf50_mNm=None, lambda_range=None, max_feedforward_slope=None,
               modified_fraction_steady=None, feasible=False, failure=None)
    if viol:
        rec["failure"] = "invalid parameters"
        rec["wall_s"] = time.perf_counter() - t0
        return rec
    failures = []
    for e0 in E0S:
        n = N_FULL if e0 == FULL_E0 else N_TR
        try:
            tau, err, ed, lam = simulate(surf, e0, n, phase, Ts)
        except (FloatingPointError, ValueError) as exc:
            rec["runs"][str(e0)] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
            failures.append(f"e0={e0}: {type(exc).__name__}")
            continue
        tr = np.abs(tau[:N_TR])
        k = int(np.argmax(tr.max(axis=1)))
        rec["runs"][str(e0)] = dict(ok=True, peak_mNm=float(tr.max() * 1e3), peak_time_s=k * Ts,
                                    peak_axis=int(np.argmax(tr[k])), settle_s=_settle(err, Ts))
        if e0 == FULL_E0:
            nrm2 = np.linalg.norm(err, axis=1) ** 2
            rec["rms_true_mrad"] = float(np.sqrt(nrm2[K_ST:].mean()) * 1e3)
            rec["rms_true_alt_mrad"] = float(np.sqrt(nrm2[K_ALT0:K_ALT1].mean()) * 1e3)
            rec["hf10_mNm"], rec["hf50_mNm"] = _hf(tau[K_SYNC:], Ts)
            rec["lambda_range"] = [float(lam.min()), float(lam.max())]
            F = np.array([surf.dsigma_de(e, d) for e, d in zip(err[::50], ed[::50])], dtype=float)
            rec["max_feedforward_slope"] = float(np.max(F / np.maximum(lam[::50], 1e-12)))
            rec["modified_fraction_steady"] = _modified_fraction(surf, err[K_ST:], ed[K_ST:])
    rec["failure"] = "; ".join(failures) or None
    rec["feasible"] = not failures
    rec["wall_s"] = time.perf_counter() - t0
    return rec


def peaks(rec: dict) -> list[float]:
    return [rec["runs"][str(e0)]["peak_mNm"] for e0 in E0S]


def settles(rec: dict) -> list[float]:
    return [rec["runs"][str(e0)].get("settle_s", math.inf) if rec["runs"].get(str(e0), {}).get("ok") else math.inf
            for e0 in E0S]
