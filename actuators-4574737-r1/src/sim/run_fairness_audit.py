"""Step-3 baseline fairness audit (targeted; exact-kinematics law; eta_att = 3.5). Not the benchmark.

For every comparison surface, exactly as configured in run_benchmark.py (nothing tuned or
changed), this records what the common "gain cap" actually limits, how often the cap or a
numerical floor is active, the effective feedback gains of the commanded torque law, the
t = 0 command, and the reaching-law residual that the cap/floor introduces.

    python run_fairness_audit.py <out_dir>
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import numpy as np
from opensmc.plants.quadrotor import Quadrotor6DOF

import run_robustness_check as rr
from baselines import DEFAULT_GAIN_CAP, NonsingularTerminalSurface, TerminalSurface
from benchmark import P_REF, disturbance
from controller import NOMINAL, rk4
from exact_kinematics import ExactKinematicsController, euler_rate_matrix
from psec_surface import LinearSurface, PSECSurface

PHASES = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
AUDIT = {
    "PSEC": PSECSurface(alpha=8.0, beta=16.0, gamma=168.0, weight=1.0 / 25.0),
    "Linear c=8": LinearSurface(c=8.0), "Linear c=14": LinearSurface(c=14.0),
    "Linear c=24": LinearSurface(c=24.0), "Linear c=28": LinearSurface(c=28.0),
    "Terminal (textbook)": TerminalSurface(beta=10.0, p=5, q=7),                       # run_benchmark.py:55
    "Terminal (tuned)": TerminalSurface(beta=7.0979, p=0.5082, q=1.0),                 # run_benchmark.py:56
    "NTSM (textbook)": NonsingularTerminalSurface(beta=10.0, p=7, q=5),                # run_benchmark.py:57
    "NTSM (tuned)": NonsingularTerminalSurface(beta=19.7137, p=1.0, q=1.0559),         # run_benchmark.py:58-59
    "NTSM q/p=7/5 (diagnostic only)": NonsingularTerminalSurface(beta=10.0, p=5, q=7),  # valid-exponent reference
}
rr.SURFACES.update(AUDIT)                    # inherited by forked workers
J_NOM = np.array([NOMINAL["Ixx"], NOMINAL["Iyy"], NOMINAL["Izz"]])


def validity(s) -> dict:
    if isinstance(s, PSECSurface):
        return dict(family="PSEC", condition="alpha > beta/8 and beta*sqrt(a) < 4",
                    valid=bool(s.alpha > s.beta / 8 and s.beta * np.sqrt(s.weight) < 4), exponent=None,
                    max_dsigma_de=s.alpha + s.beta)
    if isinstance(s, LinearSurface):
        return dict(family="linear", condition=f"c <= cap {DEFAULT_GAIN_CAP}", valid=bool(0 < s.c <= DEFAULT_GAIN_CAP),
                    exponent=None, max_dsigma_de=s.c)
    if isinstance(s, TerminalSurface):
        r = s.p / s.q
        return dict(family="TSM", condition="0 < p/q < 1", valid=bool(0 < r < 1), exponent=r,
                    cap_region_e=float((s.gain_cap / (s.beta * r)) ** (1 / (r - 1))))
    r = s.q / s.p
    out = dict(family="NTSM", condition="1 < q/p < 2", valid=bool(1 < r < 2), exponent=r)
    if r > 1:
        out["floor_region_edot"] = float((s.beta / (s.gain_cap * r)) ** (1 / (r - 1)))
    return out


def true_partials(s, e, ed):
    """Uncapped, unfloored dsigma/de and dsigma/dedot of the surface as defined."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if isinstance(s, TerminalSurface):
            r = s.p / s.q
            return s.beta * r * np.abs(e) ** (r - 1.0), np.ones(3)
        if isinstance(s, NonsingularTerminalSurface):
            r = s.q / s.p
            return np.ones(3), (r / s.beta) * np.abs(ed) ** (r - 1.0)
    return (np.broadcast_to(s.dsigma_de(e, ed), (3,)).astype(float),
            np.broadcast_to(s.input_coefficient(e, ed), (3,)).astype(float))


def law_g(s, e, ed, K, eta, phi):
    """Per-axis inner-loop command B/lambda as implemented (caps and floors included)."""
    sig = s.compute(e, ed)
    return (s.dsigma_de(e, ed) * ed + K * sig + eta * np.clip(sig / phi, -1, 1)) / s.input_coefficient(e, ed)


def detailed(spec):
    """S1, exact law, one phase: caps/floors, effective gains, t = 0 command, cap residual."""
    name, e0, phase = spec
    s = AUDIT[name]
    ctl = ExactKinematicsController(s)
    K, eta, phi = ctl.k_att, ctl.eta_att, ctl.phi_sat
    quad = Quadrotor6DOF(**NOMINAL)
    x = np.zeros(12); x[:3] = P_REF; x[3:6] = e0
    dt, n = 5e-4, int(15.0 / 5e-4)
    t = 0.0
    T, U, SIG, E, ED, FU, LU, FT, LT, WD = ([] for _ in range(10))
    KP, KD, KT = [], [], []
    for k in range(n):
        u = ctl.compute(t, x.copy(), P_REF, np.zeros(3), np.zeros(3), 0.0)
        e, ed = ctl.last_e_att.copy(), ctl.last_ed_att.copy()
        ft, lt = true_partials(s, e, ed)
        T.append(t); U.append(u[1:4]); SIG.append(s.compute(e, ed)); E.append(e); ED.append(ed)
        FU.append(np.broadcast_to(s.dsigma_de(e, ed), (3,))); LU.append(np.broadcast_to(s.input_coefficient(e, ed), (3,)))
        FT.append(ft); LT.append(lt)
        WD.append(euler_rate_matrix(x[3:6]) @ disturbance(t, phase)[9:12])
        if k % 10 == 0:                      # effective gains of the inner-loop command, central differences
            he, hd = 1e-7, 1e-6
            KP.append([(law_g(s, e + he * np.eye(3)[i], ed, K, eta, phi)[i] - law_g(s, e - he * np.eye(3)[i], ed, K, eta, phi)[i]) / (2 * he) for i in range(3)])
            KD.append([(law_g(s, e, ed + hd * np.eye(3)[i], K, eta, phi)[i] - law_g(s, e, ed - hd * np.eye(3)[i], K, eta, phi)[i]) / (2 * hd) for i in range(3)])
            KT.append(t)
        x = rk4(quad, t, x, u, disturbance(t, phase), dt)
        t += dt
        if not np.all(np.isfinite(x)):
            return dict(name=name, e0=e0, phase=phase, diverged_at=t)
    T, U, SIG, E, ED, FU, LU, FT, LT, WD = map(np.asarray, (T, U, SIG, E, ED, FU, LU, FT, LT, WD))
    KP, KD, KT = np.asarray(KP), np.asarray(KD), np.asarray(KT)
    tr, st = T <= 3.0, T >= 10.0
    kst = KT >= 10.0

    # reaching-law residual created by the cap/floor, predicted in closed form and checked by finite differences:
    # sigma_dot = F_true e_dot + L_true e_ddot, with e_ddot = -B_used/L_used - W d (exact law, nominal plant)
    B_used = FU * ED + K * SIG + eta * np.clip(SIG / phi, -1, 1)
    with np.errstate(invalid="ignore", over="ignore"):
        pred = FT * ED - (LT / LU) * B_used + K * SIG + eta * np.clip(SIG / phi, -1, 1)
        fd = (SIG[1:] - SIG[:-1]) / dt - (-K * SIG - eta * np.clip(SIG / phi, -1, 1) - LT * WD)[:-1]
    fin = np.isfinite(pred[:-1]) & np.isfinite(fd)
    mask = lambda w: np.abs(pred[w & np.all(np.isfinite(pred), axis=1)])
    nrm = np.linalg.norm(E, axis=1)
    above = np.where(nrm > 0.02 * nrm[0])[0]
    out = dict(name=name, e0=e0, phase=phase, validity=validity(s),
               peak_mNm=float(np.abs(U[tr]).max() * 1e3), peak_axis=int(np.abs(U[tr]).max(axis=0).argmax()),
               tau0_mNm=(U[0] * 1e3).tolist(), sigma0=SIG[0].tolist(), edot0=ED[0].tolist(),
               F_used0=FU[0].tolist(), F_true0=FT[0].tolist(), lam_used0=LU[0].tolist(), lam_true0=LT[0].tolist(),
               ss_rms_mrad=float(np.sqrt((nrm[st] ** 2).mean()) * 1e3),
               ss_rms_axis_mrad=(np.sqrt((E[st] ** 2).mean(axis=0)) * 1e3).tolist(),
               settle_s=float((above[-1] + 1) * dt) if len(above) else 0.0,
               cap_active_fraction=dict(all=float(np.mean(FU < FT - 1e-12)), transient=float(np.mean(FU[tr] < FT[tr] - 1e-12)),
                                        steady=float(np.mean(FU[st] < FT[st] - 1e-12))),
               floor_active_fraction=dict(all=float(np.mean(LU > LT + 1e-15)), transient=float(np.mean(LU[tr] > LT[tr] + 1e-15)),
                                          steady=float(np.mean(LU[st] > LT[st] + 1e-15))),
               bracket_amplification_1_over_lambda=dict(transient_max=float((1 / LU[tr]).max()), steady_median=float(np.median(1 / LU[st])),
                                                         steady_max=float((1 / LU[st]).max()), min=float((1 / LU).min())),
               surface_secant_slope_steady=float(np.median(np.abs(SIG[st] - ED[st]) / np.maximum(np.abs(E[st]), 1e-12)))
               if not isinstance(AUDIT[name], NonsingularTerminalSurface) else None,
               eff_gain=dict(KP_steady_median=np.median(np.abs(KP[kst]), axis=0).tolist(), KP_steady_max=np.abs(KP[kst]).max(axis=0).tolist(),
                             KD_steady_median=np.median(np.abs(KD[kst]), axis=0).tolist(), KD_steady_max=np.abs(KD[kst]).max(axis=0).tolist(),
                             KP_transient_max=np.abs(KP[KT <= 3.0]).max(axis=0).tolist(), KD_transient_max=np.abs(KD[KT <= 3.0]).max(axis=0).tolist()),
               cap_residual=dict(steady_median=float(np.median(mask(st))) if mask(st).size else None,
                                 steady_p99=float(np.percentile(mask(st), 99)) if mask(st).size else None,
                                 transient_p99=float(np.percentile(mask(tr), 99)) if mask(tr).size else None,
                                 nonfinite_steps=int((~np.all(np.isfinite(pred), axis=1)).sum()),
                                 fd_check_p99_abs_diff=float(np.percentile(np.abs(fd[fin] - pred[:-1][fin]), 99)) if fin.any() else None),
               chatter_index_Nm_s=float(np.sqrt(((np.diff(U[st], axis=0) / dt) ** 2).mean())))
    return out


def main(out_dir: str) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    det_specs = [(n, 0.3, 0.0) for n in AUDIT]
    job_specs = ([("exact", n, "S1", 0.3, float(ph), i, 5e-4, 1, None) for n in AUDIT for i, ph in enumerate(PHASES)]
                 + [("exact", n, "S4", 0.3, float(ph), i, 5e-4, 1, None) for n in AUDIT for i, ph in enumerate(PHASES)]
                 + [("exact", n, "S1", e0, 0.0, 0, 5e-4, 1, None) for n in AUDIT for e0 in (0.1, 0.2, 0.5)])
    with Pool(4) as pool:
        det = pool.map(detailed, det_specs, chunksize=1)
        runs = pool.map(_safe_job, job_specs, chunksize=1)
    print(f"{len(det_specs)} detailed + {len(job_specs)} runs in {time.perf_counter() - t0:.1f} s wall")
    (out / "fairness_detailed.json").write_text(json.dumps(det, indent=1, default=float))
    (out / "fairness_runs.json").write_text(json.dumps(runs, indent=1, default=float))
    print(f"wrote {out}")


def _safe_job(spec):
    try:
        return rr.job(spec)
    except FloatingPointError as exc:
        kind, name, scen, e0, ph, seed = spec[:6]
        return dict(kind=kind, surface=name, scen=scen, e0=e0, phase=ph, seed=seed, diverged=str(exc))


if __name__ == "__main__":
    main(sys.argv[1])
