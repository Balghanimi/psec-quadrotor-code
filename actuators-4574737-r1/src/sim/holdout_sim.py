"""Step 6B-b simulation wrapper. `trace_x` is run_rebaseline.trace (frozen, Step 5) with explicit hooks:
  scenario parameters, noise amplitude scale, disturbance amplitude scale, controller gain overrides (kp_pos, kd_pos,
  k_att, eta_att, phi_sat) and the number of samples. With all hooks at their defaults it must reproduce
  run_rebaseline.trace exactly (checked in the 6B-b preflight). Metrics of full 15 s runs come from the frozen
  run_rebaseline.analyse; 3 s transient runs report peak / peak time / peak axis / settle with the same definitions.
"""

from __future__ import annotations

import time
import traceback

import numpy as np

import run_rebaseline as rb
from benchmark import DISTURBANCE_BOUND, P_REF, disturbance
from controller import NOMINAL, rk4
from exact_kinematics import attitude_reference, euler_rate_matrix
from opensmc.plants.quadrotor import Quadrotor6DOF

N_TRANSIENT = int(round(rb.TR_END / rb.TS_REF)) + 1          # 6001 samples: t = 0 .. 3 s inclusive


def trace_x(kind, s, scen_params, e0, phase, seed, Ts, n_sub, noise_mode, noise_scale=1.0, dist_scale=1.0,
            overrides=None, n_samples=None):
    sc = scen_params
    na, nr = sc["noise_att"] * noise_scale, sc["noise_rate"] * noise_scale
    if noise_mode == "fixed_psd":
        na, nr = na * np.sqrt(rb.TS_REF / Ts), nr * np.sqrt(rb.TS_REF / Ts)
    noisy = na > 0.0 or nr > 0.0
    quad = Quadrotor6DOF(**{**NOMINAL, **{k: NOMINAL[k] * sc["inertia_scale"] for k in ("Ixx", "Iyy", "Izz")}})
    ov = overrides or {}
    ctl, cf = rb.CONTROLLERS[kind](s, **ov), rb.CONTROLLERS[kind](s, **ov)
    K, eta, phi = ctl.k_att, ctl.eta_att, ctl.phi_sat
    rng = np.random.default_rng(seed)
    x = np.zeros(12); x[:3] = P_REF; x[3:6] = e0
    n = int(rb.T_END / Ts) if n_samples is None else int(n_samples)
    h = Ts / n_sub
    dfun = (lambda t, p: disturbance(t, p)) if dist_scale == 1.0 else (lambda t, p: dist_scale * disturbance(t, p))
    z = lambda *sh: np.empty((n,) + sh)
    L = dict(t=z(), tau=z(3), tau_cf=z(3), d=z(3), e_m=z(3), ed_m=z(3), sig_m=z(3), lam_m=z(3), F_m=z(3),
             Fi_m=z(3), lami_m=z(3), e_t=z(3), ed_t=z(3), sig_t=z(3), lam_t=z(3), Wd=z(3), Dt=z(3), tilt=z())
    zero3 = np.zeros(3)
    args = (P_REF, zero3, zero3, 0.0)
    t = 0.0
    for k in range(n):
        xm = x.copy()
        if noisy:                                                   # draw order of benchmark.simulate
            xm[3:6] += rng.normal(0.0, na, 3)
            xm[9:12] += rng.normal(0.0, nr, 3)
        u = ctl.compute(t, xm, *args)
        e, ed, lam = ctl.last_e_att, ctl.last_ed_att, ctl.last_coef
        sig = s.compute(e, ed)
        F = s.dsigma_de(e, ed)
        Fi, lami = rb.unmodified(s, e, ed, F, lam)
        if noisy:
            tau_cf = cf.compute(t, x, *args)[1:4]
        else:
            tau_cf = u[1:4]
        if kind == "exact" and not noisy:
            e_t, ed_t = e, ed
        elif kind == "exact":
            e_t, ed_t = cf.last_e_att, cf.last_ed_att
        else:
            ref = attitude_reference(x, *args, ctl.kp_pos, ctl.kd_pos, ctl.mass, ctl.g)
            e_t, ed_t = ref.att - x[3:6], ref.att_dot - euler_rate_matrix(x[3:6]) @ x[9:12]
        W = euler_rate_matrix(x[3:6])
        dd = dfun(t, phase)[9:12]
        L["t"][k], L["tau"][k], L["tau_cf"][k], L["d"][k] = t, u[1:4], tau_cf, dd
        L["e_m"][k], L["ed_m"][k], L["sig_m"][k], L["lam_m"][k], L["F_m"][k] = e, ed, sig, lam, F
        L["Fi_m"][k], L["lami_m"][k] = Fi, lami
        L["e_t"][k], L["ed_t"][k], L["sig_t"][k] = e_t, ed_t, s.compute(e_t, ed_t)
        L["lam_t"][k] = rb.unmodified(s, e_t, ed_t, s.dsigma_de(e_t, ed_t), s.input_coefficient(e_t, ed_t))[1]
        L["Wd"][k], L["Dt"][k] = W @ dd, np.abs(W) @ DISTURBANCE_BOUND
        L["tilt"][k] = np.cos(x[3]) * np.cos(x[4])
        for _ in range(n_sub):
            x = rk4(quad, t, x, u, dfun(t, phase), h)
            t += h
        if not np.all(np.isfinite(x)):
            raise FloatingPointError(f"state non-finite at t={t:.4f}")
    L["gains"], L["noise_sd"], L["noisy"] = (K, eta, phi), (na, nr), noisy
    return L


def transient_metrics(L, Ts):
    tau = L["tau"]
    tr = np.abs(tau)
    k = int(tr.max(axis=1).argmax())
    nt = np.linalg.norm(L["e_t"], axis=1)
    n = len(nt)
    above = np.flatnonzero(nt > 0.02 * nt[0])
    settle = float((above[-1] + 1) * Ts) if len(above) else 0.0
    if len(above) and above[-1] >= n - 2:
        settle = float("inf")
    return dict(peak_mNm=float(tr.max() * 1e3), peak_axis_mNm=(tr.max(axis=0) * 1e3).tolist(), peak_time_s=float(L["t"][k]),
                settle_true_s=settle, min_tilt_cos=float(L["tilt"].min()), noise_sd=list(L["noise_sd"]),
                gains=list(L["gains"]))


def run_spec(spec: dict, surface) -> dict:
    """spec: id, design, family, scen, e0, phase, phase_index, seed, Ts, n_sub, noise_mode, noise_scale, dist_scale,
    overrides, length ('full' | 'transient'), study. Returns the spec plus metrics or a failure."""
    t0, c0 = time.perf_counter(), time.process_time()
    out = dict(spec)
    try:
        sc = rb.SCENARIOS[spec["scen"]]
        n = N_TRANSIENT if spec["length"] == "transient" else None
        if spec["length"] == "transient" and spec["Ts"] != rb.TS_REF:
            n = int(round(rb.TR_END / spec["Ts"])) + 1
        L = trace_x("exact", surface, sc, spec["e0"], spec["phase"], spec["seed"], spec["Ts"], spec["n_sub"], spec["noise_mode"],
                    spec.get("noise_scale", 1.0), spec.get("dist_scale", 1.0), spec.get("overrides"), n)
        if spec["length"] == "transient":
            out["metrics"] = transient_metrics(L, spec["Ts"])
        else:
            name = f"6Bb|{spec['design']}"
            rb.SURFACES[name] = surface
            rb.GROUP[name] = f"6B-b {spec['family']}"
            m = rb.analyse(L, "exact", name, spec["scen"], spec["e0"], spec["phase"], spec["seed"], spec["Ts"], spec["n_sub"],
                           spec["noise_mode"])
            m["gains"] = list(L["gains"])
            out["metrics"] = m
        out["ok"] = True
    except (FloatingPointError, ValueError) as exc:
        out["ok"], out["failed"] = False, f"{type(exc).__name__}: {exc}"
    except Exception as exc:                                  # archived, not fatal
        out["ok"], out["failed"], out["traceback"] = False, f"exception {type(exc).__name__}: {exc}", traceback.format_exc()
    out["wall_s"], out["cpu_s"] = time.perf_counter() - t0, time.process_time() - c0
    return out
