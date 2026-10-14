"""Step-2 targeted experiment: approximate vs exact inner-loop kinematics (nominal S1).

Not the benchmark: single runs at chosen upsets, phases and integration steps, with
every quantity needed for trajectory-level checks recorded at each step.

    python run_kinematics_check.py <out_dir>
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

from benchmark import AXES, DISTURBANCE_BOUND, P_REF, disturbance
from controller import NOMINAL, CascadedController, rk4
from exact_kinematics import (ExactKinematicsController, attitude_reference,
                              euler_rate_matrix, euler_rate_matrix_dot, euler_rate_matrix_inv)
from psec_surface import LinearSurface, PSECSurface

T_END, TRANSIENT_END, STEADY_START = 15.0, 3.0, 10.0
WORST_ROLL = 7.0 * np.pi / 8.0          # phase at which sup|d_roll| = 1.8 is attained
SURFACES = {"PSEC": PSECSurface(alpha=8.0, beta=16.0, gamma=168.0, weight=1.0 / 25.0),
            "Linear c=24": LinearSurface(c=24.0)}


def trace(kind: str, surface_name: str, e0: float, dt: float, phase: float) -> dict:
    """One noise-free S1 run, logging state, input, disturbance and both sliding variables."""
    surface = SURFACES[surface_name]
    ctl = (CascadedController if kind == "approx" else ExactKinematicsController)(surface)
    quad = Quadrotor6DOF(**NOMINAL)
    x = np.zeros(12); x[:3] = P_REF; x[3:6] = e0
    n = int(T_END / dt)                  # as in benchmark.simulate
    z3 = lambda: np.empty((n, 3))
    log = dict(t=np.empty(n), x=np.empty((n, 12)), u=np.empty((n, 4)), d=z3(), e=z3(),
               s_reg=z3(), fe_reg=z3(), lam_reg=z3(), att=z3(), att_d=z3(), att_dd=z3(),
               ed_true=z3(), s_true=z3(), fe_true=z3(), lam_true=z3(), W=np.empty((n, 3, 3)),
               Wd=np.empty((n, 3, 3)), clips=np.empty((n, 4), bool))
    outer_identical = True
    t = 0.0
    for k in range(n):
        u = ctl.compute(t, x.copy(), P_REF, np.zeros(3), np.zeros(3), 0.0)
        ref = attitude_reference(x, P_REF, np.zeros(3), np.zeros(3), 0.0,
                                 ctl.kp_pos, ctl.kd_pos, ctl.mass, ctl.g)
        eul, om = x[3:6], x[9:12]
        W = euler_rate_matrix(eul)
        e = ctl.last_e_att
        outer_identical &= bool(np.array_equal(e, ref.att - eul) and u[0] == ref.u1)
        ed_true = ref.att_dot - W @ om
        log["t"][k], log["x"][k], log["u"][k] = t, x, u
        log["d"][k] = disturbance(t, phase)[9:12]
        log["e"][k] = e
        log["s_reg"][k] = surface.compute(e, ctl.last_ed_att)
        log["fe_reg"][k] = surface.dsigma_de(e, ctl.last_ed_att)
        log["lam_reg"][k] = ctl.last_coef
        log["att"][k], log["att_d"][k], log["att_dd"][k] = ref.att, ref.att_dot, ref.att_ddot
        log["ed_true"][k] = ed_true
        log["s_true"][k] = surface.compute(e, ed_true)
        log["fe_true"][k] = surface.dsigma_de(e, ed_true)
        log["lam_true"][k] = surface.input_coefficient(e, ed_true)
        log["W"][k], log["Wd"][k] = W, euler_rate_matrix_dot(eul, W @ om)
        log["clips"][k] = [ref.clips["az"], ref.clips["u1"], ref.clips["phi"], ref.clips["theta"]]
        x = rk4(quad, t, x, u, disturbance(t, phase), dt)
        t += dt
        if not np.all(np.isfinite(x)):
            raise FloatingPointError(f"diverged at t={t:.4f}")
    log["outer_identical"] = outer_identical
    log["gains"] = (ctl.k_att, ctl.eta_att, ctl.phi_sat)
    return log


def _excursions(ts, s, phi):
    inside = np.abs(s) <= phi
    if not inside.any():
        return None, [], np.inf
    k0 = int(np.argmax(inside))
    out = ~inside; out[:k0] = False
    iv, k = [], k0
    while k < len(s):
        if out[k]:
            j = k
            while j + 1 < len(s) and out[j + 1]:
                j += 1
            m = k + int(np.argmax(np.abs(s[k:j + 1])))
            iv.append(dict(start=float(ts[k]), end=float(ts[j]), t_peak=float(ts[m]), peak=float(s[m]), k_peak=m))
            k = j + 1
        else:
            k += 1
    return float(ts[k0]), iv, float(np.abs(s[k0:]).max())


def analyse(log: dict, kind: str, surface_name: str, e0: float, dt: float, phase: float) -> dict:
    surface = SURFACES[surface_name]
    K, eta, phi = log["gains"]
    mu = surface.max_abs_dh_dedot() if hasattr(surface, "max_abs_dh_dedot") else 0.0
    ts, X, U, D = log["t"], log["x"], log["u"], log["d"]
    eul, om = X[:, 3:6], X[:, 9:12]
    tr, st = ts <= TRANSIENT_END, ts >= STEADY_START
    fd = lambda y: (y[1:] - y[:-1]) / dt
    sat = lambda s: np.clip(s / phi, -1.0, 1.0)
    Wd_dist = np.einsum("kij,kj->ki", log["W"], D)                 # W d
    smooth = ~np.any(log["clips"][1:] != log["clips"][:-1], axis=1)  # no saturation switch in step

    # trajectory-level checks of the analytic quantities
    I3 = np.eye(3)
    Winv = np.array([euler_rate_matrix_inv(a) for a in eul])
    chk = dict(
        W_Winv_minus_I=float(np.abs(np.einsum("kij,kjl->kil", log["W"], Winv) - I3).max()),
        Wdot_vs_fd=float(np.abs(fd(log["W"]) - log["Wd"][:-1])[smooth].max()),
        att_dot_vs_fd=float(np.abs(fd(log["att"]) - log["att_d"][:-1])[smooth].max()),
        att_ddot_vs_fd=float(np.abs(fd(log["att_d"]) - log["att_dd"][:-1])[smooth].max()),
        e_dot_true_vs_fd=float(np.abs(fd(log["e"]) - log["ed_true"][:-1])[smooth].max()),
        steps_excluded_saturation_switch=int((~smooth).sum()),
        clip_active_fraction=dict(zip(("az", "u1", "phi_d", "theta_d"), log["clips"].mean(axis=0).round(6).tolist())),
        outer_loop_identical_to_controller=bool(log["outer_identical"]))

    # reaching-law residuals
    law_true = -K * log["s_true"] - eta * sat(log["s_true"]) - log["lam_true"] * Wd_dist
    r_true = fd(log["s_true"]) - law_true[:-1]                      # vs the exact (W d) reaching law
    out = dict(kind=kind, surface=surface_name, e0=e0, dt=dt, phase=phase, mu=mu, checks=chk)
    if kind == "approx":
        law_impl = -K * log["s_reg"] - eta * sat(log["s_reg"]) - log["lam_reg"] * D
        r_impl = fd(log["s_reg"]) - law_impl[:-1]
        A = (log["fe_reg"] * log["att_d"])[:-1]                     # omitted desired-attitude rate
        Wom = np.einsum("kij,kj->ki", log["W"], om)
        B = (-log["fe_reg"] * (Wom - om))[:-1]                      # Euler-rate coupling
        decomp_err = r_impl - (A + B)
    nrm = np.linalg.norm(log["e"], axis=1)
    above = np.where(nrm > 0.02 * nrm[0])[0]
    settle = (above[-1] + 1) * dt if len(above) else 0.0
    out.update(peak_torque_mNm=float(np.abs(U[tr, 1:4]).max() * 1e3),
               peak_torque_axis_mNm=(np.abs(U[tr, 1:4]).max(axis=0) * 1e3).tolist(),
               peak_torque_time_s=float(ts[tr][np.abs(U[tr, 1:4]).max(axis=1).argmax()]),
               ss_rms_mrad=float(np.sqrt((nrm[st] ** 2).mean()) * 1e3),
               settle_s=float(settle),
               well_defined=dict(min_cos_theta=float(np.cos(eul[:, 1]).min()),
                                 max_abs_theta=float(np.abs(eul[:, 1]).max()),
                                 max_abs_phi=float(np.abs(eul[:, 0]).max()),
                                 max_cond_W=float(np.linalg.cond(log["W"]).max()),
                                 lambda_min=float(log["lam_true"].min()), lambda_max=float(log["lam_true"].max()),
                                 max_abs_sin_att_des=float(np.abs(np.sin(log["att"][:, :2])).max())),
               axes={})
    Dt = np.einsum("kij,j->ki", np.abs(log["W"]), DISTURBANCE_BOUND)  # bound on |(W d)_i|
    for i, a in enumerate(AXES):
        ax = dict(e_max_transient_mrad=float(np.abs(log["e"][tr, i]).max() * 1e3),
                  e_rms_steady_mrad=float(np.sqrt((log["e"][st, i] ** 2).mean()) * 1e3),
                  edot_true_max_transient=float(np.abs(log["ed_true"][tr, i]).max()),
                  edot_true_rms_steady=float(np.sqrt((log["ed_true"][st, i] ** 2).mean())),
                  sigma_true_0=float(log["s_true"][0, i]), sigma_reg_0=float(log["s_reg"][0, i]))
        for lab, s in (("sigma_regulated", log["s_reg"][:, i]), ("sigma_true", log["s_true"][:, i])):
            entry, iv, mx = _excursions(ts, s, phi)
            ax[lab] = dict(entry_s=entry, excursions=[{k: v for k, v in x_.items() if k != "k_peak"} for x_ in iv],
                           max_abs_after_entry=mx, steady_fraction_in_layer=float((np.abs(s[st]) <= phi).mean()),
                           steady_max_abs=float(np.abs(s[st]).max()))
            if lab == "sigma_regulated" and kind == "approx":
                for x_, src in zip(ax[lab]["excursions"], iv):
                    k = min(src["k_peak"], len(A) - 1)
                    x_.update(A_ref_rate_at_peak=float(A[k, i]), B_euler_coupling_at_peak=float(B[k, i]),
                              residual_at_peak=float(r_impl[k, i]))
        m_tr, m_st = tr[:-1], st[:-1]
        ax["residual_true_sup_transient"] = float(np.abs(r_true[m_tr & smooth, i]).max())
        ax["residual_true_sup_steady"] = float(np.abs(r_true[m_st & smooth, i]).max())
        if kind == "approx":
            ax["residual_impl_sup_transient"] = float(np.abs(r_impl[m_tr & smooth, i]).max())
            ax["residual_impl_sup_steady"] = float(np.abs(r_impl[m_st & smooth, i]).max())
            ax["A_ref_rate_sup_transient"] = float(np.abs(A[m_tr, i]).max())
            ax["B_euler_coupling_sup_transient"] = float(np.abs(B[m_tr, i]).max())
            ax["A_ref_rate_sup_steady"] = float(np.abs(A[m_st, i]).max())
            ax["B_euler_coupling_sup_steady"] = float(np.abs(B[m_st, i]).max())
            ax["decomposition_error_sup"] = float(np.abs(decomp_err[smooth, i]).max())
        # disturbance margins along the trajectory, for the reaching law of the exact controller
        req = (1.0 + mu) * Dt[:, i]
        reg = ax["sigma_regulated"]
        k_in = int(np.searchsorted(ts, reg["entry_s"])) if reg["entry_s"] is not None else len(ts)
        res_after = np.abs((r_true if kind == "exact" else r_impl)[k_in:, i][smooth[k_in:]])
        ax["margin"] = dict(
            D_transformed_max=float(Dt[:, i].max()), D_transformed_steady_max=float(Dt[st, i].max()),
            theorem_min=float((eta - req).min()), theorem_min_steady=float((eta - req)[st].min()),
            layer_min=float((eta + K * phi - req).min()),
            layer_min_after_entry=float((eta + K * phi - req)[k_in:].min()) if k_in < len(ts) else None,
            sampling_or_model_residual_sup_after_entry=float(res_after.max()) if res_after.size else None,
            realised_lambda_Wd_max=float(np.abs(log["lam_true"][:, i] * Wd_dist[:, i]).max()))
        if kind == "exact" and k_in < len(ts):
            ax["margin"]["certified_layer_margin_after_entry"] = (
                ax["margin"]["layer_min_after_entry"] - ax["margin"]["sampling_or_model_residual_sup_after_entry"])
        out["axes"][a] = ax
    return out


def job(args):
    kind, surface_name, e0, dt, phase, save = args
    t0 = time.perf_counter()
    log = trace(kind, surface_name, e0, dt, phase)
    res = analyse(log, kind, surface_name, e0, dt, phase)
    res["wall_s"] = time.perf_counter() - t0
    if save:
        np.savez_compressed(save, t=log["t"], e=log["e"], s_reg=log["s_reg"], s_true=log["s_true"],
                            u=log["u"], ed_true=log["ed_true"], att=log["att"], att_d=log["att_d"])
    return res


def main(out_dir: str) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for e0 in (0.1, 0.2, 0.3, 0.5):                              # main matrix, worst roll phase
        for kind in ("approx", "exact"):
            for dt in (5e-4, 2.5e-4):
                save = str(out / f"trace_{kind}_e0{e0}_dt{dt}.npz") if (e0 == 0.3 and dt == 5e-4) else None
                jobs.append((kind, "PSEC", e0, dt, WORST_ROLL, save))
    for kind in ("approx", "exact"):
        jobs.append((kind, "PSEC", 0.3, 1.25e-4, WORST_ROLL, None))   # third step for convergence order
        jobs.append((kind, "PSEC", 0.3, 5e-4, 0.0, None))             # cross-check with Step 1 (phase 0)
        for e0 in (0.1, 0.2, 0.3, 0.5):
            jobs.append((kind, "Linear c=24", e0, 5e-4, WORST_ROLL, None))   # comparator for the torque claim
    t0 = time.perf_counter()
    with Pool(4) as pool:
        results = pool.map(job, jobs)
    print(f"{len(jobs)} runs in {time.perf_counter() - t0:.1f} s wall")
    (out / "kinematics_check.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {out / 'kinematics_check.json'}")


if __name__ == "__main__":
    main(sys.argv[1])
