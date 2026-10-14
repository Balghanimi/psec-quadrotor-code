"""Step-2b targeted experiment: approximate vs exact inner-loop law under S2 and S4.

Not the benchmark. Single runs on chosen upsets, phases and noise seeds. The controller
only ever receives the (noisy) measured state ``xm``; the hidden true state is used for
evaluation alone. Both laws and both surfaces see identical plants, disturbances and
noise sequences for a given (scenario, e0, phase, seed).

    python run_robustness_check.py <out_dir>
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

import exact_kinematics as ek
from benchmark import AXES, DISTURBANCE_BOUND, P_REF, disturbance
from controller import NOMINAL, CascadedController, rk4
from exact_kinematics import (ExactKinematicsController, attitude_reference,
                              euler_rate_matrix, euler_rate_matrix_dot)
from psec_surface import LinearSurface, PSECSurface

T_END, TRANSIENT_END, STEADY_START = 15.0, 3.0, 10.0
WORST_ROLL = 7.0 * np.pi / 8.0
HF_CUTOFF_HZ = 10.0                        # above the 3.5 Hz disturbance band
SURFACES = {"PSEC": PSECSurface(alpha=8.0, beta=16.0, gamma=168.0, weight=1.0 / 25.0),
            "Linear c=24": LinearSurface(c=24.0)}
SCENARIOS = {"S1": dict(inertia_scale=1.0, noise_att=0.0, noise_rate=0.0),
             "S2": dict(inertia_scale=1.3, noise_att=0.0, noise_rate=0.0),
             "S4": dict(inertia_scale=1.0, noise_att=1e-3, noise_rate=5e-3)}
J_NOM = np.array([NOMINAL["Ixx"], NOMINAL["Iyy"], NOMINAL["Izz"]])


class OracleReferenceController(ExactKinematicsController):
    """DIAGNOSTIC ONLY, not implementable: the exact law with eta_d_dot and eta_d_ddot
    taken from the hidden true state instead of the measured one. It isolates how much
    measurement noise reaches the torque through the reference-derivative feedforward."""

    true_state: np.ndarray | None = None

    def compute(self, t, x, p_ref, v_ref, a_ref, psi_ref):
        real = ek.attitude_reference
        truth = self.true_state

        def patched(xm, *args):
            ref, ref_true = real(xm, *args), real(truth, *args)
            ref.att_dot, ref.att_ddot = ref_true.att_dot, ref_true.att_ddot
            return ref

        ek.attitude_reference = patched
        try:
            return super().compute(t, x, p_ref, v_ref, a_ref, psi_ref)
        finally:
            ek.attitude_reference = real


CONTROLLERS = {"approx": CascadedController, "exact": ExactKinematicsController,
               "oracle": OracleReferenceController}


def trace(kind, surface_name, scen, e0, phase, seed, Ts=5e-4, n_sub=1) -> dict:
    """Controller and sensors sample at Ts; the plant is integrated with n_sub RK4 steps per sample."""
    sc, surface = SCENARIOS[scen], SURFACES[surface_name]
    quad = Quadrotor6DOF(**{**NOMINAL, **{k: NOMINAL[k] * sc["inertia_scale"] for k in ("Ixx", "Iyy", "Izz")}})
    ctl = CONTROLLERS[kind](surface)
    rng = np.random.default_rng(seed)
    x = np.zeros(12); x[:3] = P_REF; x[3:6] = e0
    n, h = int(T_END / Ts), Ts / n_sub
    z = lambda *s: np.empty((n,) + s)
    L = dict(t=z(), x=z(12), u=z(4), d=z(3), e_m=z(3), s_reg=z(3), lam_reg=z(3),
             e_t=z(3), ed_t=z(3), s_t=z(3), fe_t=z(3), lam_t=z(3), s_it=z(3), fe_it=z(3), lam_it=z(3),
             add_t=z(3), ad_m=z(3), add_m=z(3), ad_t=z(3), ed_m=z(3), W=z(3, 3), Wd=z(3, 3), clips=np.empty((n, 4), bool))
    t = 0.0
    for k in range(n):
        xm = x.copy()                                   # same draw order as benchmark.simulate
        if sc["noise_att"] > 0.0:
            xm[3:6] += rng.normal(0.0, sc["noise_att"], 3)
        if sc["noise_rate"] > 0.0:
            xm[9:12] += rng.normal(0.0, sc["noise_rate"], 3)
        if kind == "oracle":
            ctl.true_state = x.copy()
        u = ctl.compute(t, xm, P_REF, np.zeros(3), np.zeros(3), 0.0)

        args = (P_REF, np.zeros(3), np.zeros(3), 0.0, ctl.kp_pos, ctl.kd_pos, ctl.mass, ctl.g)
        ref_t, ref_m = attitude_reference(x, *args), attitude_reference(xm, *args)
        eul, om = x[3:6], x[9:12]
        W = euler_rate_matrix(eul)
        e_t, ed_t = ref_t.att - eul, ref_t.att_dot - W @ om
        L["t"][k], L["x"][k], L["u"][k], L["d"][k] = t, x, u, disturbance(t, phase)[9:12]
        L["e_m"][k], L["ed_m"][k] = ctl.last_e_att, ctl.last_ed_att
        L["s_reg"][k], L["lam_reg"][k] = surface.compute(ctl.last_e_att, ctl.last_ed_att), ctl.last_coef
        L["e_t"][k], L["ed_t"][k] = e_t, ed_t
        L["s_t"][k], L["fe_t"][k], L["lam_t"][k] = (surface.compute(e_t, ed_t), surface.dsigma_de(e_t, ed_t),
                                                    surface.input_coefficient(e_t, ed_t))
        L["s_it"][k], L["fe_it"][k], L["lam_it"][k] = (surface.compute(e_t, -om), surface.dsigma_de(e_t, -om),
                                                       surface.input_coefficient(e_t, -om))
        L["ad_t"][k], L["add_t"][k] = ref_t.att_dot, ref_t.att_ddot
        L["ad_m"][k], L["add_m"][k] = ref_m.att_dot, ref_m.att_ddot
        L["W"][k], L["Wd"][k] = W, euler_rate_matrix_dot(eul, W @ om)
        L["clips"][k] = [ref_t.clips["az"], ref_t.clips["u1"], ref_t.clips["phi"], ref_t.clips["theta"]]
        for _ in range(n_sub):
            x = rk4(quad, t, x, u, disturbance(t, phase), h)
            t += h
        if not np.all(np.isfinite(x)):
            raise FloatingPointError(f"diverged at t={t:.4f}")
    L["gains"] = (ctl.k_att, ctl.eta_att, ctl.phi_sat)
    return L


def _layer(ts, s, phi):
    inside = np.abs(s) <= phi
    if not inside.any():
        return dict(entry_s=None)
    k0 = int(np.argmax(inside))
    out = ~inside[k0:]
    edges = np.diff(np.concatenate([[0], out.astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    dts = ts[1] - ts[0]
    return dict(entry_s=float(ts[k0]), episodes_after_entry=int(len(starts)),
                longest_episode_s=float(((ends - starts).max() * dts) if len(starts) else 0.0),
                max_abs_after_entry=float(np.abs(s[k0:]).max()))


def analyse(L, kind, surface_name, scen, e0, phase, seed, Ts, n_sub) -> dict:
    surface, sc = SURFACES[surface_name], SCENARIOS[scen]
    K, eta, phi = L["gains"]
    mu = surface.max_abs_dh_dedot() if hasattr(surface, "max_abs_dh_dedot") else 0.0
    sF = sc["inertia_scale"]; rho = 1.0 - 1.0 / sF
    ts, U, X = L["t"], L["u"], L["x"]
    om = X[:, 9:12]
    tr, st = ts <= TRANSIENT_END, ts >= STEADY_START
    nt, nm = np.linalg.norm(L["e_t"], axis=1), np.linalg.norm(L["e_m"], axis=1)
    above = np.where(nt > 0.02 * nt[0])[0]
    tau_st = U[st, 1:4]
    spec = np.fft.rfft(tau_st - tau_st.mean(axis=0), axis=0)
    freqs = np.fft.rfftfreq(tau_st.shape[0], Ts)
    spec[freqs <= HF_CUTOFF_HZ] = 0.0
    hf = np.fft.irfft(spec, n=tau_st.shape[0], axis=0)
    out = dict(kind=kind, surface=surface_name, scen=scen, e0=e0, phase=phase, seed=seed, Ts=Ts, n_sub=n_sub,
               peak_torque_mNm=float(np.abs(U[tr, 1:4]).max() * 1e3),
               peak_torque_axis_mNm=(np.abs(U[tr, 1:4]).max(axis=0) * 1e3).tolist(),
               peak_time_s=float(ts[tr][np.abs(U[tr, 1:4]).max(axis=1).argmax()]),
               ss_rms_true_mrad=float(np.sqrt((nt[st] ** 2).mean()) * 1e3),
               ss_rms_meas_mrad=float(np.sqrt((nm[st] ** 2).mean()) * 1e3),
               ss_rms_true_axis_mrad=(np.sqrt((L["e_t"][st] ** 2).mean(axis=0)) * 1e3).tolist(),
               settle_true_s=float((above[-1] + 1) * Ts) if len(above) else 0.0,
               chatter_index_Nm_s=float(np.sqrt(((np.diff(tau_st, axis=0) / Ts) ** 2).mean())),
               hf_torque_rms_mNm=float(np.sqrt((hf ** 2).mean()) * 1e3),
               hf_torque_rms_axis_mNm=(np.sqrt((hf ** 2).mean(axis=0)) * 1e3).tolist(),
               lambda_true_range=[float(L["lam_t"].min()), float(L["lam_t"].max())],
               min_cos_theta=float(np.cos(X[:, 4]).min()),
               clip_active_fraction=L["clips"].mean(axis=0).round(6).tolist(),
               noise_in_reference_steady=dict(
                   eta_d_dot_rms=float(np.sqrt(((L["ad_m"] - L["ad_t"])[st] ** 2).mean())),
                   eta_d_ddot_rms=float(np.sqrt(((L["add_m"] - L["add_t"])[st] ** 2).mean())),
                   edot_used_minus_true_rms=float(np.sqrt(((L["ed_m"] - L["ed_t"])[st] ** 2).mean()))),
               axes={})

    # noise-free scenarios: exact identities for the regulated sigma, checked along the trajectory
    noise_free = sc["noise_att"] == 0.0 and sc["noise_rate"] == 0.0
    if noise_free:
        dt = Ts                                         # sampling period = finite-difference step
        fd = lambda y: (y[1:] - y[:-1]) / dt
        sat = lambda s: np.clip(s / phi, -1.0, 1.0)
        Wd_dist = np.einsum("kij,kj->ki", L["W"], L["d"])
        gyro = np.cross(om, J_NOM * om) / J_NOM          # J^-1 (omega x J omega), nominal J
        Wom = np.einsum("kij,kj->ki", L["W"], om)
        if kind == "approx":
            s_reg, lam, F, dist = L["s_it"], L["lam_it"], L["fe_it"], L["d"]
            mismatch = rho * (F * (-om) + lam * gyro)
            pred = (F * L["ad_t"] - F * (Wom - om) + mismatch)[:-1]                 # A + B + rho-term
            dbound = np.broadcast_to(DISTURBANCE_BOUND, L["d"].shape)
        else:
            s_reg, lam, F, dist = L["s_t"], L["lam_t"], L["fe_t"], Wd_dist
            Wdom = np.einsum("kij,kj->ki", L["Wd"], om)
            mismatch = rho * (F * L["ed_t"] + lam * (L["add_t"] - Wdom + np.einsum("kij,kj->ki", L["W"], gyro)))
            pred = mismatch[:-1]
            dbound = np.einsum("kij,j->ki", np.abs(L["W"]), DISTURBANCE_BOUND)
        law = -(K * s_reg + eta * sat(s_reg)) / sF - lam * dist
        r = fd(s_reg) - law[:-1]
        err = r - pred
        smooth = ~np.any(L["clips"][1:] != L["clips"][:-1], axis=1)
        out["identity"] = dict(decomposition_error_sup=float(np.abs(err[smooth]).max()),
                               residual_sup_transient=float(np.abs(r[tr[:-1]]).max()),
                               residual_sup_steady=float(np.abs(r[st[:-1]]).max()),
                               mismatch_term_sup_transient=float(np.abs(mismatch[tr]).max()),
                               mismatch_term_sup_steady=float(np.abs(mismatch[st]).max()))
        cert = {}
        for i, a in enumerate(AXES):
            inside = np.abs(s_reg[:, i]) <= phi
            k0 = int(np.argmax(inside)) if inside.any() else len(ts) - 1
            rr = np.append(np.abs(r[:, i]), 0.0)
            req = (1.0 + mu) * dbound[:, i]
            pre = (K * np.abs(s_reg[:k0, i]) + eta) / sF - req[:k0] - rr[:k0]
            post = (K * phi + eta) / sF - req[k0:] - rr[k0:]
            cert[a] = dict(pre_entry_min=float(pre.min()) if k0 > 0 else None, post_entry_min=float(post.min()),
                           post_entry_negative_fraction=float((post < 0).mean()))
        out["certificate"] = cert
    for i, a in enumerate(AXES):
        out["axes"][a] = dict(regulated=_layer(ts, L["s_reg"][:, i], phi), true=_layer(ts, L["s_t"][:, i], phi),
                              steady_in_layer_regulated=float((np.abs(L["s_reg"][st, i]) <= phi).mean()),
                              steady_in_layer_true=float((np.abs(L["s_t"][st, i]) <= phi).mean()),
                              steady_max_abs_true=float(np.abs(L["s_t"][st, i]).max()))
    return out


def job(spec):
    kind, surface_name, scen, e0, phase, seed, Ts, n_sub, save = spec
    t0 = time.perf_counter()
    L = trace(kind, surface_name, scen, e0, phase, seed, Ts, n_sub)
    res = analyse(L, kind, surface_name, scen, e0, phase, seed, Ts, n_sub)
    res["wall_s"] = time.perf_counter() - t0
    if save:
        np.savez_compressed(save, t=L["t"], u=L["u"], e_t=L["e_t"], e_m=L["e_m"], s_reg=L["s_reg"], s_t=L["s_t"])
    return res


def specs(out: Path):
    S = []
    for kind in ("approx", "exact"):
        for surf in SURFACES:
            S.append((kind, surf, "S1", 0.3, WORST_ROLL, 0, 5e-4, 1, None))
            for e0 in (0.1, 0.3, 0.5):
                for ph in (WORST_ROLL, 0.0):
                    save = (str(out / f"trace_S2_{kind}_{surf.replace(' ', '').replace('=', '')}_e0{e0}.npz")
                            if (e0 == 0.3 and ph == WORST_ROLL) else None)
                    S.append((kind, surf, "S2", e0, ph, 0, 5e-4, 1, save))
            S.append((kind, surf, "S2", 0.3, WORST_ROLL, 0, 2.5e-4, 1, None))
            for e0 in (0.1, 0.3):
                for seed in range(5):
                    save = (str(out / f"trace_S4_{kind}_{surf.replace(' ', '').replace('=', '')}_e0{e0}_seed0.npz")
                            if (e0 == 0.3 and seed == 0) else None)
                    S.append((kind, surf, "S4", e0, WORST_ROLL, seed, 5e-4, 1, save))
            S.append((kind, surf, "S4", 0.3, WORST_ROLL, 0, 5e-4, 2, None))      # integration refinement
        S.append((kind, "PSEC", "S2", 0.3, WORST_ROLL, 0, 1.25e-4, 1, None))
    for surf in SURFACES:
        for seed in range(5):
            S.append(("oracle", surf, "S4", 0.3, WORST_ROLL, seed, 5e-4, 1, None))
    S.append(("approx", "PSEC", "S4", 0.3, 0.0, 0, 5e-4, 1, None))                 # cross-check with benchmark
    return S


def main(out_dir: str) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    jobs = specs(out)
    t0 = time.perf_counter()
    with Pool(4) as pool:
        results = pool.map(job, jobs, chunksize=1)
    print(f"{len(jobs)} runs in {time.perf_counter() - t0:.1f} s wall")
    (out / "robustness_check.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {out / 'robustness_check.json'}")


if __name__ == "__main__":
    main(sys.argv[1])
