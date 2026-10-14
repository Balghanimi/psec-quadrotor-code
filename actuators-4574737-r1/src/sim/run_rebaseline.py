"""Step-5 corrected benchmark re-baseline (provisional; no tuning, no parameter changes).

Primary: exact-kinematics inner loop, eta_att = 3.5, controller sampling Ts = 0.5 ms with one RK4
plant step per sample (the submitted benchmark's settings). Every surface keeps its published
parameters. Only commanded torque is analysed; no rotor, ESC or actuator-bandwidth model exists.

Run groups (each result carries its group tag):
  primary      exact, Ts 0.5 ms, plant step 0.5 ms, all surfaces x S1/S2/S4 x e0 {0.1,0.2,0.3,0.5} x 5 phases
  integration  as primary but plant step 0.125 ms (n_sub 4), phase B0 only
  sampling     exact, plant step fixed at 0.125 ms, Ts {0.125, 0.25, 0.5, 1} ms, e0 0.3, 5 phases
  psd          sampling runs of S4 with the noise PSD held at the benchmark value (sigma * sqrt(0.5 ms / Ts)), B0
  approx       small-angle law (eta 3.5) at the primary settings: e0 0.3 x S1/S2/S4, and S1 at e0 0.1/0.2/0.5

    python run_rebaseline.py <out_dir> [group ...]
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

from baselines import NonsingularTerminalSurface, TerminalSurface
from benchmark import DISTURBANCE_BOUND, P_REF, disturbance
from controller import NOMINAL, CascadedController, rk4
from exact_kinematics import ExactKinematicsController, attitude_reference, euler_rate_matrix
from psec_surface import LinearSurface, PSECSurface

# -- configuration (published parameters; run_benchmark.py surfaces()) ------------------------------
SURFACES = {f"Linear c={c}": LinearSurface(c=float(c)) for c in (8, 10, 12, 14, 16, 18, 20, 24, 28)}
SURFACES.update({
    "PSEC": PSECSurface(alpha=8.0, beta=16.0, gamma=168.0, weight=1.0 / 25.0),
    "TSM textbook [cap]": TerminalSurface(beta=10.0, p=5, q=7),
    "TSM tuned [cap]": TerminalSurface(beta=7.0979, p=0.5082, q=1.0),
    "NTSM tuned [floor]": NonsingularTerminalSurface(beta=19.7137, p=1.0, q=1.0559),
    "NTSM textbook [invalid]": NonsingularTerminalSurface(beta=10.0, p=7, q=5),
})
GROUP = {n: "A: slope-24 restricted" for n in SURFACES if n.startswith("Linear") and n != "Linear c=28"}
GROUP.update({"PSEC": "A: slope-24 restricted", "Linear c=28": "B: extended-range reference",
              "TSM textbook [cap]": "C: terminal, law modified by derivative cap",
              "TSM tuned [cap]": "C: terminal, law modified by derivative cap",
              "NTSM tuned [floor]": "C: terminal, law modified by input-coefficient floor",
              "NTSM textbook [invalid]": "D: invalid exponent q/p = 5/7 < 1 (diagnostic only)"})
LEGACY = {"PSEC": "PSEC (proposed)", "TSM textbook [cap]": "Terminal", "TSM tuned [cap]": "Terminal (tuned)",
          "NTSM tuned [floor]": "Nonsingular terminal (tuned)", "NTSM textbook [invalid]": "Nonsingular terminal"}
LEGACY.update({n: n for n in SURFACES if n.startswith("Linear")})
SCENARIOS = {"S1": dict(inertia_scale=1.0, noise_att=0.0, noise_rate=0.0),
             "S2": dict(inertia_scale=1.3, noise_att=0.0, noise_rate=0.0),
             "S4": dict(inertia_scale=1.0, noise_att=1e-3, noise_rate=5e-3)}
E0S = (0.1, 0.2, 0.3, 0.5)
PHASES = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)                 # B_i paired with seed i
J = np.array([NOMINAL["Ixx"], NOMINAL["Iyy"], NOMINAL["Izz"]])
T_END, TR_END, ST0, SYNC0, PERIOD = 15.0, 3.0, 10.0, 11.0, 2.0
TS_REF, H_FINE = 5e-4, 1.25e-4
BANDS = ((0.0, 5.0), (5.0, 10.0), (10.0, 50.0), (50.0, 200.0), (200.0, np.inf))
CONTROLLERS = {"exact": ExactKinematicsController, "approx": CascadedController}


def mu_of(s):
    return s.max_abs_dh_dedot() if isinstance(s, PSECSurface) else (0.0 if not isinstance(s, NonsingularTerminalSurface) else None)


def unmodified(s, e, ed, F_used, lam_used):
    """dsigma/de and dsigma/dedot of the IDEAL surface (no cap / floor), for the structural residual."""
    with np.errstate(divide="ignore", over="ignore"):
        if isinstance(s, TerminalSurface):
            r = s.p / s.q
            return s.beta * r * np.abs(e) ** (r - 1.0), lam_used
        if isinstance(s, NonsingularTerminalSurface):
            r = s.q / s.p
            return F_used, (r / s.beta) * np.abs(ed) ** (r - 1.0)
    return F_used, lam_used


# -- simulation ------------------------------------------------------------------------------------------

def trace(kind, surf, scen, e0, phase, seed, Ts, n_sub, noise_mode):
    s, sc = SURFACES[surf], SCENARIOS[scen]
    na, nr = sc["noise_att"], sc["noise_rate"]
    if noise_mode == "fixed_psd":
        na, nr = na * np.sqrt(TS_REF / Ts), nr * np.sqrt(TS_REF / Ts)
    noisy = na > 0.0 or nr > 0.0
    quad = Quadrotor6DOF(**{**NOMINAL, **{k: NOMINAL[k] * sc["inertia_scale"] for k in ("Ixx", "Iyy", "Izz")}})
    ctl, cf = CONTROLLERS[kind](s), CONTROLLERS[kind](s)
    K, eta, phi = ctl.k_att, ctl.eta_att, ctl.phi_sat
    rng = np.random.default_rng(seed)
    x = np.zeros(12); x[:3] = P_REF; x[3:6] = e0
    n, h = int(T_END / Ts), Ts / n_sub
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
        Fi, lami = unmodified(s, e, ed, F, lam)
        if noisy:
            tau_cf = cf.compute(t, x, *args)[1:4]
        else:
            tau_cf = u[1:4]
        if kind == "exact" and not noisy:
            e_t, ed_t = e, ed
        elif kind == "exact":
            e_t, ed_t = cf.last_e_att, cf.last_ed_att
        else:                                                       # approx law: true error from the exact reference
            ref = attitude_reference(x, *args, ctl.kp_pos, ctl.kd_pos, ctl.mass, ctl.g)
            e_t, ed_t = ref.att - x[3:6], ref.att_dot - euler_rate_matrix(x[3:6]) @ x[9:12]
        W = euler_rate_matrix(x[3:6])
        dd = disturbance(t, phase)[9:12]
        L["t"][k], L["tau"][k], L["tau_cf"][k], L["d"][k] = t, u[1:4], tau_cf, dd
        L["e_m"][k], L["ed_m"][k], L["sig_m"][k], L["lam_m"][k], L["F_m"][k] = e, ed, sig, lam, F
        L["Fi_m"][k], L["lami_m"][k] = Fi, lami
        L["e_t"][k], L["ed_t"][k], L["sig_t"][k] = e_t, ed_t, s.compute(e_t, ed_t)
        L["lam_t"][k] = unmodified(s, e_t, ed_t, s.dsigma_de(e_t, ed_t), s.input_coefficient(e_t, ed_t))[1]
        L["Wd"][k], L["Dt"][k] = W @ dd, np.abs(W) @ DISTURBANCE_BOUND
        L["tilt"][k] = np.cos(x[3]) * np.cos(x[4])
        for _ in range(n_sub):
            x = rk4(quad, t, x, u, disturbance(t, phase), h)
            t += h
        if not np.all(np.isfinite(x)):
            raise FloatingPointError(f"state non-finite at t={t:.4f}")
    L["gains"], L["noise_sd"], L["noisy"] = (K, eta, phi), (na, nr), noisy
    return L


# -- metrics ---------------------------------------------------------------------------------------------

def slew(y, Ts):
    r = np.diff(y, axis=0) / Ts
    return dict(ci=float(np.sqrt((r ** 2).mean())), ci_axis=np.sqrt((r ** 2).mean(axis=0)).tolist(),
                tvr=float(np.abs(r).mean()))


def spectral(y, Ts):
    """Leakage-free: the window is two disturbance periods. Per-axis band RMS in mN.m."""
    y = y - y.mean(axis=0)
    N = y.shape[0]
    P = np.abs(np.fft.rfft(y, axis=0)) ** 2 / N ** 2
    P[1:(N + 1) // 2] *= 2.0
    f = np.fft.rfftfreq(N, Ts)
    band = lambda lo, hi: np.sqrt(P[(f > lo) & (f <= hi)].sum(axis=0)) * 1e3
    out = {f"{lo:g}-{hi:g}": band(lo, hi).tolist() for lo, hi in BANDS}
    out["hp10"], out["hp50"], out["total"] = band(10.0, np.inf).tolist(), band(50.0, np.inf).tolist(), band(0.0, np.inf).tolist()
    m = f > 200.0
    out["floor_density_rtHz"] = (np.sqrt(P[m].sum(axis=0) / (m.sum() * f[1])) * 1e3).tolist() if m.any() else None
    return out


def layer_episodes(ts, s, phi):
    inside = np.abs(s) <= phi
    if not inside.any():
        return dict(entry_s=None, exits_after_entry=None, outside_after_entry=None)
    k0 = int(np.argmax(inside))
    out = ~inside[k0:]
    return dict(entry_s=float(ts[k0]), exits_after_entry=int((np.diff(out.astype(int)) == 1).sum() + int(out[0])),
                outside_after_entry=float(out.mean()))


def analyse(L, kind, surf, scen, e0, phase, seed, Ts, n_sub, noise_mode):
    s = SURFACES[surf]
    K, eta, phi = L["gains"]
    ts, tau = L["t"], L["tau"]
    n = len(ts)
    k_st, k_sync, k_tr, k_per = int(round(ST0 / Ts)), int(round(SYNC0 / Ts)), int(round(TR_END / Ts)) + 1, int(round(PERIOD / Ts))
    st, sy, tr = slice(k_st, n), slice(k_sync, n), slice(0, k_tr)
    nt = np.linalg.norm(L["e_t"], axis=1)
    above = np.flatnonzero(nt > 0.02 * nt[0])
    settle = float((above[-1] + 1) * Ts) if len(above) else 0.0
    if len(above) and above[-1] >= n - 2:
        settle = float("inf")
    out = dict(kind=kind, surface=surf, group=GROUP[surf], scen=scen, e0=e0, phase=float(phase), seed=seed, Ts=Ts,
               n_sub=n_sub, h=Ts / n_sub, noise_mode=noise_mode, noise_sd=list(L["noise_sd"]),
               peak_mNm=float(np.abs(tau[tr]).max() * 1e3), peak_axis_mNm=(np.abs(tau[tr]).max(axis=0) * 1e3).tolist(),
               peak_time_s=float(ts[tr][np.abs(tau[tr]).max(axis=1).argmax()]),
               rms_true_mrad=float(np.sqrt((nt[st] ** 2).mean()) * 1e3),
               rms_true_axis_mrad=(np.sqrt((L["e_t"][st] ** 2).mean(axis=0)) * 1e3).tolist(),
               rms_meas_mrad=float(np.sqrt((np.linalg.norm(L["e_m"][st], axis=1) ** 2).mean()) * 1e3),
               settle_true_s=settle, min_tilt_cos=float(L["tilt"].min()),
               slew=slew(tau[st], Ts), spec=spectral(tau[sy], Ts),
               resid_vs_dist_ci=float(slew((L["tau_cf"] + J * L["d"])[st], Ts)["ci"]),
               lam_used_range=[float(L["lam_m"].min()), float(L["lam_m"].max())])
    # S4 noise sensitivity: tau = tau_cf (same law on the hidden true state) + n_tau
    if L["noisy"]:
        ntau = (tau - L["tau_cf"])
        out["noise"] = dict(n_tau_sd_axis_mNm=(ntau[st].std(axis=0) * 1e3).tolist(), n_tau_ci=slew(ntau[st], Ts)["ci"],
                            n_tau_spec=spectral(ntau[sy], Ts), cf_ci=slew(L["tau_cf"][st], Ts)["ci"],
                            cf_spec_hp10=spectral(L["tau_cf"][sy], Ts)["hp10"])
    # boundary layer and switching (regulated sigma, i.e. what the controller sees)
    sig = L["sig_m"]
    outside = np.abs(sig[st]) > phi
    sat = np.clip(sig[st] / phi, -1.0, 1.0)
    T_st = (n - k_st) * Ts
    trav = sum(int((np.diff(np.sign(sig[st][outside[:, i], i])) != 0).sum()) for i in range(3))
    out["layer"] = dict(outside_steady=float(outside.mean()), outside_steady_axis=outside.mean(axis=0).tolist(),
                        sign_flips_per_s=float((sat[1:] * sat[:-1] <= -1.0 + 1e-12).sum() / T_st),
                        traverses_per_s=float(trav / T_st),
                        true_axes={a: layer_episodes(ts, L["sig_t"][:, i], phi) for i, a in enumerate("rpy")})
    # cap / floor activity and the structural reaching-law residual it creates
    with np.errstate(invalid="ignore", over="ignore"):
        capres = (L["Fi_m"] - L["F_m"]) * L["ed_m"]
        lr = L["lami_m"] / L["lam_m"]
        bracket = L["F_m"] * L["ed_m"] + K * sig + eta * np.clip(sig / phi, -1.0, 1.0)
        floorres = (1.0 - lr) * bracket
        struct = np.where(np.isfinite(capres), capres, np.nan) + np.where(np.isfinite(floorres), floorres, np.nan)
    active = (L["Fi_m"] > L["F_m"] * (1 + 1e-12)) | (L["lami_m"] < L["lam_m"] * (1 - 1e-12))
    fin = np.isfinite(struct)
    pc = lambda m, q: float(np.percentile(np.abs(struct[m][fin[m]]), q)) if fin[m].any() else None
    out["modification"] = dict(active_transient=float(active[tr].mean()), active_steady=float(active[st].mean()),
                               residual_median_steady=pc(st, 50), residual_p99_steady=pc(st, 99),
                               residual_p99_transient=pc(tr, 99), nonfinite_samples=int((~fin).sum()))
    # empirical reaching-law residual along noise-free exact-law trajectories:
    # r = d(sigma_true)/dt - [-K sigma - eta sat - lambda_true W d]   (zero for an exact, unmodified law, up to O(Ts))
    if not L["noisy"] and kind == "exact":
        st_ = L["sig_t"]
        with np.errstate(invalid="ignore", over="ignore"):
            law = -(K * st_ + eta * np.clip(st_ / phi, -1.0, 1.0)) - L["lam_t"] * L["Wd"]
            r = (st_[1:] - st_[:-1]) / Ts - law[:-1]
        fin = np.isfinite(r)
        q = lambda m, p: float(np.percentile(np.abs(r[m][fin[m]]), p)) if fin[m].any() else None
        trm, stm = np.zeros(n - 1, bool), np.zeros(n - 1, bool)
        trm[: k_tr - 1], stm[k_st:] = True, True
        trm, stm = trm[:, None] & np.ones((1, 3), bool), stm[:, None] & np.ones((1, 3), bool)
        res = dict(p99_transient=q(trm, 99), max_transient=q(trm, 100), p99_steady=q(stm, 99), max_steady=q(stm, 100),
                   nonfinite=int((~fin).sum()))
        mu = mu_of(s)
        if mu is not None:                       # margin of the reaching condition including the residual
            rr_ = np.vstack([np.abs(np.where(fin, r, np.inf)), np.zeros((1, 3))])
            req = (1.0 + mu) * L["Dt"]
            cert = {}
            for i, a_ in enumerate("rpy"):
                inside = np.abs(st_[:, i]) <= phi
                k0 = int(np.argmax(inside)) if inside.any() else n
                pre = K * np.abs(st_[:k0, i]) + eta - req[:k0, i] - rr_[:k0, i]
                post = K * phi + eta - req[k0:, i] - rr_[k0:, i]
                cert[a_] = dict(pre_min=float(pre.min()) if k0 > 0 else None,
                                post_min=float(post.min()) if k0 < n else None,
                                post_negative_fraction=float((post < 0).mean()) if k0 < n else None)
            res["certificate"] = cert
        out["reaching_residual"] = res
    if not L["noisy"]:
        a = tau[k_st + k_per:] - tau[k_st:n - k_per]
        out["periodicity_mNm"] = float(np.sqrt((a ** 2).mean()) * 1e3)
    return out


def job(spec):
    group, kind, surf, scen, e0, phase, seed, Ts, n_sub, noise_mode = spec
    t0 = time.perf_counter()
    try:
        L = trace(kind, surf, scen, e0, phase, seed, Ts, n_sub, noise_mode)
        res = analyse(L, kind, surf, scen, e0, phase, seed, Ts, n_sub, noise_mode)
    except (FloatingPointError, ValueError) as exc:
        res = dict(kind=kind, surface=surf, group=GROUP[surf], scen=scen, e0=e0, phase=float(phase), seed=seed, Ts=Ts,
                   n_sub=n_sub, h=Ts / n_sub, noise_mode=noise_mode, failed=f"{type(exc).__name__}: {exc}")
    res["run_group"], res["wall_s"] = group, time.perf_counter() - t0
    return res


def specs(groups):
    S = []
    ph = [(float(p), i) for i, p in enumerate(PHASES)]
    for surf in SURFACES:
        if "primary" in groups:
            S += [("primary", "exact", surf, sc, e0, p, i, TS_REF, 1, "per_sample") for sc in SCENARIOS for e0 in E0S for p, i in ph]
        if "integration" in groups:
            S += [("integration", "exact", surf, sc, e0, 0.0, 0, TS_REF, 4, "per_sample") for sc in SCENARIOS for e0 in E0S]
        if "sampling" in groups:
            S += [("sampling", "exact", surf, sc, 0.3, p, i, Ts, int(round(Ts / H_FINE)), "per_sample")
                  for Ts in (1.25e-4, 2.5e-4, 5e-4, 1e-3) for sc in SCENARIOS for p, i in ph]
        if "psd" in groups:
            S += [("psd", "exact", surf, "S4", 0.3, 0.0, 0, Ts, int(round(Ts / H_FINE)), "fixed_psd") for Ts in (1.25e-4, 2.5e-4, 1e-3)]
        if "approx" in groups:
            S += [("approx", "approx", surf, sc, 0.3, p, i, TS_REF, 1, "per_sample") for sc in SCENARIOS for p, i in ph]
            S += [("approx", "approx", surf, "S1", e0, p, i, TS_REF, 1, "per_sample") for e0 in (0.1, 0.2, 0.5) for p, i in ph]
    return S


def main(out_dir, groups):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    jobs = sorted(specs(groups), key=lambda s: -(1.0 / s[7]) * (1.0 + 0.1 * s[8]) * (1.6 if s[3] == "S4" else 1.0))
    fn = out / f"rebaseline_{'_'.join(groups)}.jsonl"
    print(f"{len(jobs)} runs -> {fn}", flush=True)
    t0 = time.perf_counter()
    with Pool(4) as pool, open(fn, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=1), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)} done, {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"finished {len(jobs)} runs in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["primary"])
