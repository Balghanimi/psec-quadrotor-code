"""Step-4 chattering-metric validation. Diagnostic only; not the benchmark.

Exact-kinematics law, eta_att = 3.5, frozen surface parameters. Nothing is tuned.
The commanded torque of every sample is split exactly into the five terms of the law

    tau = w x Jw + J W^-1 (eta_d_ddot - Wdot w) + J W^-1 [F edot + K sigma + eta sat(sigma/phi)] / lambda
          (gyro)   (reference feedforward)        (F)      (K)       (eta, the only switching term)

and, under noise, the controller is evaluated a second time on the hidden true state
(counterfactual; the controller is memoryless), so  tau = tau_cf + n_tau  separates the
direct noise injection n_tau from the noise-free policy along the noisy trajectory.
Only commanded torque is analysed; no rotor or ESC model exists in this code.

    python run_chatter_validation.py <out_dir>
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
from scipy.signal import welch

import run_robustness_check as rr
from baselines import TerminalSurface
from benchmark import P_REF, disturbance
from controller import NOMINAL, rk4
from exact_kinematics import (ExactKinematicsController, euler_rate_matrix, euler_rate_matrix_dot,
                              euler_rate_matrix_inv)

SURFACES = {"PSEC": rr.SURFACES["PSEC"], "Linear c=24": rr.SURFACES["Linear c=24"],
            "Terminal (tuned)": TerminalSurface(beta=7.0979, p=0.5082, q=1.0)}   # run_benchmark.py:56, cap 24
J = np.array([NOMINAL["Ixx"], NOMINAL["Iyy"], NOMINAL["Izz"]])
T_END, TR_END, ST0, SYNC0, PERIOD = 15.0, 3.0, 10.0, 11.0, 2.0   # disturbance lines 1-3.5 Hz share a 2 s period
E0, TS_REF = 0.3, 5e-4
PHASES = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)               # B_i paired with seed i
NOISE = {"S1": (0.0, 0.0), "S4": (1e-3, 5e-3), "S4att": (1e-3, 0.0), "S4rate": (0.0, 5e-3)}
CUTOFFS = (5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
BANDS = ((0.0, 5.0), (5.0, 10.0), (10.0, 50.0), (50.0, 200.0), (200.0, np.inf))
COMP = ("gyro", "ff", "F", "K", "eta")


def true_slope(s, e, ed):
    """d sigma / d e without the cap (differs from dsigma_de only for the terminal surface)."""
    if isinstance(s, TerminalSurface):
        r = s.p / s.q
        return s.beta * r * np.maximum(np.abs(e), 1e-300) ** (r - 1.0)
    return s.dsigma_de(e, ed)


def trace(surf, scen, phase, seed, Ts=TS_REF, n_sub=1, noise_mode="per_sample"):
    s = SURFACES[surf]
    na, nr = NOISE[scen]
    if noise_mode == "fixed_psd":                     # same noise PSD as the benchmark at Ts = 0.5 ms
        na, nr = na * np.sqrt(TS_REF / Ts), nr * np.sqrt(TS_REF / Ts)
    noisy = scen != "S1"
    quad = Quadrotor6DOF(**NOMINAL)
    ctl, cf = ExactKinematicsController(s), ExactKinematicsController(s)
    K, eta, phi = ctl.k_att, ctl.eta_att, ctl.phi_sat
    rng = np.random.default_rng(seed)
    x = np.zeros(12); x[:3] = P_REF; x[3:6] = E0
    n, h = int(T_END / Ts), Ts / n_sub
    z = lambda *sh: np.empty((n,) + sh)
    L = dict(t=z(), tau=z(3), comp=z(5, 3), tau_cf=z(3), d=z(3), e_m=z(3), ed_m=z(3), sig_m=z(3), lam_m=z(3),
             F_m=z(3), Ft_m=z(3), e_t=z(3), ed_t=z(3), sig_t=z(3))
    zero3 = np.zeros(3)
    t, sum_err = 0.0, 0.0
    for k in range(n):
        xm = x.copy()
        if noisy:                                     # both channels always drawn: S4att/S4rate pair with S4
            xm[3:6] += rng.normal(0.0, na, 3)
            xm[9:12] += rng.normal(0.0, nr, 3)
        u = ctl.compute(t, xm, P_REF, zero3, zero3, 0.0)
        tau = u[1:4]
        eul, om = xm[3:6], xm[9:12]
        W, Wi = euler_rate_matrix(eul), euler_rate_matrix_inv(eul)
        e, ed, lam, sig, ref = ctl.last_e_att, ctl.last_ed_att, ctl.last_coef, ctl.last_sigma, ctl.last_ref
        F = s.dsigma_de(e, ed)
        comp = np.array([np.cross(om, J * om),
                         J * (Wi @ (ref.att_ddot - euler_rate_matrix_dot(eul, W @ om) @ om)),
                         J * (Wi @ (F * ed / lam)), J * (Wi @ (K * sig / lam)),
                         J * (Wi @ (eta * np.clip(sig / phi, -1.0, 1.0) / lam))])
        sum_err = max(sum_err, float(np.abs(comp.sum(axis=0) - tau).max()))
        if noisy:
            tau_cf = cf.compute(t, x, P_REF, zero3, zero3, 0.0)[1:4]
            e_t, ed_t = cf.last_e_att, cf.last_ed_att
        else:
            tau_cf, e_t, ed_t = tau, e, ed
        L["t"][k], L["tau"][k], L["comp"][k], L["tau_cf"][k] = t, tau, comp, tau_cf
        L["d"][k] = disturbance(t, phase)[9:12]
        L["e_m"][k], L["ed_m"][k], L["sig_m"][k], L["lam_m"][k] = e, ed, sig, lam
        L["F_m"][k], L["Ft_m"][k] = F, true_slope(s, e, ed)
        L["e_t"][k], L["ed_t"][k], L["sig_t"][k] = e_t, ed_t, s.compute(e_t, ed_t)
        for _ in range(n_sub):
            x = rk4(quad, t, x, u, disturbance(t, phase), h)
            t += h
        if not np.all(np.isfinite(x)):
            raise FloatingPointError(f"diverged at t={t:.4f}")
    L["gains"], L["component_sum_err"], L["noise_sd"] = (K, eta, phi), sum_err, (na, nr)
    return L


# -- metrics ---------------------------------------------------------------------------

def slew(y, Ts):
    """y: (N, 3) torque in N.m sampled every Ts. Pooled values average the 3 axes like the benchmark."""
    dy = np.diff(y, axis=0)
    r = dy / Ts
    ms = (r ** 2).mean()
    return dict(ci=float(np.sqrt(ms)), ci_axis=np.sqrt((r ** 2).mean(axis=0)).tolist(),
                tvr=float(np.abs(r).mean()), tvr_axis=np.abs(r).mean(axis=0).tolist(),
                max_step_mNm=float(np.abs(dy).max() * 1e3), p99_step_mNm=float(np.percentile(np.abs(dy), 99) * 1e3),
                kurtosis=float((r ** 4).mean() / ms ** 2) if ms > 0 else None,
                top1pct_share=float(np.sort((r ** 2).ravel())[::-1][: max(1, r.size // 100)].sum() / (r ** 2).sum())
                if ms > 0 else None)


def periodogram(y, Ts):
    """Rectangular one-sided power per bin (N.m^2), mean removed; sums to the variance."""
    y = y - y.mean(axis=0)
    N = y.shape[0]
    P = np.abs(np.fft.rfft(y, axis=0)) ** 2 / N ** 2
    P[1:(N + 1) // 2] *= 2.0
    return np.fft.rfftfreq(N, Ts), P


def band_rms(f, P, lo, hi):
    m = (f > lo) & (f <= hi)
    return float(np.sqrt(P[m].sum(axis=0).mean()) * 1e3)          # mN.m, pooled over axes


def spectral(y, Ts):
    """Leakage-free: window = an integer number of disturbance periods."""
    f, P = periodogram(y, Ts)
    df = f[1]
    harm = np.isclose(np.mod(f / 0.5, 1.0), 0.0, atol=1e-9) | np.isclose(np.mod(f / 0.5, 1.0), 1.0, atol=1e-9)
    out = dict(total_rms_mNm=band_rms(f, P, 0.0, np.inf),
               bands_mNm={f"{lo:g}-{hi:g}": band_rms(f, P, lo, hi) for lo, hi in BANDS},
               hp_mNm={f"{fc:g}": band_rms(f, P, fc, np.inf) for fc in CUTOFFS if fc < f[-1]},
               hp_axis_mNm={f"{fc:g}": (np.sqrt(P[f > fc].sum(axis=0)) * 1e3).tolist() for fc in (10.0, 50.0)},
               bands_axis_mNm={f"{lo:g}-{hi:g}": (np.sqrt(P[(f > lo) & (f <= hi)].sum(axis=0)) * 1e3).tolist()
                               for lo, hi in BANDS},
               nonharmonic_rms_mNm=float(np.sqrt(P[~harm].sum(axis=0).mean()) * 1e3),
               nonharmonic_axis_mNm=(np.sqrt(P[~harm].sum(axis=0)) * 1e3).tolist(),
               bin_hz=float(df))
    # white-floor level above 200 Hz, as an amplitude density (mN.m/sqrt(Hz)), pooled
    m = f > 200.0
    if m.any():
        out["floor_density_mNm_rtHz"] = float(np.sqrt(P[m].sum(axis=0).mean() / (m.sum() * df)) * 1e3)
    return out


def hann_welch(y, Ts, seg_s=PERIOD):
    f, P = welch(y, fs=1.0 / Ts, window="hann", nperseg=int(round(seg_s / Ts)), detrend="constant", axis=0)
    df = f[1] - f[0]
    return dict(hp_mNm={f"{fc:g}": float(np.sqrt((P[f > fc].sum(axis=0) * df).mean()) * 1e3)
                        for fc in CUTOFFS if fc < f[-1]})


def legacy_hf(y, Ts, fc=10.0):
    """run_robustness_check.analyse: rectangular FFT on [10, 15] s, bins above fc."""
    spec = np.fft.rfft(y - y.mean(axis=0), axis=0)
    spec[np.fft.rfftfreq(y.shape[0], Ts) <= fc] = 0.0
    hf = np.fft.irfft(spec, n=y.shape[0], axis=0)
    return float(np.sqrt((hf ** 2).mean()) * 1e3)


def decimated(y, Ts, m):
    """Metric evaluated at a slower logging rate m*Ts: point samples, and block means (anti-aliased)."""
    pt = y[::m]
    nb = y.shape[0] // m
    bm = y[: nb * m].reshape(nb, m, 3).mean(axis=1)
    return dict(point=dict(ci=slew(pt, m * Ts)["ci"], tvr=slew(pt, m * Ts)["tvr"],
                           hp50=band_rms(*periodogram(pt, m * Ts), 50.0, np.inf)),
                block=dict(ci=slew(bm, m * Ts)["ci"], tvr=slew(bm, m * Ts)["tvr"],
                           hp50=band_rms(*periodogram(bm, m * Ts), 50.0, np.inf)))


def analyse(L, surf, scen, phase, seed, Ts, n_sub, noise_mode):
    s = SURFACES[surf]
    K, eta, phi = L["gains"]
    tt = L["t"]
    n = len(tt)
    k_st, k_sync, k_per = int(round(ST0 / Ts)), int(round(SYNC0 / Ts)), int(round(PERIOD / Ts))
    st, sy, tr = slice(k_st, n), slice(k_sync, n), slice(0, int(round(TR_END / Ts)) + 1)
    tau, cf, comp = L["tau"], L["tau_cf"], L["comp"]
    tau_d = -J * L["d"]                                              # ideal cancellation of the matched disturbance
    noisy = scen != "S1"
    out = dict(surface=surf, scen=scen, phase=float(phase), seed=seed, Ts=Ts, n_sub=n_sub, noise_mode=noise_mode,
               noise_sd=list(L["noise_sd"]), component_sum_err=L["component_sum_err"],
               peak_torque_mNm=float(np.abs(tau[tr]).max() * 1e3),
               ss_rms_true_mrad=float(np.sqrt((np.linalg.norm(L["e_t"][st], axis=1) ** 2).mean()) * 1e3),
               ss_rms_meas_mrad=float(np.sqrt((np.linalg.norm(L["e_m"][st], axis=1) ** 2).mean()) * 1e3))
    # 1. the existing index, reproduced, and the alternatives on the applied command
    out["applied"] = dict(slew=slew(tau[st], Ts), spec=spectral(tau[sy], Ts), welch=hann_welch(tau[st], Ts),
                          legacy_hf10_mNm=legacy_hf(tau[st], Ts),
                          decim={str(m): decimated(tau[st], Ts, m) for m in (2, 4, 8)})
    # 2. disturbance-driven part and what remains after ideal cancellation
    out["dist"] = dict(slew=slew(tau_d[st], Ts), spec=spectral(tau_d[sy], Ts))
    res = (cf if noisy else tau) + J * L["d"]
    out["policy_minus_dist"] = dict(slew=slew(res[st], Ts), spec=spectral(res[sy], Ts))
    y, yd = tau[st] - tau[st].mean(0), tau_d[st] - tau_d[st].mean(0)
    out["dist_R2"] = float(1.0 - ((y - yd) ** 2).sum() / (y ** 2).sum())
    # 3. measurement noise: tau = tau_cf + n_tau
    if noisy:
        nt = (tau - cf)[st]
        sd = nt.std(axis=0)
        rho1 = np.array([np.corrcoef(nt[1:, i], nt[:-1, i])[0, 1] for i in range(3)])
        out["noise"] = dict(n_tau_slew=slew(nt, Ts), n_tau_spec=spectral((tau - cf)[sy], Ts),
                            n_tau_sd_axis_mNm=(sd * 1e3).tolist(), n_tau_lag1_corr=rho1.tolist(),
                            white_prediction_ci=float(np.sqrt((2.0 * (1.0 - rho1) * sd ** 2).mean()) / Ts),
                            cf_slew=slew(cf[st], Ts), cf_spec=spectral(cf[sy], Ts))
    # 4. switching: the eta*sat term is the only discontinuity-capable term (continuous for phi > 0)
    sig = L["sig_m"][st]
    sat = np.clip(sig / phi, -1.0, 1.0)
    outside = np.abs(sig) > phi
    jumps = (sat[1:] * sat[:-1] <= -1.0 + 1e-12)                       # +1 -> -1 in one sample
    full = 0
    for i in range(3):
        sgn = np.sign(sig[:, i])[outside[:, i]]
        full += int((np.diff(sgn) != 0).sum())                          # traverses of the whole layer
    T_st = (n - k_st) * Ts
    dcomp = np.diff(comp[st], axis=0)
    dtau = np.diff(tau[st], axis=0)
    out["switching"] = dict(outside_layer_fraction=float(outside.mean()),
                            outside_layer_fraction_axis=outside.mean(axis=0).tolist(),
                            one_sample_sign_jumps_per_s=float(jumps.sum() / T_st),
                            layer_traverses_per_s=float(full / T_st),
                            eta_term_slew=slew(comp[st, 4], Ts), eta_term_rms_mNm=float(np.sqrt((comp[st, 4] ** 2).mean()) * 1e3),
                            lambda_range_steady=[float(L["lam_m"][st].min()), float(L["lam_m"][st].max())])
    out["slew_attribution"] = {c: dict(ci=slew(comp[st, i], Ts)["ci"]) for i, c in enumerate(COMP)}
    # share of sum(dtau^2) carried by each component increment, sum(dc*dtau)/sum(dtau^2); shares sum to 1
    shares = np.array([[(dcomp[:, j, i] * dtau[:, i]).sum() for j in range(5)] for i in range(3)])
    out["slew_share"] = dict(zip(COMP, (shares.sum(axis=0) / (dtau ** 2).sum()).tolist()))
    # the eta term is linear (gain eta/phi) while |sigma| <= phi; split its share by layer state
    both_in = ~outside[1:] & ~outside[:-1]
    deta = dcomp[:, 4, :] * dtau
    out["slew_share"]["eta_in_layer"] = float(deta[both_in].sum() / (dtau ** 2).sum())
    out["slew_share"]["eta_saturated"] = float(deta[~both_in].sum() / (dtau ** 2).sum())
    # local linearisation of the in-layer loop  e'' + (F_used + K + eta/phi)/lam e' + (K + eta/phi) F_true/lam e = -W d
    kb = K + eta / phi
    Fu, Ft, lm = (np.median(L[k][st], axis=0) for k in ("F_m", "Ft_m", "lam_m"))
    wn = np.sqrt(kb * Ft / lm)
    out["local_loop"] = dict(F_true_median=Ft.tolist(), F_used_median=Fu.tolist(), KP=(kb * Ft / lm).tolist(),
                             KD=((Fu + kb) / lm).tolist(), fn_hz=(wn / (2 * np.pi)).tolist(),
                             zeta=((Fu + kb) / lm / (2 * wn)).tolist(), KP_Ts2=(kb * Ft / lm * Ts ** 2).tolist())
    # 5. periodicity of the noise-free steady command (a limit cycle or autonomous switching would break it)
    if not noisy:
        a = tau[k_st + k_per:] - tau[k_st:n - k_per]
        out["periodicity_residual_mNm"] = float(np.sqrt((a ** 2).mean()) * 1e3)
        out["periodicity_residual_axis_mNm"] = (np.sqrt((a ** 2).mean(axis=0)) * 1e3).tolist()
        out["periodicity_rel"] = float(np.sqrt((a ** 2).mean() / ((tau[k_st:] - tau[k_st:].mean(0)) ** 2).mean()))
    # 6. cap / reaching-law residual in the regulated loop: (F_true - F_used) * edot
    capres = (L["Ft_m"] - L["F_m"]) * L["ed_m"]
    capact = L["Ft_m"] > L["F_m"] * (1.0 + 1e-12)
    out["cap"] = dict(active_fraction_steady=float(capact[st].mean()), active_fraction_transient=float(capact[tr].mean()),
                      residual_steady_median=float(np.median(np.abs(capres[st]))),
                      residual_steady_p99=float(np.percentile(np.abs(capres[st]), 99)),
                      residual_steady_max=float(np.abs(capres[st]).max()),
                      residual_transient_p99=float(np.percentile(np.abs(capres[tr]), 99)),
                      ratio_p99_to_eta=float(np.percentile(np.abs(capres[st]), 99) / eta))
    # 7. where the slew lives: share of sum(dtau^2) within +-5 samples of a sign change of the regulated e
    em = L["e_m"][st]
    near = np.zeros_like(dtau, dtype=bool)
    xs = []
    for i in range(3):
        idx = np.flatnonzero(np.diff(np.sign(em[:, i])) != 0)
        xs.append(len(idx) / T_st)
        for d_ in range(-5, 6):
            j = np.clip(idx + d_, 0, len(dtau) - 1)
            near[j, i] = True
    out["e_crossings_per_s_axis"] = xs
    out["slew_share_near_e_crossing"] = float((dtau[near] ** 2).sum() / (dtau ** 2).sum())
    out["near_e_crossing_sample_fraction"] = float(near.mean())
    # 8. transient window: high-frequency content and switching during reaching
    sig_tr = L["sig_m"][tr]
    sat_tr = np.clip(sig_tr / phi, -1.0, 1.0)
    out["transient"] = dict(slew=slew(tau[tr], Ts), welch=hann_welch(tau[tr], Ts, seg_s=1.0),
                            one_sample_sign_jumps=int((sat_tr[1:] * sat_tr[:-1] <= -1.0 + 1e-12).sum()))
    return out


def job(spec):
    surf, scen, phase, seed, Ts, n_sub, noise_mode, save = spec
    t0 = time.perf_counter()
    try:
        L = trace(surf, scen, phase, seed, Ts, n_sub, noise_mode)
    except FloatingPointError as exc:
        return dict(surface=surf, scen=scen, phase=phase, seed=seed, Ts=Ts, n_sub=n_sub, noise_mode=noise_mode,
                    diverged=str(exc))
    res = analyse(L, surf, scen, phase, seed, Ts, n_sub, noise_mode)
    res["wall_s"] = time.perf_counter() - t0
    if save:
        k = int(round(ST0 / Ts)) - int(round(1.0 / Ts))              # keep [9, 15] s and the first 3 s
        keep = np.r_[0:int(round(TR_END / Ts)) + 1, k:len(L["t"])]
        np.savez_compressed(save, **{key: L[key][keep] for key in
                                     ("t", "tau", "comp", "tau_cf", "d", "e_m", "ed_m", "sig_m", "F_m", "Ft_m", "e_t")})
    return res


def specs(out: Path):
    S = []
    tag = lambda *a: str(out / ("trace_" + "_".join(str(v) for v in a).replace(" ", "").replace("=", "")
                                .replace("(", "").replace(")", "") + ".npz"))
    for surf in SURFACES:
        for scen in ("S1", "S4"):
            for i, ph in enumerate(PHASES):                                   # A. core, 5 paired phases
                S.append((surf, scen, float(ph), i, TS_REF, 1, "per_sample", tag(surf, scen, "B0") if i == 0 else None))
            for ns in (2, 4):                                                 # B. plant integration step
                S.append((surf, scen, 0.0, 0, TS_REF, ns, "per_sample", None))
        for Ts in (2.5e-4, 1e-3):                                             # C. controller sampling period
            for i, ph in enumerate(PHASES):
                S.append((surf, "S1", float(ph), i, Ts, 1, "per_sample", None))
                for mode in ("per_sample", "fixed_psd"):
                    S.append((surf, "S4", float(ph), i, Ts, 1, mode, None))
        S.append((surf, "S1", 0.0, 0, 1.25e-4, 1, "per_sample", tag(surf, "S1", "B0", "Ts125")))
        S.append((surf, "S4", 0.0, 0, 1.25e-4, 1, "fixed_psd", None))
        for scen in ("S4att", "S4rate"):                                      # D. noise channels, paired draws
            for i, ph in enumerate(PHASES):
                S.append((surf, scen, float(ph), i, TS_REF, 1, "per_sample", None))
    return S


def main(out_dir: str) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    jobs = sorted(specs(out), key=lambda s: -(1.0 / s[4]) * s[5])          # longest first
    t0 = time.perf_counter()
    with Pool(4) as pool:
        results = pool.map(job, jobs, chunksize=1)
    print(f"{len(jobs)} runs in {time.perf_counter() - t0:.1f} s wall")
    (out / "chatter_validation.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {out / 'chatter_validation.json'}")


if __name__ == "__main__":
    main(sys.argv[1])
