"""Build the frozen Step 6B-b holdout protocol (holdout-6Bb-v1.0) from frozen Step 6B-a evidence.

usage: python build_holdout_protocol.py <frozen_v6ba_dir> <sim_dir> <out.json>
Nothing here reads or creates holdout results.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

F6A, SIM, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
pi = math.pi
E0K = ("0.1", "0.2", "0.3", "0.5")

# -- holdout phases (amendment) ------------------------------------------------------------------------------------
deg = [18 * k + (6 if k < 10 else 12) for k in range(20)]
phases = [pi * (k + (1 / 3 if k < 10 else 2 / 3)) / 10 for k in range(20)]
used = {"training": [0.2 * pi, 1.1 * pi], "model_selection": [0.6 * pi, 1.0 * pi, 1.4 * pi],
        "step5_benchmark": [2 * pi * i / 5 for i in range(5)]}
ang = lambda a, b: min((a - b) % (2 * pi), (b - a) % (2 * pi))
forb = [p for v in used.values() for p in v] + [(p + pi) % (2 * pi) for v in used.values() for p in v]
sep_used = min(ang(p, f) for p in phases for f in forb)
sep_anti = min(ang((p + pi) % (2 * pi), q) for p in phases for q in phases)
sep_self = min(ang(p, q) for i, p in enumerate(phases) for j, q in enumerate(phases) if i != j)
gaps = sorted({round(math.degrees((phases[(i + 1) % 20] - phases[i]) % (2 * pi)), 6) for i in range(20)})
assert sep_used > math.radians(5.99) and sep_anti > math.radians(5.99)

# -- designs: the 37 frozen 6B-b proposals + 4 published references + 1 diagnostic ---------------------------------
LBL = {"Linear": "Linear", "PSEC_R": "PSEC-R", "PSEC_U": "PSEC-U", "TSM": "modified TSM", "NTSM": "NTSM (reference)"}
EUL = [(0.0, 0.944), (0.1, 0.887), (0.2, 0.804), (0.3, 0.703), (0.5, 0.468)]


def cert(mu):
    ok = [t for t, m in EUL if mu <= m]
    return dict(mu=mu, scalar_condition=mu < 0.944, euler_certified_equal_angle_tilt_up_to_rad=max(ok) if ok else None,
                euler_certified_at={str(t): mu <= m for t, m in EUL})


designs, matched, ordered = [], {}, {}
for fam in ("Linear", "PSEC_R", "PSEC_U", "TSM", "NTSM"):
    s = json.loads((F6A / f"out/ms/{fam}/ms_summary.json").read_text())
    tier = "R" if fam == "PSEC_R" else "U"
    t = s["selections"][tier]
    ordered[fam] = t["ordered_unique"]
    for tr, tt in s["selections"].items():
        matched[f"{fam}[{tr}]"] = tt["selected"]
    for c in t["holdout_designs_for_6Bb (not run)"]:
        x = s["ms_records"][c]["x"]
        d = dict(id=f"{fam}:{c}", family=fam, label=f"{LBL[fam]} {c}", role="validated", tier=tier if fam != "Linear" else ("R" if x[0] <= 24 + 1e-12 else "U"),
                 surface=dict(type="decode", family=fam, x=x), x=x,
                 selected_for=[k for tr, tt in s["selections"].items() for k, v in tt["selected"].items() if v == c],
                 ms_rms_mrad=s["ms_records"][c]["rms_ms_mrad"], ms_peak_mean_mNm=s["ms_records"][c]["peak_ms_mean_mNm"])
        if fam.startswith("PSEC"):
            d["certificate"] = cert(x[3])
        designs.append(d)
assert len(designs) == 37, len(designs)
refs = [("PSEC (published)", "PSEC", "PSEC_ref", dict(alpha=8.0, beta=16.0, gamma=168.0, a=1 / 25)),
        ("TSM textbook [cap]", "TSM textbook [cap]", "TSM", dict(beta=10.0, r=5 / 7)),
        ("TSM tuned [cap]", "TSM tuned [cap]", "TSM", dict(beta=7.0979, r=0.5082)),
        ("NTSM tuned [floor]", "NTSM tuned [floor]", "NTSM", dict(beta=19.7137, q_over_p=1.0559))]
for label, name, fam, par in refs:
    d = dict(id=f"ref:{name}", family=fam, label=f"{label} (published reference)", role="published_reference",
             tier="R (slope 24)" if fam == "PSEC_ref" else "U", surface=dict(type="ref", name=name), params=par)
    if fam == "PSEC_ref":
        d["certificate"] = cert(16.0 * math.sqrt(1 / 25) / 4)
    designs.append(d)
designs.append(dict(id="diag:NTSM textbook [invalid]", family="NTSM", label="NTSM textbook q/p = 5/7 (INVALID, diagnostic only)",
                    role="diagnostic_invalid", tier="—", surface=dict(type="ref", name="NTSM textbook [invalid]"),
                    params=dict(beta=10.0, q_over_p=5 / 7)))

# -- representative designs (2 per family), fixed before any holdout run ------------------------------------------
rep = []
for fam in ("Linear", "PSEC_R", "PSEC_U", "TSM", "NTSM"):
    tier = "R" if fam == "PSEC_R" else "U"
    sel = matched[f"{fam}[{tier}]"]
    chosen = []
    for key in ("e0=0.3|rms<=0.9101", "e0=0.3|rms<=0.617"):
        c = sel.get(key)
        if c and c not in chosen:
            chosen.append(c)
    for c in ordered[fam]:
        if len(chosen) >= 2:
            break
        if c not in chosen:
            chosen.append(c)
    rep += [f"{fam}:{c}" for c in chosen[:2]]
ids = {d["id"] for d in designs}
assert all(r in ids for r in rep) and len(rep) == 10, rep

# -- R2-3 perturbation variants (PSEC representatives + published PSEC) --------------------------------------------
D = {d["id"]: d for d in designs}
r23 = []
psec_bases = [r for r in rep if r.startswith("PSEC")] + ["ref:PSEC"]
FACT = [("alpha", 0.8), ("alpha", 1.25), ("beta", 0.8), ("beta", 1.25), ("gamma", 0.5), ("gamma", 2.0), ("a", 0.64), ("a", 1.5625)]
for b in psec_bases:
    if b == "ref:PSEC":
        p0 = dict(alpha=8.0, beta=16.0, gamma=168.0, a=1 / 25); cap = 24.0; fam = "PSEC_ref"
    else:
        x = D[b]["x"]; p0 = dict(alpha=x[0], beta=x[1], gamma=10 ** x[2], a=(4 * x[3] / x[1]) ** 2)
        cap = 24.0 if D[b]["family"] == "PSEC_R" else 60.0; fam = D[b]["family"]
    for par, f in FACT:
        p = dict(p0); p[par] *= f
        mu = p["beta"] * math.sqrt(p["a"]) / 4
        admissible = p["alpha"] > p["beta"] / 8 and mu < 1
        flags = [n for n, c in (("mu > 0.8 (outside search restriction)", mu > 0.8), ("alpha + beta above tier cap", p["alpha"] + p["beta"] > cap + 1e-12)) if c]
        v = dict(id=f"r23|{b}|{par}x{f:g}", base=b, family=fam, parameter=par, factor=f, params=p, mu=mu, admissible=admissible,
                 flags=flags, certificate=cert(mu) if admissible else None)
        if admissible:
            v["surface"] = dict(type="psec_params", alpha=p["alpha"], beta=p["beta"], gamma=p["gamma"], weight=p["a"])
        r23.append(v)

code_files = ["holdout_sim.py", "run_holdout.py", "run_rebaseline.py", "opt_eval.py", "controller.py", "exact_kinematics.py",
              "psec_surface.py", "baselines.py", "benchmark.py"]
H5 = [0, 4, 8, 12, 16]
P = {
 "version": "holdout-6Bb-v1.0",
 "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
 "status": "FROZEN before any holdout simulation. Step 6B-b only. No selection, retuning or reselection uses these results.",
 "parents": {"opt_protocol_v1.0": "a7acab181da5b2be4ded31c80b3277d84822dd10361dff39257ac0444cc4161c (preserved unchanged)",
             "frozen_6Ba_evidence_manifest": sha(F6A.parent / "MANIFEST_v6ba_step6ba.txt"),
             "6Ba_end_manifest": sha(F6A / "MANIFEST_step6ba_end.txt")},
 "data_classes": {
  "training (6B-a)": "S1 at 0.2*pi and 1.1*pi",
  "model_selection (6B-a)": "S1 at 0.6*pi, pi, 1.4*pi; S2 at 0.6*pi; S4 at 0.6*pi seeds 101-103",
  "previously_examined_step5": "phases 2*pi*i/5 with seeds 0-4: reproducibility only, NOT an unseen holdout, not run in 6B-b except the preflight reproduction check",
  "prospective_holdout (this protocol)": "the 20 phases and seeds below"},
 "amendment": {
  "what": "the reserved holdout phases pi*(k + 0.25)/10 of opt-v1.0 are replaced, before any holdout run, by 20 phases from a deterministic stratified rule",
  "why": "the reserved set formed 10 exact antipodal pairs (k, k + 10); the benchmark disturbance satisfies d(t, phi + pi) = -d(t, phi), so antipodal phases give nearly mirror-image steady-state conditions",
  "rule": "phi_k = pi (k + 1/3) / 10 for k = 0..9 and pi (k + 2/3) / 10 for k = 10..19 (one phase in each 18-degree stratum [18k, 18k + 18) degrees at offset 6 or 12 degrees; the offset differs between a stratum and its antipodal stratum)",
  "verification": {"min_separation_from_training_MS_step5_phases_and_their_antipodes_deg": round(math.degrees(sep_used), 6),
                   "min_separation_between_a_holdout_phase_and_any_holdout_antipode_deg": round(math.degrees(sep_anti), 6),
                   "min_separation_between_holdout_phases_deg": round(math.degrees(sep_self), 6), "gaps_deg": gaps,
                   "coverage": "every 18-degree stratum of [0, 360) contains exactly one phase",
                   "upper_bound_note": "52 points (20 phases, their 20 antipodes, 12 used phases/antipodes) cannot all be separated by more than 360/52 = 6.9 degrees"},
  "seeds": "S4 noise seed for phase k is 200 + k (the seeds reserved in opt-v1.0, never used); S1/S2 are noise-free"},
 "holdout": {"phases_rad": phases, "phases_deg": deg, "seeds": list(range(200, 220))},
 "designs": designs,
 "representative_designs": rep,
 "representative_rule": "per family, the e0 = 0.3 model-selection selections at RMS <= 0.9101 and RMS <= 0.617 mrad (tier R for PSEC-R, tier U otherwise); if they coincide or one is unattainable, the next distinct design of the frozen ordered selection list",
 "matched_map_frozen_from_model_selection": matched,
 "studies": {
  "main": {"scenarios": ["S1", "S2", "S4"], "e0": [0.1, 0.2, 0.3, 0.5], "phases": "all 20",
           "length": "e0 = 0.3: full 15 s run, Step-5 metrics (rb.analyse); other e0: 3 s transient (peak, peak time, peak axis, settle)",
           "Ts_s": 5e-4, "n_sub": 1, "noise_convention": "per-sample sigma (1 mrad attitude, 5 mrad/s rate), as in the benchmark"},
  "sampling": {"designs": "representative", "Ts_s": [1.25e-4, 2.5e-4, 5e-4, 1e-3], "plant_step_s": 1.25e-4, "phase_indices": H5,
               "scenarios": "S1 and S4 (per-sample sigma); S4 also with the fixed-PSD convention (sigma * sqrt(0.5 ms / Ts)) for Ts != 0.5 ms",
               "e0": [0.3]},
  "noise_amp": {"designs": "representative", "noise_scales": [0.5, 2.0], "nominal": "main study (scale 1)", "phases": "all 20 (paired seeds)",
                "Ts_s": 5e-4, "convention": "per-sample sigma scaled", "e0": [0.3]},
  "r2_3": {"bases": psec_bases, "perturbations": [f"{p} x {f:g}" for p, f in FACT], "variants": r23, "e0": [0.1, 0.3, 0.5],
           "phase_indices": H5, "scenario": "S1", "baseline": "main-study runs of the same base design at the same phases",
           "rule": "one-at-a-time; inadmissible perturbations (alpha <= beta/8 or mu >= 1) are recorded, not simulated; search-restriction exceedances are flagged"},
  "r1_3": {"variants": [{"overrides": {"kp_pos": 4.0}}, {"overrides": {"kp_pos": 9.0}}, {"overrides": {"kd_pos": 3.0}}, {"overrides": {"kd_pos": 5.0}}],
           "nominal": "kp = 6, kd = 4 (main study)", "designs": "representative", "e0": [0.1, 0.3, 0.5], "phase_indices": H5, "scenario": "S1"},
  "r2_1": {"variants": [{"dist_scale": 1.25}, {"dist_scale": 1.5}, {"overrides": {"eta_att": 2.5}}, {"overrides": {"eta_att": 5.0}}],
           "nominal": "disturbance scale 1, eta = 3.5 (main study)", "designs": "representative", "e0": [0.1, 0.3, 0.5],
           "phase_indices": H5, "scenario": "S1",
           "meaning": "disturbance x1.25 / x1.5 = the design bound D is underestimated by 20 % / 33 %; eta 2.5 / 5.0 = under / over-designed switching gain"}},
 "metrics": {
  "true_rms": "true attitude-error RMS on [10, 15) s, mrad (e0 = 0.3 runs)",
  "peak": "max |commanded torque| over axes, t in [0, 3] s, mN.m; mean and worst (max) over the 20 holdout phases (S4: phase-seed pairs)",
  "settle": "last sample with ||e_true|| > 2 % of ||e(0)||, + 1 sample", "peak_time": "time of the peak sample",
  "hf_spectral": "leakage-free commanded-torque band RMS on [11, 15) s: hp10, hp50 (per axis, pooled)",
  "noise_induced_torque": "S4: sd of tau - tau_cf (same law on the true state) on [10, 15) s, per axis, pooled",
  "boundary_layer": "fraction of steady samples with |sigma| > phi, sign flips and traverses per second, exits after first entry (true sigma)",
  "reaching_residual_and_certificate": "S1 exact-law runs: |d sigma/dt - (-K sigma - eta sat - lambda W d)| p99 and the reaching-condition margins (pre-/post-layer-entry minima) including that residual; conditional on the assumed bound D",
  "cap_floor": "fraction of samples where the implemented law differs from the ideal surface law (TSM cap, NTSM floor)"},
 "reporting_rules": {
  "no_reselection": "the 37 designs, the representative set and the matched map are frozen here; holdout results never change them",
  "settle_filter": "primary: holdout-feasible = settle <= 3.0 s for every e0 and every phase in S1; reported as well with no filter and with 2.0 s and 1.5 s, by family and scenario",
  "statistics": "per design, scenario and e0: mean, sd, min and max (worst) over the 20 phases; paired differences between designs over the same 20 phase(-seed) pairs with t-based 95 % intervals and sign counts",
  "matched_tables": "frozen model-selection map evaluated on the holdout; whether each selected design still attains its level on the holdout is reported; selections not carried to the holdout (cap of 8) are marked",
  "claims": "only holdout results support validated statements; model-selection and training results are labelled as such; commanded torque only; no actuator-torque claim; no 33x chattering claim",
  "optimizer_seeds": "two search seeds are not evidence of global convergence"},
 "integrity": {"archive": "every run (ok or failed) is one JSONL line with its full spec", "replay": "10 random holdout runs re-evaluated and compared field by field (timing excluded)",
               "manifests": "sha256 of protocol, code, outputs; frozen evidence re-verified"},
 "execution": {"workers": 4, "batch": 40, "jobs": "<= 100 min each, resumable"},
 "code_files": code_files,
 "code_sha256": {f: sha(SIM / f) for f in code_files},
}
OUT.write_text(json.dumps(P, indent=1) + "\n")
print("designs", len(designs), "| representative", rep)
print("phase separation (deg): used", round(math.degrees(sep_used), 4), "antipodal", round(math.degrees(sep_anti), 4), "self", round(math.degrees(sep_self), 4), "gaps", gaps)
print("r2_3 variants", len(r23), "admissible", sum(v["admissible"] for v in r23), "flagged", sum(bool(v["flags"]) for v in r23 if v["admissible"]))
