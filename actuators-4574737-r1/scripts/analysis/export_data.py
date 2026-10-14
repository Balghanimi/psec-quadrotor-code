"""Compact, traceable CSV exports of the Step 6B-b evidence (PSEC final handoff).

usage: python export_data.py <frozen_v6bb_dir> <frozen_v6ba_dir> <out_dir>
Reads only frozen evidence: <v6bb>/final/analysis_6bb.json, bounds_6bb.json, linfront_6bb.json, integrity_6bb.json,
<v6bb>/protocol/holdout_protocol_6Bb_v1.0.json and the frozen 6B-a Linear model-selection grid. Writes one CSV per
result family. Every row carries `evidence_class`: H = prospective holdout (protocol holdout-6Bb-v1.0), MS = 6B-a model
selection, A = analytic. Units: rms_mrad (true attitude-error RMS on [10,15) s, e0 = 0.3 runs), torque in mN·m
(commanded body torque, not realised actuator torque), time in s.
"""
import csv
import json
import sys
from pathlib import Path

V6BB, V6BA, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
A = json.loads((V6BB / "final/analysis_6bb.json").read_text())
P = json.loads((V6BB / "protocol/holdout_protocol_6Bb_v1.0.json").read_text())
BND = json.loads((V6BB / "final/bounds_6bb.json").read_text())
LF = json.loads((V6BB / "final/linfront_6bb.json").read_text())
INTEG = json.loads((V6BB / "final/integrity_6bb.json").read_text())
LIN = json.loads((V6BA / "out/ms/Linear/ms_summary.json").read_text())
E0S = ("0.1", "0.2", "0.3", "0.5")
SCEN = ("S1", "S2", "S4")


def num(v):
    return None if v is None else (float("inf") if v == "inf" else v)


def write(name, rows, cols):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in cols})
    print(f"{name}: {len(rows)} rows")


# 1. designs and parameters -------------------------------------------------------------------------------------------
PN = {"Linear": ("c",), "PSEC_R": ("alpha", "beta", "log10_gamma", "mu"), "PSEC_U": ("alpha", "beta", "log10_gamma", "mu"),
      "TSM": ("log10_beta", "r"), "NTSM": ("log10_beta", "q_over_p")}
rows = []
for d in P["designs"]:
    fam, r = d["family"], dict(design=d["id"], family=d["family"], role=d["role"], tier=d.get("tier"), label=d.get("label"))
    if d.get("x"):
        for n, v in zip(PN[fam], d["x"]):
            r["x_" + n] = v
        if fam.startswith("PSEC"):
            al, be, lg, mu = d["x"]
            r.update(alpha=al, beta=be, gamma=10 ** lg, a=(4 * mu / be) ** 2, mu=mu, alpha_plus_beta=al + be,
                     transition_radius_rad=(10 ** lg) ** -0.5, monotonicity_margin=al / (be / 8) - 1)
        elif fam == "TSM":
            r.update(beta=10 ** d["x"][0], r=d["x"][1], law_modification="dsigma/de capped at 24")
        elif fam == "NTSM":
            r.update(beta=10 ** d["x"][0], q_over_p=d["x"][1], law_modification="lambda floored at 1/24; sigma in rad")
        else:
            r.update(c=d["x"][0])
    else:
        p = d["params"]
        r.update({k: v for k, v in p.items()})
        if "alpha" in p:
            r.update(mu=p["beta"] * p["a"] ** 0.5 / 4, alpha_plus_beta=p["alpha"] + p["beta"], transition_radius_rad=p["gamma"] ** -0.5,
                     monotonicity_margin=p["alpha"] / (p["beta"] / 8) - 1)
        if "q_over_p" in p:
            r.update(law_modification="lambda floored at 1/24" if p["q_over_p"] > 1 else "INVALID: q/p < 1 (diagnostic only)")
        elif "r" in p:
            r.update(law_modification="dsigma/de capped at 24")
    c = d.get("certificate")
    if c:
        r.update(euler_certified_equal_angle_tilt_up_to_rad=c["euler_certified_equal_angle_tilt_up_to_rad"],
                 scalar_condition_mu_lt_0p944=c["scalar_condition"], **{f"certified_at_tilt_{k}": v for k, v in c["euler_certified_at"].items()})
    b = BND.get(d["id"], {})
    r["bound_activity"] = "; ".join(b.get("bound_activity", [])) if b else None
    r["selected_for_ms_levels"] = "; ".join(dict.fromkeys(d.get("selected_for", []))) if d.get("selected_for") else None
    r["representative"] = d["id"] in P["representative_designs"]
    r["evidence_class"] = "MS selection (frozen 6B-a) / published"
    rows.append(r)
cols = ["design", "family", "role", "tier", "label", "representative", "selected_for_ms_levels", "x_c", "x_alpha", "x_beta", "x_log10_gamma",
        "x_mu", "x_log10_beta", "x_r", "x_q_over_p", "c", "alpha", "beta", "gamma", "a", "mu", "alpha_plus_beta", "transition_radius_rad",
        "monotonicity_margin", "r", "q_over_p", "law_modification", "scalar_condition_mu_lt_0p944", "euler_certified_equal_angle_tilt_up_to_rad",
        "certified_at_tilt_0.0", "certified_at_tilt_0.1", "certified_at_tilt_0.2", "certified_at_tilt_0.3", "certified_at_tilt_0.5",
        "bound_activity", "evidence_class"]
write("design_parameters.csv", rows, cols)

# 2. holdout summary per design x scenario x e0 -------------------------------------------------------------------
rows = []
for did, o in A["designs"].items():
    for sc in SCEN:
        s = o["scen"][sc]
        for e0 in E0S:
            x = s[e0]
            r = dict(design=did, family=o["family"], role=o["role"], scenario=sc, e0_rad=e0, n_runs=x["n_ok"], evidence_class="H",
                     holdout_feasible_S1_3s=o["holdout_feasible_S1_3s"])
            for k in ("mean", "sd", "min", "max"):
                r[f"peak_mNm_{k}"] = x["peak"][k] if x["peak"] else None
                r[f"peak_time_s_{k}"] = x["peak_time"][k] if x["peak_time"] else None
                r[f"settle_s_{k}_finite"] = x["settle"][k] if x["settle"] else None
            r["settle_censored_gt3s"] = x["settle_inf"]
            r["peak_at_t0_fraction"] = x["peak_at_t0_fraction"]
            if e0 == "0.3":
                for k, key in (("rms_mrad", "rms"), ("hf10_mNm", "hp10"), ("hf50_mNm", "hp50"), ("outside_layer_frac_measured_sigma", "outside_layer"),
                               ("sign_flips_per_s_measured_sigma", "sign_flips_per_s"), ("traverses_per_s", "traverses_per_s"),
                               ("exits_after_entry_true_sigma", "exits_after_entry"), ("cap_floor_active_steady_frac", "cap_floor_active_steady"),
                               ("noise_induced_torque_sd_mNm", "noise_torque_sd"), ("reaching_residual_p99_steady", "residual_p99_steady"),
                               ("reaching_residual_p99_transient", "residual_p99_transient")):
                    st = s.get(key)
                    if st:
                        r[k + "_mean"], r[k + "_sd"], r[k + "_min"], r[k + "_max"] = st["mean"], st["sd"], st["min"], st["max"]
                cm = s.get("certificate_margins")
                if cm:
                    r.update(cert_pre_entry_margin_min=cm["pre_entry_min"], cert_post_entry_margin_min=cm["post_entry_min"],
                             cert_max_post_negative_fraction=cm["max_post_negative_fraction"])
            rows.append(r)
metric_cols = []
for k in ("rms_mrad", "hf10_mNm", "hf50_mNm", "outside_layer_frac_measured_sigma", "sign_flips_per_s_measured_sigma", "traverses_per_s",
          "exits_after_entry_true_sigma", "cap_floor_active_steady_frac", "noise_induced_torque_sd_mNm", "reaching_residual_p99_steady",
          "reaching_residual_p99_transient"):
    metric_cols += [k + "_mean", k + "_sd", k + "_min", k + "_max"]
cols = (["design", "family", "role", "scenario", "e0_rad", "n_runs", "holdout_feasible_S1_3s"]
        + [f"peak_mNm_{k}" for k in ("mean", "sd", "min", "max")] + [f"peak_time_s_{k}" for k in ("mean", "sd", "min", "max")]
        + ["peak_at_t0_fraction"] + [f"settle_s_{k}_finite" for k in ("mean", "sd", "min", "max")] + ["settle_censored_gt3s"]
        + metric_cols + ["cert_pre_entry_margin_min", "cert_post_entry_margin_min", "cert_max_post_negative_fraction", "evidence_class"])
write("holdout_summary_by_design_scenario_e0.csv", rows, cols)

# 3. paired comparisons -------------------------------------------------------------------------------------------
rows = []
for p_ in A["paired_comparisons"]:
    for q, c in p_["comparisons"].items():
        if not c:
            continue
        rows.append(dict(level_or_label=p_["level"], a=p_["a"], b=p_["b"], a_group=p_.get("a_group"), b_group=p_.get("b_group"), quantity=q,
                         n=c["n"], mean_diff=c["mean_diff"], ci95_low=c["ci95"][0], ci95_high=c["ci95"][1], rel_mean_diff=c["rel_mean_diff"],
                         a_lower_count=c["a_lower_count"], infeasible_designs="; ".join(p_.get("infeasible", [])), evidence_class="H",
                         note="rel = mean(a-b)/mean(b); S1/S2 differences are (near-)constant across phases, so S1/S2 intervals are degenerate"))
write("paired_comparisons.csv", rows, ["level_or_label", "a", "b", "a_group", "b_group", "quantity", "n", "mean_diff", "ci95_low", "ci95_high",
                                       "rel_mean_diff", "a_lower_count", "infeasible_designs", "evidence_class", "note"])

# 4. matched levels (frozen MS map evaluated on the holdout) -------------------------------------------------------
rows = []
for key, groups in A["matched_tables_frozen_map"].items():
    for g, r_ in groups.items():
        r = dict(level=key, group=g, status=r_.get("status"), design=r_.get("design"), attains_level_S1=r_.get("holdout_attains_level_S1"),
                 holdout_feasible_S1_3s=r_.get("holdout_feasible_S1_3s"), evidence_class="MS map / H values")
        for sc in SCEN:
            v = r_.get(sc)
            if v:
                r.update({f"{sc}_peak_mean_mNm": v["peak_mean"], f"{sc}_peak_worst_mNm": v["peak_worst"], f"{sc}_rms_mean_mrad": v["rms_mean"],
                          f"{sc}_rms_sd_mrad": v["rms_sd"]})
        rows.append(r)
cols = ["level", "group", "status", "design", "attains_level_S1", "holdout_feasible_S1_3s"] + [f"{sc}_{k}" for sc in SCEN for k in (
    "peak_mean_mNm", "peak_worst_mNm", "rms_mean_mrad", "rms_sd_mrad")] + ["evidence_class"]
write("matched_levels_frozen_map.csv", rows, cols)

# 5. settle filter -------------------------------------------------------------------------------------------------
rows = []
for did, o in A["designs"].items():
    for sc in SCEN:
        f_ = o["settle_filter"][sc]
        rows.append(dict(design=did, family=o["family"], role=o["role"], scenario=sc, worst_settle_s=f_["worst_settle_s"],
                         censored_runs_gt3s=o["settle_censored_runs"][sc], pass_3s=f_["pass_3.0"], pass_2s=f_["pass_2.0"], pass_1p5s=f_["pass_1.5"],
                         holdout_feasible_primary_rule=o["holdout_feasible_S1_3s"], evidence_class="H"))
write("settle_filter.csv", rows, ["design", "family", "role", "scenario", "worst_settle_s", "censored_runs_gt3s", "pass_3s", "pass_2s", "pass_1p5s",
                                  "holdout_feasible_primary_rule", "evidence_class"])

# 6. focused studies -------------------------------------------------------------------------------------------------
rows = []
for did, v in A["sampling"].items():
    for key, m in v.items():
        if not isinstance(m, dict):
            continue
        sc, nm, ts = key.split("|")
        rows.append(dict(design=did, scenario=sc, noise_convention=nm, Ts_s=float(ts[3:]), n_phases=m["n"], rms_mrad=m["rms"], peak_mNm=m["peak"],
                         hf50_mNm=m["hp50"], hf10_mNm=m["hp10"], outside_layer_frac=m["outside"], noise_induced_torque_sd_mNm=m["noise_sd"],
                         D1_sampled_data_flag=v.get("D1_sampled_data_flag"), evidence_class="H (5 holdout phases)"))
write("sampling_sensitivity.csv", rows, ["design", "scenario", "noise_convention", "Ts_s", "n_phases", "rms_mrad", "peak_mNm", "hf50_mNm", "hf10_mNm",
                                         "outside_layer_frac", "noise_induced_torque_sd_mNm", "D1_sampled_data_flag", "evidence_class"])
rows = []
for did, v in A["noise_amplitude"].items():
    for ns, m in v.items():
        r = dict(design=did, noise_scale=float(ns), evidence_class="H (20 phase-seed pairs)")
        for k in ("rms", "noise_sd", "outside", "hp50", "sign_flips"):
            if m.get(k):
                r[k + "_mean"], r[k + "_sd"], r["n"] = m[k]["mean"], m[k]["sd"], m[k]["n"]
        rows.append(r)
write("noise_amplitude.csv", rows, ["design", "noise_scale", "n", "rms_mean", "rms_sd", "noise_sd_mean", "noise_sd_sd", "outside_mean", "outside_sd",
                                    "hp50_mean", "hp50_sd", "sign_flips_mean", "sign_flips_sd", "evidence_class"])
rows = []
for e in A["noise_amplitude_pairs"]:
    for ns, c in e["scales"].items():
        for q in ("rms", "noise_torque"):
            x = c[q]
            rows.append(dict(a=e["a"], b=e["b"], noise_scale=float(ns), quantity=q, n=x["n"], rel_mean_diff=x["rel_mean_diff"], mean_diff=x["mean_diff"],
                             ci95_low=x["ci95"][0], ci95_high=x["ci95"][1], a_lower_count=x["a_lower_count"], evidence_class="H"))
write("noise_amplitude_pairs.csv", rows, ["a", "b", "noise_scale", "quantity", "n", "rel_mean_diff", "mean_diff", "ci95_low", "ci95_high", "a_lower_count",
                                          "evidence_class"])
for study, fname in (("r2_3", "R2-3_psec_parameter_sensitivity.csv"), ("r1_3", "R1-3_pd_gain_sensitivity.csv"), ("r2_1", "R2-1_disturbance_eta_sensitivity.csv")):
    rows = []
    for did, vs in A[study].items():
        for vk, e in vs.items():
            for e0 in ("0.1", "0.3", "0.5"):
                if e0 not in e:
                    continue
                x = e[e0]
                rows.append(dict(base_design=did, variant=vk, e0_rad=e0, n_phases=x["n"], failed_runs_variant=e.get("n_failed", 0),
                                 peak_rel_change=x["peak_rel"], settle_max_s=x["settle_max"], settle_max_nominal_s=x["settle_max_base"],
                                 settle_censored=x.get("settle_censored"), rms_rel_change=x.get("rms_rel"), rms_mrad=x.get("rms_mean"),
                                 outside_layer_frac=x.get("outside_layer"),
                                 post_entry_margin_min=(x.get("post_entry_margin_min") if "disturbance" not in vk else None),
                                 evidence_class="H (5 holdout phases)",
                                 note=("margin omitted: computed with the nominal design bound D" if "disturbance" in vk else None)))
    write(fname, rows, ["base_design", "variant", "e0_rad", "n_phases", "failed_runs_variant", "peak_rel_change", "settle_max_s", "settle_max_nominal_s",
                        "settle_censored", "rms_rel_change", "rms_mrad", "outside_layer_frac", "post_entry_margin_min", "evidence_class", "note"])
rows = [dict(variant=v["id"], base=v["base"], perturbation=v["variant"], mu=v["mu"], reason=v["reason"], evidence_class="A")
        for v in A["r2_3_inadmissible"]]
write("R2-3_inadmissible_variants.csv", rows, ["variant", "base", "perturbation", "mu", "reason", "evidence_class"])
rows = []
for did, v in A["r2_1_analytical"].items():
    if v is None:
        rows.append(dict(design=did, note="NTSM: input coefficient unbounded; no reaching condition", evidence_class="A"))
        continue
    for s, row in v.items():
        for t, x in row.items():
            rows.append(dict(design=did, disturbance_scale=float(s.split("x")[1]), equal_angle_tilt_rad=float(t.split()[1]),
                             eta_needed=x["eta_needed"], eta_3p5_sufficient=x["eta_3p5_ok"], evidence_class="A"))
write("R2-1_analytic_reaching_condition.csv", rows, ["design", "disturbance_scale", "equal_angle_tilt_rad", "eta_needed", "eta_3p5_sufficient", "note",
                                                     "evidence_class"])

# 7. frontier: frozen 87-point Linear grid (MS, S1) and H17 -----------------------------------------------------------
rows = []
for k, r_ in sorted(LIN["ms_records"].items(), key=lambda kv: kv[1]["x"][0]):
    r = dict(grid_id="Linear:" + k, c=r_["x"][0], rms_mrad=r_["rms_ms_mrad"], ms_feasible=r_.get("ms_feasible"), evidence_class="MS (S1, 3 phases)")
    for e0 in E0S:
        r[f"peak_mNm_e0_{e0}"] = r_["peak_ms_mean_mNm"][e0]
    rows.append(r)
write("linear_grid_S1_model_selection.csv", rows, ["grid_id", "c", "rms_mrad", "peak_mNm_e0_0.1", "peak_mNm_e0_0.2", "peak_mNm_e0_0.3", "peak_mNm_e0_0.5",
                                                    "ms_feasible", "evidence_class"])
rows = []
for did, v in LF["results"].items():
    for e0, x in v.items():
        rows.append(dict(design=did, e0_rad=e0, peak_mNm=x["peak"], rms_mrad=x["rms"], frontier_rms_at_equal_peak_mrad=x["frontier_rms_at_equal_peak"],
                         design_rms_vs_frontier_rel=x["rel"], dominance_gap=x["dominance_gap"], evidence_class="H design vs MS frontier"))
write("equal_peak_vs_linear_frontier.csv", rows, ["design", "e0_rad", "peak_mNm", "rms_mrad", "frontier_rms_at_equal_peak_mrad", "design_rms_vs_frontier_rel",
                                                   "dominance_gap", "evidence_class"])

# 8. integrity -------------------------------------------------------------------------------------------------------
rows = [dict(study=st, **{k: INTEG[st][k] for k in ("specs", "archived", "unique", "missing", "unexpected", "failed", "worker_cpu_h", "worker_wall_h")})
        for st in ("main", "sampling", "noise_amp", "r2_3", "r1_3", "r2_1")]
write("archive_integrity.csv", rows, ["study", "specs", "archived", "unique", "missing", "unexpected", "failed", "worker_cpu_h", "worker_wall_h"])
print("replay", INTEG["replay"]["identical"], "/", INTEG["replay"]["n"])
