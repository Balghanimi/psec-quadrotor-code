"""Step 6B-b holdout analysis (descriptive; no selection). Prospective holdout = the frozen 20 phases / seeds 200-219.

usage: python analyze_6bb.py <holdout_protocol.json> <out_dir> <analysis.json>
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

P = json.loads(Path(sys.argv[1]).read_text())
OUT = Path(sys.argv[2])
E0S = (0.1, 0.2, 0.3, 0.5)
SCEN = ("S1", "S2", "S4")
T975 = 2.093                                               # t quantile, 19 degrees of freedom
D = {d["id"]: d for d in P["designs"]}
NPH = len(P["holdout"]["phases_rad"])


def load(study):
    p = OUT / f"{study}.jsonl"
    if not p.exists():
        return []
    rows = []
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    for i, l in enumerate(lines):
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:
            if i != len(lines) - 1:                        # only a torn final line (file being written) is tolerated
                raise
    return rows


def pooled(v):
    return float(np.sqrt(np.mean(np.square(v))))


def stats(v):
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], float)
    if not len(v):
        return None
    return dict(n=int(len(v)), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0, min=float(v.min()), max=float(v.max()))


def paired(a, b):
    """a, b: dict k -> value; returns mean difference a - b, 95 % t interval, n, count a < b."""
    ks = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in ks], float)
    if len(d) < 2:
        return None
    se = d.std(ddof=1) / math.sqrt(len(d))
    return dict(n=len(d), mean_diff=float(d.mean()), ci95=[float(d.mean() - T975 * se), float(d.mean() + T975 * se)],
                a_lower_count=int((d < 0).sum()), rel_mean_diff=float(d.mean() / np.mean([b[k] for k in ks])))


main = load("main")
R = {}
fails = []
for r in main:
    key = (r["design"], r["scen"], r["e0"])
    if not r["ok"]:
        fails.append(dict(id=r["id"], failed=r.get("failed")))
        continue
    R.setdefault(key, {})[r["phase_index"]] = r["metrics"]
res = {"note": "PROSPECTIVE HOLDOUT (frozen holdout-6Bb-v1.0). No selection or tuning uses these results.",
       "counts": dict(main_runs=len(main), main_failures=len(fails), failures=fails[:50]), "designs": {}}

# -- per-design summaries ----------------------------------------------------------------------------------------------
PER = {}
for d in P["designs"]:
    did = d["id"]
    out = {"family": d["family"], "role": d["role"], "label": d["label"], "x": d.get("x"), "params": d.get("params"),
           "certificate": d.get("certificate"), "scen": {}}
    for sc in SCEN:
        o = {}
        for e0 in E0S:
            m = R.get((did, sc, e0), {})
            o[str(e0)] = dict(n_ok=len(m), peak=stats([v["peak_mNm"] for v in m.values()]),
                              peak_time=stats([v["peak_time_s"] for v in m.values()]),
                              peak_at_t0_fraction=float(np.mean([v["peak_time_s"] == 0.0 for v in m.values()])) if m else None,
                              settle=stats([v["settle_true_s"] for v in m.values()]),
                              settle_inf=int(sum(not math.isfinite(v["settle_true_s"]) for v in m.values())))
        m3 = R.get((did, sc, 0.3), {})
        if m3:
            o["rms"] = stats([v["rms_true_mrad"] for v in m3.values()])
            o["hp10"] = stats([pooled(v["spec"]["hp10"]) for v in m3.values()])
            o["hp50"] = stats([pooled(v["spec"]["hp50"]) for v in m3.values()])
            o["outside_layer"] = stats([v["layer"]["outside_steady"] for v in m3.values()])
            o["sign_flips_per_s"] = stats([v["layer"]["sign_flips_per_s"] for v in m3.values()])
            o["traverses_per_s"] = stats([v["layer"]["traverses_per_s"] for v in m3.values()])
            o["exits_after_entry"] = stats([sum(a["exits_after_entry"] or 0 for a in v["layer"]["true_axes"].values()) for v in m3.values()])
            o["cap_floor_active_steady"] = stats([v["modification"]["active_steady"] for v in m3.values()])
            if sc == "S4":
                o["noise_torque_sd"] = stats([pooled(v["noise"]["n_tau_sd_axis_mNm"]) for v in m3.values()])
            if sc == "S1":
                rr = [v.get("reaching_residual") for v in m3.values() if v.get("reaching_residual")]
                o["residual_p99_steady"] = stats([x["p99_steady"] for x in rr])
                o["residual_p99_transient"] = stats([x["p99_transient"] for x in rr])
                cs = [x["certificate"] for x in rr if "certificate" in x]
                if cs:
                    pre = [min(a["pre_min"] for a in c.values() if a["pre_min"] is not None) for c in cs]
                    post = [min(a["post_min"] for a in c.values() if a["post_min"] is not None) for c in cs]
                    neg = [max(a["post_negative_fraction"] or 0.0 for a in c.values()) for c in cs]
                    o["certificate_margins"] = dict(pre_entry_min=float(min(pre)), post_entry_min=float(min(post)),
                                                    max_post_negative_fraction=float(max(neg)), phases=len(cs))
        o["generalisation_vs_ms"] = None
        out["scen"][sc] = o
    if d.get("ms_rms_mrad") and out["scen"]["S1"].get("rms"):
        out["holdout_vs_ms"] = dict(rms_rel=out["scen"]["S1"]["rms"]["mean"] / d["ms_rms_mrad"] - 1,
                                    peak_rel={str(e0): (out["scen"]["S1"][str(e0)]["peak"]["mean"] / d["ms_peak_mean_mNm"][str(e0)] - 1)
                                              if out["scen"]["S1"][str(e0)]["peak"] else None for e0 in E0S})
    # settle filter (holdout-feasible) per scenario and threshold
    sf = {}
    for sc in SCEN:
        mx = [max(v["settle_true_s"] for v in R.get((did, sc, e0), {}).values()) for e0 in E0S if R.get((did, sc, e0))]
        worst = max(mx) if mx else None
        sf[sc] = {"worst_settle_s": worst, **{f"pass_{t}": (worst is not None and worst <= t) for t in (3.0, 2.0, 1.5)}}
    out["settle_filter"] = sf
    out["holdout_feasible_S1_3s"] = bool(sf["S1"]["pass_3.0"]) and all(len(R.get((did, "S1", e0), {})) == NPH for e0 in E0S)
    out["settle_censored_runs"] = {sc: int(sum(o_["settle_inf"] for o_ in [out["scen"][sc][str(e0)] for e0 in E0S])) for sc in SCEN}
    PER[did] = out
res["designs"] = PER

# -- settle-filter counts by family -----------------------------------------------------------------------------------
cnt = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
for did, o in PER.items():
    if o["role"] != "validated":
        continue
    for sc in SCEN:
        for t in (3.0, 2.0, 1.5):
            cnt[o["family"]][sc][f"fail_{t}"] += int(not o["settle_filter"][sc][f"pass_{t}"])
        cnt[o["family"]][sc]["n"] += 1
res["settle_filter_by_family"] = {f: {sc: dict(v) for sc, v in d_.items()} for f, d_ in cnt.items()}
res["settle_filter_references"] = {did: {sc: {f"pass_{t}": o["settle_filter"][sc][f"pass_{t}"] for t in (3.0, 2.0, 1.5)} for sc in SCEN}
                                   for did, o in PER.items() if o["role"] != "validated"}
res["holdout_infeasible_validated"] = [did for did, o in PER.items() if o["role"] == "validated" and not o["holdout_feasible_S1_3s"]]

# -- matched-level tables from the frozen model-selection map ---------------------------------------------------------
val = {d["id"] for d in P["designs"] if d["role"] == "validated"}
MT = {}
for famtier, sel in P["matched_map_frozen_from_model_selection"].items():
    fam = famtier.split("[")[0]
    for key, c in sel.items():
        e0 = key.split("|")[0].split("=")[1]
        did = f"{fam}:{c}" if c else None
        if did is None:
            MT.setdefault(key, {})[famtier] = dict(status="unattainable at model selection")
            continue
        if did not in val:
            MT.setdefault(key, {})[famtier] = dict(status="selected at model selection, not carried to the holdout (cap of 8)", design=did)
            continue
        o = PER[did]["scen"]
        lvl = key.split("|")[1]
        row = dict(design=did, status="validated")
        for sc in SCEN:
            pk = o[sc][e0]["peak"]
            row[sc] = dict(peak_mean=pk["mean"] if pk else None, peak_worst=pk["max"] if pk else None,
                           rms_mean=o[sc]["rms"]["mean"] if o[sc].get("rms") else None, rms_sd=o[sc]["rms"]["sd"] if o[sc].get("rms") else None)
        if lvl.startswith("rms<="):
            row["holdout_attains_level_S1"] = row["S1"]["rms_mean"] <= float(lvl[5:]) if row["S1"]["rms_mean"] else None
        elif lvl.startswith("peak<="):                     # anchor = holdout S1 mean peak of the named constant slope at this e0
            anc = {"c8": "Linear:grid:12", "c14": "Linear:grid:24", "c24": "Linear:grid:44"}[lvl[6:]]
            ap = PER[anc]["scen"]["S1"][e0]["peak"]["mean"]
            row["holdout_attains_level_S1"] = row["S1"]["peak_mean"] <= ap * (1 + 1e-9)
            row["anchor"] = dict(design=anc, peak_mean=ap)
        row["holdout_feasible_S1_3s"] = PER[did]["holdout_feasible_S1_3s"]
        MT.setdefault(key, {})[famtier] = row
res["matched_tables_frozen_map"] = MT


# -- paired comparisons ----------------------------------------------------------------------------------------------
def series(did, sc, e0, what):
    m = R.get((did, sc, e0), {})
    if what == "peak":
        return {k: v["peak_mNm"] for k, v in m.items()}
    if what == "rms":
        return {k: v["rms_true_mrad"] for k, v in R.get((did, sc, 0.3), {}).items()}
    if what == "noise":
        return {k: pooled(v["noise"]["n_tau_sd_axis_mNm"]) for k, v in R.get((did, sc, 0.3), {}).items()}


PAIRS = []
for key in [k for k in MT if k.startswith("e0=0.3|")]:
    row = MT[key]
    have = {ft: r["design"] for ft, r in row.items() if r.get("status") == "validated"}
    comb = [("PSEC_U[U]", "Linear[U]"), ("PSEC_R[R]", "Linear[R]"), ("PSEC_U[U]", "TSM[U]"), ("PSEC_R[R]", "TSM[U]"),
            ("PSEC_U[U]", "NTSM[U]"), ("TSM[U]", "Linear[U]")]
    for a, b in comb:
        if a in have and b in have:
            ent = dict(level=key, a=have[a], b=have[b], a_group=a, b_group=b, comparisons={},
                       infeasible=[x for x in (have[a], have[b]) if not PER[x]["holdout_feasible_S1_3s"]])
            for sc in SCEN:
                for e0 in E0S:
                    ent["comparisons"][f"{sc}|peak|e0={e0}"] = paired(series(have[a], sc, e0, "peak"), series(have[b], sc, e0, "peak"))
                ent["comparisons"][f"{sc}|rms"] = paired(series(have[a], sc, 0.3, "rms"), series(have[b], sc, 0.3, "rms"))
            ent["comparisons"]["S4|noise_torque"] = paired(series(have[a], "S4", 0.3, "noise"), series(have[b], "S4", 0.3, "noise"))
            PAIRS.append(ent)
REFP = [("ref:PSEC", "Linear:grid:44", "published PSEC vs c = 24 (submitted matched-accuracy claim)"),
        ("ref:PSEC", "Linear:grid:24", "published PSEC vs c = 14"),
        ("ref:TSM tuned [cap]", "ref:PSEC", "tuned TSM vs published PSEC"),
        ("ref:NTSM tuned [floor]", "ref:PSEC", "tuned NTSM vs published PSEC")]
for a, b, lab in REFP:
    ent = dict(level=lab, a=a, b=b, comparisons={}, infeasible=[x for x in (a, b) if not PER[x]["holdout_feasible_S1_3s"]])
    for sc in SCEN:
        for e0 in E0S:
            ent["comparisons"][f"{sc}|peak|e0={e0}"] = paired(series(a, sc, e0, "peak"), series(b, sc, e0, "peak"))
        ent["comparisons"][f"{sc}|rms"] = paired(series(a, sc, 0.3, "rms"), series(b, sc, 0.3, "rms"))
    ent["comparisons"]["S4|noise_torque"] = paired(series(a, "S4", 0.3, "noise"), series(b, "S4", 0.3, "noise"))
    PAIRS.append(ent)
res["paired_comparisons"] = PAIRS

# -- holdout fronts among validated designs (descriptive; no selection) ----------------------------------------------
HF = {}
for sc in SCEN:
    for e0 in E0S:
        pts = [(did, PER[did]["scen"][sc][str(e0)]["peak"]["mean"], PER[did]["scen"][sc]["rms"]["mean"]) for did in val
               if PER[did]["scen"][sc][str(e0)]["peak"] and PER[did]["scen"][sc].get("rms")]
        pts.sort(key=lambda t: (t[1], t[2]))
        front, best = [], math.inf
        for did, p, r in pts:
            if r < best:
                front.append(dict(design=did, family=D[did]["family"], peak=p, rms=r, holdout_feasible_S1_3s=PER[did]["holdout_feasible_S1_3s"])); best = r
        HF[f"{sc}|e0={e0}"] = front
res["holdout_fronts_validated_designs"] = HF

# -- focused studies ---------------------------------------------------------------------------------------------------
FS, FAILS = {}, {}
samp = load("sampling")
for r in samp:
    if not r["ok"]:
        FAILS.setdefault("sampling", []).append(dict(id=r["id"], failed=r.get("failed")))
        continue
    k = (r["design"], r["scen"], r["noise_mode"], r["Ts"])
    FS.setdefault(k, {})[r["phase_index"]] = r["metrics"]
common = {}                                                   # phases present at every Ts of a (design, scen, mode) group
for (did, sc, nm, Ts), by in FS.items():
    common.setdefault((did, sc), []).append(set(by))
common = {k: set.intersection(*v) for k, v in common.items()}
SAMP = {}
for (did, sc, nm, Ts), by in FS.items():
    ms = [by[k] for k in sorted(common[(did, sc)])]
    if not ms:
        continue
    SAMP.setdefault(did, {})[f"{sc}|{nm}|Ts={Ts}"] = dict(n=len(ms), n_run=len(by), rms=np.mean([m["rms_true_mrad"] for m in ms]),
                                                        peak=np.mean([m["peak_mNm"] for m in ms]),
                                                        hp50=np.mean([pooled(m["spec"]["hp50"]) for m in ms]),
                                                        hp10=np.mean([pooled(m["spec"]["hp10"]) for m in ms]),
                                                        outside=np.mean([m["layer"]["outside_steady"] for m in ms]),
                                                        noise_sd=np.mean([pooled(m["noise"]["n_tau_sd_axis_mNm"]) for m in ms]) if sc == "S4" else None)
for did, v in SAMP.items():
    a, b = v.get("S1|per_sample|Ts=0.0005"), v.get("S1|per_sample|Ts=0.000125")
    if a and b:
        v["D1_sampled_data_flag"] = bool(a["hp50"] > 0.1 and a["hp50"] > 10 * b["hp50"])
        v["rms_ratio_Ts1ms_vs_0p125"] = v["S1|per_sample|Ts=0.001"]["rms"] / b["rms"] if v.get("S1|per_sample|Ts=0.001") else None
res["sampling"] = {k: {kk: (vv if not isinstance(vv, dict) else {a: (float(b) if isinstance(b, (np.floating, float)) else b) for a, b in vv.items()})
                       for kk, vv in v.items()} for k, v in SAMP.items()}
NA = defaultdict(dict)
for r in load("noise_amp"):
    if r["ok"]:
        NA[r["design"]].setdefault(r["noise_scale"], {})[r["phase_index"]] = r["metrics"]
    else:
        FAILS.setdefault("noise_amp", []).append(dict(id=r["id"], failed=r.get("failed")))
NOISE = {}
for did in P["representative_designs"]:
    row = {}
    lv = {1.0: R.get((did, "S4", 0.3), {}), **NA.get(did, {})}
    for ns, m in sorted(lv.items()):
        row[str(ns)] = dict(rms=stats([v["rms_true_mrad"] for v in m.values()]), noise_sd=stats([pooled(v["noise"]["n_tau_sd_axis_mNm"]) for v in m.values()]),
                            outside=stats([v["layer"]["outside_steady"] for v in m.values()]), hp50=stats([pooled(v["spec"]["hp50"]) for v in m.values()]),
                            sign_flips=stats([v["layer"]["sign_flips_per_s"] for v in m.values()]))
    NOISE[did] = row
res["noise_amplitude"] = NOISE
# paired comparisons per noise scale (same phase-seed pairs), representative matched pairs from the frozen map
NPAIRS = [("PSEC_U:s11:1056", "Linear:grid:44"), ("PSEC_R:s11:1189", "Linear:grid:44"), ("PSEC_U:s11:1056", "TSM:s10:705"),
          ("PSEC_U:s11:1056", "TSM:s11:744"), ("PSEC_U:s10:1046", "Linear:grid:24"), ("PSEC_R:s11:1362", "Linear:grid:24"),
          ("PSEC_U:s10:1046", "TSM:s10:705")]
NAP = []
for a, b in NPAIRS:
    ent = dict(a=a, b=b, scales={})
    for ns in (0.5, 1.0, 2.0):
        ma = R.get((a, "S4", 0.3), {}) if ns == 1.0 else NA.get(a, {}).get(ns, {})
        mb = R.get((b, "S4", 0.3), {}) if ns == 1.0 else NA.get(b, {}).get(ns, {})
        if ma and mb:
            ent["scales"][str(ns)] = dict(rms=paired({k: v["rms_true_mrad"] for k, v in ma.items()}, {k: v["rms_true_mrad"] for k, v in mb.items()}),
                                          noise_torque=paired({k: pooled(v["noise"]["n_tau_sd_axis_mNm"]) for k, v in ma.items()},
                                                              {k: pooled(v["noise"]["n_tau_sd_axis_mNm"]) for k, v in mb.items()}))
    NAP.append(ent)
res["noise_amplitude_pairs"] = NAP


def focused(study, base_key):
    rows = defaultdict(lambda: defaultdict(dict))
    nfail = defaultdict(lambda: defaultdict(int))
    for r in load(study):
        if not r["ok"]:
            FAILS.setdefault(study, []).append(dict(id=r["id"], failed=r.get("failed")))
            nfail[r["design"]][base_key(r)] += 1
            rows[r["design"]][base_key(r)]                    # keep the variant visible even if every run failed
            continue
        rows[r["design"]][base_key(r)].setdefault(r["e0"], {})[r["phase_index"]] = r["metrics"]
    return rows, nfail


H5 = P["studies"]["r1_3"]["phase_indices"]

def var_label(r):
    """readable variant label for r1_3 / r2_1 (no '|' characters)"""
    ovr = r.get("overrides") or {}
    parts = [{"kp_pos": "kp", "kd_pos": "kd", "eta_att": "η"}[k] + f" = {v:g}" for k, v in sorted(ovr.items())]
    if r.get("dist_scale", 1.0) != 1.0:
        parts.append(f"disturbance ×{r['dist_scale']:g}")
    return ", ".join(parts) or "nominal"


R23 = {v["id"]: v for v in P["studies"]["r2_3"]["variants"]}



def summarise(rows_nfail, base_did_of):
    rows, nfail = rows_nfail
    out = {}
    for did, vars_ in rows.items():
        bd = base_did_of(did)
        base = {e0: {k: R[(bd, "S1", e0)][k] for k in H5 if k in R.get((bd, "S1", e0), {})} for e0 in (0.1, 0.3, 0.5)}
        o = {}
        for vk, by in vars_.items():
            e = {}
            for e0 in (0.1, 0.3, 0.5):
                m, b = by.get(e0, {}), base[e0]
                ks = sorted(set(m) & set(b))
                if not ks:
                    continue
                e[str(e0)] = dict(n=len(ks), settle_censored=int(sum(not math.isfinite(m[k]["settle_true_s"]) for k in ks)),
                                  peak_rel=float(np.mean([m[k]["peak_mNm"] / b[k]["peak_mNm"] - 1 for k in ks])),
                                  settle_max=float(max(m[k]["settle_true_s"] for k in ks)), settle_max_base=float(max(b[k]["settle_true_s"] for k in ks)))
                if e0 == 0.3:
                    e[str(e0)]["rms_rel"] = float(np.mean([m[k]["rms_true_mrad"] / b[k]["rms_true_mrad"] - 1 for k in ks]))
                    e[str(e0)]["rms_mean"] = float(np.mean([m[k]["rms_true_mrad"] for k in ks]))
                    e[str(e0)]["outside_layer"] = float(np.mean([m[k]["layer"]["outside_steady"] for k in ks]))
                    cert = [m[k].get("reaching_residual", {}).get("certificate") for k in ks]
                    cert = [c for c in cert if c]
                    if cert:
                        e[str(e0)]["post_entry_margin_min"] = float(min(min(a["post_min"] for a in c.values() if a["post_min"] is not None) for c in cert))
            e["n_failed"] = int(nfail[did][vk])
            o[vk] = e
        out[did] = o
    return out


res["r1_3"] = summarise(focused("r1_3", var_label), lambda d: d)
res["r2_1"] = summarise(focused("r2_1", var_label), lambda d: d)
r23rows, r23fail = focused("r2_3", lambda r: r["design"])
r23b, r23f = defaultdict(dict), defaultdict(lambda: defaultdict(int))     # regroup by base design, variant = "parameter xfactor"
for vid, by in r23rows.items():
    v = R23[vid]
    lab = f"{v['parameter']} ×{v['factor']:g}"
    r23b[v["base"]][lab] = by[vid]
    r23f[v["base"]][lab] = r23fail[vid][vid]
res["r2_3"] = summarise((r23b, r23f), lambda d: d)


def inadm_reason(v):
    p = v["params"]
    why = []
    if not p["alpha"] > p["beta"] / 8:
        why.append(f"monotonicity alpha > beta/8 violated (alpha = {p['alpha']:.4g}, beta/8 = {p['beta'] / 8:.4g})")
    if not v["mu"] < 1.0 - 1e-12:
        why.append(f"well-posedness mu = beta*sqrt(a)/4 < 1 violated (mu = {v['mu']:.4g})")
    return "; ".join(why) or "other (see protocol flags)"


res["r2_3_inadmissible"] = [dict(id=v["id"], base=v["base"], variant=f"{v['parameter']} ×{v['factor']:g}", mu=v["mu"], reason=inadm_reason(v),
                                 flags=v["flags"]) for v in R23.values() if not v["admissible"]]
res["r2_3_flags"] = {f"{v['base']}: {v['parameter']} ×{v['factor']:g}": v["flags"] for v in R23.values() if v["flags"] and v["admissible"]}
res["r2_3_variant_certificate"] = {f"{v['base']}: {v['parameter']} ×{v['factor']:g}": (v["certificate"] or {}).get("euler_certified_equal_angle_tilt_up_to_rad")
                                   for v in R23.values() if v["admissible"]}
res["focused_failures"] = FAILS
# analytical R2-1 condition: eta needed for the scaled true bound, per design mu
eul = {0.0: (1.8,), 0.1: (1.855,), 0.2: (1.9399,), 0.3: (2.0553,), 0.5: (2.3846,)}


def mu_for(did):
    fam = D[did]["family"]
    if fam == "NTSM":
        return None                                           # input coefficient unbounded: the theorem gives no condition
    if fam.startswith("PSEC"):
        return D[did]["certificate"]["mu"]
    return 0.0                                                # Linear and the ideal TSM law: lambda == 1


res["r2_1_analytical"] = {did: ({f"dist x{s}": {f"tilt {t}": dict(eta_needed=(1 + mu_for(did)) * s * v[0], eta_3p5_ok=3.5 > (1 + mu_for(did)) * s * v[0])
                                                for t, v in eul.items()} for s in (1.0, 1.25, 1.5)} if mu_for(did) is not None else None)
                          for did in P["representative_designs"] + ["ref:PSEC"]}


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        o = float(o)
        return "inf" if o == math.inf else ("-inf" if o == -math.inf else (None if math.isnan(o) else o))
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


Path(sys.argv[3]).write_text(json.dumps(clean(res), indent=1, allow_nan=False) + "\n")
print("main runs", len(main), "failures", len(fails), "| designs summarised", len(PER), "| pairs", len(PAIRS))
