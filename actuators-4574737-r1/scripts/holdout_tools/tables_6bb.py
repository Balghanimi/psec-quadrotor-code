"""Markdown tables for the Step 6B-b report from analysis_6bb.json + the frozen protocol (no hand-copied numbers).

usage: python tables_6bb.py <holdout_protocol.json> <analysis.json> <integrity.json|-> <tables.md>
Units: RMS in mrad (true attitude error, steady window [10, 15) s); torque in mN·m (commanded, not realised); time in s;
reaching residual in rad/s². "> 3 s" = settle right-censored at the end of the 3 s transient window (not divergence).
‡ = fails the frozen holdout settle filter (S1, settle <= 3.0 s for every e0 and phase).
"""
import json
import sys
from pathlib import Path

P = json.loads(Path(sys.argv[1]).read_text())
A = json.loads(Path(sys.argv[2]).read_text())
I = json.loads(Path(sys.argv[3]).read_text()) if sys.argv[3] != "-" else None
E0S = ("0.1", "0.2", "0.3", "0.5")
PN = {"Linear": ("c",), "PSEC_R": ("α", "β", "log10γ", "μ"), "PSEC_U": ("α", "β", "log10γ", "μ"), "TSM": ("log10β", "r"), "NTSM": ("log10β", "q/p")}
LBL = {"Linear": "Linear", "PSEC_R": "PSEC-R", "PSEC_U": "PSEC-U", "TSM": "modified TSM", "NTSM": "NTSM (ref.)", "PSEC_ref": "PSEC (published)"}
W = []
w = W.append
D = A["designs"]


def num(v):
    return v if isinstance(v, (int, float)) else (float("inf") if v == "inf" else None)


def f1(v, n=1):
    v = num(v)
    return "—" if v is None else ("> 3 s" if v == float("inf") else f"{v:.{n}f}")


def g3(v):
    v = num(v)
    return "—" if v is None else f"{v:.3g}"


def pm(s, n=3):
    return "—" if not s else f"{s['mean']:.{n}g} ± {s['sd']:.2g}"


def pk(s):
    return "—" if not s else f"{s['mean']:.1f} / {s['max']:.1f}"


def tag(did):
    return f"{did} ‡" if did in D and not D[did].get("holdout_feasible_S1_3s", True) else did


def pct(x):
    return f"{100 * x:+.2f} %" if abs(x) < 0.001 else f"{100 * x:+.1f} %"


def worst_settle(did, sc):
    v = D[did]["settle_filter"][sc]["worst_settle_s"]
    c = D[did]["settle_censored_runs"][sc]
    return f"> 3 s ({c} run{'s' if c != 1 else ''})" if v == "inf" else f1(v, 2)


w("Units: RMS mrad (true attitude error on [10, 15) s, e0 = 0.3 runs); torque mN·m (commanded, not realised); time s. "
  "‡ = fails the frozen holdout settle filter (S1, ≤ 3.0 s for every e0 and phase). \"> 3 s\" = settle right-censored at the end of the "
  "3 s transient window. Holdout = 20 phases (S4: 20 phase-seed pairs, seeds 200–219).\n")
w("### H1. Designs: 37 validated, 4 published references, 1 diagnostic — full parameter vectors and certificate status\n")
w("| Design | Family / role | Parameters (search space) | Physical parameters | μ | Euler-system certificate up to equal-angle tilt (rad) |")
w("|---|---|---|---|---|---|")
for d in P["designs"]:
    fam = d["family"]
    if d.get("x"):
        par = ", ".join(f"{n}={v:.6g}" for n, v in zip(PN[fam], d["x"]))
        if fam.startswith("PSEC"):
            x = d["x"]; phys = f"α={x[0]:.6g}, β={x[1]:.6g}, γ={10 ** x[2]:.6g}, a={(4 * x[3] / x[1]) ** 2:.6g}"
        elif fam == "TSM":
            phys = f"β={10 ** d['x'][0]:.6g}, r={d['x'][1]:.6g} (dσ/de cap 24)"
        elif fam == "NTSM":
            phys = f"β={10 ** d['x'][0]:.6g}, q/p={d['x'][1]:.6g} (λ floor 1/24)"
        else:
            phys = f"c={d['x'][0]:g}"
    else:
        par = "published"; phys = ", ".join(f"{k}={v:.6g}" for k, v in d["params"].items())
    c = d.get("certificate")
    w(f"| {d['id']} | {LBL.get(fam, fam)} / {d['role']} | {par} | {phys} | {f1(c['mu'], 3) if c else '—'} | "
      f"{(c['euler_certified_equal_angle_tilt_up_to_rad'] if c else 'n/a')} |")
w("")

w("### H2. Holdout results, S1 nominal: RMS mean ± sd; peak commanded torque mean / worst (mN·m) per e0; worst settle over all e0\n")
w("| Design | RMS (mrad) | Peak e0 0.1 | Peak e0 0.2 | Peak e0 0.3 | Peak e0 0.5 | Worst settle (s) | Fraction of phases with peak at t = 0 (e0 0.1) |")
w("|---|---|---|---|---|---|---|---|")
for did, o in D.items():
    s = o["scen"]["S1"]
    w(f"| {tag(did)} | {pm(s.get('rms'))} | " + " | ".join(pk(s[e]['peak']) for e in E0S) +
      f" | {worst_settle(did, 'S1')} | {f1(s['0.1']['peak_at_t0_fraction'], 2)} |")
w("")
for sc, title in (("S2", "S2 +30 % inertia (controller nominal)"), ("S4", "S4 measurement noise (paired seeds 200–219)")):
    w(f"### H3-{sc}. Holdout results, {title}; peak mean / worst (mN·m)\n")
    extra = (" | Noise-induced torque sd (mN·m) | Outside layer (measured σ) | Sign flips / s (measured σ) | HF50 (mN·m)" if sc == "S4" else "")
    w("| Design | RMS (mrad) | Peak e0 0.1 | Peak e0 0.2 | Peak e0 0.3 | Peak e0 0.5 | Worst settle (s)" + extra + " |")
    w("|---|---|---|---|---|---|---|" + ("---|---|---|---|" if sc == "S4" else ""))
    for did, o in D.items():
        s = o["scen"][sc]
        ex = (f" | {pm(s.get('noise_torque_sd'))} | {pm(s.get('outside_layer'), 2)} | {pm(s.get('sign_flips_per_s'))} | {pm(s.get('hp50'))}"
              if sc == "S4" else "")
        w(f"| {tag(did)} | {pm(s.get('rms'))} | " + " | ".join(pk(s[e]['peak']) for e in E0S) + f" | {worst_settle(did, sc)}{ex} |")
    w("")

w("### H4. Matched-level comparison on the holdout (frozen model-selection map, e0 = 0.3 selections; S1 / S2 / S4)\n")
w("Cells: holdout peak at e0 = 0.3, mean / worst (mN·m); RMS mean (mrad). ✓ / ✗ = the design still attains its level on the holdout "
  "(S1 mean RMS ≤ level; or S1 mean peak ≤ holdout peak of the anchor constant slope c = 8 / 14 / 24). ‡ = fails the holdout settle filter.\n")
MT = A["matched_tables_frozen_map"]
groups = ["Linear[U]", "Linear[R]", "PSEC_R[R]", "PSEC_U[U]", "TSM[U]", "NTSM[U]"]
w("| Level | Scen | " + " | ".join(groups) + " |")
w("|---|---|" + "---|" * len(groups))
for key in [k for k in MT if k.startswith("e0=0.3|")]:
    for sc in ("S1", "S2", "S4"):
        cells = []
        for g in groups:
            r = MT[key].get(g)
            if not r:
                cells.append("")
            elif r.get("status") != "validated":
                cells.append("unattainable" if r["status"].startswith("unatt") else "not carried")
            else:
                v = r[sc]
                att = ""
                if sc == "S1" and r.get("holdout_attains_level_S1") is not None:
                    att = " ✓" if r["holdout_attains_level_S1"] else " ✗"
                fz = " ‡" if (sc == "S1" and not r.get("holdout_feasible_S1_3s", True)) else ""
                cells.append(f"{f1(v['peak_mean'])} / {f1(v['peak_worst'])}; {g3(v['rms_mean'])}{att}{fz}")
        w(f"| {key.split('|')[1]} | {sc} | " + " | ".join(cells) + " |")
w("")

w("### H5. Paired holdout comparisons at frozen matched levels\n")
w("Cell: relative mean difference rel = mean(a − b) / mean(b) over the 20 phase(-seed) pairs, e0 = 0.3 unless stated; "
  "[count of pairs in which a is lower]. ‡ = a or b fails the holdout settle filter.\n")
QS = [("S1|rms", "S1 RMS"), ("S1|peak|e0=0.1", "S1 peak 0.1"), ("S1|peak|e0=0.3", "S1 peak 0.3"), ("S1|peak|e0=0.5", "S1 peak 0.5"),
      ("S2|rms", "S2 RMS"), ("S4|rms", "S4 RMS"), ("S4|noise_torque", "S4 noise-induced torque sd")]
w("| a − b | Level | " + " | ".join(q[1] for q in QS) + " |")
w("|---|---|" + "---|" * len(QS))
ci0 = []
for p_ in A["paired_comparisons"]:
    cells = []
    for q, lab in QS:
        c = p_["comparisons"].get(q)
        cells.append("—" if not c else f"{pct(c['rel_mean_diff'])} [{c['a_lower_count']}/{c['n']}]")
        if c and c["ci95"][0] <= 0 <= c["ci95"][1]:
            ci0.append(f"{p_['a']} − {p_['b']} ({lab})")
    fz = " ‡" if p_.get("infeasible") else ""
    w(f"| {p_['a']} − {p_['b']}{fz} | {p_['level'].replace('e0=0.3|', '')} | " + " | ".join(cells) + " |")
w("\nStatistics: paired t-intervals (n = 20, t = 2.093) are in analysis_6bb.json. In S1 and S2 the per-phase differences are (near) "
  "constant because the steady-state RMS and the t = 0 peak are phase-invariant; those intervals are degenerate and the sign counts "
  "reflect phase invariance, not 20 independent confirmations (e.g. a −0.02 % RMS difference is \"significant\"). Only S4 "
  "(new noise seeds) carries sampling variability. Displayed differences whose interval includes zero: "
  + ("; ".join(ci0) if ci0 else "none") + ".\n")

w("### H6. Settle filter on the holdout: validated designs failing each threshold (worst over all e0 and all 20 phases)\n")
w("| Family | Scenario | Validated designs | > 3.0 s | > 2.0 s | > 1.5 s |")
w("|---|---|---|---|---|---|")
for fam, v in A["settle_filter_by_family"].items():
    for sc, c in v.items():
        w(f"| {LBL.get(fam, fam)} | {sc} | {c['n']} | {c.get('fail_3.0', 0)} | {c.get('fail_2.0', 0)} | {c.get('fail_1.5', 0)} |")
w("\nPublished references (pass ✓ / fail ✗ at 3.0 / 2.0 / 1.5 s, S1; S2; S4): " + "; ".join(
    f"{did}: " + ", ".join("".join("✓" if v[sc][f'pass_{t}'] else "✗" for t in (3.0, 2.0, 1.5)) for sc in ("S1", "S2", "S4"))
    for did, v in A["settle_filter_references"].items()) + ".")
w(f"Holdout-infeasible validated designs (primary rule): {', '.join(A['holdout_infeasible_validated']) or 'none'}.\n")

w("### H7. Reaching-law residual and certificate margins (S1, e0 = 0.3 full runs, 20 phases; conditional on the assumed bound D)\n")
w("Transient-only runs (e0 = 0.1, 0.2, 0.5) have no residual or margin; for e0 = 0.5 see the certificate coverage in H16. "
  "Linear and the ideal TSM law have λ ≡ 1 (margins computed with μ = 0); NTSM has no reaching condition (unbounded input coefficient).\n")
w("| Design | μ | Certified tilt (rad) | Residual p99 steady / transient (rad/s²) | Pre-entry margin min | Post-entry margin min | Max post-entry negative fraction | Cap/floor active (steady) |")
w("|---|---|---|---|---|---|---|---|")
for did, o in D.items():
    s = o["scen"]["S1"]
    c = o.get("certificate")
    m = s.get("certificate_margins")
    mu = f1(c["mu"], 3) if c else ("0 (λ ≡ 1)" if o["family"] in ("Linear", "TSM") else "none")
    w(f"| {tag(did)} | {mu} | {c['euler_certified_equal_angle_tilt_up_to_rad'] if c else 'n/a'} | "
      f"{g3(s['residual_p99_steady']['mean']) if s.get('residual_p99_steady') else '—'} / {g3(s['residual_p99_transient']['mean']) if s.get('residual_p99_transient') else '—'} | "
      f"{f1(m['pre_entry_min'], 3) if m else '—'} | {f1(m['post_entry_min'], 3) if m else '—'} | {f1(m['max_post_negative_fraction'], 3) if m else '—'} | "
      f"{f1(s['cap_floor_active_steady']['mean'], 3) if s.get('cap_floor_active_steady') else '—'} |")
w("")

w("### H8. Holdout versus model selection (S1 means; generalisation of the selected designs)\n")
w("| Design | RMS holdout / MS − 1 | Peak holdout / MS − 1 (e0 0.1 / 0.2 / 0.3 / 0.5) |")
w("|---|---|---|")
for did, o in D.items():
    g = o.get("holdout_vs_ms")
    if g:
        w(f"| {tag(did)} | {100 * g['rms_rel']:+.3f} % | " + " / ".join(f"{100 * g['peak_rel'][e]:+.2f} %" if g['peak_rel'][e] is not None else "—" for e in E0S) + " |")
w("")

w("### H9. Sampling sensitivity (representative designs, holdout phases k = 0, 4, 8, 12, 16; e0 = 0.3; plant step 0.125 ms)\n")
w("Means over the phases present at every Ts of the group (n shown). Per-sample σ: 1 mrad / 5 mrad/s per sample at every Ts; "
  "fixed PSD: σ·√(0.5 ms / Ts). D1 flag: S1 HF50 > 0.1 mN·m and > 10× its value at 0.125 ms (sampled-data artefact).\n")
w("| Design | Quantity | n | Ts 0.125 ms | 0.25 ms | 0.5 ms | 1 ms | D1 flag |")
w("|---|---|---|---|---|---|---|---|")
for did, v in A["sampling"].items():
    for lab, sc, nm, f in (("S1 RMS (mrad)", "S1", "per_sample", "rms"), ("S1 HF50 (mN·m)", "S1", "per_sample", "hp50"),
                           ("S1 peak e0 0.3 (mN·m)", "S1", "per_sample", "peak"),
                           ("S4 RMS (mrad), per-sample σ", "S4", "per_sample", "rms"), ("S4 RMS (mrad), fixed PSD", "S4", "fixed_psd", "rms"),
                           ("S4 noise-induced torque sd (mN·m), per-sample σ", "S4", "per_sample", "noise_sd"),
                           ("S4 noise-induced torque sd (mN·m), fixed PSD", "S4", "fixed_psd", "noise_sd")):
        cells, ns = [], set()
        for Ts in ("0.000125", "0.00025", "0.0005", "0.001"):
            k = f"{sc}|{nm}|Ts={float(Ts)}"
            if nm == "fixed_psd" and Ts == "0.0005":
                k = f"{sc}|per_sample|Ts={float(Ts)}"
            cells.append(g3(v[k][f]) if v.get(k) else "—")
            if v.get(k):
                ns.add(v[k]["n"])
        w(f"| {did} | {lab} | {'/'.join(map(str, sorted(ns))) or '—'} | " + " | ".join(cells) +
          f" | {v.get('D1_sampled_data_flag', '—') if lab.startswith('S1 HF50') else ''} |")
w("")

w("### H10. Measurement-noise amplitude (S4, per-sample σ scaled; 20 paired holdout phase-seed pairs; e0 = 0.3)\n")
w("| Design | Scale | n | RMS (mrad) | Noise-induced torque sd (mN·m) | Outside layer (measured σ) | HF50 (mN·m) | Sign flips / s |")
w("|---|---|---|---|---|---|---|---|")
for did, v in A["noise_amplitude"].items():
    for ns in ("0.5", "1.0", "2.0"):
        r = v.get(ns)
        if r and r.get("rms"):
            w(f"| {did} | ×{ns} | {r['rms']['n']} | {pm(r['rms'])} | {pm(r['noise_sd'])} | {pm(r['outside'], 2)} | {pm(r['hp50'])} | {pm(r['sign_flips'])} |")
w("")
w("Paired differences per noise scale (a − b, rel = mean(a − b)/mean(b) over the 20 phase-seed pairs; [pairs with a lower]):\n")
w("| a − b | Scale | S4 RMS | Noise-induced torque sd |")
w("|---|---|---|---|")
for e in A.get("noise_amplitude_pairs", []):
    for ns, c in e["scales"].items():
        w(f"| {e['a']} − {tag(e['b'])} | ×{ns} | {pct(c['rms']['rel_mean_diff'])} [{c['rms']['a_lower_count']}/{c['rms']['n']}] | "
          f"{pct(c['noise_torque']['rel_mean_diff'])} [{c['noise_torque']['a_lower_count']}/{c['noise_torque']['n']}] |")
w("")


def focused_table(name, title, dkey, margin_ok=lambda vk: True):
    w(f"### {name}. {title}\n")
    w("Changes are paired (same phases) against the nominal main-study run of the same design: mean over phases of (variant / nominal − 1). "
      "n = phases at e0 = 0.3; failed runs are counted, never dropped silently.\n")
    w("| Design | Variant | n (e0 0.3) | Failed runs | RMS change (e0 0.3) | RMS (mrad) | Peak change e0 0.1 / 0.3 / 0.5 | Worst settle (s) [nominal] | Outside layer | Post-entry margin min |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for did, vs in A[dkey].items():
        for vk, e in vs.items():
            nf = e.get("n_failed", 0)
            if "0.3" not in e:
                w(f"| {did} | {vk} | 0 | {nf} | no successful run | | | | | |")
                continue
            pk_ = " / ".join(pct(e[x]["peak_rel"]) if x in e else "—" for x in ("0.1", "0.3", "0.5"))
            sts = [num(e[x]["settle_max"]) for x in ("0.1", "0.3", "0.5") if x in e]
            sbs = [num(e[x]["settle_max_base"]) for x in ("0.1", "0.3", "0.5") if x in e]
            cen = sum(e[x].get("settle_censored", 0) for x in ("0.1", "0.3", "0.5") if x in e)
            st = f1(max(sts), 2) + (f" ({cen} censored)" if cen else "")
            mg = f1(e["0.3"].get("post_entry_margin_min"), 3) if margin_ok(vk) else "n/a (assumes nominal D; see H14)"
            w(f"| {did} | {vk} | {e['0.3']['n']} | {nf} | {pct(e['0.3']['rms_rel'])} | {g3(e['0.3']['rms_mean'])} | {pk_} | {st} [{f1(max(sbs), 2)}] | "
              f"{f1(e['0.3'].get('outside_layer'), 3)} | {mg} |")
    w("")


focused_table("H11", "R2-3 PSEC parameter sensitivity (one-at-a-time, predeclared; S1; 5 holdout phases)", "r2_3")
w("Inadmissible perturbations (recorded in the protocol, not simulated): " + "; ".join(
    f"{v['base']}: {v['variant']} — {v['reason']}" for v in A["r2_3_inadmissible"]) + ".\n")
w("Admissible but outside the search restriction (simulated): " + ("; ".join(f"{k} ({', '.join(v)})" for k, v in A["r2_3_flags"].items()) or "none") + ".\n")
w("Certificate of each simulated variant (equal-angle tilt up to, rad): " + "; ".join(f"{k}: {v}" for k, v in A["r2_3_variant_certificate"].items()) + ".\n")
focused_table("H12", "R1-3 outer-loop PD gains (one-at-a-time, kp 4 / 9, kd 3 / 5 vs nominal 6 / 4; S1; 5 holdout phases)", "r1_3")
focused_table("H13", "R2-1 disturbance-bound and switching-gain sensitivity (disturbance ×1.25 / ×1.5 at η = 3.5; η = 2.5 / 5.0; S1; 5 holdout phases)",
              "r2_1", margin_ok=lambda vk: "disturbance" not in vk)
w("### H14. R2-1 analytical reaching condition with a misestimated bound: η needed = (1 + μ)·s·D̃(tilt), roll axis; ✓ = η = 3.5 suffices\n")
w("| Design | Disturbance scale s | tilt 0 | 0.1 | 0.2 | 0.3 | 0.5 |")
w("|---|---|---|---|---|---|---|")
for did, v in A["r2_1_analytical"].items():
    if v is None:
        w(f"| {did} | — | n/a (NTSM: input coefficient unbounded, no reaching condition) | | | | |")
        continue
    for s, row in v.items():
        w(f"| {did} | {s} | " + " | ".join(f"{row[t]['eta_needed']:.2f} {'✓' if row[t]['eta_3p5_ok'] else '✗'}"
                                       for t in ("tilt 0.0", "tilt 0.1", "tilt 0.2", "tilt 0.3", "tilt 0.5")) + " |")
w("")
if A.get("focused_failures"):
    w("Failed focused-study runs: " + "; ".join(f"{st}: {len(v)}" for st, v in A["focused_failures"].items()) + " (ids in analysis_6bb.json).\n")
if I:
    w("### H15. Archive integrity and computational cost\n")
    w("| Study | Specs | Archived | Unique | Missing | Unexpected | Failed | Worker CPU (h) | Worker wall (h) |")
    w("|---|---|---|---|---|---|---|---|---|")
    for st in ("main", "sampling", "noise_amp", "r2_3", "r1_3", "r2_1"):
        r = I[st]
        w(f"| {st} | {r['specs']} | {r['archived']} | {r['unique']} | {r['missing']} | {r['unexpected']} | {r['failed']} | {r['worker_cpu_h']:.2f} | {r['worker_wall_h']:.2f} |")
    w(f"\nReplay: {I['replay']['identical']}/{I['replay']['n']} re-simulated runs identical (timing excluded). All complete: {I['all_complete']}.\n")
Path(sys.argv[4]).write_text("\n".join(W) + "\n")
print("tables written", sys.argv[4])
