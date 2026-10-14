"""Claims registry: every numerical claim proposed for the revised manuscript, recomputed from frozen evidence.

usage: python verify_claims.py <frozen_v6bb_dir> <frozen_v6ba_dir> <out_dir>
Each claim has an id, the stated value as it should appear in the manuscript (rounded), the exact source, and a
recomputation from analysis_6bb.json / bounds / linfront / the raw holdout archive (main.jsonl). A claim PASSES when the
recomputed value rounds to the stated value (tolerance = half a unit in the last stated digit unless given).
Outputs: claims_registry.csv (all claims with recomputed values and status) and claims_verification.txt.
Evidence classes: H = prospective holdout, MS = 6B-a model selection (frozen), A = analytic.
"""
import csv
import json
import math
import sys
from pathlib import Path

V6BB, V6BA, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
A = json.loads((V6BB / "final/analysis_6bb.json").read_text())
LF = json.loads((V6BB / "final/linfront_6bb.json").read_text())["results"]
BND = json.loads((V6BB / "final/bounds_6bb.json").read_text())
I = json.loads((V6BB / "final/integrity_6bb.json").read_text())
P = json.loads((V6BB / "protocol/holdout_protocol_6Bb_v1.0.json").read_text())
LIN = json.loads((V6BA / "out/ms/Linear/ms_summary.json").read_text())
RAW = [json.loads(l) for l in (V6BB / "out/main.jsonl").read_text().splitlines() if l.strip()]
D = A["designs"]
PC = {(p["a"], p["b"], p["level"]): p["comparisons"] for p in A["paired_comparisons"]}
PCab = {}
for p in A["paired_comparisons"]:
    PCab.setdefault((p["a"], p["b"]), p["comparisons"])
NAP = {(e["a"], e["b"]): e["scales"] for e in A["noise_amplitude_pairs"]}

PUB, C24, C14, C8, C54 = "ref:PSEC", "Linear:grid:44", "Linear:grid:24", "Linear:grid:12", "Linear:grid:80"
U1056, R1189, U847, TSMT, NTSMT = "PSEC_U:s11:1056", "PSEC_R:s11:1189", "PSEC_U:s11:847", "ref:TSM tuned [cap]", "ref:NTSM tuned [floor]"


def pk(did, sc, e0, k="mean"):
    return D[did]["scen"][sc][e0]["peak"][k]


def rms(did, sc):
    return D[did]["scen"][sc]["rms"]["mean"]


def rel(a, b, q):
    return 100 * PCab[(a, b)][q]["rel_mean_diff"]


def cnt(a, b, q):
    return PCab[(a, b)][q]["a_lower_count"]


def lam_range(did, sc):
    lr = [r["metrics"]["lam_used_range"] for r in RAW if r["design"] == did and r["scen"] == sc and r["e0"] == 0.3 and r["ok"]]
    return min(x[0] for x in lr), max(x[1] for x in lr), len(lr)


def dominating_c(e0="0.1"):
    p0, r0 = pk(PUB, "S1", e0), rms(PUB, "S1")
    cs = sorted(r["x"][0] for r in LIN["ms_records"].values() if r["peak_ms_mean_mNm"][e0] < p0 and r["rms_ms_mrad"] < r0)
    return cs


C = []   # (id, manuscript_location_hint, statement, stated_value, unit, digits, compute, source, evidence_class)


def add(cid, loc, statement, stated, unit, digits, fn, source, ev="H"):
    C.append(dict(id=cid, location=loc, statement=statement, stated=stated, unit=unit, digits=digits, fn=fn, source=source, evidence_class=ev))


AJ = "final/analysis_6bb.json"
# --- integrity and protocol -----------------------------------------------------------------------------------------
add("INT-1", "§6 protocol", "holdout runs archived (all studies)", 12710, "runs", 0, lambda: sum(I[s]["archived"] for s in ("main", "sampling", "noise_amp", "r2_3", "r1_3", "r2_1")), "final/integrity_6bb.json")
add("INT-2", "§6 protocol", "failed holdout runs", 0, "runs", 0, lambda: sum(I[s]["failed"] for s in ("main", "sampling", "noise_amp", "r2_3", "r1_3", "r2_1")), "final/integrity_6bb.json")
add("INT-3", "§6 protocol", "replayed runs identical", 25, "runs", 0, lambda: I["replay"]["identical"], "final/integrity_6bb.json")
add("INT-4", "§6 protocol", "main holdout runs", 10080, "runs", 0, lambda: I["main"]["archived"], "final/integrity_6bb.json")
add("PROT-1", "§6 protocol", "holdout phases", 20, "phases", 0, lambda: len(P["holdout"]["phases_rad"]), "protocol/holdout_protocol_6Bb_v1.0.json")
add("PROT-2", "§6 protocol", "first holdout phase (deg)", 6, "deg", 0, lambda: P["holdout"]["phases_deg"][0], "protocol")
add("PROT-3", "§6 protocol", "last holdout phase (deg)", 354, "deg", 0, lambda: P["holdout"]["phases_deg"][-1], "protocol")
# --- published PSEC vs c = 24 (submitted matched-accuracy claim) ------------------------------------------------------
add("PUB-1", "abstract/§6/§7", "published PSEC S1 RMS", 0.617, "mrad", 3, lambda: rms(PUB, "S1"), AJ + " designs.ref:PSEC.scen.S1.rms.mean")
add("PUB-2", "abstract/§6/§7", "c = 24 S1 RMS", 0.617, "mrad", 3, lambda: rms(C24, "S1"), AJ)
add("PUB-3", "§6", "published PSEC − c = 24 S1 RMS (rel, %)", -0.02, "%", 2, lambda: rel(PUB, C24, "S1|rms"), AJ + " paired_comparisons")
add("PUB-4", "abstract/§6/§7", "published PSEC peak e0 = 0.3", 211.3, "mN·m", 1, lambda: pk(PUB, "S1", "0.3"), AJ)
add("PUB-5", "abstract/§6/§7", "c = 24 peak e0 = 0.3", 437.2, "mN·m", 1, lambda: pk(C24, "S1", "0.3"), AJ)
add("PUB-6", "abstract/§6/§7", "published PSEC − c = 24 peak e0 = 0.3 (%)", -51.7, "%", 1, lambda: rel(PUB, C24, "S1|peak|e0=0.3"), AJ)
for e0, v in (("0.1", 32.6), ("0.2", -41.6), ("0.5", -57.3)):
    add(f"PUB-7-{e0}", "§6 upset sweep", f"published PSEC − c = 24 peak e0 = {e0} (%)", v, "%", 1, lambda e0=e0: rel(PUB, C24, f"S1|peak|e0={e0}"), AJ)
for e0, v in (("0.1", 194.2), ("0.2", 169.2), ("0.5", 300.2)):
    add(f"PUB-8-{e0}", "§6 upset sweep", f"published PSEC peak e0 = {e0}", v, "mN·m", 1, lambda e0=e0: pk(PUB, "S1", e0), AJ)
for e0, v in (("0.1", 146.4), ("0.2", 289.9), ("0.5", 702.4)):
    add(f"C24-PK-{e0}", "§6 upset sweep", f"c = 24 peak e0 = {e0}", v, "mN·m", 1, lambda e0=e0: pk(C24, "S1", e0), AJ)
add("PUB-9", "§6", "phases with published PSEC peak > c = 24 at e0 = 0.1", 20, "of 20", 0, lambda: 20 - cnt(PUB, C24, "S1|peak|e0=0.1"), AJ)
add("PUB-10", "§6 S2", "published PSEC S2 RMS", 0.817, "mrad", 3, lambda: rms(PUB, "S2"), AJ)
add("PUB-11", "§6 S2", "c = 24 S2 RMS", 0.817, "mrad", 3, lambda: rms(C24, "S2"), AJ)
add("PUB-12", "§6 S2", "published PSEC − c = 24 peak e0 = 0.3, S2 (%)", -51.7, "%", 1, lambda: rel(PUB, C24, "S2|peak|e0=0.3"), AJ)
add("PUB-13", "§6 S4", "published PSEC S4 RMS", 0.688, "mrad", 3, lambda: rms(PUB, "S4"), AJ)
add("PUB-14", "§6 S4", "c = 24 S4 RMS", 0.690, "mrad", 3, lambda: rms(C24, "S4"), AJ)
add("PUB-15", "§6 S4", "published PSEC − c = 24 peak e0 = 0.3, S4 (%)", -51.6, "%", 1, lambda: rel(PUB, C24, "S4|peak|e0=0.3"), AJ)
add("PUB-16", "§6 S4", "published PSEC − c = 24 peak e0 = 0.1, S4 (%)", 33.7, "%", 1, lambda: rel(PUB, C24, "S4|peak|e0=0.1"), AJ)
add("PUB-17", "§6 S4", "published PSEC − c = 24 noise-induced torque sd (%)", 0.1, "%", 1, lambda: rel(PUB, C24, "S4|noise_torque"), AJ)
add("PUB-18", "§6 S4", "published PSEC noise-induced torque sd", 12.3, "mN·m", 1, lambda: D[PUB]["scen"]["S4"]["noise_torque_sd"]["mean"], AJ)
add("PUB-19", "§6 S4", "c = 24 noise-induced torque sd", 12.3, "mN·m", 1, lambda: D[C24]["scen"]["S4"]["noise_torque_sd"]["mean"], AJ)
add("PUB-20", "§6 S4", "published PSEC − c = 14 noise-induced torque sd (%)", 50.1, "%", 1, lambda: rel(PUB, C14, "S4|noise_torque"), AJ)
add("PUB-21", "§6", "published PSEC − c = 14 S1 RMS (%)", -32.2, "%", 1, lambda: rel(PUB, C14, "S1|rms"), AJ)
for e0, v in (("0.1", 96.5), ("0.2", -10.5), ("0.3", -24.7), ("0.5", -32.2)):
    add(f"PUB-22-{e0}", "§6", f"published PSEC − c = 14 peak e0 = {e0} (%)", v, "%", 1, lambda e0=e0: rel(PUB, C14, f"S1|peak|e0={e0}"), AJ)
add("PUB-23", "§6", "published PSEC worst S1 settle (s)", 0.59, "s", 2, lambda: D[PUB]["settle_filter"]["S1"]["worst_settle_s"], AJ)
add("PUB-24", "§6 λ-range (§6.3 of manuscript)", "published PSEC λ min along S1 e0 = 0.3 trajectories (20 phases)", 0.876, "-", 3, lambda: lam_range(PUB, "S1")[0], "out/main.jsonl metrics.lam_used_range")
add("PUB-25", "§6 λ-range", "published PSEC λ max along S1 e0 = 0.3 trajectories (20 phases)", 1.525, "-", 3, lambda: lam_range(PUB, "S1")[1], "out/main.jsonl metrics.lam_used_range")
# --- equal-peak frontier (H design vs MS Linear grid) -------------------------------------------------------------------
for e0, v in (("0.1", -34.5), ("0.2", 38.0), ("0.3", 44.9), ("0.5", 47.6)):
    add(f"FR-1-{e0}", "§6 frontier", f"published PSEC RMS below the Linear-frontier RMS at equal peak, e0 = {e0} (% of frontier RMS; negative = above the frontier, i.e. less accurate)", v, "%", 1,
        lambda e0=e0: -100 * LF[PUB][e0]["rel"], "final/linfront_6bb.json", "H design vs MS frontier")
add("FR-2", "§6 frontier", "frontier RMS at the published PSEC peak, e0 = 0.3", 1.12, "mrad", 2, lambda: LF[PUB]["0.3"]["frontier_rms_at_equal_peak"], "final/linfront_6bb.json", "MS")
add("FR-3", "§6 frontier", "dominance gap, published PSEC e0 = 0.1 (%)", -13.3, "%", 1, lambda: 100 * LF[PUB]["0.1"]["dominance_gap"], "final/linfront_6bb.json", "H design vs MS frontier")
add("FR-4", "§6 frontier", "smallest grid slope dominating published PSEC at e0 = 0.1", 24.5, "c", 1, lambda: dominating_c()[0], "frozen 6B-a ms/Linear/ms_summary.json", "H design vs MS frontier")
add("FR-5", "§6 frontier", "largest grid slope dominating published PSEC at e0 = 0.1", 34.0, "c", 1, lambda: dominating_c()[-1], "frozen 6B-a ms/Linear/ms_summary.json", "H design vs MS frontier")
add("FR-6", "§6 frontier", "number of grid slopes dominating published PSEC at e0 = 0.1", 16, "grid points", 0, lambda: len(dominating_c()), "frozen 6B-a ms/Linear/ms_summary.json", "H design vs MS frontier")
for e0, v in (("0.1", 60.0), ("0.3", 60.3), ("0.5", 60.3)):
    add(f"FR-7-{e0}", "§6 frontier", f"s11:1056 accuracy advantage at equal peak, e0 = {e0} (%)", v, "%", 1, lambda e0=e0: -100 * LF[U1056][e0]["rel"], "final/linfront_6bb.json", "H design vs MS frontier")
# --- procedure-selected designs vs c = 24 -----------------------------------------------------------------------------
add("U-1", "abstract/§6", "s11:1056 − c = 24 S1 RMS (%)", -4.3, "%", 1, lambda: rel(U1056, C24, "S1|rms"), AJ)
for e0, v in (("0.1", -67.3), ("0.2", -72.7), ("0.3", -74.9), ("0.5", -77.4)):
    add(f"U-2-{e0}", "abstract/§6", f"s11:1056 − c = 24 peak e0 = {e0} (%)", v, "%", 1, lambda e0=e0: rel(U1056, C24, f"S1|peak|e0={e0}"), AJ)
for e0, v in (("0.1", 47.9), ("0.2", 79.1), ("0.3", 109.9), ("0.5", 158.5)):
    add(f"U-3-{e0}", "§6", f"s11:1056 peak e0 = {e0}", v, "mN·m", 1, lambda e0=e0: pk(U1056, "S1", e0), AJ)
add("U-4", "§6", "s11:1056 S1 RMS", 0.590, "mrad", 3, lambda: rms(U1056, "S1"), AJ)
add("U-5", "§6 S2", "s11:1056 − c = 24 S2 RMS (%)", -4.4, "%", 1, lambda: rel(U1056, C24, "S2|rms"), AJ)
add("U-6", "§6 S4", "s11:1056 − c = 24 S4 RMS (%)", -2.7, "%", 1, lambda: rel(U1056, C24, "S4|rms"), AJ)
add("U-7", "§6 S4", "s11:1056 − c = 24 noise-induced torque sd (%)", 3.7, "%", 1, lambda: rel(U1056, C24, "S4|noise_torque"), AJ)
add("U-8", "§6 S4", "s11:1056 − c = 24 peak e0 = 0.1, S4 (%)", -62.2, "%", 1, lambda: rel(U1056, C24, "S4|peak|e0=0.1"), AJ)
add("U-9", "§6", "s11:1056 worst S1 settle (s)", 1.04, "s", 2, lambda: D[U1056]["settle_filter"]["S1"]["worst_settle_s"], AJ)
add("U-10", "§6", "c = 24 worst S1 settle (s)", 0.59, "s", 2, lambda: D[C24]["settle_filter"]["S1"]["worst_settle_s"], AJ)
add("U-11", "§6", "s11:1056 mean settle e0 = 0.3 (s)", 0.85, "s", 2, lambda: D[U1056]["scen"]["S1"]["0.3"]["settle"]["mean"], AJ)
add("U-12", "§6", "c = 24 mean settle e0 = 0.3 (s)", 0.52, "s", 2, lambda: D[C24]["scen"]["S1"]["0.3"]["settle"]["mean"], AJ)
add("U-13", "§4/§6 certificate", "s11:1056 μ", 0.203, "-", 3, lambda: D[U1056]["certificate"]["mu"], "protocol designs[].certificate", "A")
add("U-14", "§4/§6 certificate", "s11:1056 certified equal-angle tilt (rad)", 0.5, "rad", 1, lambda: D[U1056]["certificate"]["euler_certified_equal_angle_tilt_up_to_rad"], "protocol", "A")
add("U-15", "§6", "s11:1056 monotonicity margin α/(β/8) − 1 (%)", 9.2, "%", 1, lambda: 100 * BND[U1056]["monotonicity_margin"], "final/bounds_6bb.json", "A")
add("U-16", "§6", "s11:1056 α + β", 25.35, "-", 2, lambda: sum([x for x in P["designs"] if x["id"] == U1056][0]["x"][:2]), "protocol", "MS")
add("U-17", "§6 λ-range", "s11:1056 λ max along S1 e0 = 0.3 trajectories", 1.177, "-", 3, lambda: lam_range(U1056, "S1")[1], "out/main.jsonl")
for e0, v in (("0.1", -18.0), ("0.2", -21.9), ("0.3", -23.0), ("0.5", -23.9)):
    add(f"R-1-{e0}", "§6", f"s11:1189 − c = 24 peak e0 = {e0} (%)", v, "%", 1, lambda e0=e0: rel(R1189, C24, f"S1|peak|e0={e0}"), AJ)
add("R-2", "§6", "s11:1189 − c = 24 S1 RMS (%)", -0.2, "%", 1, lambda: rel(R1189, C24, "S1|rms"), AJ)
add("R-3", "§6", "s11:1189 − c = 24 S4 RMS (%)", -3.0, "%", 1, lambda: rel(R1189, C24, "S4|rms"), AJ)
add("R-4", "§4/§6 certificate", "s11:1189 certified equal-angle tilt (rad)", 0.3, "rad", 1, lambda: D[R1189]["certificate"]["euler_certified_equal_angle_tilt_up_to_rad"], "protocol", "A")
add("PUB-C1", "§4 certificate", "published PSEC certified equal-angle tilt (rad)", 0.2, "rad", 1, lambda: D[PUB]["certificate"]["euler_certified_equal_angle_tilt_up_to_rad"], "protocol", "A")
# --- TSM and NTSM ---------------------------------------------------------------------------------------------------
add("T-1", "§6 terminal", "tuned TSM S1 RMS", 0.00678, "mrad", 5, lambda: rms(TSMT, "S1"), AJ)
add("T-2", "§6 terminal", "tuned TSM peak e0 = 0.3", 220.7, "mN·m", 1, lambda: pk(TSMT, "S1", "0.3"), AJ)
add("T-3", "§6 terminal", "tuned TSM − published PSEC S1 RMS (%)", -98.9, "%", 1, lambda: rel(TSMT, PUB, "S1|rms"), AJ)
add("T-4", "§6 terminal", "tuned TSM − published PSEC S4 RMS (%)", -25.3, "%", 1, lambda: rel(TSMT, PUB, "S4|rms"), AJ)
add("T-5", "§6 terminal", "tuned TSM / published PSEC noise-induced torque sd (ratio)", 2.7, "×", 1,
    lambda: D[TSMT]["scen"]["S4"]["noise_torque_sd"]["mean"] / D[PUB]["scen"]["S4"]["noise_torque_sd"]["mean"], AJ)
add("T-6", "§6 terminal", "tuned TSM outside-layer fraction S4 (measured σ)", 0.95, "-", 2, lambda: D[TSMT]["scen"]["S4"]["outside_layer"]["mean"], AJ)
add("T-7", "§6 terminal", "tuned TSM cap active fraction (S1 steady)", 1.0, "-", 2, lambda: D[TSMT]["scen"]["S1"]["cap_floor_active_steady"]["mean"], AJ)
add("T-8", "§6 terminal", "TSM s10:705 S1 settle censored (>3 s) runs", 2, "runs", 0, lambda: D["TSM:s10:705"]["settle_censored_runs"]["S1"], AJ)
add("T-9", "§6 terminal", "s11:1056 − TSM s10:705 S4 RMS (%)", -21.7, "%", 1, lambda: rel(U1056, "TSM:s10:705", "S4|rms"), AJ)
add("T-10", "§6 terminal", "s11:1056 − TSM s10:705 S1 RMS (%)", 22.6, "%", 1, lambda: rel(U1056, "TSM:s10:705", "S1|rms"), AJ)
add("T-11", "§6 terminal", "s11:847 − TSM s11:744 S4 RMS (%)", -33.3, "%", 1, lambda: rel(U847, "TSM:s11:744", "S4|rms"), AJ)
add("T-12", "§6 terminal", "s11:932 − TSM s10:705 S4 RMS (%) [looser level]", 39.2, "%", 1, lambda: rel("PSEC_U:s11:932", "TSM:s10:705", "S4|rms"), AJ)
add("T-13", "§6 terminal", "s10:1046 − TSM s10:705 S4 RMS (%) [looser level]", 0.9, "%", 1, lambda: rel("PSEC_U:s10:1046", "TSM:s10:705", "S4|rms"), AJ)
add("N-1", "§6 terminal", "tuned NTSM peak e0 = 0.3", 749.3, "mN·m", 1, lambda: pk(NTSMT, "S1", "0.3"), AJ)
add("N-2", "§6 terminal", "tuned NTSM − published PSEC peak e0 = 0.3 (%)", 254.6, "%", 1, lambda: rel(NTSMT, PUB, "S1|peak|e0=0.3"), AJ)
add("N-3", "§6 terminal", "tuned NTSM − published PSEC S1 RMS (%)", 1.9, "%", 1, lambda: rel(NTSMT, PUB, "S1|rms"), AJ)
# --- noise amplitude, sampling, R1-3, R2-1, R2-3 ---------------------------------------------------------------------
for ns, v in (("0.5", -4.1), ("1.0", -2.7), ("2.0", -1.2)):
    add(f"NA-1-{ns}", "§6 noise", f"s11:1056 − c = 24 S4 RMS at noise ×{ns} (%)", v, "%", 1, lambda ns=ns: 100 * NAP[(U1056, C24)][ns]["rms"]["rel_mean_diff"], AJ)
for ns, v in (("0.5", 10.6), ("1.0", -8.4), ("2.0", -12.4)):
    add(f"NA-2-{ns}", "§6 noise", f"s11:1056 − TSM s11:744 S4 RMS at noise ×{ns} (%)", v, "%", 1, lambda ns=ns: 100 * NAP[(U1056, "TSM:s11:744")][ns]["rms"]["rel_mean_diff"], AJ)
add("SA-1", "§6 sampling", "max S1 RMS change across Ts 0.125–1 ms, representative designs (%)", 0.06, "%", 2,
    lambda: 100 * max(abs(v["S1|per_sample|Ts=0.001"]["rms"] / v["S1|per_sample|Ts=0.000125"]["rms"] - 1) for v in A["sampling"].values()), AJ + " sampling")
add("SA-2", "§6 sampling", "D1 sampled-data flags among representative designs", 0, "designs", 0, lambda: sum(bool(v.get("D1_sampled_data_flag")) for v in A["sampling"].values()), AJ)
add("R13-1", "§5 PD gains", "max |PSEC/Linear peak-ratio change| over PD variants (%)", 4.4, "%", 1,
    lambda: 100 * max(abs((1 + A["r1_3"][a][v][e]["peak_rel"]) / (1 + A["r1_3"][b][v][e]["peak_rel"]) - 1)
                      for a, b in ((U1056, C24), (R1189, C24), ("PSEC_R:s11:1362", C14), ("PSEC_U:s10:1046", C14))
                      for v in A["r1_3"][a] for e in ("0.1", "0.3", "0.5")), AJ + " r1_3")
add("R13-2", "§5 PD gains", "max |RMS change| over PD variants, all representative designs (%)", 0.0, "%", 2,
    lambda: 100 * max(abs(e["0.3"]["rms_rel"]) for vs in A["r1_3"].values() for e in vs.values()), AJ + " r1_3")
add("R21-1", "§4 remark (R2-1)", "s11:1056 RMS change, disturbance ×1.5 (%)", 50.1, "%", 1, lambda: 100 * A["r2_1"][U1056]["disturbance ×1.5"]["0.3"]["rms_rel"], AJ + " r2_1")
add("R21-2", "§4 remark (R2-1)", "failed runs in R2-1 study", 0, "runs", 0, lambda: I["r2_1"]["failed"], "final/integrity_6bb.json")
add("R21-3", "§4 remark (R2-1)", "η needed, published PSEC, D underestimated 20 %, tilt 0", 4.05, "-", 2, lambda: A["r2_1_analytical"][PUB]["dist x1.25"]["tilt 0.0"]["eta_needed"], AJ, "A")
add("R23-1", "§6 sensitivity", "published PSEC e0 = 0.1 peak change, γ ×0.5 (%)", 86.1, "%", 1, lambda: 100 * A["r2_3"][PUB]["gamma ×0.5"]["0.1"]["peak_rel"], AJ + " r2_3")
add("R23-2", "§6 sensitivity", "published PSEC e0 = 0.1 peak change, γ ×2 (%)", -37.4, "%", 1, lambda: 100 * A["r2_3"][PUB]["gamma ×2"]["0.1"]["peak_rel"], AJ + " r2_3")
add("R23-3", "§6 sensitivity", "s11:1056 RMS change, β ×0.8 (%)", 16.6, "%", 1, lambda: 100 * A["r2_3"][U1056]["beta ×0.8"]["0.3"]["rms_rel"], AJ + " r2_3")
add("R23-4", "§6 sensitivity", "inadmissible R2-3 perturbations", 8, "of 40", 0, lambda: len(A["r2_3_inadmissible"]), AJ, "A")
# --- envelope, Step 1 scalar consistency, mechanism trace ------------------------------------------------------------
PSECS = [d for d, o in D.items() if o["family"].startswith("PSEC")]
add("ENV-1", "§5 remark (actuator interpretation)", "max mean peak commanded torque over all PSEC configurations, scenarios, e0", 674.8, "mN·m", 1,
    lambda: max(D[d]["scen"][sc][e]["peak"]["mean"] for d in PSECS for sc in ("S1", "S2", "S4") for e in ("0.1", "0.2", "0.3", "0.5")), AJ)
add("ENV-2", "§5 remark (actuator interpretation)", "max worst-phase peak commanded torque over all PSEC configurations, scenarios, e0", 677.1, "mN·m", 1,
    lambda: max(D[d]["scen"][sc][e]["peak"]["max"] for d in PSECS for sc in ("S1", "S2", "S4") for e in ("0.1", "0.2", "0.3", "0.5")), AJ)
STEP1 = (V6BB.parent / "v1_eta3.5/_step1_evidence/validate_step1.txt").read_text()


def step1(tag):
    import re
    line = [l for l in STEP1.splitlines() if tag in l and "max |sigma_dot_actual" in l][0]
    return float(re.search(r"= ([0-9.e+-]+) \(relative", line).group(1))


add("SC-1", "§6.2 proof-implementation consistency", "scalar max |sigma_dot - RHS|, undisturbed (eta = 3.5)", 7.1e-15, "-", 16, lambda: step1("no disturbance"),
    "frozen/v1_eta3.5/_step1_evidence/validate_step1.txt", "X")
add("SC-2", "§6.2 proof-implementation consistency", "scalar max |sigma_dot - RHS|, d = 2 sin 6t (eta = 3.5)", 1.07e-14, "-", 16, lambda: step1("d = 2.0*sin(6t)"),
    "frozen/v1_eta3.5/_step1_evidence/validate_step1.txt", "X")
# --- phase invariance and variability -------------------------------------------------------------------------------
add("V-1", "§6 protocol (R1-4)", "upper bound: max S1 RMS phase sd / mean, Linear and PSEC designs, is below the stated value", 0.0001, "-", 4,
    lambda: max(o["scen"]["S1"]["rms"]["sd"] / o["scen"]["S1"]["rms"]["mean"] for o in D.values() if o["family"] in ("Linear", "PSEC_R", "PSEC_U", "PSEC_ref")), AJ)
add("V-2", "§6 protocol (R1-4)", "fraction of phases with peak at t = 0, published PSEC, S1 e0 = 0.3", 1.0, "-", 2, lambda: D[PUB]["scen"]["S1"]["0.3"]["peak_at_t0_fraction"], AJ)


def stated_text(c):
    """Stated value as it should be printed, keeping trailing zeros (e.g. 0.690, 1.00)."""
    if c["id"].startswith("SC-"):
        return repr(c["stated"])
    return f"{c['stated']:.{c['digits']}f}"


def check(c):
    v = c["fn"]()
    if c["id"] == "V-1":                                       # upper-bound claim
        ok = v < c["stated"]
        return v, ok
    if c["id"].startswith("SC-"):
        return v, abs(v - c["stated"]) <= 0.01 * abs(c["stated"])
    tol = 0.5 * 10 ** (-c["digits"]) + 1e-12
    return v, abs(v - c["stated"]) <= tol


rows, lines, nfail = [], [], 0
for c in C:
    try:
        v, ok = check(c)
    except Exception as exc:                                    # pragma: no cover - reported, not hidden
        v, ok = f"ERROR {type(exc).__name__}: {exc}", False
    nfail += not ok
    rows.append(dict(id=c["id"], manuscript_location=c["location"], statement=c["statement"], stated_value=stated_text(c), unit=c["unit"],
                     recomputed_value=v, status="PASS" if ok else "FAIL", source=c["source"], evidence_class=c["evidence_class"]))
    lines.append(f"{'PASS' if ok else 'FAIL'}  {c['id']:<12} {c['statement']}: stated {stated_text(c)} {c['unit']}, recomputed {v}")
with open(OUT / "claims_registry.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
summary = f"{len(C)} claims, {len(C) - nfail} PASS, {nfail} FAIL"
(OUT / "claims_verification.txt").write_text(summary + "\n\n" + "\n".join(lines) + "\n")
print(summary)
for l in lines:
    if l.startswith("FAIL"):
        print(l)
