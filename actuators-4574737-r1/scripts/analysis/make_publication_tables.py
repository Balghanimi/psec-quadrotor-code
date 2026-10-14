"""Publication-ready replacement data for the three manuscript tables (tab:s1, tab:s2, tab:s4) plus one optional table.

usage: python make_publication_tables.py <frozen_v6bb_dir> <out_dir>
Same table structure as the submitted `results/tables.tex` (Surface | Peak torque | Steady-state RMS | third column), with
holdout values (20 phases; S4: 20 phase-seed pairs). The third column, "Chattering (N·m/s)", is withdrawn (sampling-
dependent index) and replaced by worst settle time (S1, S2) and by the noise-induced torque sd (S4). Rows: only designs
evaluated on the holdout (the submitted c = 10, 12, 16, 18, 20 and 28 rows were not re-run on the holdout; the invalid
textbook NTSM row is dropped). Captions are factual drafts; numbers must not be changed.
Writes tables_publication.tex, tables_publication.csv and table_optional_upset_sweep.{tex,csv}.
"""
import csv
import json
import sys
from pathlib import Path

V6BB, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
D = json.loads((V6BB / "final/analysis_6bb.json").read_text())["designs"]
ROWS = [("Linear $c=8$", "Linear:grid:12"), ("Linear $c=14$", "Linear:grid:24"), ("Linear $c=24$", "Linear:grid:44"),
        ("Linear $c=28.5$", "Linear:grid:53"), ("Linear $c=54$", "Linear:grid:80"),
        ("Terminal", "ref:TSM textbook [cap]"), ("Terminal (tuned)", "ref:TSM tuned [cap]"),
        ("Nonsingular terminal (tuned)", "ref:NTSM tuned [floor]"),
        ("PSEC (submitted)", "ref:PSEC"), ("PSEC-R (selected)", "PSEC_R:s11:1189"),
        ("PSEC-U (selected)", "PSEC_U:s11:1056")]
MID = 8   # rule before the PSEC rows


def fmt_rms(v):
    return f"{v:.4f}" if v < 0.1 else f"{v:.3f}"


def settle(did, sc):
    v = D[did]["settle_filter"][sc]["worst_settle_s"]
    c = D[did]["settle_censored_runs"][sc]
    return (f"$>3$ ({c})" if v == "inf" else f"{v:.2f}"), v


tex, csvrows = [], []
CAP = {
    "S1": ("Dual-regime benchmark, nominal plant (S1), prospective holdout: mean over 20 disturbance phase offsets not used for "
           "tuning or selection. Peak commanded torque at $e_0=\\SI{0.3}{\\radian}$ (identical in all 20 phases, attained at $t=0$); "
           "steady-state RMS of the true attitude error on $[10,15)$~s; worst settling time over all $e_0\\in\\{0.1,0.2,0.3,0.5\\}$~rad "
           "and phases. Phase-to-phase standard deviations are below the last digit shown. Terminal surfaces use the published law "
           "with $\\partial\\sigma/\\partial e$ capped at 24 (active in the steady state); the nonsingular terminal law floors $\\lambda$ at 1/24. "
           "PSEC-R and the linear surfaces up to $c=24$ have origin slope $\\le 24$; PSEC-U ($\\alpha+\\beta=25.35$) and $c>24$ do not, "
           "so the comparison is not one of equal actuator authority. PSEC (submitted): $\\alpha=8$, $\\beta=16$, $\\gamma=168$, $a=1/25$; "
           "PSEC-R and PSEC-U (selected): chosen by the common tuning procedure at the accuracy of $c=24$ before the holdout."),
    "S2": ("As Table~\\ref{tab:s1}, with a \\SI{30}{\\percent} inertia increase applied to the plant but not to the controller model (S2). "
           "Peak torques equal the S1 values because the peak is the initial command."),
    "S4": ("As Table~\\ref{tab:s1}, with additive measurement noise (S4): independent Gaussian samples with standard deviation "
           "\\SI{1}{\\milli\\radian} on the Euler angles and \\SI{5}{\\milli\\radian\\per\\second} on the body rates at every controller "
           "sample ($T_s=\\SI{0.5}{\\milli\\second}$), 20 phase--seed pairs. Peak: mean over the pairs. Last column: standard deviation "
           "of the noise-induced commanded torque (commanded torque minus the same law evaluated on the true state), pooled over axes. "
           "Unlike S1, the S4 peaks vary across the pairs and are not always attained at $t=0$ (for example 18 of 20 pairs for PSEC-U "
           "at $e_0=\\SI{0.3}{\\radian}$), and the phase-to-phase standard deviation of the RMS is 0.009--0.017~mrad."),
}
for sc, lab in (("S1", "tab:s1"), ("S2", "tab:s2"), ("S4", "tab:s4")):
    third = "Worst settling" if sc != "S4" else "Noise-induced torque s.d."
    unit3 = "(\\si{\\second})" if sc != "S4" else "torque s.d. (\\si{\\milli\\newton\\metre})"
    head3 = third if sc != "S4" else "Noise-induced"          # two-line header keeps the S4 table within the text width
    tex += ["\\begin{table}[H]", "\\centering", "\\begin{tabular}{lrrr}", "\\toprule",
            f"Surface & Peak torque & Steady-state RMS & {head3} \\\\",
            f" & (\\si{{\\milli\\newton\\metre}}) & (\\si{{\\milli\\radian}}) & {unit3} \\\\", "\\midrule"]
    for i, (name, did) in enumerate(ROWS):
        if i == MID:
            tex.append("\\midrule")
        s = D[did]["scen"][sc]
        pk = s["0.3"]["peak"]["mean"]
        rm = s["rms"]["mean"]
        if sc == "S4":
            t3s, t3 = f"{s['noise_torque_sd']['mean']:.1f}", s["noise_torque_sd"]["mean"]
        else:
            t3s, t3 = settle(did, sc)
        bold = name.startswith("PSEC")
        cells = [f"\\textbf{{{name}}}" if bold else name, f"{pk:.1f}", fmt_rms(rm), t3s]
        tex.append(" & ".join(cells) + " \\\\")
        csvrows.append(dict(table=lab, scenario=sc, row=name.replace("$", ""), design=did, peak_mNm_e0_0p3=pk, rms_mrad=rm,
                            third_column=third, third_value=t3, rms_sd_mrad=s["rms"]["sd"], peak_worst_mNm=s["0.3"]["peak"]["max"],
                            evidence_class="H"))
    tex += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{CAP[sc]}}}", f"\\label{{{lab}}}", "\\end{table}", ""]
(OUT / "tables_publication.tex").write_text("% Replacement data for results/tables.tex (generated; numbers traceable to analysis_6bb.json)\n" + "\n".join(tex))
with open(OUT / "tables_publication.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(csvrows[0])); w.writeheader(); w.writerows(csvrows)

# optional: upset-size sweep (replaces the numbers in the submitted "Dependence on upset size" paragraph)
UP = [("Linear $c=14$", "Linear:grid:24"), ("Linear $c=24$", "Linear:grid:44"), ("PSEC (submitted)", "ref:PSEC"),
      ("PSEC-R (selected)", "PSEC_R:s11:1189"), ("PSEC-U (selected)", "PSEC_U:s11:1056"),
      ("Terminal (tuned)", "ref:TSM tuned [cap]")]
t = ["\\begin{table}[H]", "\\centering", "\\begin{tabular}{lrrrr}", "\\toprule",
     "Surface & $e_0=0.1$ & $0.2$ & $0.3$ & $0.5$~rad \\\\", "\\midrule"]
rows = []
for name, did in UP:
    v = [D[did]["scen"]["S1"][e]["peak"]["mean"] for e in ("0.1", "0.2", "0.3", "0.5")]
    t.append(name + " & " + " & ".join(f"{x:.1f}" for x in v) + " \\\\")
    rows.append(dict(row=name.replace("$", ""), design=did, **{f"peak_mNm_e0_{e}": x for e, x in zip(("0.1", "0.2", "0.3", "0.5"), v)}, evidence_class="H"))
t += ["\\bottomrule", "\\end{tabular}",
      "\\caption{Peak commanded torque (\\si{\\milli\\newton\\metre}) versus initial upset $e_0$, S1, prospective holdout (20 phases; "
      "identical in every phase). Commanded, not realised, torque.}", "\\label{tab:upset}", "\\end{table}"]
(OUT / "table_optional_upset_sweep.tex").write_text("% OPTIONAL (a 4th table would exceed the 3-table baseline; the numbers can instead be quoted in the text)\n" + "\n".join(t) + "\n")
with open(OUT / "table_optional_upset_sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("written", OUT)
