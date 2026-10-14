"""Equal-peak comparison against the full constant-slope frontier (S1), for the submitted "equal actuator effort" claims.

usage: python linear_frontier_6bb.py <analysis_6bb.json> <frozen ms/Linear/ms_summary.json> <out.json> <out.md>
Data classes: the PSEC values are PROSPECTIVE HOLDOUT means (20 phases); the constant-slope frontier is the frozen 87-point
Linear grid at MODEL SELECTION (S1, 3 phases). S1 Linear metrics are phase-invariant: the 6 Linear points re-run on the
holdout differ from their model-selection values by < 0.001 % (table H8), so the grid stands in for the holdout frontier.
Equal peak: the frontier RMS at the design's peak, by log-log interpolation along c (peak increases with c at every e0).
Dominance gap: min over c of max(peak_c / peak_d, rms_c / rms_d) - 1, i.e. the smallest uniform relative slack that lets
one constant slope match the design on both coordinates (a precise stand-in for "the closest constant slope remains x %
short"); negative values mean some constant slope dominates the design.
"""
import json
import math
import sys
from pathlib import Path

A = json.loads(Path(sys.argv[1]).read_text())
L = json.loads(Path(sys.argv[2]).read_text())
grid = sorted(((r["x"][0], r["rms_ms_mrad"], r["peak_ms_mean_mNm"]) for r in L["ms_records"].values() if r.get("finite")),
              key=lambda t: t[0])
E0S = ("0.1", "0.2", "0.3", "0.5")
DES = ("ref:PSEC", "PSEC_U:s11:1056", "PSEC_R:s11:1189", "PSEC_U:s10:1046", "PSEC_R:s11:1362", "PSEC_U:s11:847",
       "ref:TSM tuned [cap]", "TSM:s11:744")


def frontier_rms_at(peak, e0):
    pts = [(p[e0], r) for _, r, p in grid]
    for (p0, r0), (p1, r1) in zip(pts, pts[1:]):
        if p1 < p0:
            raise SystemExit("peak not monotone in c")
        if p0 <= peak <= p1:
            w = (math.log(peak) - math.log(p0)) / (math.log(p1) - math.log(p0))
            return math.exp((1 - w) * math.log(r0) + w * math.log(r1))
    return None                                            # outside the grid's peak range


out, W = {}, []
W += ["### H17. Equal-peak comparison with the full constant-slope frontier (S1; design = holdout mean; frontier = frozen 87-point Linear grid, c ∈ [2, 60])\n",
      "| Design | e0 | Peak (mN·m) | RMS (mrad) | Frontier RMS at equal peak | Design RMS vs frontier | Dominance gap |", "|---|---|---|---|---|---|---|"]
for did in DES:
    o = A["designs"].get(did)
    if not o:
        continue
    rms = o["scen"]["S1"]["rms"]["mean"]
    out[did] = {}
    for e0 in E0S:
        pk = o["scen"]["S1"][e0]["peak"]["mean"]
        fr = frontier_rms_at(pk, e0)
        gap = min(max(p[e0] / pk, r / rms) for _, r, p in grid) - 1
        out[did][e0] = dict(peak=pk, rms=rms, frontier_rms_at_equal_peak=fr, rel=(rms / fr - 1) if fr else None, dominance_gap=gap)
        W.append(f"| {did} | {e0} | {pk:.1f} | {rms:.3g} | {('%.3g' % fr) if fr else 'outside grid'} | "
                 f"{('%+.1f %%' % (100 * (rms / fr - 1))) if fr else '—'} | {100 * gap:+.1f} % |")
W.append("\nDominance gap > 0: no constant slope in [2, 60] is within that relative margin of the design on both peak and RMS; < 0: "
         "a constant slope is better on both. Model-selection frontier, holdout design values.\n")
Path(sys.argv[3]).write_text(json.dumps(dict(note="holdout design values vs frozen model-selection Linear grid (S1)", grid_points=len(grid),
                                             results=out), indent=1) + "\n")
Path(sys.argv[4]).write_text("\n".join(W) + "\n")
print("\n".join(W))
