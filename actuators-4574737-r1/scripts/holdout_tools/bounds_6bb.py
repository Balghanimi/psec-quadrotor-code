"""Search-bound activity of the 37 validated designs and certificate coverage per upset size (Step 6B-b report).

usage: python bounds_6bb.py <holdout_protocol.json> <opt_protocol_v1.0.json> <out.json> <out.md>
Bounds are read from the frozen opt-v1.0 protocol text (families_and_tiers) and restated below; a parameter is "at a bound"
when it lies within 1 % of the search range of that bound; the linear constraint alpha + beta <= cap likewise.
Certificate coverage: the Euler-system condition eta > (1 + mu) D~(tilt) tabulated at equal-angle tilts 0, 0.1, 0.2, 0.3,
0.5 rad (frozen in the holdout protocol); an upset e0 is covered when e0 <= the largest certified tabulated tilt.
"""
import json
import sys
from pathlib import Path

P = json.loads(Path(sys.argv[1]).read_text())
O = json.loads(Path(sys.argv[2]).read_text())
FT = O["families_and_tiers"]
# restated from FT (checked against the text below so a silent edit of either is caught)
BOUNDS = {
    "PSEC_R": dict(names=("alpha", "beta", "log10 gamma", "mu"), box=((1, 24), (1, 23), (0, 3.5), (0.05, 0.8)), sum_cap=24,
                   text=FT["Tier_R (slope-restricted)"]["members"]["PSEC_R"]),
    "PSEC_U": dict(names=("alpha", "beta", "log10 gamma", "mu"), box=((1, 40), (1, 50), (0, 3.5), (0.05, 0.8)), sum_cap=60,
                   text=FT["Tier_U (broader)"]["members"]["PSEC_U"]),
    "TSM": dict(names=("log10 beta", "r"), box=((-0.3, 2), (0.3, 0.95)), sum_cap=None, text=FT["Tier_U (broader)"]["members"]["TSM"]),
    "NTSM": dict(names=("log10 beta", "q/p"), box=((-0.3, 2), (1.05, 1.95)), sum_cap=None, text=FT["Tier_U (broader)"]["members"]["NTSM"]),
    "Linear": dict(names=("c",), box=((2, 60),), sum_cap=None, text=FT["Tier_U (broader)"]["members"]["Linear"]),
}
for fam, b in BOUNDS.items():                                    # consistency with the frozen protocol wording
    for lo, hi in b["box"]:
        for v in (lo, hi):
            s = f"{v:g}" if not isinstance(v, float) or v != int(v) else f"{int(v)}"
            if s not in b["text"] and f"{v:.2f}" not in b["text"]:
                raise SystemExit(f"bound {v} of {fam} not found in protocol text: {b['text']}")
TOL = 0.01
res, rows = {}, []
for d in P["designs"]:
    if d["role"] != "validated":
        continue
    b, x = BOUNDS[d["family"]], d["x"]
    act = []
    for n, v, (lo, hi) in zip(b["names"], x, b["box"]):
        if v - lo <= TOL * (hi - lo):
            act.append(f"{n} at lower bound ({v:.4g})")
        if hi - v <= TOL * (hi - lo):
            act.append(f"{n} at upper bound ({v:.4g})")
    if b["sum_cap"] and b["sum_cap"] - (x[0] + x[1]) <= TOL * b["sum_cap"]:
        act.append(f"alpha + beta at cap ({x[0] + x[1]:.4g} / {b['sum_cap']})")
    cov = None
    c = d.get("certificate")
    mono = (x[0] / (x[1] / 8) - 1) if d["family"].startswith("PSEC") else None   # alpha > beta / 8: monotone surface
    if c:
        t = c["euler_certified_equal_angle_tilt_up_to_rad"]
        cov = {str(e0): (t is not None and e0 <= t + 1e-12) for e0 in (0.1, 0.2, 0.3, 0.5)}
    res[d["id"]] = dict(bound_activity=act, certificate_coverage_by_e0=cov, monotonicity_margin=mono)
    rows.append((d["id"], act, cov, c, mono))
for d in P["designs"]:                                          # published PSEC: coverage only
    if d["id"] == "ref:PSEC" and d.get("certificate"):
        t = d["certificate"]["euler_certified_equal_angle_tilt_up_to_rad"]
        cov = {str(e0): (t is not None and e0 <= t + 1e-12) for e0 in (0.1, 0.2, 0.3, 0.5)}
        pp = d["params"]; mono = pp["alpha"] / (pp["beta"] / 8) - 1
        res[d["id"]] = dict(bound_activity=["published (not searched)"], certificate_coverage_by_e0=cov, monotonicity_margin=mono)
        rows.append((d["id"], ["published (not searched)"], cov, d["certificate"], mono))
n_act = {f: sum(1 for i, a, *_ in rows if i.startswith(f + ":") and a) for f in BOUNDS}
n_all = {f: sum(1 for i, *_ in rows if i.startswith(f + ":")) for f in BOUNDS}
res["_summary"] = dict(tolerance_fraction_of_range=TOL, designs_with_active_bound=n_act, designs=n_all)
Path(sys.argv[3]).write_text(json.dumps(res, indent=1) + "\n")
W = ["### H16. Search-bound activity (within 1 % of the range) and Euler-system certificate coverage per upset size\n",
     "| Design | Bound activity | α/(β/8) − 1 (monotonicity margin) | μ | Certified tilt (rad) | e0 0.1 | 0.2 | 0.3 | 0.5 |",
     "|---|---|---|---|---|---|---|---|---|"]
for i, a, cov, c, mono in rows:
    mm = f"{100 * mono:+.1f} %" if mono is not None else "—"
    cc = " | ".join(("✓" if cov[k] else "✗ no guarantee") for k in ("0.1", "0.2", "0.3", "0.5")) if cov else "n/a | n/a | n/a | n/a"
    W.append(f"| {i} | {'; '.join(a) if a else 'none'} | {mm} | {c['mu']:.3f} | {c['euler_certified_equal_angle_tilt_up_to_rad']} | {cc} |" if c else
             f"| {i} | {'; '.join(a) if a else 'none'} | {mm} | — | n/a | {cc} |")
W.append(f"\nDesigns with at least one active bound: " + ", ".join(f"{f} {n_act[f]}/{n_all[f]}" for f in BOUNDS) + ".\n")
Path(sys.argv[4]).write_text("\n".join(W) + "\n")
print("\n".join(W))
