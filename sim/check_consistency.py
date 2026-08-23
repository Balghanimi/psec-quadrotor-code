"""Audit every numeric claim in the manuscript against results/benchmark.json.

Numbers get updated in the results section and left stale in the abstract and
the conclusions. This lists every numeric literal in the prose together with the
values actually present in the data, so that no quoted figure survives a re-run
unchecked.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
RESULTS = ROOT / "results"

NUM = re.compile(r"\\SI\{([-\d.e]+)\}|\\num\{([-\d.e]+)\}")
WATCH = ("main.tex", "sections/06_results.tex", "sections/07_conclusions.tex",
         "sections/01_introduction.tex")


def data_values() -> dict[str, float]:
    payload = json.loads((RESULTS / "benchmark.json").read_text())
    out: dict[str, float] = {}
    for scen, table in payload["scenarios"].items():
        psec = table.get("PSEC (proposed)")
        if not psec:
            continue
        pk_p, rms_p = psec["peak_torque"][0], psec["ss_rms"][0]
        out[f"{scen}: PSEC peak (mN.m)"] = pk_p
        out[f"{scen}: PSEC ss-RMS (mrad)"] = rms_p * 1e3
        for name, v in table.items():
            if name.startswith("Linear"):
                if abs(v["ss_rms"][0] - rms_p) / rms_p < 0.01:
                    out[f"{scen}: matched-accuracy {name} peak reduction (%)"] = \
                        100 * (pk_p - v["peak_torque"][0]) / v["peak_torque"][0]
                if abs(v["peak_torque"][0] - pk_p) / pk_p < 0.05:
                    out[f"{scen}: matched-peak {name} rms reduction (%)"] = \
                        100 * (rms_p - v["ss_rms"][0]) / v["ss_rms"][0]
    for scen, rep in payload.get("domination", {}).items():
        out[f"{scen}: closest-constant shortfall (%)"] = rep["closest_constant_shortfall_pct"]
        out[f"{scen}: dominated_by"] = len(rep["dominated_by"])
    return out


def main() -> None:
    print("=" * 84)
    print("VALUES PRESENT IN benchmark.json")
    print("=" * 84)
    for k, v in sorted(data_values().items()):
        print(f"  {k:<58} {v:10.4f}")

    print("\n" + "=" * 84)
    print("NUMERIC LITERALS QUOTED IN THE PROSE  (verify each against the list above)")
    print("=" * 84)
    for rel in WATCH:
        path = PAPER / rel
        if not path.exists():
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            hits = [m.group(1) or m.group(2) for m in NUM.finditer(line)]
            hits = [h for h in hits if h and any(ch.isdigit() for ch in h)]
            if hits:
                print(f"  {rel}:{i:<4} {', '.join(hits)}")


if __name__ == "__main__":
    main()
