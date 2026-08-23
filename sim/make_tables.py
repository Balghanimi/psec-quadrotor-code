"""Emit LaTeX tables directly from results/benchmark.json.

Tables are generated rather than typed so that the manuscript cannot drift out
of step with the data it reports.
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
ORDER = ["Linear c=8", "Linear c=10", "Linear c=12", "Linear c=14", "Linear c=16",
         "Linear c=18", "Linear c=20", "Linear c=24", "Linear c=28",
         "Terminal", "Terminal (tuned)", "Nonsingular terminal",
         "Nonsingular terminal (tuned)", "PSEC (proposed)"]
LABEL = {"PSEC (proposed)": r"\textbf{PSEC (proposed)}",
         "Nonsingular terminal": "Nonsingular terminal"}


def _row(name: str, m: dict, noise: bool) -> str:
    disp = LABEL.get(name, name).replace("Linear c=", "Linear $c=")
    if disp.startswith("Linear $c="):
        disp += "$"
    pk = m["peak_torque"]
    rms = m["ss_rms"]
    ch = m["chatter"]
    cells = [disp, f"{pk[0]:.1f}", f"{rms[0]*1e3:.4f}"]
    cells.append(f"{ch[0]*1e-3:.1f}" if noise else f"{ch[0]*1e-3:.2f}")
    return " & ".join(cells) + r" \\"


def table(scenario: str, caption: str, label: str, data: dict) -> str:
    noise = "noise" in scenario
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"Surface & Peak torque & Steady-state RMS & Chattering \\",
        r" & (\si{\milli\newton\metre}) & (\si{\milli\radian}) "
        r"& (\si{\newton\metre\per\second}) \\",
        r"\midrule",
    ]
    for name in ORDER:
        if name not in data:
            continue
        if name == "PSEC (proposed)":
            lines.append(r"\midrule")
        lines.append(_row(name, data[name], noise))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main() -> None:
    payload = json.loads((RESULTS / "benchmark.json").read_text())
    common = (
        "Mean over five disturbance phase offsets. All surfaces use the identical "
        "control law and the identical maximum-gain cap $\\alpha+\\beta=24$."
    )
    specs = [
        ("S1 nominal", "tab:s1",
         "Dual-regime benchmark, nominal plant. Mean over five disturbance phase "
         "offsets; standard deviations are below the last digit shown except where "
         "noted in the text. All surfaces use the identical control law and the "
         "identical maximum-gain cap $\\alpha+\\beta=24$."),
        ("S2 inertia +30%", "tab:s2",
         "Dual-regime benchmark with a \\SI{30}{\\percent} inertia increase applied "
         "to the plant but not to the controller model. " + common),
        ("S4 sensor noise", "tab:s4",
         "Dual-regime benchmark with additive measurement noise "
         "(\\SI{1}{\\milli\\radian} attitude, \\SI{5}{\\milli\\radian\\per\\second} rate). "
         "Reported as a limitation: the margin over the constant-slope family narrows. "
         + common),
    ]
    out = []
    for scenario, label, caption in specs:
        out.append(table(scenario, caption, label, payload["scenarios"][scenario]))
    path = RESULTS / "tables.tex"
    path.write_text("\n\n".join(out) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
