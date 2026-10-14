"""Driver: runs the full benchmark suite and writes tables to ../results.

    python run_benchmark.py            # scenarios S1, S2, S4
    python run_benchmark.py --tune     # additionally run the tuning utility

Every surface is driven by the identical control law and the identical
maximum-gain cap. Terminal and nonsingular-terminal baselines are reported both
at textbook and differential-evolution tuned settings. The headline PSEC
configuration is fixed separately at alpha=8, beta=16, gamma=168 and a=1/25;
it is not the output of the exploratory three-parameter PSEC search in tune.py.
That distinction is kept explicit so the reported configuration cannot be
confused with the output of an unconstrained search.
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import numpy as np

from baselines import DEFAULT_GAIN_CAP, NonsingularTerminalSurface, TerminalSurface
from benchmark import AXES, Scenario, check_reaching_condition, simulate, simulate_ensemble
from controller import CascadedController
from psec_surface import LinearSurface, PSECSurface

RESULTS = _HERE.parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

CONST_GAINS = (8, 10, 12, 14, 16, 18, 20, 24, 28)
PHASES = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
# Headline design used by the paper.  alpha and alpha+beta fix the far- and
# near-origin slope limits, a=1/25 gives mu=0.8, and gamma controls the
# transition scale.  See Section 6 for the reported gamma sensitivity.
PSEC_KW = dict(alpha=8.0, beta=16.0, gamma=168.0, weight=1.0 / 25.0)

SCENARIOS = (
    Scenario("S1 nominal", e0=0.30),
    Scenario("S2 inertia +30%", e0=0.30, inertia_scale=1.30),
    Scenario("S4 sensor noise", e0=0.30, noise_att=1e-3, noise_rate=5e-3),
)
E0_SWEEP = (0.10, 0.20, 0.30, 0.50)


def surfaces() -> list[tuple[str, object]]:
    items: list[tuple[str, object]] = [
        (f"Linear c={c}", LinearSurface(c=float(c))) for c in CONST_GAINS
    ]
    items.append(("Terminal", TerminalSurface(beta=10.0, p=5, q=7)))
    items.append(("Terminal (tuned)", TerminalSurface(beta=7.0979, p=0.5082, q=1.0)))
    items.append(("Nonsingular terminal", NonsingularTerminalSurface(beta=10.0, p=7, q=5)))
    items.append(("Nonsingular terminal (tuned)",
                  NonsingularTerminalSurface(beta=19.7137, p=1.0, q=1.0559)))
    items.append(("PSEC (proposed)", PSECSurface(**PSEC_KW)))
    return items


def _job(args):
    name, surface, scenario = args
    return name, scenario.name, simulate_ensemble(surface, scenario, PHASES)


def _fmt(mean_std: tuple[float, float], scale: float = 1.0, digits: int = 3) -> str:
    m, s = mean_std
    if not np.isfinite(m):
        return "diverged"
    return f"{m*scale:.{digits}f} ± {s*scale:.{digits}f}"


def domination_report(table: dict[str, dict], scenario_name: str) -> dict:
    """Locate the proposed surface against the dense constant-gain frontier."""
    psec = table["PSEC (proposed)"]
    pk_p, rms_p = psec["peak_torque"][0], psec["ss_rms"][0]
    consts = [(n, v["peak_torque"][0], v["ss_rms"][0])
              for n, v in table.items() if n.startswith("Linear")]
    # Domination must be tested against EVERY baseline, not only the constant
    # slopes; restricting it to the constant-slope family hides the terminal
    # surfaces, which are the strongest competitors on this metric pair.
    every = [(n, v["peak_torque"][0], v["ss_rms"][0])
             for n, v in table.items() if n != "PSEC (proposed)"]

    dominators = [n for n, pk, rms in every if pk <= pk_p * 1.0001 and rms <= rms_p * 1.0001]
    acc = min(consts, key=lambda r: abs(r[2] - rms_p))
    peak = min(consts, key=lambda r: abs(r[1] - pk_p))
    shortfall = min(max(100 * (pk_p - pk) / pk, 100 * (rms_p - rms) / rms)
                    for _, pk, rms in consts)

    rep = dict(
        scenario=scenario_name,
        dominated_by=dominators,
        matched_accuracy=dict(baseline=acc[0], peak_reduction_pct=100 * (pk_p - acc[1]) / acc[1]),
        matched_peak=dict(baseline=peak[0], rms_reduction_pct=100 * (rms_p - peak[2]) / peak[2]),
        closest_constant_shortfall_pct=-shortfall,
    )
    print(f"\n  domination: {'DOMINATED by ' + dominators[0] if dominators else 'none'}")
    print(f"  at matched accuracy ({acc[0]}): peak torque {rep['matched_accuracy']['peak_reduction_pct']:+.1f}%")
    print(f"  at matched peak     ({peak[0]}): ss-RMS     {rep['matched_peak']['rms_reduction_pct']:+.1f}%")
    print(f"  closest constant gain falls short by {-shortfall:.1f}% on its better coordinate")
    return rep


def reaching_preflight() -> dict[str, dict]:
    """Theorem 1's condition for every benchmarked surface at the configured gains.

    Raises before any simulation if a surface with a certified input-coefficient
    bound violates ``eta > sup|lambda| * D_i`` on some axis. The condition covers
    the matched disturbance only, not the S2 inertia mismatch or the S4 noise.
    """
    return {name: check_reaching_condition(CascadedController(s)) for name, s in surfaces()}


def main(tune: bool) -> None:
    print(f"gain cap for every surface: {DEFAULT_GAIN_CAP} rad/s")
    print(f"disturbance phase draws: {len(PHASES)}   workers: {max(cpu_count()-2, 1)}")
    reaching = reaching_preflight()
    for name, m in reaching.items():
        if m["certified"]:
            print(f"  reaching margin eta - sup|lambda|*D  {name:<30}"
                  + "  ".join(f"{a} {v:+.3f}" for a, v in zip(AXES, m["theorem"])))
        else:
            print(f"  reaching condition not certified    {name:<30}(unbounded input coefficient)")

    jobs = [(n, s, sc) for sc in SCENARIOS for n, s in surfaces()]
    with Pool(max(cpu_count() - 2, 1)) as pool:
        raw = pool.map(_job, jobs)

    tables: dict[str, dict[str, dict]] = {sc.name: {} for sc in SCENARIOS}
    for name, scen, metrics in raw:
        tables[scen][name] = metrics

    report = {}
    for sc in SCENARIOS:
        t = tables[sc.name]
        print("\n" + "=" * 92)
        print(f"{sc.name}   (e0 = {sc.e0} rad, inertia x{sc.inertia_scale}, "
              f"noise {sc.noise_att} rad / {sc.noise_rate} rad/s)")
        print("=" * 92)
        print("  %-24s %20s %22s %16s" % ("surface", "peak (mN.m)", "ss-RMS (mrad)", "chatter (N.m/s)"))
        for name in t:
            print("  %-24s %20s %22s %16s"
                  % (name, _fmt(t[name]["peak_torque"], 1.0, 1),
                     _fmt(t[name]["ss_rms"], 1e3, 4),
                     _fmt(t[name]["chatter"], 1e-3, 2)))
        report[sc.name] = domination_report(t, sc.name)

    # initial-condition sweep on the nominal scenario
    print("\n" + "=" * 92)
    print("INITIAL-CONDITION SWEEP (nominal plant)")
    print("=" * 92)
    sweep_jobs = [(n, s, Scenario(f"e0={e0}", e0=e0))
                  for e0 in E0_SWEEP for n, s in surfaces()
                  if n in ("Linear c=14", "Linear c=24", "PSEC (proposed)")]
    with Pool(max(cpu_count() - 2, 1)) as pool:
        sweep_raw = pool.map(_job, sweep_jobs)
    sweep: dict[str, dict] = {}
    for name, scen, metrics in sweep_raw:
        sweep.setdefault(scen, {})[name] = metrics
    print("  %-10s %-24s %18s %20s" % ("e0 (rad)", "surface", "peak (mN.m)", "ss-RMS (mrad)"))
    for e0 in E0_SWEEP:
        key = f"e0={e0}"
        for name in ("Linear c=14", "Linear c=24", "PSEC (proposed)"):
            print("  %-10s %-24s %18s %20s"
                  % (e0, name, _fmt(sweep[key][name]["peak_torque"], 1.0, 1),
                     _fmt(sweep[key][name]["ss_rms"], 1e3, 4)))

    payload = dict(
        gain_cap=DEFAULT_GAIN_CAP,
        psec_parameters=PSEC_KW,
        phases=len(PHASES),
        reaching_condition=reaching,
        scenarios={k: {n: {m: list(v) for m, v in mv.items()} for n, mv in t.items()}
                   for k, t in tables.items()},
        sweep={k: {n: {m: list(v) for m, v in mv.items()} for n, mv in t.items()}
               for k, t in sweep.items()},
        domination=report,
    )
    out = RESULTS / "benchmark.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="run the separate tuning utility")
    main(ap.parse_args().tune)