"""Step 6B-a two-phase training evaluator (protocol opt-v1.0). Wraps opt_eval (unchanged, sha256 ee3e2567...).

Phase A = 0.2*pi: opt_eval.evaluate -> e0 = 0.3 for 15 s (RMS [10,15) s, HF, lambda, effective slope, cap/floor
          activity, peak, settle) and 3 s runs at e0 = 0.1, 0.2, 0.5 (peak, settle).
Phase B = 1.1*pi: four 3 s transient runs at e0 = 0.1, 0.2, 0.3, 0.5 (peak, peak time/axis, settle), computed with the
          same simulate() and the same peak / settle definitions as opt_eval.
Frozen aggregation (opt-v1.0): primary peak_e0 = mean of the phase-A and phase-B peaks; worst-phase peak = max of
          the two (recorded, used only for sensitivity); RMS from phase A only.
Feasible (primary) = valid parameters, all eight runs finite, settle_e0 <= 3.0 s for every e0 at BOTH phases.
"""

from __future__ import annotations

import math
import time

import numpy as np

import opt_eval as oe

PHASE_A = 0.2 * math.pi
PHASE_B = 1.1 * math.pi
SETTLE_MAX = 3.0
E0S = oe.E0S
KEYS = tuple(str(e) for e in E0S)


def transient(surface, e0: float, phase: float, Ts: float = oe.TS) -> dict:
    """3 s run (samples 0..6000): peak exactly as in opt_eval.evaluate, settle by opt_eval._settle."""
    tau, err, ed, lam = oe.simulate(surface, e0, oe.N_TR, phase, Ts)
    tr = np.abs(tau[:oe.N_TR])
    k = int(np.argmax(tr.max(axis=1)))
    return dict(ok=True, peak_mNm=float(tr.max() * 1e3), peak_time_s=k * Ts, peak_axis=int(np.argmax(tr[k])),
                settle_s=oe._settle(err, Ts))


def evaluate_training(family: str, x) -> dict:
    t0, c0 = time.perf_counter(), time.process_time()
    A = oe.evaluate(family, x, PHASE_A)
    rec = dict(family=family, x=A["x"], params=A["params"], valid=A["valid"], violations=A["violations"],
               phase_A_rad=PHASE_A, phase_B_rad=PHASE_B, A=A, B={}, failures=[])
    if A["valid"] and A["feasible"]:
        surf, _, _ = oe.decode(family, x)
        for e0 in E0S:
            try:
                rec["B"][str(e0)] = transient(surf, e0, PHASE_B)
            except (FloatingPointError, ValueError) as exc:
                rec["B"][str(e0)] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
                rec["failures"].append(f"B e0={e0}: {type(exc).__name__}")
    elif A["valid"]:
        rec["failures"].append(f"A: {A['failure']}")
    finite = A["valid"] and A["feasible"] and all(rec["B"].get(k, {}).get("ok") for k in KEYS)
    rec["finite"] = bool(finite)
    if finite:
        pa = {k: A["runs"][k]["peak_mNm"] for k in KEYS}
        pb = {k: rec["B"][k]["peak_mNm"] for k in KEYS}
        rec["peak_A_mNm"], rec["peak_B_mNm"] = pa, pb
        rec["peak_mean_mNm"] = {k: 0.5 * (pa[k] + pb[k]) for k in KEYS}
        rec["peak_worst_mNm"] = {k: max(pa[k], pb[k]) for k in KEYS}
        rec["settle_A_s"] = {k: A["runs"][k]["settle_s"] for k in KEYS}
        rec["settle_B_s"] = {k: rec["B"][k]["settle_s"] for k in KEYS}
        rec["settle_max_s"] = {k: max(rec["settle_A_s"][k], rec["settle_B_s"][k]) for k in KEYS}
        for f in ("rms_true_mrad", "rms_true_alt_mrad", "hf10_mNm", "hf50_mNm", "lambda_range", "max_feedforward_slope",
                  "modified_fraction_steady"):
            rec[f] = A[f]
        rec["feasible"] = bool(all(s <= SETTLE_MAX for s in rec["settle_max_s"].values()))
    else:
        rec["feasible"] = False
    rec["wall_s"], rec["cpu_s"] = time.perf_counter() - t0, time.process_time() - c0
    return rec
