"""Step-2b evidence audit: the benchmark's five paired disturbance phases, all upsets.

Re-uses run_robustness_check.job unchanged. Phase B_i = 2*pi*i/5 is paired with noise seed i,
the convention of benchmark.simulate_ensemble. Every (scenario, e0, phase, seed) is run
for both inner-loop laws and both surfaces, so all comparisons are paired.

    python run_phase_audit.py <out_dir>
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import numpy as np

from run_robustness_check import SURFACES, job

PHASES = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)     # as in run_benchmark.PHASES


def specs():
    return [(kind, surf, scen, e0, float(ph), i, 5e-4, 1, None)
            for scen in ("S1", "S2", "S4") for e0 in (0.1, 0.2, 0.3, 0.5)
            for kind in ("approx", "exact") for surf in SURFACES for i, ph in enumerate(PHASES)]


def main(out_dir: str) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    jobs = specs()
    t0 = time.perf_counter()
    with Pool(4) as pool:
        results = pool.map(job, jobs, chunksize=1)
    print(f"{len(jobs)} runs in {time.perf_counter() - t0:.1f} s wall")
    (out / "phase_audit.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {out / 'phase_audit.json'}")


if __name__ == "__main__":
    main(sys.argv[1])
