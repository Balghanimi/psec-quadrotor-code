"""Step 6B-1 ADDENDUM PILOT (diagnostic only): the pre-registered fallback "quasi-random (Sobol) sampling with local
refinement", run at the same 480-candidate budget, phase and evaluator as pilot v0.1 so that it can be compared,
within each family, with the v0.1 RANDOM and NSGA runs. Every candidate is archived, valid or not.

    python run_opt_addendum.py <addendum_protocol.json> <out_dir> addendum
    python run_opt_addendum.py <addendum_protocol.json> <out_dir> smoke      (tiny budgets, throwaway output)
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import numpy as np
from scipy.stats import qmc

import opt_eval as oe
from run_opt_pilot import Archive, pilot_feasible

E0S = ("0.1", "0.2", "0.3", "0.5")


def per_e0_front_union(recs: list[dict], settle_max: float) -> list[dict]:
    """Union over e0 of the non-dominated sets in (peak_e0, log10 rms) among pilot-feasible records."""
    feas = [r for r in recs if pilot_feasible(r, settle_max)]
    keep = set()
    for e0 in E0S:
        P = np.array([[r["runs"][e0]["peak_mNm"], math.log10(r["rms_true_mrad"])] for r in feas])
        best = math.inf
        for i in np.lexsort((P[:, 1], P[:, 0])):
            if P[i, 1] < best:
                keep.add(feas[i]["record_id"])
                best = P[i, 1]
    return sorted((r for r in feas if r["record_id"] in keep), key=lambda r: r["record_id"])


def sobol_refine(archive: Archive, family: str, seed: int, cfg: dict) -> dict:
    spec = oe.FAMILIES[family]
    lo, hi = np.array(spec["lo"], float), np.array(spec["hi"], float)
    d, batch = len(lo), cfg["log_batch"]
    run = dict(run_id=f"{family}|SOBOL_REFINE|s{seed}", method="SOBOL_REFINE", seed=seed, count=0)
    t0 = time.perf_counter()
    seen: list[dict] = []
    gen = 0
    # stage 1: scrambled Sobol over the family box (2^m points)
    X1 = qmc.scale(qmc.Sobol(d=d, scramble=True, seed=cfg["stage1_seed_base"] + seed).random_base2(cfg["stage1_log2_n"]), lo, hi)
    for k in range(0, len(X1), batch):
        gen += 1
        seen += archive.batch(family, X1[k:k + batch], run, gen)
    # stage 2: local Sobol clouds around the current per-e0 front union, shrinking half-width
    for rnd, (n2, h) in enumerate(zip(cfg["refine_round_sizes"], cfg["refine_half_widths"]), start=1):
        F = per_e0_front_union(seen, archive.settle_max)
        m = int(math.ceil(math.log2(max(n2, 2))))
        V = 2.0 * qmc.Sobol(d=d, scramble=True, seed=cfg["refine_seed_base"] + 100 * seed + rnd).random_base2(m)[:n2] - 1.0
        if not F:
            X2 = qmc.scale((V + 1.0) / 2.0, lo, hi)          # no feasible design yet: fall back to global points
        else:
            centres = np.array([F[j % len(F)]["x"] for j in range(n2)], float)
            X2 = np.clip(centres + h * V * (hi - lo), lo, hi)
        for k in range(0, len(X2), batch):
            gen += 1
            seen += archive.batch(family, X2[k:k + batch], run, gen)
        archive.f_pop.write(json.dumps(dict(run_id=run["run_id"], refine_round=rnd, front_union_size=len(F), half_width=h,
                                            centres=[r["record_id"] for r in F])) + "\n")
        archive.f_pop.flush()
    return dict(run_id=run["run_id"], evaluations=run["count"], wall_s=time.perf_counter() - t0)


def main(protocol_path: str, out_dir: str, mode: str) -> None:
    proto = json.loads(Path(protocol_path).read_text())
    proto_sha = hashlib.sha256(Path(protocol_path).read_bytes()).hexdigest()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    A = proto["addendum"]
    cfg = dict(A["sobol_refine"]) if mode == "addendum" else dict(A["smoke"])
    tag = "" if mode == "addendum" else "_smoke"
    archive = Archive(out, A["training_phase_rad"], A["pilot_settle_max_s"], use_cache=True, tag=tag)
    log = open(out / f"pilot_log_{mode}.jsonl", "a")
    for item in (A["runs"] if mode == "addendum" else A["smoke_runs"]):
        res = sobol_refine(archive, item["family"], item["seed"], cfg)
        res.update(protocol_sha256=proto_sha, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
        log.write(json.dumps(res) + "\n"); log.flush()
        print(json.dumps(res), flush=True)
    archive.pool.close()


if __name__ == "__main__":
    main(*sys.argv[1:4])
