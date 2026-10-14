"""Step 6B-1 DIAGNOSTIC PILOT (not the optimisation campaign; results are not evidence of any ranking).

Compares, at equal evaluation counts, five-objective NSGA-II, five-objective NSGA-III, two-objective NSGA-II
and Latin-hypercube random sampling on two families (PSEC_U, TSM), plus the 1-D linear grid. Every evaluated
candidate is archived (valid or not) with the information needed to reproduce it.

    python run_opt_pilot.py <protocol.json> <out_dir> pilot
    python run_opt_pilot.py <protocol.json> <out_dir> determinism
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.callback import Callback
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions
from scipy.stats import qmc

import opt_eval as oe

PEN = 1e9


def lhs(family: str, n: int, seed: int) -> np.ndarray:
    spec = oe.FAMILIES[family]
    return qmc.scale(qmc.LatinHypercube(d=len(spec["lo"]), seed=seed).random(n), spec["lo"], spec["hi"])


def pilot_feasible(rec: dict, settle_max: float) -> bool:
    return bool(rec["valid"] and rec["feasible"] and all(s <= settle_max for s in oe.settles(rec)))


def constraint(rec: dict, settle_max: float) -> float:
    if not rec["valid"]:
        return 1e3 + len(rec["violations"])
    if not rec["feasible"]:
        return 1e2 + rec["failure"].count("e0=")
    return float(sum(50.0 if not math.isfinite(s) else max(0.0, s - settle_max) for s in oe.settles(rec)))


def objectives(rec: dict, kind: str, settle_max: float) -> list[float]:
    n = 5 if kind == "5obj" else 2
    if not pilot_feasible(rec, settle_max):
        return [PEN] * n
    lr, P = math.log10(rec["rms_true_mrad"]), oe.peaks(rec)
    return [lr] + P if kind == "5obj" else [lr, math.log10(math.exp(np.mean(np.log(P))))]


def _job(args):
    family, x, phase = args
    return oe.evaluate(family, x, phase)


class Archive:
    def __init__(self, out: Path, phase: float, settle_max: float, use_cache: bool = True, tag: str = ""):
        self.pool = Pool(4)
        self.phase, self.settle_max, self.use_cache = phase, settle_max, use_cache
        self.cache: dict = {}
        self.f_eval = open(out / f"pilot_evals{tag}.jsonl", "a")
        self.f_run = open(out / f"pilot_runs{tag}.jsonl", "a")
        self.f_pop = open(out / f"pilot_pops{tag}.jsonl", "a")
        self.next_id = 0

    def batch(self, family: str, X: np.ndarray, run: dict, gen: int) -> list[dict]:
        keys = [(family, tuple(np.round(np.asarray(x, float), 12))) for x in X]
        todo = [i for i, k in enumerate(keys) if not (self.use_cache and k in self.cache)]
        new = self.pool.map(_job, [(family, list(map(float, X[i])), self.phase) for i in todo], chunksize=1)
        for i, rec in zip(todo, new):
            rec["record_id"] = self.next_id
            self.next_id += 1
            self.f_eval.write(json.dumps(rec) + "\n")
            self.cache[keys[i]] = rec
        self.f_eval.flush()
        recs = []
        for j, k in enumerate(keys):
            rec = self.cache[k]
            cached = j not in todo
            row = dict(run_id=run["run_id"], family=family, method=run["method"], seed=run["seed"], gen=gen,
                       eval_index=run["count"], record_id=rec["record_id"], cached=cached,
                       pilot_feasible=pilot_feasible(rec, self.settle_max), cv=constraint(rec, self.settle_max),
                       F5=objectives(rec, "5obj", self.settle_max), F2=objectives(rec, "2obj", self.settle_max))
            run["count"] += 1
            self.f_run.write(json.dumps(row) + "\n")
            recs.append(rec)
        self.f_run.flush()
        return recs


class PilotProblem(Problem):
    def __init__(self, archive: Archive, family: str, kind: str, run: dict):
        spec = oe.FAMILIES[family]
        super().__init__(n_var=len(spec["lo"]), n_obj=5 if kind == "5obj" else 2, n_ieq_constr=1,
                         xl=np.array(spec["lo"], float), xu=np.array(spec["hi"], float))
        self.archive, self.family, self.kind, self.run, self.gen = archive, family, kind, run, 0

    def _evaluate(self, X, out, *args, **kwargs):
        self.gen += 1
        recs = self.archive.batch(self.family, X, self.run, self.gen)
        sm = self.archive.settle_max
        out["F"] = np.array([objectives(r, self.kind, sm) for r in recs], float)
        out["G"] = np.array([[constraint(r, sm)] for r in recs], float)


class PopLogger(Callback):
    def __init__(self, archive: Archive, run: dict):
        super().__init__()
        self.archive, self.run = archive, run

    def notify(self, algorithm):
        self.archive.f_pop.write(json.dumps(dict(run_id=self.run["run_id"], gen=algorithm.n_gen,
                                                 X=algorithm.pop.get("X").tolist(), F=algorithm.pop.get("F").tolist(),
                                                 CV=algorithm.pop.get("CV").ravel().tolist())) + "\n")
        self.archive.f_pop.flush()


def run_method(archive: Archive, family: str, method: str, seed: int, pop: int, ngen: int, x0: np.ndarray) -> dict:
    run = dict(run_id=f"{family}|{method}|s{seed}", method=method, seed=seed, count=0)
    t0 = time.perf_counter()
    if method == "RANDOM":
        X = np.vstack([x0, lhs(family, pop * ngen - len(x0), 20000 + seed)])
        for g in range(ngen):
            archive.batch(family, X[g * pop:(g + 1) * pop], run, g + 1)
    elif method == "GRID":
        archive.batch(family, x0, run, 1)
    else:
        kind = "5obj" if method.endswith("_5") else "2obj"
        ops = dict(pop_size=pop, sampling=x0, crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20),
                   eliminate_duplicates=True)
        if method.startswith("NSGA3"):
            algo = NSGA3(ref_dirs=get_reference_directions("das-dennis", 5, n_partitions=3), **ops)
        else:
            algo = NSGA2(**ops)
        minimize(PilotProblem(archive, family, kind, run), algo, ("n_gen", ngen), seed=seed, verbose=False,
                 callback=PopLogger(archive, run))
    return dict(run_id=run["run_id"], evaluations=run["count"], wall_s=time.perf_counter() - t0)


def main(protocol_path: str, out_dir: str, mode: str) -> None:
    proto = json.loads(Path(protocol_path).read_text())
    proto_sha = hashlib.sha256(Path(protocol_path).read_bytes()).hexdigest()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    P = proto["pilot"]
    phase, settle_max, pop, ngen = P["training_phase_rad"], P["pilot_settle_max_s"], P["pop"], P["generations"]
    log = open(out / f"pilot_log_{mode}.jsonl", "a")
    if mode == "pilot":
        archive = Archive(out, phase, settle_max)
        for item in P["runs"]:
            family, method, seed = item["family"], item["method"], item["seed"]
            if method == "GRID":
                x0 = np.array([[c] for c in P["linear_grid"]], float)
            else:
                x0 = lhs(family, pop, 10000 + seed)
            res = run_method(archive, family, method, seed, pop, ngen, x0)
            res.update(protocol_sha256=proto_sha, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
            log.write(json.dumps(res) + "\n"); log.flush()
            print(json.dumps(res), flush=True)
    elif mode == "determinism":
        d = P["determinism_check"]
        archive = Archive(out, phase, settle_max, use_cache=False, tag="_determinism")
        res = run_method(archive, d["family"], d["method"], d["seed"], pop, d["generations"], lhs(d["family"], pop, 10000 + d["seed"]))
        res.update(protocol_sha256=proto_sha)
        log.write(json.dumps(res) + "\n"); print(json.dumps(res), flush=True)
    archive.pool.close()


if __name__ == "__main__":
    main(*sys.argv[1:4])
