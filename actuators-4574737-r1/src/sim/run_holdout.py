"""Step 6B-b holdout driver (protocol holdout-6Bb-v1.0). Runs ONLY the run specifications generated from the frozen
holdout protocol: the main holdout grid and the predeclared focused studies. No selection or tuning happens here.

usage:
  python run_holdout.py <holdout_protocol.json> <out_dir> <study> [--max-wall-min M] [--max-batches N] [--only-count]
  study: main | sampling | noise_amp | r2_3 | r1_3 | r2_1 | all
Every run is one JSONL line (ok or failed) in <out_dir>/<study>.jsonl, keyed by a deterministic run id; resuming skips
finished ids. Exit 0 = study complete, 3 = stopped at a limit (re-run to resume).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import holdout_sim as hs  # noqa: E402
import opt_eval as oe  # noqa: E402
import run_rebaseline as rb  # noqa: E402
from psec_surface import PSECSurface  # noqa: E402

STUDIES = ("main", "sampling", "noise_amp", "r2_3", "r1_3", "r2_1")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    raw = path.read_text()
    parts = raw.split("\n")
    good = []
    for i, l in enumerate(parts):
        if not l.strip():
            continue
        try:
            good.append(json.loads(l))
        except json.JSONDecodeError:
            if any(q.strip() for q in parts[i + 1:]):
                raise RuntimeError(f"corrupt line {i} in {path}")
            tmp = path.with_name(path.name + ".tmp")           # torn final line: rewrite the good prefix atomically
            tmp.write_text("".join(json.dumps(g) + "\n" for g in good))
            os.replace(tmp, path)
            break
    return good


def build_surface(sd: dict):
    if sd["type"] == "decode":
        surf, _, viol = oe.decode(sd["family"], sd["x"])
        if viol:
            raise ValueError(f"invalid design: {viol}")
        return surf
    if sd["type"] == "ref":
        return rb.SURFACES[sd["name"]]
    if sd["type"] == "psec_params":
        return PSECSurface(alpha=sd["alpha"], beta=sd["beta"], gamma=sd["gamma"], weight=sd["weight"])
    raise KeyError(sd["type"])


def _work(spec):
    try:
        surf = build_surface(spec["surface"])
    except Exception as exc:
        return dict(spec, ok=False, failed=f"surface: {type(exc).__name__}: {exc}", wall_s=0.0, cpu_s=0.0)
    return hs.run_spec(spec, surf)


def run_id(sp: dict) -> str:
    ov = json.dumps(sp.get("overrides") or {}, sort_keys=True)
    return (f"{sp['study']}|{sp['design']}|{sp['scen']}|e0={sp['e0']}|k={sp['phase_index']}|Ts={sp['Ts']}|nsub={sp['n_sub']}|"
            f"{sp['noise_mode']}|ns={sp['noise_scale']}|ds={sp['dist_scale']}|ov={ov}|{sp['length']}")


def specs_for(P: dict, study: str) -> list:
    H = P["holdout"]
    phases, seeds = H["phases_rad"], H["seeds"]
    D = {d["id"]: d for d in P["designs"]}
    base = dict(Ts=5e-4, n_sub=1, noise_mode="per_sample", noise_scale=1.0, dist_scale=1.0, overrides=None)
    out = []

    def add(study_, d, scen, e0, k, **kw):
        sp = dict(base, study=study_, design=d["id"], family=d["family"], surface=d["surface"], scen=scen, e0=e0,
                  phase_index=k, phase=phases[k], seed=seeds[k], length="full" if e0 == 0.3 else "transient")
        sp.update(kw)
        sp["id"] = run_id(sp)
        out.append(sp)

    M = P["studies"]
    if study == "main":
        for d in P["designs"]:
            for scen in M["main"]["scenarios"]:
                for e0 in M["main"]["e0"]:
                    for k in range(len(phases)):
                        add("main", d, scen, e0, k)
    elif study == "sampling":
        S = M["sampling"]
        for did in P["representative_designs"]:
            for k in S["phase_indices"]:
                for Ts in S["Ts_s"]:
                    nsub = int(round(Ts / S["plant_step_s"]))
                    add("sampling", D[did], "S1", 0.3, k, Ts=Ts, n_sub=nsub)
                    add("sampling", D[did], "S4", 0.3, k, Ts=Ts, n_sub=nsub, noise_mode="per_sample")
                    if abs(Ts - 5e-4) > 1e-12:
                        add("sampling", D[did], "S4", 0.3, k, Ts=Ts, n_sub=nsub, noise_mode="fixed_psd")
    elif study == "noise_amp":
        S = M["noise_amp"]
        for did in P["representative_designs"]:
            for ns in S["noise_scales"]:
                for k in range(len(phases)):
                    add("noise_amp", D[did], "S4", 0.3, k, noise_scale=ns)
    elif study == "r2_3":
        S = M["r2_3"]
        for v in S["variants"]:
            if not v["admissible"]:                       # recorded in the protocol, never simulated
                continue
            d = dict(id=v["id"], family=v["family"], surface=v["surface"])
            for e0 in S["e0"]:
                for k in S["phase_indices"]:
                    add("r2_3", d, "S1", e0, k)
    elif study in ("r1_3", "r2_1"):
        S = M[study]
        for did in P["representative_designs"]:
            for var in S["variants"]:
                for e0 in S["e0"]:
                    for k in S["phase_indices"]:
                        add(study, D[did], "S1", e0, k, overrides=var.get("overrides"), dist_scale=var.get("dist_scale", 1.0))
    else:
        raise KeyError(study)
    ids = [s["id"] for s in out]
    if len(ids) != len(set(ids)):
        raise RuntimeError(f"duplicate run ids in {study}")
    return out


def run_study(P, out: Path, study: str, deadline: float, max_batches, pool, proto_sha: str) -> bool:
    path = out / f"{study}.jsonl"
    done = {r["id"] for r in read_jsonl(path)}
    todo = [s for s in specs_for(P, study) if s["id"] not in done]
    t0 = time.time()
    B, nb, complete = P["execution"]["batch"], 0, True
    for i in range(0, len(todo), B):
        if time.time() > deadline or (max_batches is not None and nb >= max_batches):
            complete = False
            break
        res = pool.map(_work, todo[i:i + B], chunksize=1)
        with open(path, "a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
            f.flush()
            os.fsync(f.fileno())
        nb += 1
    with open(out / "jobs.jsonl", "a") as f:
        f.write(json.dumps(dict(study=study, start_utc=None, end_utc=utc(), wall_s=time.time() - t0, batches=nb, complete=complete,
                                remaining_before=len(todo), protocol_sha256=proto_sha,
                                code_sha256={n: sha(_HERE / n) for n in P["code_files"]})) + "\n")
    return complete


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol"); ap.add_argument("out"); ap.add_argument("study")
    ap.add_argument("--max-wall-min", type=float, default=100.0)
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--only-count", action="store_true")
    a = ap.parse_args()
    pp = Path(a.protocol)
    P = json.loads(pp.read_text())
    proto_sha = sha(pp)
    for n, h in P["code_sha256"].items():
        if sha(_HERE / n) != h:
            raise SystemExit(f"code hash mismatch for {n}: refusing to run")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    studies = STUDIES if a.study == "all" else (a.study,)
    if a.only_count:
        for st in studies:
            sp = specs_for(P, st)
            done = {r["id"] for r in read_jsonl(out / f"{st}.jsonl")}
            print(st, "specs", len(sp), "done", len(done & {s['id'] for s in sp}))
        return 0
    deadline = time.time() + 60.0 * a.max_wall_min
    ok = True
    with mp.get_context("fork").Pool(P["execution"]["workers"]) as pool:
        for st in studies:
            if not run_study(P, out, st, deadline, a.max_batches, pool, proto_sha):
                ok = False
                break
    print(json.dumps(dict(study=a.study, complete=ok, utc=utc())), flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
