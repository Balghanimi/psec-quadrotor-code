"""Step 6B-a campaign driver (protocol opt-v1.0): SOBOL_REFINE training with the two-phase evaluator, and model
selection. There is deliberately NO holdout code path in this file (Step 6B-b is separately authorised).

usage:
  python run_campaign.py <protocol.json> <out_dir> smoke <family>
  python run_campaign.py <protocol.json> <out_dir> train <family> <seed|grid>
  python run_campaign.py <protocol.json> <out_dir> train-all
  python run_campaign.py <protocol.json> <out_dir> ms <family>
  python run_campaign.py <protocol.json> <out_dir> ms-all
options: --max-wall-min M (stop cleanly before the next batch once M minutes have elapsed; re-run to resume)
         --max-batches N, --cfg-override JSON (preflight testing only; refused for the campaign output directory)
exit code 0 = requested work complete; 3 = stopped at a limit (resume by re-running the same command).

Archive: one JSONL line per PROPOSED candidate, in sequence order: status "invalid" (decode violations listed),
"cache_hit" (duplicate of an evaluated vector, ref_seq given) or "evaluated" (full two-phase record). Lines of a batch
are written together and fsync'ed; a torn final line is dropped on resume; generation is deterministic, so resuming
reproduces exactly the sequence an uninterrupted run would produce. The budget counts NEW VALID SIMULATIONS only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import time
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import numpy as np
import scipy
from scipy.stats import qmc

import campaign_eval as ce
import opt_eval as oe

E0K = ce.KEYS
CAMPAIGN_OUT_MARKER = "CAMPAIGN_OUTPUT_DIR"          # a file of this name marks the real campaign directory


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


CODE_FILES = ("run_campaign.py", "campaign_eval.py", "opt_eval.py", "run_rebaseline.py", "controller.py",
              "exact_kinematics.py", "psec_surface.py", "baselines.py", "benchmark.py")


def code_hashes() -> dict:
    return {f: sha(_HERE / f) for f in CODE_FILES}


def versions() -> dict:
    import opensmc
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                opensmc=getattr(opensmc, "__version__", "?"))


def fail(msg: str):
    raise RuntimeError(msg)


def atomic_write(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_jsonl(path: Path, repair: bool = False) -> list:
    """Parse JSONL. A torn FINAL line is dropped (file rewritten atomically if repair=True); corruption elsewhere raises."""
    if not path.exists():
        return []
    raw = path.read_text()
    parts = raw.split("\n")
    good, torn = [], False
    for i, l in enumerate(parts):
        if not l.strip():
            continue
        try:
            good.append(json.loads(l))
        except json.JSONDecodeError:
            if any(q.strip() for q in parts[i + 1:]):
                fail(f"corrupt line {i} in {path}")
            torn = True
    if repair and (torn or (raw and not raw.endswith("\n"))):
        atomic_write(path, "".join(json.dumps(l) + "\n" for l in good))
    return good


def append_jsonl(path: Path, objs: list):
    with open(path, "a") as f:
        for o in objs:
            f.write(json.dumps(o) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ---------------------------------------------------------------------------------------------------------------
def assert_separation(C: dict) -> dict:
    """Training and model-selection cases must be disjoint from the Step-5 benchmark and the reserved holdout."""
    sep, ms = C["separation"], C["ms"]
    train = [ce.PHASE_A, ce.PHASE_B]
    if not all(abs(a - b) < 1e-12 for a, b in zip(train, C["training_phases_rad"], strict=True)):
        fail("evaluator phases != protocol")
    sel = ms["S1_phases_rad"] + [ms["S2_phase_rad"], ms["S4_phase_rad"]]
    banned = sep["step5_benchmark_phases_rad"] + sep["reserved_holdout_phases_rad"]
    for p in train + sel:
        if not all(abs(p - b) > 1e-9 for b in banned):
            fail(f"phase {p} collides with benchmark/holdout")
    for p in train:
        if not all(abs(p - q) > 1e-9 for q in sel):
            fail(f"training phase {p} collides with model selection")
    seeds_banned = set(sep["step5_benchmark_seeds"]) | set(sep["reserved_holdout_seeds"])
    if set(ms["S4_seeds"]) & seeds_banned:
        fail("model-selection noise seeds collide with benchmark/holdout")
    return dict(training=train, model_selection=sel, banned_phases=len(banned), banned_seeds=sorted(seeds_banned), ok=True)


def keyof(x) -> tuple:
    return tuple(np.round(np.asarray(x, float), 12).tolist())


def front_ids(recs: list[dict], e0: str, rule: str = "mean") -> list:
    """Non-dominated set in (peak_<rule>[e0], log10 rms) among the given records (each has 'rid')."""
    if not recs:
        return []
    P = np.array([[r[f"peak_{rule}_mNm"][e0], math.log10(r["rms_true_mrad"])] for r in recs])
    keep, best = [], math.inf
    for i in np.lexsort((P[:, 1], P[:, 0])):
        if P[i, 1] < best:
            keep.append(recs[i]["rid"])
            best = P[i, 1]
    return keep


def _eval(args):
    family, x = args
    try:
        return ce.evaluate_training(family, x)
    except Exception as exc:                             # archived as a failure instead of aborting the campaign
        return dict(family=family, x=[float(v) for v in x], valid=True, violations=[], A={}, B={}, finite=False, feasible=False,
                    failures=[f"exception {type(exc).__name__}: {exc}"], traceback=traceback.format_exc(), wall_s=0.0, cpu_s=0.0)


def _eval_ms(args):
    family, x, phase = args
    t0, c0 = time.perf_counter(), time.process_time()
    try:
        r = oe.evaluate(family, x, phase)
    except Exception as exc:
        r = dict(family=family, x=[float(v) for v in x], valid=True, feasible=False, runs={},
                 failure=f"exception {type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    r["cpu_s"], r["wall_total_s"] = time.process_time() - c0, time.perf_counter() - t0
    return r


# ---------------------------------------------------------------------------------------------------------------
class Archive:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lines: list[dict] = read_jsonl(path, repair=True)
        for k, l in enumerate(self.lines):
            if l["seq"] != k:
                fail(f"sequence gap in {path}")
        self.keys = {keyof(l["x"]): l["seq"] for l in self.lines if l["status"] == "evaluated"}
        self.f = open(path, "a")

    def stage_lines(self, stage):
        return [l for l in self.lines if l["stage"] == stage]

    def append(self, lines: list[dict]):
        for l in lines:
            self.f.write(json.dumps(l) + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())
        self.lines += lines
        for l in lines:
            if l["status"] == "evaluated":
                self.keys[keyof(l["x"])] = l["seq"]


class Runner:
    def __init__(self, C: dict, out: Path, deadline: float, max_batches: int | None, pool):
        self.C, self.out, self.deadline, self.max_batches, self.pool = C, out, deadline, max_batches, pool
        self.batches = 0

    def limit(self) -> bool:
        return time.time() > self.deadline or (self.max_batches is not None and self.batches >= self.max_batches)

    def run_stage(self, arch: Archive, family: str, stage: str, gen, target: int) -> bool:
        """Propose candidates in order until `target` new valid simulations exist for this stage."""
        mine = arch.stage_lines(stage)
        done = sum(l["status"] == "evaluated" for l in mine)
        idx = len(mine)
        B = self.C["batch"]
        while done < target:
            if self.limit():
                return False
            lines, todo, pending = [], [], {}
            while len(todo) < min(B, target - done):
                x, meta = gen(idx)
                x = [float(v) for v in x]
                _, _, viol = oe.decode(family, x)
                line = dict(seq=len(arch.lines) + len(lines), stage=stage, idx=idx, x=x, **meta)
                k = keyof(x)
                if viol:
                    line.update(status="invalid", violations=viol)
                elif k in arch.keys or k in pending:
                    line.update(status="cache_hit", ref_seq=arch.keys.get(k, pending.get(k)))
                else:
                    line.update(status="evaluated")
                    pending[k] = line["seq"]
                    todo.append(line)
                lines.append(line)
                idx += 1
            recs = self.pool.map(_eval, [(family, l["x"]) for l in todo], chunksize=1)
            for l, r in zip(todo, recs):
                l["record"] = r
            arch.append(lines)
            done += len(todo)
            self.batches += 1
        return True


def family_box(family):
    spec = oe.FAMILIES[family]
    return np.array(spec["lo"], float), np.array(spec["hi"], float)


def feasible_records(arch: Archive, stages=None, tag="") -> list[dict]:
    out = []
    for l in arch.lines:
        if l["status"] == "evaluated" and l["record"]["feasible"] and (stages is None or l["stage"] in stages):
            r = dict(l["record"])
            r["rid"] = f"{tag}{l['seq']}" if tag else l["seq"]
            r["seq"] = l["seq"]
            out.append(r)
    return out


def refine_centres(arch: Archive, prev_stages) -> list[int]:
    recs = feasible_records(arch, prev_stages)
    ids = set()
    for e0 in E0K:
        ids |= set(front_ids(recs, e0, "mean"))
    return sorted(ids)


def job_log(d: Path, entry: dict):
    entry.setdefault("versions", versions())
    append_jsonl(d / "jobs.jsonl", [entry])


# ---------------------------------------------------------------------------------------------------------------
def train(R: Runner, family: str, seed, proto_sha: str, smoke: bool = False) -> bool:
    C = R.C
    if smoke:
        d = R.out / "smoke" / family
        sm = C["smoke"]
        plan = [("sobol", sm["valid"], sm["seed_base"] + C["families"].index(family))]
    elif seed == "grid":
        d = R.out / "train" / family / "grid"
        plan = [("grid", len(set(C["linear_grid"])), None)]
    else:
        seed = int(seed)
        d = R.out / "train" / family / f"s{seed}"
        plan = [("sobol", C["stage1_valid"], C["stage1_seed_base"] + seed)]
        plan += [(f"refine{k}", n, C["refine_seed_base"] + 100 * seed + k) for k, n in enumerate(C["refine_valid"], start=1)]
    arch = Archive(d / "archive.jsonl")
    t0, c0, n0 = time.time(), time.process_time(), len(arch.lines)
    entry = dict(start_utc=utc(), family=family, seed=seed, smoke=smoke, protocol_sha256=proto_sha, code_sha256=code_hashes(),
                 lines_before=n0)
    lo, hi = family_box(family)
    dim = len(lo)
    complete = True
    stages_meta_path = d / "stages.jsonl"
    stored = {j["stage"]: j for j in read_jsonl(stages_meta_path, repair=True)}
    for k, (stage, target, sseed) in enumerate(plan):
        if stage == "grid":
            grid = C["linear_grid"]
            gen = lambda i: ([grid[i]], dict(source="grid"))
        elif stage == "sobol":
            P = qmc.scale(qmc.Sobol(d=dim, scramble=True, seed=sseed).random_base2(C["sobol_log2_block"]), lo, hi)
            gen = (lambda P: (lambda i: (P[i], dict(source=f"sobol(seed={sseed})"))))(P)
        else:
            prev = [s for s, _, _ in plan[:k]]
            prev_done = all(sum(l["status"] == "evaluated" for l in arch.stage_lines(s)) >= t for s, t, _ in plan[:k])
            if not prev_done:
                complete = False
                break
            F = refine_centres(arch, prev)
            if stage in stored:
                if stored[stage]["centres"] != F:
                    fail(f"{d}: refinement centres differ from the stored ones (non-deterministic resume)")
            else:
                append_jsonl(stages_meta_path, [dict(stage=stage, centres=F, half_width=C["half_widths"][k - 1], seed=sseed, utc=utc())])
                stored[stage] = dict(centres=F)
            V = 2.0 * qmc.Sobol(d=dim, scramble=True, seed=sseed).random_base2(C["sobol_log2_block"]) - 1.0
            h = C["half_widths"][k - 1]
            xs = {l["seq"]: np.array(l["x"]) for l in arch.lines if l["status"] == "evaluated"}
            if F:
                gen = (lambda V, F, h: (lambda i: (np.clip(xs[F[i % len(F)]] + h * V[i] * (hi - lo), lo, hi),
                                                   dict(source=f"refine(seed={sseed}, h={h})", centre_seq=F[i % len(F)]))))(V, F, h)
            else:
                gen = (lambda V: (lambda i: (lo + (V[i] + 1.0) / 2.0 * (hi - lo), dict(source="refine fallback: no feasible centre"))))(V)
        if not R.run_stage(arch, family, stage, gen, target):
            complete = False
            break
    entry.update(end_utc=utc(), wall_s=time.time() - t0, driver_cpu_s=time.process_time() - c0, lines_after=len(arch.lines),
                 new_lines=len(arch.lines) - n0, complete=complete,
                 new_worker_cpu_s=sum(l["record"]["cpu_s"] for l in arch.lines[n0:] if l["status"] == "evaluated"))
    job_log(d, entry)
    return complete


def train_complete(C, out, family, seed) -> bool:
    d = out / "train" / family / ("grid" if seed == "grid" else f"s{int(seed)}")
    p = d / "archive.jsonl"
    if not p.exists():
        return False
    lines = read_jsonl(p)
    if seed == "grid":
        return sum(l["status"] == "evaluated" for l in lines) >= len(set(C["linear_grid"]))
    need = {"sobol": C["stage1_valid"], **{f"refine{k}": n for k, n in enumerate(C["refine_valid"], start=1)}}
    return all(sum(l["status"] == "evaluated" and l["stage"] == s for l in lines) >= n for s, n in need.items())


# ---------------------------------------------------------------------------------------------------------------
def training_tags(C, family) -> list:
    return [("grid", "grid")] if family == "Linear" else [(s, f"s{s}") for s in C["seeds"]]


def load_training(C, out, family) -> list[dict]:
    recs = []
    for s, tag in training_tags(C, family):
        if not train_complete(C, out, family, s):
            fail(f"training of {family} {tag} is not complete: model selection refused")
        a = Archive(out / "train" / family / tag / "archive.jsonl")
        a.f.close()
        recs += feasible_records(a, None, tag=f"{tag}:")
    return recs


def ms(R: Runner, family: str, proto_sha: str) -> bool:
    import run_rebaseline as rb
    C, M = R.C, R.C["ms"]
    d = R.out / "ms" / family
    d.mkdir(parents=True, exist_ok=True)
    t0, c0 = time.time(), time.process_time()
    recs = load_training(C, R.out, family)
    by = {r["rid"]: r for r in recs}
    cand = set()
    if family == "Linear":                               # the grid is small: every feasible grid point is a candidate
        cand = {r["rid"] for r in recs}
    else:                                                # union over seeds of each seed's per-e0 fronts, both rules
        for _, tag in training_tags(C, family):
            sub = [r for r in recs if r["rid"].startswith(tag + ":")]
            for rule in M["front_rules"]:
                for e0 in E0K:
                    cand |= set(front_ids(sub, e0, rule))
    cand = sorted(cand, key=lambda k: (k.split(":")[0], int(k.split(":")[1])))
    cpath = d / "candidates.json"
    if cpath.exists():
        if json.loads(cpath.read_text())["candidates"] != cand:
            fail("model-selection candidate set changed")
    else:
        atomic_write(cpath, json.dumps(dict(family=family, rules=M["front_rules"], candidates=cand, n_training_feasible=len(recs),
                                            definition="Linear: all feasible grid points; others: union over seeds of per-seed per-e0 fronts (mean and worst rules)",
                                            utc=utc()), indent=1) + "\n")
    # --- MS-S1 at the three model-selection phases ------------------------------------------------------------
    s1p = d / "s1.jsonl"
    done = {(j["cand"], j["phase_index"]) for j in read_jsonl(s1p, repair=True)}
    todo = [(c, i, p) for c in cand for i, p in enumerate(M["S1_phases_rad"]) if (c, i) not in done]
    complete = True
    with open(s1p, "a") as f:
        B = C["batch"]
        for k in range(0, len(todo), B):
            if R.limit():
                complete = False
                break
            chunk = todo[k:k + B]
            res = R.pool.map(_eval_ms, [(family, by[c]["x"], p) for c, i, p in chunk], chunksize=1)
            for (c, i, p), r in zip(chunk, res):
                f.write(json.dumps(dict(cand=c, phase_index=i, phase=p, record=r)) + "\n")
            f.flush(); os.fsync(f.fileno())
            R.batches += 1
    if not complete:
        job_log(d, dict(start_utc=None, end_utc=utc(), wall_s=time.time() - t0, stage="ms_s1", complete=False, protocol_sha256=proto_sha))
        return False
    S1 = {}
    for j in read_jsonl(s1p):
        S1.setdefault(j["cand"], {})[j["phase_index"]] = j["record"]
    nph = len(M["S1_phases_rad"])
    msrec = {}
    for c in cand:
        rr = [S1[c][i] for i in range(nph)]
        ok = all(r["valid"] and r["feasible"] for r in rr)
        m = dict(cand=c, x=by[c]["x"], finite=ok)
        if ok:
            m["rms_ms_mrad"] = float(np.mean([r["rms_true_mrad"] for r in rr]))
            m["rms_ms_phases"] = [r["rms_true_mrad"] for r in rr]
            m["peak_ms_mean_mNm"] = {e: float(np.mean([r["runs"][e]["peak_mNm"] for r in rr])) for e in E0K}
            m["peak_ms_worst_mNm"] = {e: float(np.max([r["runs"][e]["peak_mNm"] for r in rr])) for e in E0K}
            m["peak_ms_phases"] = {e: [r["runs"][e]["peak_mNm"] for r in rr] for e in E0K}
            m["settle_ms_max_s"] = {e: float(np.max([r["runs"][e]["settle_s"] for r in rr])) for e in E0K}
            m["ms_feasible"] = all(v <= ce.SETTLE_MAX for v in m["settle_ms_max_s"].values())
        else:
            m["ms_feasible"] = False
        msrec[c] = m
    # --- selections (frozen rule, MS-S1 means only) -------------------------------------------------------------
    tiers = {"R": None} if family == "PSEC_R" else {"U": None}
    if family == "Linear":
        tiers = {"U": C["ms"]["linear_tiers"]["U"], "R": C["ms"]["linear_tiers"]["R"]}
    selections = {}
    for tier, cmax in tiers.items():
        pool_c = [m for m in msrec.values() if m["ms_feasible"] and (cmax is None or m["x"][0] <= cmax + 1e-12)]
        sel, order = {}, []
        for e0 in M["selection_e0_order"]:
            for L in M["rms_levels_mrad"]:
                ok = [m for m in pool_c if m["rms_ms_mrad"] <= L]
                if ok:
                    b = min(ok, key=lambda m: (m["peak_ms_mean_mNm"][e0], m["rms_ms_mrad"], m["cand"]))
                    sel[f"e0={e0}|rms<={L}"] = b["cand"]
                    order.append(b["cand"])
                else:
                    sel[f"e0={e0}|rms<={L}"] = None
            for an, Pv in M["dual_peak_anchors_mNm"].items():
                ok = [m for m in pool_c if m["peak_ms_mean_mNm"][e0] <= Pv[E0K.index(e0)]]
                if ok:
                    b = min(ok, key=lambda m: (m["rms_ms_mrad"], m["peak_ms_mean_mNm"][e0], m["cand"]))
                    sel[f"e0={e0}|peak<={an}"] = b["cand"]
                    order.append(b["cand"])
                else:
                    sel[f"e0={e0}|peak<={an}"] = None
        uniq = list(dict.fromkeys(order))
        selections[tier] = dict(selected=sel, ordered_unique=uniq, screen=uniq[:M["screen_n"]])
    # --- S2 / S4 robustness screen (model-selection phase and seeds only) ---------------------------------------
    to_screen = list(dict.fromkeys(c for t in selections.values() for c in t["screen"]))
    scp = d / "screen.jsonl"
    sdone = {(j["cand"], j["scen"], j["seed"]): j for j in read_jsonl(scp, repair=True)}
    specs, names = [], {}
    for c in to_screen:
        surf, _, viol = oe.decode(family, msrec[c]["x"])
        name = f"cand|{family}|{c}"
        rb.SURFACES[name] = surf
        rb.GROUP[name] = f"6B-a model-selection screen ({family})"
        names[name] = c
        s2seed = M["S4_seeds"][0]                      # S2 is noise-free; the seed is unused but kept off benchmark seeds
        if (c, "S2", s2seed) not in sdone:
            specs.append(("ms_screen", "exact", name, "S2", 0.3, M["S2_phase_rad"], s2seed, oe.TS, 1, "per_sample"))
        for s in M["S4_seeds"]:
            if (c, "S4", s) not in sdone:
                specs.append(("ms_screen", "exact", name, "S4", 0.3, M["S4_phase_rad"], s, oe.TS, 1, "per_sample"))
    if specs:
        if R.limit():
            return False
        with mp.get_context("fork").Pool(C["workers"]) as p2:      # fork: workers inherit the registered surfaces
            res = p2.map(rb.job, specs, chunksize=1)
        append_jsonl(scp, [dict(cand=names[sp[2]], scen=sp[3], seed=sp[6], result=r) for sp, r in zip(specs, res)])
    screen = {}
    for j in read_jsonl(scp):
        screen.setdefault(j["cand"], []).append(j)
    for tier, t in selections.items():
        passed = []
        for c in t["screen"]:
            runs = screen.get(c, [])
            bad = [j for j in runs if "failed" in j["result"] or j["result"].get("settle_true_s", math.inf) > ce.SETTLE_MAX]
            t.setdefault("screen_result", {})[c] = dict(n_runs=len(runs), excluded=bool(bad) or len(runs) < 1 + len(M["S4_seeds"]),
                                                        reasons=[(j["scen"], j["seed"], j["result"].get("failed") or j["result"].get("settle_true_s")) for j in bad])
            if not t["screen_result"][c]["excluded"]:
                passed.append(c)
        t["holdout_designs_for_6Bb (not run)"] = passed[:M["holdout_designs"]]
    summary = dict(family=family, protocol_sha256=proto_sha, code_sha256=code_hashes(), n_candidates=len(cand),
                   n_ms_finite=sum(m["finite"] for m in msrec.values()), n_ms_feasible=sum(m["ms_feasible"] for m in msrec.values()),
                   selections=selections, ms_records=msrec, utc=utc())
    atomic_write(d / "ms_summary.json", json.dumps(summary, indent=1) + "\n")
    job_log(d, dict(end_utc=utc(), wall_s=time.time() - t0, driver_cpu_s=time.process_time() - c0, stage="ms", complete=True,
                    protocol_sha256=proto_sha, code_sha256=code_hashes()))
    return True


def _ok_json(l: str) -> bool:
    try:
        json.loads(l)
        return True
    except json.JSONDecodeError:
        return False


# ---------------------------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol"); ap.add_argument("out"); ap.add_argument("mode"); ap.add_argument("args", nargs="*")
    ap.add_argument("--max-wall-min", type=float, default=100.0)
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--cfg-override", default=None)
    a = ap.parse_args()
    proto_path = Path(a.protocol)
    P = json.loads(proto_path.read_text())
    proto_sha = sha(proto_path)
    C = dict(P["campaign"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cfg_override or a.max_batches is not None:
        if (out / CAMPAIGN_OUT_MARKER).exists():
            raise SystemExit("test overrides are refused for the campaign output directory")
        if a.cfg_override:
            C.update(json.loads(a.cfg_override))
    sep = assert_separation(C)
    deadline = time.time() + 60.0 * a.max_wall_min
    with mp.get_context("fork").Pool(C["workers"]) as pool:
        R = Runner(C, out, deadline, a.max_batches, pool)
        if a.mode == "smoke":
            ok = train(R, a.args[0], None, proto_sha, smoke=True)
        elif a.mode == "train":
            ok = train(R, a.args[0], a.args[1], proto_sha)
        elif a.mode == "train-all":
            ok = True
            for fam, s in C["order"]:
                if train_complete(C, out, fam, s):
                    continue
                if not train(R, fam, s, proto_sha):
                    ok = False
                    break
        elif a.mode == "ms":
            ok = ms(R, a.args[0], proto_sha)
        elif a.mode == "ms-all":
            ok = True
            for fam in C["families"]:
                if (out / "ms" / fam / "ms_summary.json").exists():
                    continue
                if not ms(R, fam, proto_sha):
                    ok = False
                    break
        else:
            raise SystemExit(f"unknown mode {a.mode}")
    print(json.dumps(dict(mode=a.mode, args=a.args, complete=ok, separation=sep["ok"], utc=utc())), flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
