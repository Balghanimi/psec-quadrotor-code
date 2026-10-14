"""Archive integrity for Step 6B-b: completeness against the frozen specs, duplicates, failures, and a replay of 10
random runs per study (rng seed 6) compared field by field (timing excluded).

usage: python replay_6bb.py <holdout_protocol.json> <step0_dir> <out_dir> <integrity.json>
"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

PROTO, S0, OUT, DEST = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, str(S0 / "step6bb/psec-code/sim"))
import run_holdout as rh  # noqa: E402

P = json.loads(PROTO.read_text())


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in ("wall_s", "cpu_s", "run_group")}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


res = {}
rng = np.random.default_rng(6)
picks = []
for st in rh.STUDIES:
    specs = {s["id"]: s for s in rh.specs_for(P, st)}
    rows = rh.read_jsonl(OUT / f"{st}.jsonl")
    ids = [r["id"] for r in rows]
    res[st] = dict(specs=len(specs), archived=len(rows), unique=len(set(ids)), missing=len(set(specs) - set(ids)),
                   unexpected=len(set(ids) - set(specs)), failed=sum(not r["ok"] for r in rows),
                   failed_ids=[r["id"] for r in rows if not r["ok"]][:20],
                   worker_cpu_h=sum(r["cpu_s"] for r in rows) / 3600, worker_wall_h=sum(r["wall_s"] for r in rows) / 3600)
    if rows:
        for i in rng.choice(len(rows), size=min(10 if st == "main" else 3, len(rows)), replace=False):
            picks.append(rows[int(i)])
with get_context("fork").Pool(4) as pool:
    rep = pool.map(rh._work, [{k: v for k, v in r.items() if k not in ("metrics", "ok", "failed", "traceback", "wall_s", "cpu_s")} for r in picks],
                   chunksize=1)
same = [json.dumps(strip(a), sort_keys=True, default=str) == json.dumps(strip(b), sort_keys=True, default=str) for a, b in zip(picks, rep)]
res["replay"] = dict(n=len(picks), identical=int(sum(same)), ids=[p["id"] for p in picks], all_identical=all(same))
res["all_complete"] = all(res[st]["missing"] == 0 and res[st]["unexpected"] == 0 and res[st]["unique"] == res[st]["archived"] for st in rh.STUDIES)
DEST.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: (v if k != "replay" else {kk: vv for kk, vv in v.items() if kk != "ids"}) for k, v in res.items()}, indent=1))
