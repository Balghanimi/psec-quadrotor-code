#!/usr/bin/env python3
"""Integrity check of this release.

usage: python verify_release.py [release_root]

1. Every file listed in SHA256SUMS.txt is present and has the recorded SHA-256.
2. The files copied from the frozen research archive (data/frozen/, src/sim/ and protocols/)
   match the SHA-256 recorded in the frozen manifests (data/frozen/manifests/). Manifest
   entries for files that are not part of this release are counted as "not shipped".
Exit code 0 only if there is no mismatch.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


bad = 0
# 1. release checksums
n = 0
for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
    digest, name = line.split(None, 1)
    name = name.lstrip("*")
    p = ROOT / name
    n += 1
    if not p.is_file() or sha(p) != digest:
        bad += 1
        print("CHECKSUM MISMATCH or missing:", name)
print(f"[1] SHA256SUMS.txt: {n} files, {n - bad} OK")

# 2. frozen manifests (paths in a manifest are relative to its evidence tree)
# where each frozen tree's files are shipped in this release
TREES = {
    "v6bb_step6bb": [ROOT / "data/frozen/v6bb_step6bb"],
    "v6ba_step6ba": [ROOT / "data/frozen/v6ba_step6ba"],
    "v1_eta3.5": [ROOT / "data/frozen/v1_eta3.5"],
    "v2_step2_exact": [ROOT / "data/frozen/v2_step2_exact"],
    "v2b_step2b": [ROOT / "data/frozen/v2b_step2b"],
    "v4_step4": [ROOT / "data/frozen/v4_step4"],
}
EXTRA = {  # frozen paths shipped elsewhere in the release
    ("v6bb_step6bb", "psec-code/sim/"): ROOT / "src/sim",
    ("v6bb_step6bb", "protocol/"): ROOT / "protocols/holdout_6Bb-v1.0",
    ("v6ba_step6ba", "protocol/"): ROOT / "protocols/tuning_opt-v1.0",
}
fail2 = 0
for man in sorted((ROOT / "data/frozen/manifests").glob("MANIFEST_*.txt")):
    tree = man.stem[len("MANIFEST_"):]
    ok = shipped_missing = 0
    for line in man.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        rel = rel.lstrip("*").removeprefix("./")
        cands = [base / rel for base in TREES.get(tree, [])]
        for (t, prefix), dest in EXTRA.items():
            if t == tree and rel.startswith(prefix):
                cands.append(dest / rel[len(prefix):])
        found = [c for c in cands if c.is_file()]
        if not found:
            shipped_missing += 1
            continue
        for c in found:
            if sha(c) == digest:
                ok += 1
            else:
                fail2 += 1
                print("FROZEN MISMATCH:", tree, rel, "->", c.relative_to(ROOT))
    print(f"[2] {man.name}: {ok} shipped copies verified, {shipped_missing} entries not shipped")
bad += fail2
print("RESULT:", "ALL CHECKS PASSED" if bad == 0 else f"{bad} PROBLEM(S)")
sys.exit(0 if bad == 0 else 1)
