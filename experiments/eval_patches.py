"""Check winding-label purity on human-verified patches.

A verified patch lies on one winding, so the share of its labelled vertices
that carry the patch's majority winding (purity) measures how often the
labeller would raise a false sheet switch. Writes one JSON line per patch.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
import wstore  # noqa: E402


def load_tifxyz(d: Path, stride: int):
    x = tifffile.imread(d / "x.tif")[::stride, ::stride].astype(np.float32)
    y = tifffile.imread(d / "y.tif")[::stride, ::stride].astype(np.float32)
    z = tifffile.imread(d / "z.tif")[::stride, ::stride].astype(np.float32)
    valid = (x > 0) & (y > 0) & (z > 0) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    return np.stack([z, y, x], -1), valid


def kind(name: str) -> str:
    return re.sub(r"[_-]?\d{8}.*$|_\d+$", "", name) or name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--radius", type=float, default=4.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    data = Path(a.data)
    t0 = time.time()
    L = wstore.WindingLabels(data / "winding_inference", data / "umbilicus.json")
    print("store loaded", L.stats, round(time.time() - t0, 1), "s", flush=True)
    dirs = sorted(p for p in (data / "verified_patches").iterdir()
                  if (p / "z.tif").exists())
    if a.limit:
        rng = np.random.default_rng(0)
        dirs = [dirs[i] for i in sorted(rng.choice(len(dirs), min(a.limit, len(dirs)), replace=False))]
    with open(a.out, "w") as out:
        for d in dirs:
            try:
                zyx, valid = load_tifxyz(d, a.stride)
            except Exception as e:  # unreadable patch
                out.write(json.dumps({"patch": d.name, "error": str(e)}) + "\n")
                continue
            pts = zyx[valid]
            if not len(pts):
                continue
            lab, sup, agr = L.query(pts, radius=a.radius)
            has = lab != -9999
            rec = {"patch": d.name, "kind": kind(d.name), "vertices": int(len(pts)),
                   "labelled": int(has.sum())}
            if has.any():
                vals, cnt = np.unique(lab[has], return_counts=True)
                order = np.argsort(-cnt)
                rec.update(majority=int(vals[order[0]]),
                           purity=float(cnt[order[0]] / has.sum()),
                           windings={int(v): int(c) for v, c in zip(vals[order][:4], cnt[order][:4])})
            out.write(json.dumps(rec) + "\n")
    print("done", len(dirs), "patches", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
