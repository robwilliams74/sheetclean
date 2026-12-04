"""For every verified patch, record which store crossings it touches.

Output npz: patch_idx, ray, raw_w (one row per distinct (patch, ray, raw_w)),
count, plus the patch names. Nearest crossing within `radius` voxels of each
sampled vertex (stride) counts as a hit.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import wstore
from eval_patches import load_tifxyz

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--stride", type=int, default=8); ap.add_argument("--radius", type=float, default=4.0)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
data = Path(a.data); t0 = time.time()
L = wstore.WindingLabels(data / "winding_inference", data / "umbilicus.json")
print("store", L.stats, round(time.time() - t0, 1), "s", flush=True)
dirs = sorted(p for p in (data / "verified_patches").iterdir() if (p / "z.tif").exists())
if a.limit:
    rng = np.random.default_rng(0)
    dirs = [dirs[i] for i in sorted(rng.choice(len(dirs), min(a.limit, len(dirs)), replace=False))]
P, R, W, C, NV = [], [], [], [], []
for pi, d in enumerate(dirs):
    try:
        zyx, valid = load_tifxyz(d, a.stride)
    except Exception:
        NV.append(0); continue
    pts = zyx[valid]; NV.append(len(pts))
    if not len(pts): continue
    dist, idx = L.tree.query(pts, k=1, distance_upper_bound=a.radius, workers=-1)
    idx = idx[np.isfinite(dist)]
    if not len(idx): continue
    key = np.stack([L.ray[idx].astype(np.int64), L.winding[idx].astype(np.int64)], 1)
    u, c = np.unique(key, axis=0, return_counts=True)
    P.append(np.full(len(u), pi, np.int32)); R.append(u[:, 0]); W.append(u[:, 1]); C.append(c)
    if pi % 2000 == 0: print(pi, round(time.time() - t0, 1), "s", flush=True)
np.savez_compressed(a.out, patch=np.concatenate(P), ray=np.concatenate(R).astype(np.int32),
                    raw_w=np.concatenate(W).astype(np.int16), count=np.concatenate(C).astype(np.int32),
                    names=np.array([d.name for d in dirs]), nverts=np.array(NV))
print("done", len(dirs), round(time.time() - t0, 1), "s")
