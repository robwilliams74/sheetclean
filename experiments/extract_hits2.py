"""Crossing-to-surface hits for every verified patch (fixes the vertex-sampling artefact).

tifxyz grids here step about 20 voxels, so sampling vertices and looking for
crossings within a few voxels of them misses most rays that pierce the surface.
Instead, for each patch: gather store crossings in the 64-voxel blocks that the
patch occupies, take each one's nearest full-resolution vertex (within `reach`),
and accept it as a hit when its distance along that vertex's surface normal is
at most `tol` voxels. One row per distinct (patch, ray, raw_w).
"""
import argparse, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
import wstore
from eval_patches import load_tifxyz

B = 64
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tol", type=float, default=3.0); ap.add_argument("--reach", type=float, default=16.0)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
data = Path(a.data); t0 = time.time()
L = wstore.WindingLabels(data / "winding_inference", data / "umbilicus.json")
blk = np.floor(L.points / B).astype(np.int64)
key = (blk[:, 0] * 4096 + blk[:, 1]) * 4096 + blk[:, 2]
order = np.argsort(key, kind="stable"); skey = key[order]
print("store indexed", round(time.time() - t0, 1), "s", flush=True)

def crossings_in(keys):
    keys = np.unique(keys)
    lo = np.searchsorted(skey, keys, "left"); hi = np.searchsorted(skey, keys, "right")
    m = hi > lo
    if not m.any(): return np.zeros(0, np.int64)
    return np.concatenate([order[l:h] for l, h in zip(lo[m], hi[m])])

def normals(zyx, valid):
    gu = np.zeros_like(zyx); gv = np.zeros_like(zyx)
    gu[1:-1] = zyx[2:] - zyx[:-2]; gv[:, 1:-1] = zyx[:, 2:] - zyx[:, :-2]
    gu[0] = zyx[1] - zyx[0]; gu[-1] = zyx[-1] - zyx[-2]
    gv[:, 0] = zyx[:, 1] - zyx[:, 0]; gv[:, -1] = zyx[:, -1] - zyx[:, -2]
    n = np.cross(gu, gv); nn = np.linalg.norm(n, axis=-1, keepdims=True)
    ok = valid & (nn[..., 0] > 0)
    return n / np.maximum(nn, 1e-9), ok

dirs = sorted(p for p in (data / "verified_patches").iterdir() if (p / "z.tif").exists())
if a.limit:
    rng = np.random.default_rng(0)
    dirs = [dirs[i] for i in sorted(rng.choice(len(dirs), min(a.limit, len(dirs)), replace=False))]
P, R, W, C, ND, X = [], [], [], [], [], []
for pi, d in enumerate(dirs):
    try:
        zyx, valid = load_tifxyz(d, 1)
    except Exception:
        ND.append(0); continue
    nrm, ok = normals(zyx, valid)
    v = zyx[ok]; n = nrm[ok]
    if len(v) < 4: ND.append(0); continue
    vb = np.floor(v / B).astype(np.int64)
    # include neighbouring blocks so crossings just over a block edge are seen
    sh = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    ub = np.unique(vb, axis=0)
    nb = (ub[:, None, :] + sh[None]).reshape(-1, 3)
    cand = crossings_in((nb[:, 0] * 4096 + nb[:, 1]) * 4096 + nb[:, 2])
    if not len(cand): ND.append(0); continue
    T = cKDTree(v)
    dist, vi = T.query(L.points[cand], k=1, distance_upper_bound=a.reach, workers=-1)
    m = np.isfinite(dist)
    cand, vi = cand[m], vi[m]
    nd = np.abs(np.einsum("ij,ij->i", L.points[cand] - v[vi], n[vi]))
    hit = cand[nd <= a.tol]
    ND.append(len(hit))
    if not len(hit): continue
    k2 = np.stack([L.ray[hit].astype(np.int64), L.winding[hit].astype(np.int64)], 1)
    u, inv, c = np.unique(k2, axis=0, return_inverse=True, return_counts=True)
    xyz = np.zeros((len(u), 3)); np.add.at(xyz, inv.ravel(), L.points[hit]); xyz /= c[:, None]
    P.append(np.full(len(u), pi, np.int32)); R.append(u[:, 0]); W.append(u[:, 1]); C.append(c); X.append(xyz.astype(np.float32))
    if pi % 2000 == 0: print(pi, round(time.time() - t0, 1), "s", flush=True)
np.savez_compressed(a.out, patch=np.concatenate(P), ray=np.concatenate(R).astype(np.int32),
                    raw_w=np.concatenate(W).astype(np.int16), count=np.concatenate(C).astype(np.int32), zyx=np.concatenate(X),
                    names=np.array([d.name for d in dirs]), nhits=np.array(ND))
print("done", len(dirs), round(time.time() - t0, 1), "s")
