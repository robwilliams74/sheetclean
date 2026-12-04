import sys
from pathlib import Path
import numpy as np, tifffile
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion
sys.path.insert(0, ".")
from eval_patches import load_tifxyz
from normal_profile_lib import normals
data = Path("../../data/spiral_PHercParis4"); z0, z1 = 9216, 9792; M = 24
G = data / "gen19" / "tifxyz"; zz = tifffile.imread(G / "z.tif")
rows = np.flatnonzero(((zz > z0) & (zz < z1)).any(1)); r0, r1 = rows.min() - 1, rows.max() + 2
g = np.stack([zz[r0:r1], tifffile.imread(G / "y.tif")[r0:r1], tifffile.imread(G / "x.tif")[r0:r1]], -1).astype(np.float64)
gn, gok = normals(g, (g > 0).all(-1)); gok &= (g[..., 0] > z0 + M) & (g[..., 0] < z1 - M)
flat = g.reshape(-1, 3); gidx = np.flatnonzero(gok.ravel()); gtree = cKDTree(flat[gidx])
dirs = sorted(p for p in (data / "verified_patches").iterdir() if (p / "z.tif").exists())
rng = np.random.default_rng(0); rng.shuffle(dirs)
fr_wrong, fr_edge, fr_wrong_interior, n = [], [], [], 0
for d in dirs:
    zyx, valid = load_tifxyz(d, 1); nrm, ok = normals(zyx, valid)
    ok &= (zyx[..., 0] > z0 + M) & (zyx[..., 0] < z1 - M)
    if ok.sum() < 50: continue
    interior = binary_erosion(ok, iterations=2)
    v = zyx[ok].astype(float); nn = nrm[ok].astype(float); intr = interior[ok]
    lo, hi = v.min(0) - 24, v.max(0) + 24
    cand = gtree.query_ball_point((lo + hi) / 2, np.linalg.norm(hi - lo) / 2)
    if not cand: continue
    cand = gidx[np.array(cand)]
    dist, vi = cKDTree(v).query(flat[cand], k=1, distance_upper_bound=24)
    m = np.isfinite(dist); cand, vi, dist = cand[m], vi[m], dist[m]
    sd = np.abs(np.einsum("ij,ij->i", flat[cand] - v[vi], nn[vi]))
    m = np.sqrt(np.maximum(dist ** 2 - sd ** 2, 0)) <= 14; vi, sd = vi[m], sd[m]
    on, wr = sd <= 2, (sd >= 9) & (sd <= 18)
    if on.sum() < 5 or wr.sum() < 5: continue
    fr_wrong.append(wr.sum() / (on.sum() + wr.sum())); fr_edge.append(float((~intr[vi[wr]]).mean()))
    fr_wrong_interior.append(float((wr & intr[vi]).sum() / max(((on | wr) & intr[vi]).sum(), 1)))
    n += 1
    if n >= 200: break
print("patches with on and wrong (any strand):", n)
print("wrong share of on+wrong, median", np.median(fr_wrong).round(3))
print("share of wrong vertices whose nearest patch vertex is on the patch edge (2 cells), median", np.median(fr_edge).round(3))
print("wrong share using interior patch vertices only, median", np.median(fr_wrong_interior).round(3), "p25", np.percentile(fr_wrong_interior, 25).round(3))
