"""One bounded experiment (3 Dec 2026): does the PHerc0139-style label sink the cropper on PHercParis4 too?

Slab C (z 10368..10944, prediction chunk rows 54..56), unused before. Design fixed before the run.
CROPPER (unchanged, via the sheetclean package): misalignment for gen-19 vertices with
z in [z0+24, z1-24), 3x3 smoothing, keep the lowest 50% of scored cells, 8-connected
regions >= 200 cells.
LABEL (PHerc0139 style, applied to the cropped surface itself, as on PHerc0139):
another winding of gen-19 = a gen-19 vertex within 24 voxels in space but more than
10 grid cells away (Chebyshev) on the grid. WRONG: within 2 voxels of such a vertex
along its normal, in-plane <= 7, that vertex in the interior (2-cell erosion of the
usable grid). ON: such a vertex 6..20 voxels away and no WRONG. Interior vertices only.
BASELINE: random crops of the same kept fraction, 5x5 cell blocks, 20 draws, seed 3.
Reports area kept with every wrong share.
"""
import os
import sys, json, time
from pathlib import Path
import numpy as np, tifffile, zarr
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sheetclean.core import grid_normals, misalignment, smooth_grid, clean_regions

data = Path(os.environ.get("SHEETCLEAN_DATA", "data")) / "spiral_PHercParis4"
z0, z1 = 10368, 10944; M = 24
t0 = time.time()
G = data / "gen19" / "tifxyz"
zz = tifffile.imread(G / "z.tif")
rows = np.flatnonzero(((zz > z0) & (zz < z1)).any(1)); r0, r1 = rows.min() - 1, rows.max() + 2
g = np.stack([zz[r0:r1], tifffile.imread(G / "y.tif")[r0:r1], tifffile.imread(G / "x.tif")[r0:r1]], -1).astype(np.float64)
del zz
valid = (g > 0).all(-1)
nrm, ok = grid_normals(g, valid)
R, C = ok.shape
vol = zarr.open(str(data / "surface_m7_L2.zarr" / "0"), mode="r")
mis = np.full((R, C), np.nan)
rr, cc = np.nonzero(ok)
mis[rr, cc] = misalignment(g[rr, cc], nrm[rr, cc], vol, (z0 + M, z1 - M))
sm = smooth_grid(mis)
thr = float(np.nanpercentile(sm, 50))
reg = clean_regions(sm, thr, 200)
usable = np.isfinite(sm); kept = reg > 0
print("cropper done", round(time.time() - t0, 1), "s; area kept", round(kept.sum() / usable.sum(), 4), flush=True)

# label
interior = binary_erosion(usable, iterations=2)
ui = np.flatnonzero(usable.ravel()); ur, uc = np.divmod(ui, C)
P = g.reshape(-1, 3)[ui]; N = nrm.reshape(-1, 3)[ui]; INT = interior.ravel()[ui]
T = cKDTree(P)
d, j = T.query(P, k=32, distance_upper_bound=24, workers=-1)
fin = np.isfinite(d); j = np.where(fin, j, 0)
far = (np.maximum(np.abs(ur[j] - ur[:, None]), np.abs(uc[j] - uc[:, None])) > 10) & fin & INT[j]
sd = np.abs(np.einsum("ikj,ikj->ik", P[:, None, :] - P[j], N[j]))
ip = np.sqrt(np.maximum(np.where(fin, d, 0) ** 2 - sd ** 2, 0))
okp = far & (ip <= 7)
wrong_v = (okp & (sd <= 2)).any(1) & INT
on_v = (okp & (sd >= 6) & (sd <= 20)).any(1) & ~wrong_v & INT
WR = np.zeros(R * C, bool); ON = np.zeros(R * C, bool); WR[ui[wrong_v]] = True; ON[ui[on_v]] = True
WR = WR.reshape(R, C); ON = ON.reshape(R, C)
frac = kept.sum() / usable.sum()
rng = np.random.default_rng(3); rws = []; ron = []
for _ in range(20):
    blk = rng.random((R // 5 + 1, C // 5 + 1)) < frac
    rk = np.kron(blk, np.ones((5, 5), bool))[:R, :C] & usable
    rws.append(WR[rk].sum() / max((ON | WR)[rk].sum(), 1)); ron.append(ON[rk].sum() / max(ON[usable].sum(), 1))
out = {"slab": [z0, z1], "label": "PHerc0139 style on gen-19 itself", "area_kept": float(frac), "regions": int(reg.max()),
       "eval_on": int(ON[usable].sum()), "eval_wrong": int(WR[usable].sum()),
       "uncropped_wrong_share": float(WR[usable].sum() / max((ON | WR)[usable].sum(), 1)),
       "cropped_wrong_share": float(WR[kept].sum() / max((ON | WR)[kept].sum(), 1)),
       "random_crop_wrong_share_mean": float(np.mean(rws)), "random_crop_wrong_share_sd": float(np.std(rws)),
       "wrong_removed": float(1 - WR[kept].sum() / max(WR[usable].sum(), 1)),
       "on_retained": float(ON[kept].sum() / max(ON[usable].sum(), 1)), "random_on_retained_mean": float(np.mean(ron))}
print(json.dumps(out, indent=1))
