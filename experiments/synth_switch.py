"""Synthetic sheet switch test on verified patches, scored with the surface prediction.

For each verified patch inside the slab: pick a switch column c at random; move
every vertex in columns > c onto the real neighbouring sheet (the strongest
prediction peak 8..18 voxels along its normal, on a random side). Then for each
column edge j..j+1, sample the prediction around the edge midpoint (max within
+-2 voxels along the normal) and compute the share of rows where it is low.
A detector works if the switch column ranks first among the patch's columns.
Clean columns of the same patch supply the false alarm distribution.
"""
import sys, json, time
from pathlib import Path
import numpy as np, zarr
from scipy.ndimage import map_coordinates
sys.path.insert(0, str(Path(__file__).parent))
from eval_patches import load_tifxyz
from normal_profile_lib import normals

data = Path(sys.argv[1]); z0, z1 = int(sys.argv[2]), int(sys.argv[3]); maxpatch = int(sys.argv[4]); thr = float(sys.argv[5]); MODE = sys.argv[6] if len(sys.argv) > 6 else "mid"
rng = np.random.default_rng(7)
t0 = time.time()
slab = zarr.open(str(data / "surface_m7_L2.zarr" / "0"), mode="r")[z0:z1]
print("slab loaded", round(time.time() - t0, 1), "s", flush=True)
M = 24

def samp(p):  # p (..., 3) zyx absolute
    q = p.reshape(-1, 3).T.copy(); q[0] -= z0
    return map_coordinates(slab, q, order=1, mode="constant", cval=0).reshape(p.shape[:-1])

def onscore(p, n):  # max within +-2 voxels along n
    return np.max(np.stack([samp(p + k * n) for k in (-2, -1, 0, 1, 2)]), 0)

ranks, ncols, clean_fr, sw_fr, used = [], [], [], [], 0
dirs = sorted(p for p in (data / "verified_patches").iterdir() if (p / "z.tif").exists())
rng.shuffle(dirs)
for d in dirs:
    try:
        zyx, valid = load_tifxyz(d, 1)
    except Exception:
        continue
    nrm, ok = normals(zyx, valid)
    ok &= (zyx[..., 0] > z0 + M) & (zyx[..., 0] < z1 - M)
    rows = np.flatnonzero(ok.sum(1) >= 8)
    if len(rows) < 6: continue
    zyx, nrm, ok = zyx[rows].astype(np.float64), nrm[rows].astype(np.float64), ok[rows]
    cols = np.flatnonzero(ok.sum(0) >= 6)
    if len(cols) < 12: continue
    lo, hi = cols.min(), cols.max()
    zyx, nrm, ok = zyx[:, lo:hi + 1], nrm[:, lo:hi + 1], ok[:, lo:hi + 1]
    R, C = ok.shape
    c = int(rng.integers(3, C - 4))
    side = rng.choice([-1.0, 1.0])
    # neighbour sheet: strongest prediction peak 8..18 voxels along side*normal
    ks = np.arange(8, 19)
    prof = np.stack([samp(zyx + side * k * nrm) for k in ks], -1)
    best = ks[prof.argmax(-1)]
    moved = zyx.copy(); moved[:, c + 1:] += (side * best[:, c + 1:])[..., None] * nrm[:, c + 1:]
    # edge midpoints and their on scores, for the switched surface
    e_ok = ok[:, :-1] & ok[:, 1:]
    mid = 0.5 * (moved[:, :-1] + moved[:, 1:])
    mn = nrm[:, :-1] + nrm[:, 1:]; mn /= np.maximum(np.linalg.norm(mn, axis=-1, keepdims=True), 1e-9)
    sc = onscore(mid, mn)
    if MODE == "kink":
        vs = onscore(moved, nrm)  # vertex on scores
        low = (sc < thr) & (vs[:, :-1] >= thr) & (vs[:, 1:] >= thr) & e_ok
    else:
        low = (sc < thr) & e_ok
    frac = low.sum(0) / np.maximum(e_ok.sum(0), 1)
    good = e_ok.sum(0) >= 6
    if not good[c]: continue
    others = np.flatnonzero(good & (np.arange(C - 1) != c))
    if len(others) < 8: continue
    ranks.append(int((frac[others] >= frac[c]).sum()) + 1); ncols.append(len(others) + 1)
    sw_fr.append(float(frac[c])); clean_fr.extend(frac[others].tolist())
    used += 1
    if used >= maxpatch: break
ranks, ncols = np.array(ranks), np.array(ncols)
cf, sf = np.array(clean_fr), np.array(sw_fr)
x = np.r_[sf, cf]; rk = x.argsort().argsort() + 1
auc = (rk[:len(sf)].sum() - len(sf) * (len(sf) + 1) / 2) / (len(sf) * len(cf))
print(json.dumps({"patches": used, "threshold": thr, "mode": MODE, "median_columns": float(np.median(ncols)),
                  "switch_ranked_first": float(np.mean(ranks == 1)), "switch_in_top3": float(np.mean(ranks <= 3)),
                  "column_AUC": float(auc), "switch_low_frac_median": float(np.median(sf)),
                  "clean_low_frac_median": float(np.median(cf)), "clean_low_frac_p95": float(np.percentile(cf, 95)),
                  "clean_columns_over_0.5": float(np.mean(cf > 0.5)), "switch_over_0.5": float(np.mean(sf > 0.5))}, indent=1))
