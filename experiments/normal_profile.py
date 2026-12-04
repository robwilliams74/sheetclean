"""Surface prediction sampled along verified patch normals, inside a downloaded z slab.

For every valid full resolution vertex of each verified patch inside the slab,
sample the prediction (trilinear) at offsets -15..+15 voxels along the normal.
Reports the mean profile and how well an on-sheet score separates true
positions (offset 0) from between-sheet positions (about half a pitch off).
"""
import sys, json, time
from pathlib import Path
import numpy as np, zarr
from scipy.ndimage import map_coordinates
sys.path.insert(0, str(Path(__file__).parent))
from eval_patches import load_tifxyz

def normals(zyx, valid):
    gu = np.zeros_like(zyx); gv = np.zeros_like(zyx)
    gu[1:-1] = zyx[2:] - zyx[:-2]; gv[:, 1:-1] = zyx[:, 2:] - zyx[:, :-2]
    gu[0] = zyx[1] - zyx[0]; gu[-1] = zyx[-1] - zyx[-2]
    gv[:, 0] = zyx[:, 1] - zyx[:, 0]; gv[:, -1] = zyx[:, -1] - zyx[:, -2]
    n = np.cross(gu, gv); nn = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(nn, 1e-9), valid & (nn[..., 0] > 0)

data = Path(sys.argv[1]); z0, z1 = int(sys.argv[2]), int(sys.argv[3]); maxpatch = int(sys.argv[4])
arr = zarr.open(str(data / "surface_m7_L2.zarr" / "0"), mode="r")
t0 = time.time()
slab = arr[z0:z1]  # (z, y, x) uint8 in memory
print("slab", slab.shape, round(slab.nbytes / 2**30, 2), "GiB", round(time.time() - t0, 1), "s", flush=True)
offs = np.arange(-15, 16)
dirs = sorted(p for p in (data / "verified_patches").iterdir() if (p / "z.tif").exists())
prof, npatch = [], 0
M = 16  # keep away from slab edges
for d in dirs:
    try:
        zyx, valid = load_tifxyz(d, 1)
    except Exception:
        continue
    nrm, ok = normals(zyx, valid)
    ok &= (zyx[..., 0] > z0 + M) & (zyx[..., 0] < z1 - M)
    if ok.sum() < 20: continue
    v = zyx[ok].astype(np.float64); n = nrm[ok].astype(np.float64)
    pts = v[:, None, :] + offs[None, :, None] * n[:, None, :]
    pts[..., 0] -= z0
    val = map_coordinates(slab, pts.reshape(-1, 3).T, order=1, mode="constant", cval=0).reshape(len(v), len(offs))
    prof.append(val.astype(np.float32)); npatch += 1
    if npatch >= maxpatch: break
P = np.concatenate(prof)
np.save("normal_profiles.npy", P)
mean = P.mean(0)
print("patches", npatch, "vertices", len(P))
print("mean profile by offset:", " ".join(f"{o}:{m:.0f}" for o, m in zip(offs, mean)))
on = P[:, 13:18].max(1)  # within +-2 of the trace
def auc(a, b):
    x = np.r_[a, b]; rk = x.argsort().argsort() + 1
    return (rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
for half in (5, 6, 7):
    off = np.maximum(P[:, 15 + half - 2:15 + half + 3].max(1), P[:, 15 - half - 2:15 - half + 3].max(1))
    # between-sheet: value exactly at +-half (no +-2 window, the trace is there)
    mid = np.r_[P[:, 15 + half], P[:, 15 - half]]
    print(f"half pitch {half}: AUC on-trace (max within 2) vs value at +-{half}: {auc(on, mid):.3f}")
print(json.dumps({"on_p10": float(np.percentile(on, 10)), "on_median": float(np.median(on)),
                  "zero_value_share_on": float((on == 0).mean())}))
