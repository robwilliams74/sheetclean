"""Normal alignment between gen-19 and the surface prediction, at real switch and clean edges.

At each edge endpoint, cut an 11-voxel cube of the prediction, smooth lightly,
and take the gradient structure tensor's dominant eigenvector as the local sheet
normal. Alignment = |dot(gen-19 normal, sheet normal)|. Also records the
on-sheet score (max within +-2 voxels along the gen-19 normal). Reports AUCs.
"""
import sys, json
from pathlib import Path
import numpy as np, zarr, tifffile
from scipy.ndimage import map_coordinates, gaussian_filter
sys.path.insert(0, str(Path(__file__).parent))
from normal_profile_lib import normals
data = Path(sys.argv[1]); z0, z1 = int(sys.argv[2]), int(sys.argv[3]); N = int(sys.argv[4])
slab = zarr.open(str(data / "surface_m7_L2.zarr" / "0"), mode="r")[z0:z1]
e = np.load("real_switch_edges.npz"); r0 = int(e["r0"]); E = e["E"]; y = e["y"]
G = data / "gen19" / "tifxyz"
zz = tifffile.imread(G / "z.tif"); C = zz.shape[1]; R = int(E.max() // C) + 2
g = np.stack([zz[r0:r0 + R], tifffile.imread(G / "y.tif")[r0:r0 + R], tifffile.imread(G / "x.tif")[r0:r0 + R]], -1).astype(np.float64)
gn, _ = normals(g, (g > 0).all(-1)); flat = g.reshape(-1, 3); fn = gn.reshape(-1, 3)
rng = np.random.default_rng(1)
pick = np.r_[rng.choice(np.flatnonzero(y), N, replace=False), rng.choice(np.flatnonzero(~y), N, replace=False)]
lab = np.r_[np.ones(N, bool), np.zeros(N, bool)]
H = 5
def sheet_normal(p):
    c = np.round(p).astype(int); c[0] -= z0
    cube = slab[c[0] - H:c[0] + H + 1, c[1] - H:c[1] + H + 1, c[2] - H:c[2] + H + 1].astype(np.float32)
    if cube.shape != (2 * H + 1,) * 3 or cube.max() == 0: return None
    cube = gaussian_filter(cube, 1.0)
    gz, gy, gx = np.gradient(cube)
    T = np.array([[np.sum(a * b) for b in (gz, gy, gx)] for a in (gz, gy, gx)])
    w, v = np.linalg.eigh(T)
    return v[:, -1], w[-1] / max(w.sum(), 1e-9)
def onscore(p, n):
    pts = np.stack([p + k * n for k in (-2, -1, 0, 1, 2)]); q = pts.reshape(-1, 3).T.copy(); q[0] -= z0
    return map_coordinates(slab, q, order=1).reshape(5, -1).max(0)
align = np.full(len(pick), np.nan); coher = np.full(len(pick), np.nan)
for i, ei in enumerate(pick):
    al = []; co = []
    for vtx in E[ei]:
        r = sheet_normal(flat[vtx])
        if r is None: continue
        al.append(abs(float(np.dot(r[0], fn[vtx])))); co.append(r[1])
    if al: align[i] = min(al); coher[i] = min(co)
on = np.minimum(onscore(flat[E[pick, 0]], fn[E[pick, 0]]), onscore(flat[E[pick, 1]], fn[E[pick, 1]]))
ok = np.isfinite(align)
def auc(s, y):
    rk = s.argsort().argsort() + 1; npos = y.sum(); nneg = len(y) - npos
    return float((rk[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))
out = {"edges_each": N, "usable": int(ok.sum()),
       "align_median_switch": float(np.median(align[ok & lab])), "align_median_clean": float(np.median(align[ok & ~lab])),
       "AUC_misalignment": auc(-align[ok], lab[ok]), "AUC_off_sheet": auc(-on[ok], lab[ok]),
       "AUC_combined_rank": auc(-(align[ok].argsort().argsort() + on[ok].argsort().argsort()), lab[ok])}
for t in (0.9, 0.8):
    f = align[ok] < t
    out[f"align<{t}_recall"] = float(f[lab[ok]].mean()); out[f"align<{t}_false_alarm"] = float(f[~lab[ok]].mean())
print(json.dumps(out, indent=1))
