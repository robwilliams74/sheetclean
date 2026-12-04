"""Score the surface prediction detector on real switches in the gen-19 spiral fit.

Ground truth from human verified patches: for each verified patch in the slab,
every gen-19 vertex lying over it (in-plane distance <= 14 voxels to its nearest
patch vertex) gets a signed offset d along that patch vertex's normal.
A gen-19 grid edge (a, b) is a REAL SWITCH edge if one end is on the patch
(|d| <= 3), the other is off it by at least 4 more voxels (|da - db| >= 4),
and both are within 18 voxels. It is CLEAN if both ends have |d| <= 2.
Edges labelled both ways by different patches are dropped.
Detector on gen-19's own geometry: midpoint on-score (max within +-2 voxels
along the gen-19 normal) and the two endpoint on-scores.
"""
import sys, json, time
from pathlib import Path
import numpy as np, zarr, tifffile
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
from eval_patches import load_tifxyz
from normal_profile_lib import normals

data = Path(sys.argv[1]); z0, z1 = int(sys.argv[2]), int(sys.argv[3])
t0 = time.time()
slab = zarr.open(str(data / "surface_m7_L2.zarr" / "0"), mode="r")[z0:z1]
print("slab", round(time.time() - t0, 1), "s", flush=True)
G19 = data / "gen19" / "tifxyz"
zz = tifffile.imread(G19 / "z.tif")
rows = np.flatnonzero(((zz > z0) & (zz < z1)).any(1)); r0, r1 = rows.min() - 1, rows.max() + 2
g = np.stack([zz[r0:r1], tifffile.imread(G19 / "y.tif")[r0:r1], tifffile.imread(G19 / "x.tif")[r0:r1]], -1).astype(np.float64)
del zz
gv = (g > 0).all(-1)
gn, gok = normals(g, gv)
M = 24
gok &= (g[..., 0] > z0 + M) & (g[..., 0] < z1 - M)
R, C = gok.shape
flat = g.reshape(-1, 3); fok = gok.ravel()
print("gen19 block", g.shape, "usable vertices", int(fok.sum()), flush=True)
gidx = np.flatnonzero(fok); gtree = cKDTree(flat[gidx])

# edges: horizontal (r,c)-(r,c+1) and vertical (r,c)-(r+1,c), as flat index pairs
ids = np.arange(R * C).reshape(R, C)
E = np.concatenate([np.stack([ids[:, :-1].ravel(), ids[:, 1:].ravel()], 1),
                    np.stack([ids[:-1, :].ravel(), ids[1:, :].ravel()], 1)])
E = E[fok[E[:, 0]] & fok[E[:, 1]]]
sw = np.zeros(len(E), bool); cl = np.zeros(len(E), bool); offmax = np.zeros(len(E)); jump = np.zeros(len(E))
dmap = np.full(R * C, np.nan)
dirs = sorted(p for p in (data / "verified_patches").iterdir() if (p / "z.tif").exists())
npatch = 0
for d in dirs:
    try:
        zyx, valid = load_tifxyz(d, 1)
    except Exception:
        continue
    nrm, ok = normals(zyx, valid)
    ok &= (zyx[..., 0] > z0 + M) & (zyx[..., 0] < z1 - M)
    if ok.sum() < 20: continue
    v = zyx[ok].astype(np.float64); n = nrm[ok].astype(np.float64)
    lo, hi = v.min(0) - 24, v.max(0) + 24
    cand = gtree.query_ball_point((lo + hi) / 2, np.linalg.norm(hi - lo) / 2)
    if not cand: continue
    cand = gidx[np.array(cand)]
    pt = cKDTree(v)
    dist, vi = pt.query(flat[cand], k=1, distance_upper_bound=24)
    m = np.isfinite(dist); cand, vi, dist = cand[m], vi[m], dist[m]
    sd = np.einsum("ij,ij->i", flat[cand] - v[vi], n[vi])
    inplane = np.sqrt(np.maximum(dist ** 2 - sd ** 2, 0))
    m = inplane <= 14; cand, sd = cand[m], sd[m]
    if len(cand) < 2: continue
    dmap[cand] = sd
    a, b = dmap[E[:, 0]], dmap[E[:, 1]]
    both = np.isfinite(a) & np.isfinite(b)
    aa, bb = np.abs(a), np.abs(b)
    hit = both & (np.minimum(aa, bb) <= 3) & (np.abs(a - b) >= 4) & (np.maximum(aa, bb) <= 18)
    offmax[hit] = np.maximum(offmax[hit], np.maximum(aa, bb)[hit]); jump[hit] = np.maximum(jump[hit], np.abs(a - b)[hit])
    sw |= hit
    cl |= both & (aa <= 2) & (bb <= 2)
    dmap[cand] = np.nan
    npatch += 1
amb = sw & cl; sw &= ~amb; cl &= ~amb
print("patches", npatch, "switch edges", int(sw.sum()), "clean edges", int(cl.sum()), "ambiguous dropped", int(amb.sum()), flush=True)

def samp(p):
    q = p.reshape(-1, 3).T.copy(); q[0] -= z0
    return map_coordinates(slab, q, order=1, mode="constant", cval=0).reshape(p.shape[:-1])
def onscore(p, n):
    return np.max(np.stack([samp(p + k * n) for k in (-2, -1, 0, 1, 2)]), 0)
fn = gn.reshape(-1, 3)
sel = np.flatnonzero(sw | cl)
ea, eb = E[sel, 0], E[sel, 1]
mid = 0.5 * (flat[ea] + flat[eb]); mn = fn[ea] + fn[eb]; mn /= np.maximum(np.linalg.norm(mn, axis=-1, keepdims=True), 1e-9)
ms = onscore(mid, mn); sa = onscore(flat[ea], fn[ea]); sb = onscore(flat[eb], fn[eb])
y = sw[sel]
def auc(s, y):
    rk = s.argsort().argsort() + 1; npos = y.sum(); nneg = len(y) - npos
    return float((rk[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))
out = {"patches": int(npatch), "switch_edges": int(y.sum()), "clean_edges": int((~y).sum())}
out["AUC_mid_low"] = auc(-ms, y)
out["AUC_contrast"] = auc(np.minimum(sa, sb) - ms, y)
for thr in (64, 128):
    kink = (ms < thr) & (sa >= thr) & (sb >= thr); midlow = ms < thr
    for name, f in (("kink", kink), ("midlow", midlow)):
        out[f"{name}{thr}_recall"] = float(f[y].mean()); out[f"{name}{thr}_false_alarm"] = float(f[~y].mean())
np.savez_compressed("real_switch_edges.npz", E=E[sel], y=y, ms=ms, sa=sa, sb=sb, r0=r0, offmax=offmax[sel], jump=jump[sel])
om = offmax[sel][y]
out["switch_offmax_hist_4_6_9_12_15_18"] = np.histogram(om, bins=[4, 6, 9, 12, 15, 18.01])[0].tolist()
for lo_, hi_ in ((4, 9), (9, 18.01)):
    yy = y.copy(); yy[y] = (om >= lo_) & (om < hi_)
    keep = yy | ~y
    out[f"AUC_contrast_off{lo_}to{int(hi_)}"] = auc((np.minimum(sa, sb) - ms)[keep], yy[keep])
    out[f"AUC_mid_low_off{lo_}to{int(hi_)}"] = auc(-ms[keep], yy[keep])
    out[f"n_off{lo_}to{int(hi_)}"] = int(yy.sum())
print(json.dumps(out, indent=1))
