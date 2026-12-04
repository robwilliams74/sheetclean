"""Angle-free test of the misalignment feature, per verified patch.

LABEL (no angles, no per-edge rates): gen-19 vertices lying over a verified
patch P (in-plane <= 14 voxels) are ON if |d| <= 2 along P's normal, WRONG if
9 <= |d| <= 18 (a full pitch off: gen-19 is on another sheet there). A patch is
SWITCHED if one gen-19 grid-connected strand over P (8-neighbour components of
the vertices with |d| <= 18) holds at least 5 ON and at least 5 WRONG vertices:
the same strand of gen-19 changed sheet over P. Strands of gen-19's other
windings lie a pitch away too but are far apart in the grid, so they never join.
CLEAN if no strand is switched, some strand has at least 20 ON vertices, and no
strand has any WRONG vertex joined to ON vertices.
FEATURE (fixed before looking): per gen-19 vertex, misalignment = 1 - |dot(gen-19
normal, prediction sheet normal)|, sheet normal from the gradient structure
tensor of an 11-voxel cube (sigma 1). Patch score = 95th percentile of
misalignment over the gen-19 vertices over P (ON, WRONG or between).
Reports AUC switched vs clean, overall and within patch size bins.
"""
import sys, json, time
from pathlib import Path
import numpy as np, zarr, tifffile
from scipy.ndimage import gaussian_filter, label as cc_label, binary_erosion
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
from eval_patches import load_tifxyz
from normal_profile_lib import normals

data = Path(sys.argv[1]); z0, z1 = int(sys.argv[2]), int(sys.argv[3]); tag = sys.argv[4]
t0 = time.time()
slab = zarr.open(str(data / "surface_m7_L2.zarr" / "0"), mode="r")[z0:z1]
G19 = data / "gen19" / "tifxyz"
zz = tifffile.imread(G19 / "z.tif")
rows = np.flatnonzero(((zz > z0) & (zz < z1)).any(1)); r0, r1 = rows.min() - 1, rows.max() + 2
g = np.stack([zz[r0:r1], tifffile.imread(G19 / "y.tif")[r0:r1], tifffile.imread(G19 / "x.tif")[r0:r1]], -1).astype(np.float64)
del zz
gn, gok = normals(g, (g > 0).all(-1))
M = 24
gok &= (g[..., 0] > z0 + M) & (g[..., 0] < z1 - M)
flat = g.reshape(-1, 3); fn = gn.reshape(-1, 3); fok = gok.ravel(); C = g.shape[1]
gidx = np.flatnonzero(fok); gtree = cKDTree(flat[gidx])
print(tag, "loaded", round(time.time() - t0, 1), "s; gen19 usable", len(gidx), flush=True)

# pass 1: labels and the gen-19 vertices over each patch
recs = []
dirs = sorted(p for p in (data / "verified_patches").iterdir() if (p / "z.tif").exists())
for d in dirs:
    try:
        zyx, valid = load_tifxyz(d, 1)
    except Exception:
        continue
    nrm, ok = normals(zyx, valid)
    ok &= (zyx[..., 0] > z0 + M) & (zyx[..., 0] < z1 - M)
    if ok.sum() < 20: continue
    intr_grid = binary_erosion(ok, iterations=2)
    v = zyx[ok].astype(np.float64); n = nrm[ok].astype(np.float64); intr = intr_grid[ok]
    lo, hi = v.min(0) - 24, v.max(0) + 24
    cand = gtree.query_ball_point((lo + hi) / 2, np.linalg.norm(hi - lo) / 2)
    if not cand: continue
    cand = gidx[np.array(cand)]
    dist, vi = cKDTree(v).query(flat[cand], k=1, distance_upper_bound=24)
    m = np.isfinite(dist); cand, vi, dist = cand[m], vi[m], dist[m]
    sd = np.abs(np.einsum("ij,ij->i", flat[cand] - v[vi], n[vi]))
    ip = np.sqrt(np.maximum(dist ** 2 - sd ** 2, 0))
    m = ip <= 14; cand, sd, vi, ip = cand[m], sd[m], vi[m], ip[m]
    keep = sd <= 18; cand, sd, vi, ip = cand[keep], sd[keep], vi[keep], ip[keep]
    solid = intr[vi] & (ip <= 7)  # over the patch interior, not near its edge
    if len(cand) < 5: continue
    rr, cc = np.divmod(cand, C)
    rmin, cmin = rr.min(), cc.min()
    grid = np.zeros((rr.max() - rmin + 1, cc.max() - cmin + 1), bool); grid[rr - rmin, cc - cmin] = True
    comp, ncomp = cc_label(grid, structure=np.ones((3, 3)))
    cid = comp[rr - rmin, cc - cmin]
    on = (sd <= 2) & solid; wr = (sd >= 9) & solid
    n_on = np.bincount(cid, on, minlength=ncomp + 1); n_wr = np.bincount(cid, wr, minlength=ncomp + 1)
    sw_c = np.flatnonzero((n_on >= 5) & (n_wr >= 5))
    mixed = np.flatnonzero((n_on > 0) & (n_wr > 0))
    clean_c = np.flatnonzero((n_on >= 20) & (n_wr == 0))
    if len(sw_c):
        lab, use = 1, np.isin(cid, sw_c)
    elif len(mixed) == 0 and len(clean_c):
        lab, use = 0, np.isin(cid, clean_c)
    else:
        continue
    recs.append((d.name, lab, cand[use], len(v)))
print(tag, "patches switched", sum(r[1] == 1 for r in recs), "clean", sum(r[1] == 0 for r in recs), flush=True)

# pass 2: misalignment at every gen-19 vertex used, vectorised in batches of cubes
need = np.unique(np.concatenate([r[2] for r in recs]))
H = 5; off = np.arange(-H, H + 1)
mis = np.full(len(flat), np.nan)
for s in range(0, len(need), 50000):
    idx = need[s:s + 50000]
    c = np.round(flat[idx]).astype(int); c[:, 0] -= z0
    inside = (c[:, 0] >= H) & (c[:, 0] < slab.shape[0] - H) & (c[:, 1] >= H) & (c[:, 1] < slab.shape[1] - H) & (c[:, 2] >= H) & (c[:, 2] < slab.shape[2] - H)
    idx, c = idx[inside], c[inside]
    cubes = slab[c[:, 0, None, None, None] + off[None, :, None, None],
                 c[:, 1, None, None, None] + off[None, None, :, None],
                 c[:, 2, None, None, None] + off[None, None, None, :]].astype(np.float32)
    cubes = gaussian_filter(cubes, (0, 1, 1, 1))
    gz, gy, gx = np.gradient(cubes, axis=(1, 2, 3))
    comps = (gz, gy, gx)
    T = np.stack([np.stack([(a * b).sum((1, 2, 3)) for b in comps], -1) for a in comps], -2)
    w, vec = np.linalg.eigh(T)
    sn = vec[:, :, -1]
    good = cubes.reshape(len(idx), -1).max(1) > 0
    al = np.abs(np.einsum("ij,ij->i", sn, fn[idx]))
    mis[idx[good]] = 1 - al[good]
print(tag, "misalignment computed for", int(np.isfinite(mis).sum()), "vertices", round(time.time() - t0, 1), "s", flush=True)

def auc(s, y):
    s = np.asarray(s); y = np.asarray(y, bool)
    rk = s.argsort().argsort() + 1; npos = y.sum(); nneg = len(y) - npos
    return float((rk[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos and nneg else float("nan")
# difficulty that knows nothing about switches or the fit's orientation:
# share of prediction voxels >= 128 in a 31-voxel cube, median over up to 40 strand vertices
HD = 15; offd = np.arange(-HD, HD + 1, 3)  # every 3rd voxel, 11 per axis
rngd = np.random.default_rng(11)
def occupancy(idx):
    c = np.round(flat[idx]).astype(int); c[:, 0] -= z0
    ins = (c[:, 0] >= HD) & (c[:, 0] < slab.shape[0] - HD) & (c[:, 1] >= HD) & (c[:, 1] < slab.shape[1] - HD) & (c[:, 2] >= HD) & (c[:, 2] < slab.shape[2] - HD)
    c = c[ins]
    if not len(c): return np.nan
    cub = slab[c[:, 0, None, None, None] + offd[None, :, None, None], c[:, 1, None, None, None] + offd[None, None, :, None], c[:, 2, None, None, None] + offd[None, None, None, :]]
    return float(np.median((cub >= 128).mean((1, 2, 3))))
score, lab, size, ncov, occ = [], [], [], [], []
for name, l, cov, nv in recs:
    m = mis[cov]; m = m[np.isfinite(m)]
    if len(m) < 5: continue
    score.append(np.percentile(m, 95)); lab.append(l); size.append(nv); ncov.append(len(m))
    occ.append(occupancy(rngd.choice(cov, min(40, len(cov)), replace=False)))
score, lab, size, ncov, occ = map(np.array, (score, lab, size, ncov, occ))
out = {"tag": tag, "z": [z0, z1], "switched": int(lab.sum()), "clean": int((lab == 0).sum()),
       "AUC_p95_misalignment": auc(score, lab == 1), "AUC_size_only": auc(ncov, lab == 1)}
qs = np.percentile(ncov, [0, 25, 50, 75, 100])
for i in range(4):
    m = (ncov >= qs[i]) & (ncov <= qs[i + 1])
    out[f"AUC_sizebin{i + 1}"] = auc(score[m], lab[m] == 1); out[f"n_sizebin{i + 1}"] = [int((lab[m] == 1).sum()), int((lab[m] == 0).sum())]
ok_o = np.isfinite(occ)
out["AUC_density_only"] = auc(occ[ok_o], lab[ok_o] == 1)
qo = np.percentile(occ[ok_o], [0, 25, 50, 75, 100])
for i in range(4):
    m = ok_o & (occ >= qo[i]) & (occ <= qo[i + 1])
    out[f"AUC_densitybin{i + 1}"] = auc(score[m], lab[m] == 1); out[f"n_densitybin{i + 1}"] = [int((lab[m] == 1).sum()), int((lab[m] == 0).sum())]
    out[f"densitybin{i + 1}_range"] = [round(float(qo[i]), 3), round(float(qo[i + 1]), 3)]
# both controls at once: logistic-free check, rank residual of score after density and size (2x2 strata)
med_o, med_s = np.median(occ[ok_o]), np.median(ncov)
for a_ in (0, 1):
    for b_ in (0, 1):
        m = ok_o & ((occ > med_o) == a_) & ((ncov > med_s) == b_)
        out[f"AUC_density{'hi' if a_ else 'lo'}_size{'hi' if b_ else 'lo'}"] = auc(score[m], lab[m] == 1)
np.savez_compressed(f"patch_label_{tag}.npz", score=score, lab=lab, ncov=ncov, occ=occ)
print(json.dumps(out, indent=1))
