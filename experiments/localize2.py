"""Switch LOCALISATION, experiment 11: candidate scores compared (label and evaluation identical to localize.py).

Candidates (fixed before any run):
  c0 baseline : misalignment, 3x3 mean (as localize.py)
  c1 wider    : misalignment, 5x5 mean
  c2 offsheet : 1 - (mean raw prediction in the 3x3x3 voxels at the vertex)/255, 3x3 mean
  c3 combined : mean of the slab-wide percentile ranks of c0 and c2
Selection on slab A only: highest vertex AUC (transition vs >= 4 cells away); tie within 0.005 broken by peak within 1 cell.

Original header follows.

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
    recs.append((d.name, lab, cand[use], len(v), sd[use], solid[use]))
print(tag, "patches switched", sum(r[1] == 1 for r in recs), "clean", sum(r[1] == 0 for r in recs), flush=True)

# pass 2: misalignment at every gen-19 vertex used, vectorised in batches of cubes
need = np.unique(np.concatenate([r[2] for r in recs]))
H = 5; off = np.arange(-H, H + 1)
mis = np.full(len(flat), np.nan); pval = np.full(len(flat), np.nan)
for s in range(0, len(need), 50000):
    idx = need[s:s + 50000]
    c = np.round(flat[idx]).astype(int); c[:, 0] -= z0
    inside = (c[:, 0] >= H) & (c[:, 0] < slab.shape[0] - H) & (c[:, 1] >= H) & (c[:, 1] < slab.shape[1] - H) & (c[:, 2] >= H) & (c[:, 2] < slab.shape[2] - H)
    idx, c = idx[inside], c[inside]
    cubes = slab[c[:, 0, None, None, None] + off[None, :, None, None],
                 c[:, 1, None, None, None] + off[None, None, :, None],
                 c[:, 2, None, None, None] + off[None, None, None, :]].astype(np.float32)
    pv_raw = cubes[:, H - 1:H + 2, H - 1:H + 2, H - 1:H + 2].mean((1, 2, 3))
    cubes = gaussian_filter(cubes, (0, 1, 1, 1))
    gz, gy, gx = np.gradient(cubes, axis=(1, 2, 3))
    comps = (gz, gy, gx)
    T = np.stack([np.stack([(a * b).sum((1, 2, 3)) for b in comps], -1) for a in comps], -2)
    w, vec = np.linalg.eigh(T)
    sn = vec[:, :, -1]
    good = cubes.reshape(len(idx), -1).max(1) > 0
    al = np.abs(np.einsum("ij,ij->i", sn, fn[idx]))
    mis[idx[good]] = 1 - al[good]; pval[idx] = pv_raw
print(tag, "misalignment computed for", int(np.isfinite(mis).sum()), "vertices", round(time.time() - t0, 1), "s", flush=True)

def auc(s, y):
    s = np.asarray(s); y = np.asarray(y, bool)
    rk = s.argsort().argsort() + 1; npos = y.sum(); nneg = len(y) - npos
    return float((rk[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos and nneg else float("nan")

# ---- localisation ----
from scipy.ndimage import convolve, distance_transform_edt
Rg, Cg = g.shape[:2]
def msmooth(grid, w):
    k = np.ones((w, w)); val = np.where(np.isfinite(grid), grid, 0.0); cnt = np.isfinite(grid).astype(float)
    sm = convolve(val, k, mode="constant") / np.maximum(convolve(cnt, k, mode="constant"), 1)
    sm[cnt == 0] = np.nan; return sm
def prank(grid):
    out_ = np.full(grid.shape, np.nan); f = np.isfinite(grid)
    out_[f] = (grid[f].argsort().argsort() + 0.5) / f.sum(); return out_
mgrid = mis.reshape(Rg, Cg); pgrid = np.where(np.isfinite(mgrid), 1 - pval.reshape(Rg, Cg) / 255.0, np.nan)
c0 = msmooth(mgrid, 3); c2 = msmooth(pgrid, 3)
CANDS = {"c0_baseline": c0, "c1_wider": msmooth(mgrid, 5), "c2_offsheet": c2, "c3_combined": (prank(c0) + prank(c2)) / 2}
results = {}
for cname, smooth in CANDS.items():
  rng = np.random.default_rng(5)
  dist_det, dist_rand, dist_centre, sizes, tshare, pos_v, neg_v = [], [], [], [], [], [], []
  for name, l, cov, nv, sdv, sol in recs:
      if l != 1: continue
      rr, cc = np.divmod(cov, Cg)
      r0_, c0_ = rr.min(), cc.min()
      shp = (rr.max() - r0_ + 1, cc.max() - c0_ + 1)
      cls = np.zeros(shp, np.int8)  # 0 none, 1 on, 2 wrong, 3 between
      on = (sdv <= 2); wr = (sdv >= 9); bt = ~on & ~wr
      cls[rr - r0_, cc - c0_] = np.where(on, 1, np.where(wr, 2, 3))
      # transition: between vertices, plus on/wrong vertices with an 8-neighbour of the other class
      def dil(m): return convolve(m.astype(int), np.ones((5, 5)), mode="constant") > 0
      trans = dil(cls == 1) & dil(cls == 2) & (cls > 0)  # strand cells whose 5x5 window holds both ON and WRONG
      if not trans.any(): continue
      dt = distance_transform_edt(~trans)
      sm = smooth[rr, cc]
      if not np.isfinite(sm).any(): continue
      best = np.nanargmax(sm)
      dist_det.append(dt[rr[best] - r0_, cc[best] - c0_])
      j = rng.integers(len(rr)); dist_rand.append(dt[rr[j] - r0_, cc[j] - c0_])
      cr, ccn = int(np.round(rr.mean())), int(np.round(cc.mean()))
      jc = np.argmin((rr - cr) ** 2 + (cc - ccn) ** 2); dist_centre.append(dt[rr[jc] - r0_, cc[jc] - c0_])
      sizes.append(len(rr)); tshare.append(trans[rr - r0_, cc - c0_].mean())
      dv = dt[rr - r0_, cc - c0_]; okv = np.isfinite(sm)
      pos_v.append(sm[okv & (dv == 0)]); neg_v.append(sm[okv & (dv >= 4)])
  dd, dr, dc = map(np.array, (dist_det, dist_rand, dist_centre))
  out = {"tag": tag, "switched_strands": int(len(dd)), "median_strand_vertices": float(np.median(sizes)), "median_transition_share_of_strand": float(np.median(tshare))}
  for name, a in (("detector_peak", dd), ("random_vertex", dr), ("strand_centre", dc)):
      out[name] = {"median_cells": float(np.median(a)), "within_1": float(np.mean(a <= 1)), "within_2": float(np.mean(a <= 2)), "within_4": float(np.mean(a <= 4))}
  pv, nv_ = np.concatenate(pos_v), np.concatenate(neg_v)
  yy = np.r_[np.ones(len(pv), bool), np.zeros(len(nv_), bool)]; xx = np.r_[pv, nv_]
  rk = xx.argsort().argsort() + 1
  out["vertex_AUC_transition_vs_far4"] = float((rk[yy].sum() - yy.sum() * (yy.sum() + 1) / 2) / (yy.sum() * (~yy).sum()))
  out["vertex_counts_transition_far4"] = [int(len(pv)), int(len(nv_))]
  out["detector_closer_than_random"] = float(np.mean(dd < dr)); out["ties"] = float(np.mean(dd == dr))
  results[cname] = out

print(json.dumps(results, indent=1))
