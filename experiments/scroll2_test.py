"""Second scroll test (PHerc0139): misalignment feature on per-wrap human segments.

LABEL (geometry only, no angles): each segment is one winding. Tiles of 20x20
grid cells. For a tile of segment A, and any segment B of another winding:
ON-B = A vertices within 2 voxels of B along B's normal (in-plane <= 7, B interior);
SEP-B = A vertices 6..20 voxels from B. SWITCHED tile: some B with >= 5 ON-B and
>= 5 SEP-B in the tile (A and B meet and part within the tile: a winding conflict
starts there). CLEAN tile: >= 20 vertices SEP from some other winding and no ON
to any. Limit: adjacent wraps that truly touch would also count as ON.
FEATURE (unchanged from PHercParis4): misalignment = 1 - |dot(segment normal,
prediction sheet normal)|, structure tensor of an 11-voxel cube, sigma 1;
tile score = 95th percentile. Controls: tile vertex count, and local density
(share of prediction >= 128 in a 25-voxel cube, median per tile).
"""
import os
import sys, json, re, time
from pathlib import Path
import numpy as np, tifffile, zarr
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion, gaussian_filter
sys.path.insert(0, str(Path(__file__).parent))
from normal_profile_lib import normals
D = Path(os.environ.get("SHEETCLEAN_DATA", "data")) / "PHerc0139"
arr = zarr.open(str(D / "surface_m7_L0.zarr" / "0"), mode="r")
TILE = 20; H = 5; HD = 12; CH = 192
t0 = time.time()
segs = []
for s in sorted((D / "meshes").iterdir()):
    w = int(re.search(r"-w(\d{3})_", s.name).group(1))
    zyx = np.stack([tifffile.imread(s / f) for f in ("z.tif", "y.tif", "x.tif")], -1).astype(np.float64)
    n, ok = normals(zyx, (zyx > 0).all(-1)); intr = binary_erosion(ok, iterations=2)
    rr, cc = np.nonzero(ok)
    segs.append(dict(w=w, name=s.name, v=zyx[ok], n=n[ok], intr=intr[ok], tile=(rr // TILE) * 100000 + cc // TILE))
print("segments", len(segs), round(time.time() - t0, 1), "s", flush=True)

# per-vertex misalignment and density, chunk by chunk with a margin
offc = np.arange(-H, H + 1); offd = np.arange(-HD, HD + 1, 3)
for sg in segs:
    v = sg["v"]; mis = np.full(len(v), np.nan); occ = np.full(len(v), np.nan)
    ck = np.floor(v / CH).astype(int)
    keys, inv = np.unique(ck, axis=0, return_inverse=True); inv = inv.ravel()
    for k, key in enumerate(keys):
        idx = np.flatnonzero(inv == k)
        lo = key * CH - HD - 1; hi = (key + 1) * CH + HD + 1
        lo = np.maximum(lo, 0)
        blk = arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        c = np.round(v[idx]).astype(int) - lo
        ins = ((c >= HD) & (c < np.array(blk.shape) - HD)).all(1)
        idx, c = idx[ins], c[ins]
        if not len(idx): continue
        cubes = blk[c[:, 0, None, None, None] + offc[None, :, None, None], c[:, 1, None, None, None] + offc[None, None, :, None], c[:, 2, None, None, None] + offc[None, None, None, :]].astype(np.float32)
        good = cubes.reshape(len(idx), -1).max(1) > 0
        cubes = gaussian_filter(cubes, (0, 1, 1, 1))
        g3 = np.gradient(cubes, axis=(1, 2, 3))
        T = np.stack([np.stack([(a * b).sum((1, 2, 3)) for b in g3], -1) for a in g3], -2)
        sn = np.linalg.eigh(T)[1][:, :, -1]
        al = np.abs(np.einsum("ij,ij->i", sn, sg["n"][idx]))
        mis[idx[good]] = 1 - al[good]
        cd = blk[c[:, 0, None, None, None] + offd[None, :, None, None], c[:, 1, None, None, None] + offd[None, None, :, None], c[:, 2, None, None, None] + offd[None, None, None, :]]
        occ[idx] = (cd >= 128).mean((1, 2, 3))
    sg["mis"] = mis; sg["occ"] = occ
print("features done", round(time.time() - t0, 1), "s", flush=True)

# labels: ON / SEP relations to other-winding segments
for sg in segs:
    sg["T"] = cKDTree(sg["v"])
score, lab, nvt, occt, which = [], [], [], [], []
for A in segs:
    nA = len(A["v"]); on_any = np.zeros(nA, bool)
    rel = []  # per other segment: (on mask, sep mask)
    for B in segs:
        if B["w"] == A["w"]: continue
        d, i = B["T"].query(A["v"], k=1, distance_upper_bound=24)
        m = np.isfinite(d)
        if not m.any(): continue
        on = np.zeros(nA, bool); sep = np.zeros(nA, bool)
        mi = np.flatnonzero(m); bi = i[m]
        sd = np.abs(np.einsum("ij,ij->i", A["v"][mi] - B["v"][bi], B["n"][bi]))
        ip = np.sqrt(np.maximum(d[m] ** 2 - sd ** 2, 0))
        okb = B["intr"][bi] & (ip <= 7)
        on[mi[okb & (sd <= 2)]] = True; sep[mi[okb & (sd >= 6) & (sd <= 20)]] = True
        if on.any() or sep.any(): rel.append((on, sep)); on_any |= on
    for t in np.unique(A["tile"]):
        tm = (A["tile"] == t) & A["intr"]
        if tm.sum() < 50: continue
        sw = any((on[tm].sum() >= 5) and (sep[tm].sum() >= 5) for on, sep in rel)
        cl = (not on_any[tm].any()) and any(sep[tm].sum() >= 20 for _, sep in rel)
        if not (sw or cl): continue
        m = A["mis"][tm]; m = m[np.isfinite(m)]
        if len(m) < 20: continue
        score.append(np.percentile(m, 95)); lab.append(1 if sw else 0); nvt.append(len(m))
        occt.append(np.nanmedian(A["occ"][tm])); which.append(A["w"])
score, lab, nvt, occt, which = map(np.array, (score, lab, nvt, occt, which))
def auc(s, y):
    y = np.asarray(y, bool); rk = np.asarray(s).argsort().argsort() + 1; p = y.sum(); q = len(y) - p
    return float((rk[y].sum() - p * (p + 1) / 2) / (p * q)) if p and q else float("nan")
out = {"scroll": "PHerc0139", "tiles_switched": int(lab.sum()), "tiles_clean": int((lab == 0).sum()),
       "AUC_misalignment": auc(score, lab == 1), "AUC_size_only": auc(nvt, lab == 1), "AUC_density_only": auc(occt, lab == 1)}
qo = np.nanpercentile(occt, [0, 25, 50, 75, 100])
out["AUC_density_quartiles"] = [auc(score[(occt >= qo[i]) & (occt <= qo[i + 1])], lab[(occt >= qo[i]) & (occt <= qo[i + 1])] == 1) for i in range(4)]
qs = np.percentile(nvt, [0, 25, 50, 75, 100])
out["AUC_size_quartiles"] = [auc(score[(nvt >= qs[i]) & (nvt <= qs[i + 1])], lab[(nvt >= qs[i]) & (nvt <= qs[i + 1])] == 1) for i in range(4)]
# drop the two big conflict pairs (w41/42, w45/46) to see the result is not just them
keep = ~np.isin(which, [41, 42, 45, 46])
out["AUC_without_w41_42_45_46"] = auc(score[keep], lab[keep] == 1); out["switched_without"] = int(lab[keep].sum())
np.savez_compressed("scroll2_tiles.npz", score=score, lab=lab, nvt=nvt, occ=occt, w=which)
print(json.dumps(out, indent=1))
