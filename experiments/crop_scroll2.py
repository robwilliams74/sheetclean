"""Cropper on PHerc0139 per-wrap segments, unchanged from crop_test.py: 3x3 smoothed
misalignment, keep the lowest 50% (percentile over all segment vertices pooled),
then 8-connected regions of >= 200 vertices, per segment grid.

Evaluation label (PHerc0139's own, differs from PHercParis4): WRONG = vertex
within 2 voxels of a segment of another winding (along its normal, over its
interior, in-plane <= 7): a winding conflict, though either segment may be the one
off its sheet. ON = another winding is 6..20 voxels away and nothing coincides.
Baseline: random crops of the same kept fraction in 5x5 cell blocks (20 draws).
Also saves per-vertex misalignment for reuse (mis_PHerc0139.npz).
"""
import os
import sys, json, re, time
from pathlib import Path
import numpy as np, tifffile, zarr
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion, gaussian_filter, convolve, label as cc_label
sys.path.insert(0, str(Path(__file__).parent))
from normal_profile_lib import normals
D = Path(os.environ.get("SHEETCLEAN_DATA", "data")) / "PHerc0139"
arr = zarr.open(str(D / "surface_m7_L0.zarr" / "0"), mode="r")
H = 5; CH = 192; KEEP = 0.5; MINREG = 200
t0 = time.time()
cache = Path("mis_PHerc0139.npz")
segs = []
for s in sorted((D / "meshes").iterdir()):
    w = int(re.search(r"-w(\d{3})_", s.name).group(1))
    zyx = np.stack([tifffile.imread(s / f) for f in ("z.tif", "y.tif", "x.tif")], -1).astype(np.float64)
    n, ok = normals(zyx, (zyx > 0).all(-1)); intr = binary_erosion(ok, iterations=2)
    rr, cc = np.nonzero(ok)
    segs.append(dict(w=w, name=s.name, shape=ok.shape, rr=rr, cc=cc, v=zyx[ok], n=n[ok], intr=intr[ok]))
offc = np.arange(-H, H + 1)
if cache.exists():
    z = np.load(cache, allow_pickle=False)
    for i, sg in enumerate(segs): sg["mis"] = z[f"m{i}"]
else:
    for sg in segs:
        v = sg["v"]; mis = np.full(len(v), np.nan)
        ck = np.floor(v / CH).astype(int)
        keys, inv = np.unique(ck, axis=0, return_inverse=True); inv = inv.ravel()
        for k, key in enumerate(keys):
            idx = np.flatnonzero(inv == k)
            lo = np.maximum(key * CH - H - 1, 0); hi = (key + 1) * CH + H + 1
            blk = arr[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            c = np.round(v[idx]).astype(int) - lo
            ins = ((c >= H) & (c < np.array(blk.shape) - H)).all(1); idx, c = idx[ins], c[ins]
            if not len(idx): continue
            cubes = blk[c[:, 0, None, None, None] + offc[None, :, None, None], c[:, 1, None, None, None] + offc[None, None, :, None], c[:, 2, None, None, None] + offc[None, None, None, :]].astype(np.float32)
            good = cubes.reshape(len(idx), -1).max(1) > 0
            cubes = gaussian_filter(cubes, (0, 1, 1, 1)); g3 = np.gradient(cubes, axis=(1, 2, 3))
            T = np.stack([np.stack([(a * b).sum((1, 2, 3)) for b in g3], -1) for a in g3], -2)
            sn = np.linalg.eigh(T)[1][:, :, -1]
            mis[idx[good]] = 1 - np.abs(np.einsum("ij,ij->i", sn, sg["n"][idx]))[good]
        sg["mis"] = mis
    np.savez_compressed(cache, **{f"m{i}": sg["mis"] for i, sg in enumerate(segs)})
print("misalignment ready", round(time.time() - t0, 1), "s", flush=True)

# smoothing on each segment grid
for sg in segs:
    R, C = sg["shape"]; grid = np.full((R, C), np.nan); grid[sg["rr"], sg["cc"]] = sg["mis"]
    val = np.where(np.isfinite(grid), grid, 0.0); cnt = np.isfinite(grid).astype(float)
    sm = convolve(val, np.ones((3, 3)), mode="constant") / np.maximum(convolve(cnt, np.ones((3, 3)), mode="constant"), 1)
    sm[cnt == 0] = np.nan; sg["smooth"] = sm[sg["rr"], sg["cc"]]
tau = np.nanpercentile(np.concatenate([sg["smooth"] for sg in segs]), KEEP * 100)

# labels
for sg in segs: sg["T"] = cKDTree(sg["v"])
tot = dict(usable=0, kept=0, on=0, wr=0, on_k=0, wr_k=0); rnd = []
rng = np.random.default_rng(3)
per = []
for A in segs:
    nA = len(A["v"]); on_any = np.zeros(nA, bool); sep_any = np.zeros(nA, bool)
    for B in segs:
        if B["w"] == A["w"]: continue
        d, i = B["T"].query(A["v"], k=1, distance_upper_bound=24); m = np.isfinite(d)
        if not m.any(): continue
        mi, bi = np.flatnonzero(m), i[m]
        sd = np.abs(np.einsum("ij,ij->i", A["v"][mi] - B["v"][bi], B["n"][bi])); ip = np.sqrt(np.maximum(d[m] ** 2 - sd ** 2, 0))
        okb = B["intr"][bi] & (ip <= 7)
        on_any[mi[okb & (sd <= 2)]] = True; sep_any[mi[okb & (sd >= 6) & (sd <= 20)]] = True
    WR = on_any & A["intr"]; ON = sep_any & ~on_any & A["intr"]
    usable = np.isfinite(A["smooth"])
    R, C = A["shape"]; mask = np.zeros((R, C), bool); mask[A["rr"], A["cc"]] = usable & (A["smooth"] <= tau)
    comp, nc = cc_label(mask, structure=np.ones((3, 3))); sz = np.bincount(comp.ravel()); big = sz >= MINREG; big[0] = False
    kept = big[comp][A["rr"], A["cc"]]
    per.append((usable, kept, ON, WR, R, C, A["rr"], A["cc"]))
    tot["usable"] += usable.sum(); tot["kept"] += kept.sum()
    tot["on"] += (ON & usable).sum(); tot["wr"] += (WR & usable).sum(); tot["on_k"] += (ON & kept).sum(); tot["wr_k"] += (WR & kept).sum()
frac = tot["kept"] / tot["usable"]
for _ in range(20):
    o = w_ = 0
    for usable, kept, ON, WR, R, C, rr, cc in per:
        blk = rng.random((R // 5 + 1, C // 5 + 1)) < frac
        rk = blk[rr // 5, cc // 5] & usable
        o += (ON & rk).sum(); w_ += (WR & rk).sum()
    rnd.append(w_ / max(o + w_, 1))
out = {"scroll": "PHerc0139", "label": "segments of different windings coinciding (WRONG) vs separated by 6..20 voxels (ON)",
       "keep_level": KEEP, "area_kept": float(frac), "eval_on": int(tot["on"]), "eval_wrong": int(tot["wr"]),
       "uncropped_wrong_share": float(tot["wr"] / (tot["on"] + tot["wr"])),
       "cropped_wrong_share": float(tot["wr_k"] / max(tot["on_k"] + tot["wr_k"], 1)),
       "random_crop_wrong_share_mean": float(np.mean(rnd)), "random_crop_wrong_share_sd": float(np.std(rnd)),
       "wrong_removed": float(1 - tot["wr_k"] / tot["wr"]), "on_retained": float(tot["on_k"] / tot["on"])}
print(json.dumps(out, indent=1))
