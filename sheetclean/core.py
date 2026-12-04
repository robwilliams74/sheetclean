"""Core steps: load tifxyz, normals, misalignment against a prediction, smoothing, cropping, writing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import convolve, gaussian_filter, label

CUBE_HALF = 5          # 11-voxel cube for the structure tensor
CUBE_SIGMA = 1.0
CHUNK = 192            # block size used when streaming the prediction


def load_tifxyz(path: Path, rows: slice | None = None):
    """Return (zyx grid float64 [R, C, 3], valid mask, meta dict). Invalid points are -1 or 0."""
    path = Path(path)
    rs = rows if rows is not None else slice(None)
    z = tifffile.imread(path / "z.tif")[rs]
    y = tifffile.imread(path / "y.tif")[rs]
    x = tifffile.imread(path / "x.tif")[rs]
    zyx = np.stack([z, y, x], -1).astype(np.float64)
    valid = (zyx > 0).all(-1) & np.isfinite(zyx).all(-1)
    meta = json.loads((path / "meta.json").read_text()) if (path / "meta.json").exists() else {}
    return zyx, valid, meta


def grid_normals(zyx, valid):
    """Unit normals from central differences on the grid; also returns where they are defined."""
    gu = np.zeros_like(zyx); gv = np.zeros_like(zyx)
    gu[1:-1] = zyx[2:] - zyx[:-2]; gv[:, 1:-1] = zyx[:, 2:] - zyx[:, :-2]
    gu[0] = zyx[1] - zyx[0]; gu[-1] = zyx[-1] - zyx[-2]
    gv[:, 0] = zyx[:, 1] - zyx[:, 0]; gv[:, -1] = zyx[:, -1] - zyx[:, -2]
    n = np.cross(gu, gv)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    # Note: as evaluated, normals next to invalid neighbours are kept. Masking them
    # is a possible improvement that has not been scored yet.
    ok = valid & (nn[..., 0] > 0)
    return n / np.maximum(nn, 1e-9), ok


def misalignment(points, normals, volume, z_range=None):
    """1 - |dot(surface normal, prediction sheet normal)| per point (NaN where not computable).

    volume: a zarr-like array indexed [z, y, x] (uint8 surface prediction).
    The sheet normal is the dominant eigenvector of the gradient structure tensor
    of an 11-voxel cube (Gaussian sigma 1). Reads the volume block by block.
    """
    out = np.full(len(points), np.nan)
    off = np.arange(-CUBE_HALF, CUBE_HALF + 1)
    shape = np.array(volume.shape)
    sel = np.ones(len(points), bool)
    if z_range is not None:
        sel &= (points[:, 0] >= z_range[0]) & (points[:, 0] < z_range[1])
    ids = np.flatnonzero(sel)
    if not len(ids):
        return out
    keys, inv = np.unique(np.floor(points[ids] / CHUNK).astype(int), axis=0, return_inverse=True)
    inv = inv.ravel()
    for k, key in enumerate(keys):
        idx = ids[inv == k]
        lo = np.maximum(key * CHUNK - CUBE_HALF - 1, 0)
        hi = np.minimum((key + 1) * CHUNK + CUBE_HALF + 1, shape)
        if (hi <= lo).any():
            continue
        blk = np.asarray(volume[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
        c = np.round(points[idx]).astype(int) - lo
        inside = ((c >= CUBE_HALF) & (c < np.array(blk.shape) - CUBE_HALF)).all(1)
        idx, c = idx[inside], c[inside]
        if not len(idx):
            continue
        cubes = blk[c[:, 0, None, None, None] + off[None, :, None, None],
                    c[:, 1, None, None, None] + off[None, None, :, None],
                    c[:, 2, None, None, None] + off[None, None, None, :]].astype(np.float32)
        nonempty = cubes.reshape(len(idx), -1).max(1) > 0
        cubes = gaussian_filter(cubes, (0, CUBE_SIGMA, CUBE_SIGMA, CUBE_SIGMA))
        g = np.gradient(cubes, axis=(1, 2, 3))
        T = np.stack([np.stack([(a * b).sum((1, 2, 3)) for b in g], -1) for a in g], -2)
        sheet_n = np.linalg.eigh(T)[1][:, :, -1]
        al = np.abs(np.einsum("ij,ij->i", sheet_n, normals[idx]))
        out[idx[nonempty]] = 1.0 - al[nonempty]
    return out


def smooth_grid(grid):
    """3x3 mean over defined cells; undefined stays NaN."""
    val = np.where(np.isfinite(grid), grid, 0.0)
    cnt = np.isfinite(grid).astype(float)
    k = np.ones((3, 3))
    sm = convolve(val, k, mode="constant") / np.maximum(convolve(cnt, k, mode="constant"), 1)
    sm[cnt == 0] = np.nan
    return sm


def clean_regions(smooth, threshold, min_region=200):
    """Label 8-connected regions where smooth <= threshold, dropping regions under min_region cells."""
    mask = np.isfinite(smooth) & (smooth <= threshold)
    comp, _ = label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(comp.ravel())
    keep = sizes >= min_region
    keep[0] = False
    remap = np.zeros(len(sizes), int)
    remap[keep] = np.arange(1, keep.sum() + 1)
    return remap[comp]


def write_tifxyz(out_dir: Path, zyx, valid, meta_base: dict, uuid: str, extra: dict | None = None):
    """Write x.tif, y.tif, z.tif (float32, -1 where invalid) and meta.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, ax in enumerate("zyx"):
        a = np.where(valid, zyx[..., i], -1.0).astype(np.float32)
        tifffile.imwrite(out_dir / f"{ax}.tif", a)
    pts = zyx[valid]
    meta = {"format": "tifxyz", "type": "seg", "uuid": uuid,
            "scale": meta_base.get("scale", [0.05, 0.05]),
            "bbox": [pts[:, ::-1].min(0).tolist(), pts[:, ::-1].max(0).tolist()] if len(pts) else None}
    if extra:
        meta.update(extra)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
