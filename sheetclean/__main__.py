"""Command line: python -m sheetclean --surface DIR --prediction ZARR --out DIR [options]."""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
import zarr

from . import __version__
from .core import clean_regions, grid_normals, load_tifxyz, misalignment, smooth_grid, write_tifxyz


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sheetclean", description=__doc__)
    ap.add_argument("--surface", required=True, help="tifxyz directory (x.tif, y.tif, z.tif, meta.json)")
    ap.add_argument("--prediction", required=True, help="surface prediction zarr array in the same voxel frame, e.g. .../surface.zarr/0")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--keep", type=float, default=0.5, help="fraction of scored cells kept before the region size filter (default 0.5)")
    ap.add_argument("--threshold", type=float, default=None, help="fixed smoothed misalignment threshold; overrides --keep")
    ap.add_argument("--min-region", type=int, default=200, help="smallest kept region in grid cells (default 200)")
    ap.add_argument("--z-range", type=float, nargs=2, default=None, help="only score points with z in [lo, hi)")
    ap.add_argument("--rows", type=int, nargs=2, default=None, help="only load grid rows [lo, hi)")
    a = ap.parse_args(argv)

    rows = slice(*a.rows) if a.rows else None
    row0 = a.rows[0] if a.rows else 0
    zyx, valid, meta = load_tifxyz(Path(a.surface), rows)
    normals, ok = grid_normals(zyx, valid)
    vol = zarr.open(a.prediction, mode="r")
    R, C = valid.shape
    mis = np.full((R, C), np.nan)
    rr, cc = np.nonzero(ok)
    mis[rr, cc] = misalignment(zyx[rr, cc], normals[rr, cc], vol, a.z_range)
    sm = smooth_grid(mis)
    thr = a.threshold if a.threshold is not None else float(np.nanpercentile(sm, a.keep * 100))
    regions = clean_regions(sm, thr, a.min_region)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(out / "misalignment.tif", np.nan_to_num(sm, nan=-1).astype(np.float32))
    tifffile.imwrite(out / "regions.tif", regions.astype(np.int32))
    patches = []
    for k in range(1, regions.max() + 1):
        m = regions == k
        r_idx, c_idx = np.nonzero(m)
        r0, r1, c0, c1 = r_idx.min(), r_idx.max() + 1, c_idx.min(), c_idx.max() + 1
        name = f"clean_{k:04d}"
        write_tifxyz(out / "patches" / name, zyx[r0:r1, c0:c1], m[r0:r1, c0:c1] & valid[r0:r1, c0:c1], meta, name,
                     {"source_surface": str(Path(a.surface).name), "source_rows": [int(r0 + row0), int(r1 + row0)],
                      "source_cols": [int(c0), int(c1)], "sheetclean": {"version": __version__, "threshold": thr, "min_region": a.min_region}})
        patches.append({"name": name, "cells": int(m.sum())})
    scored = int(np.isfinite(sm).sum())
    summary = {"version": __version__, "surface": str(a.surface), "prediction": str(a.prediction), "threshold": thr,
               "scored_cells": scored, "kept_cells": int((regions > 0).sum()),
               "area_kept": float((regions > 0).sum() / max(scored, 1)), "patches": len(patches)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
