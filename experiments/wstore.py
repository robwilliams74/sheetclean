"""Absolute winding labels from a published winding-inference crossing store.

Each ray in the store was seeded on a spiral-fit winding (seed_winding) at
sample `anchor_sample`; crossing_level counts sheet passages along +t. We turn
each crossing into an absolute winding number

    w = seed_winding + orient * (level - level_at_seed)

where level_at_seed is the level of the crossing nearest the seed sample and
orient is the outward sign from villa/spiral-fitting/winding_supervision.py
(ray_orientation). All points are zyx in the store's reference frame
(9.6 um voxels for PHercParis4, the same frame as the spiral dataset patches).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

INWARD_RAY_TREND = -0.5


def load_umbilicus(path):
    pts = json.loads(Path(path).read_text())["control_points"]
    z = np.array([p["z"] for p in pts], float)
    y = np.array([p["y"] for p in pts], float)
    x = np.array([p["x"] for p in pts], float)
    order = np.argsort(z)
    z, y, x = z[order], y[order], x[order]

    def z_to_yx(zq):
        zq = np.asarray(zq, float)
        return np.stack([np.interp(zq, z, y), np.interp(zq, z, x)], axis=-1)

    return z_to_yx


def _orientation(origin, step, t, offset, z_to_yx):
    sign = np.ones(len(origin), np.float32)
    first, last = offset[:-1], offset[1:] - 1
    rays = np.flatnonzero(last > first)

    def radius(tt):
        p = origin[rays] + tt[:, None] * step[rays]
        return np.linalg.norm(p[:, 1:] - z_to_yx(p[:, 0]), axis=-1)

    tf, tl = t[first[rays]], t[last[rays]]
    span = (tl - tf) * np.linalg.norm(step[rays], axis=-1)
    trend = (radius(tl) - radius(tf)) / np.maximum(span, 1e-9)
    sign[rays[trend < INWARD_RAY_TREND]] = -1.0
    return sign


class WindingLabels:
    def __init__(self, store_dir, umbilicus_json, *, seed_tolerance=6.0):
        root = Path(store_dir)
        manifest = json.loads((root / "manifest.json").read_text())
        anchor = float(manifest["anchor_sample"])
        z_to_yx = load_umbilicus(umbilicus_json)
        pts, wind, rayid = [], [], []
        rseed, rorient = [], []
        ray_base = 0
        self.stats = {"rays": 0, "rays_no_seed_crossing": 0, "crossings": 0}
        for shard in manifest["shards"]:
            d = root / shard["name"]
            a = shard["arrays"]
            ld = lambda k: np.load(d / a[k]["file"], allow_pickle=False)
            origin = ld("ray_origin_zyx").astype(np.float64)
            step = ld("ray_step_zyx").astype(np.float64)
            t = ld("crossing_t").astype(np.float64)
            level = ld("crossing_level").astype(np.int32)
            offset = ld("crossing_offsets").astype(np.int64)
            seed_w = ld("seed_winding").astype(np.int32)
            orient = _orientation(origin, step, t, offset, z_to_yx)
            n = len(origin)
            counts = np.diff(offset)
            ray_of = np.repeat(np.arange(n), counts)
            # crossing nearest the seed sample on each ray
            dist = np.abs(t - anchor) * np.linalg.norm(step[ray_of], axis=-1)
            big = np.full(n, np.inf)
            np.minimum.at(big, ray_of, dist)
            is_min = dist == big[ray_of]
            seed_level = np.zeros(n, np.int32)
            seed_level[ray_of[is_min]] = level[is_min]
            ok_ray = big <= seed_tolerance
            keep = ok_ray[ray_of]
            w = seed_w[ray_of] + orient[ray_of].astype(np.int32) * (level - seed_level[ray_of])
            p = origin[ray_of] + t[:, None] * step[ray_of]
            pts.append(p[keep].astype(np.float32))
            wind.append(w[keep].astype(np.int16))
            rayid.append((ray_of[keep] + ray_base).astype(np.int32))
            rseed.append(seed_w); rorient.append(orient)
            ray_base += n
            self.stats["rays"] += n
            self.stats["rays_no_seed_crossing"] += int((~ok_ray).sum())
            self.stats["crossings"] += int(keep.sum())
        self.points = np.concatenate(pts)
        self.winding = np.concatenate(wind)
        self.ray = np.concatenate(rayid)
        self.ray_seed = np.concatenate(rseed).astype(np.int32)
        self.ray_orient = np.concatenate(rorient).astype(np.int8)
        self.tree = cKDTree(self.points)

    def query(self, zyx, radius=6.0, k=8):
        """Per query point: (label, support, agreement).

        label is the majority absolute winding among crossings within
        `radius` voxels (-9999 if none), support the number of crossings
        used, agreement the fraction voting for the label.
        """
        zyx = np.asarray(zyx, np.float32)
        d, i = self.tree.query(zyx, k=k, distance_upper_bound=radius, workers=-1)
        valid = np.isfinite(d)
        i = np.where(valid, i, 0)
        w = np.where(valid, self.winding[i], -9999).astype(np.int32)
        label = np.full(len(zyx), -9999, np.int32)
        support = valid.sum(1)
        agree = np.zeros(len(zyx), np.float32)
        has = support > 0
        if has.any():
            ws = w[has]
            # majority vote per row
            srt = np.sort(ws, axis=1)
            best = np.full(len(ws), -9999)
            bestc = np.zeros(len(ws), int)
            for c in range(k):
                v = srt[:, c]
                cnt = (srt == v[:, None]).sum(1)
                better = (v != -9999) & (cnt > bestc)
                best = np.where(better, v, best)
                bestc = np.where(better, cnt, bestc)
            label[has] = best
            agree[has] = bestc / np.maximum(support[has], 1)
        return label, support, agree
