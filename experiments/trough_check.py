"""Is there a gap between sheets where gen-19 really switches? Trough depth along the normal.

For each labelled edge (from real_switch.py), take the endpoint nearer the
verified sheet... approximated here by both endpoints: sample the prediction
along the gen-19 normal at offsets -15..15 and record the deepest trough on
each side (min over offsets 3..9). Compares switch edges with clean edges.
"""
import sys, json
from pathlib import Path
import numpy as np, zarr, tifffile
from scipy.ndimage import map_coordinates
sys.path.insert(0, str(Path(__file__).parent))
from normal_profile_lib import normals
data = Path(sys.argv[1]); z0, z1 = int(sys.argv[2]), int(sys.argv[3])
slab = zarr.open(str(data / "surface_m7_L2.zarr" / "0"), mode="r")[z0:z1]
e = np.load("real_switch_edges.npz"); r0 = int(e["r0"]); E = e["E"]; y = e["y"]; om = e["offmax"]
G = data / "gen19" / "tifxyz"
zz = tifffile.imread(G / "z.tif"); C = zz.shape[1]
R = int(E.max() // C) + 2
g = np.stack([zz[r0:r0 + R], tifffile.imread(G / "y.tif")[r0:r0 + R], tifffile.imread(G / "x.tif")[r0:r0 + R]], -1).astype(np.float64)
gn, _ = normals(g, (g > 0).all(-1)); flat = g.reshape(-1, 3); fn = gn.reshape(-1, 3)
rng = np.random.default_rng(0)
pick = np.r_[rng.choice(np.flatnonzero(y), 20000, replace=False), rng.choice(np.flatnonzero(~y), 20000, replace=False)]
offs = np.arange(-15, 16)
def prof(idx):
    p = flat[idx][:, None, :] + offs[None, :, None] * fn[idx][:, None, :]
    q = p.reshape(-1, 3).T.copy(); q[0] -= z0
    return map_coordinates(slab, q, order=1, mode="constant", cval=0).reshape(len(idx), len(offs))
res = {}
for name, sel in (("switch", pick[:20000]), ("clean", pick[20000:])):
    P = np.maximum(prof(E[sel, 0]), 0)
    trough = np.minimum(P[:, 15 + 3:15 + 10].min(1), P[:, 15 - 9:15 - 2].min(1))  # shallower side counts
    deep = np.maximum(P[:, 15 + 3:15 + 10].min(1), P[:, 15 - 9:15 - 2].min(1))      # both sides must have a gap
    res[name] = {"mean_profile": [int(v) for v in P.mean(0)],
                 "share_no_gap_on_some_side(min>=128)": float((deep >= 128).mean()),
                 "share_gap_both_sides(min<64)": float((deep < 64).mean()),
                 "center_on_sheet(max within 2 >=128)": float((P[:, 13:18].max(1) >= 128).mean())}
print(json.dumps(res, indent=1))
