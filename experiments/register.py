"""Per-ray integer offset registration from verified patches, scored on held-out patches.

Model: corrected winding of a hit = raw_w + o[ray]; every verified patch has one
winding. Fit o on train patches by alternating weighted modes; score purity
(share of hit weight on the patch's majority winding) on held-out patches,
raw versus registered, over the same hits (rays seen in training only).
"""
import argparse, json
import numpy as np

def wmode(groups, vals, wts, n):
    """Weighted mode of vals per group id in [0, n). Returns mode, winner weight, total weight."""
    if len(groups) == 0:
        return np.zeros(n, np.int64), np.full(n, -1.0), np.zeros(n)
    order = np.lexsort((vals, groups))
    g, v, w = groups[order], vals[order], wts[order]
    new = np.r_[True, (g[1:] != g[:-1]) | (v[1:] != v[:-1])]
    run = np.cumsum(new) - 1
    rw = np.bincount(run, w); rg = g[new]; rv = v[new]
    best = np.full(n, -1.0); mode = np.zeros(n, np.int64)
    o2 = np.lexsort((rw, rg))  # within group ascending weight, last wins
    best[rg[o2]] = rw[o2]; mode[rg[o2]] = rv[o2]
    tot = np.bincount(g, w, minlength=n)
    return mode, best, tot

ap = argparse.ArgumentParser()
ap.add_argument("hits"); ap.add_argument("--test-frac", type=float, default=0.1)
ap.add_argument("--iters", type=int, default=15); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default="")
a = ap.parse_args()
h = np.load(a.hits)
p, r, w, c = h["patch"].astype(np.int64), h["ray"].astype(np.int64), h["raw_w"].astype(np.int64), h["count"].astype(float)
npatch = len(h["names"]); nray = int(r.max()) + 1
rng = np.random.default_rng(a.seed)
test = rng.random(npatch) < a.test_frac
tr = ~test[p]
o = np.zeros(nray, np.int64)
for it in range(a.iters):
    Wp, _, _ = wmode(p[tr], w[tr] + o[r[tr]], c[tr], npatch)
    newo, _, _ = wmode(r[tr], Wp[p[tr]] - w[tr], c[tr], nray)
    seen = np.bincount(r[tr], minlength=nray) > 0
    changed = int((newo[seen] != o[seen]).sum()); o[seen] = newo[seen]
    fit = (w[tr] + o[r[tr]] == Wp[p[tr]])
    print(f"iter {it}: rays changed {changed}, train hit-weight agreement {np.average(fit, weights=c[tr]):.4f}", flush=True)
    if changed == 0: break

def purity(sel, vals):
    m, b, t = wmode(p[sel], vals, c[sel], npatch)
    ok = t > 0
    return b[ok] / t[ok], t[ok]

te = test[p] & seen[r]
if not te.any():
    raise SystemExit("no held-out hits on registered rays (patches share no rays)")
res = {}
for name, vals in [("raw", w[te]), ("registered", w[te] + o[r[te]])]:
    pur, wt = purity(te, vals)
    res[name] = dict(patches=int(len(pur)), median=float(np.median(pur)), p10=float(np.percentile(pur, 10)),
                     weighted_mean=float(np.average(pur, weights=wt)), share_pure=float((pur >= 0.999).mean()))
te_all = test[p]
res["test_hit_weight_on_registered_rays"] = float(c[te].sum() / c[te_all].sum())
res["test_patches"] = int(test.sum()); res["train_rays_registered"] = int(seen.sum())
print(json.dumps(res, indent=1))
if a.out:
    np.savez_compressed(a.out, offset=o, seen=seen, test=test)
