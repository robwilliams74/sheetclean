"""Shared helpers."""
import numpy as np

def normals(zyx, valid):
    gu = np.zeros_like(zyx); gv = np.zeros_like(zyx)
    gu[1:-1] = zyx[2:] - zyx[:-2]; gv[:, 1:-1] = zyx[:, 2:] - zyx[:, :-2]
    gu[0] = zyx[1] - zyx[0]; gu[-1] = zyx[-1] - zyx[-2]
    gv[:, 0] = zyx[:, 1] - zyx[:, 0]; gv[:, -1] = zyx[:, -1] - zyx[:, -2]
    n = np.cross(gu, gv); nn = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(nn, 1e-9), valid & (nn[..., 0] > 0)

