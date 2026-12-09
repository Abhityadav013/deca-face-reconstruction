"""Small helpers shared by the visualisation scripts (NumPy + Matplotlib only, no OpenGL)."""
import pickle

import numpy as np
from matplotlib.collections import PolyCollection


def read_obj(path):
    """Plain OBJ reader that keeps the original vertex order (UVs / normals ignored).
    trimesh would split vertices at UV seams (5023 -> 5118), which breaks the
    1:1 correspondence with the FLAME template."""
    V, F = [], []
    for line in open(path):
        if line.startswith('v '):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('f '):
            F.append([int(t.split('/')[0]) - 1 for t in line.split()[1:4]])
    return np.array(V), np.array(F)


def load_flame_template(pkl_path):
    flame = pickle.load(open(pkl_path, 'rb'), encoding='latin1')   # needs (patched) chumpy
    return np.array(flame['v_template'])


def kabsch(X, T):
    """Rotation R and centre mu such that (X - mu) @ R.T best matches the centred template T.
    Used to remove DECA's estimated head pose (same 5023-vertex FLAME topology)."""
    Tc = T - T.mean(0)
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc.T @ Tc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, X.mean(0)


def rot(yaw, pitch):
    y, p = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return Rx @ Ry


def render(ax, V, F, yaw, pitch):
    """Orthographic grey-shaded render: back-face culling + painter's algorithm + Lambert light."""
    P = V @ rot(yaw, pitch).T
    tri = P[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    if (n[:, 2] > 0).mean() < 0.3:          # winding convention check
        n = -n
    keep = n[:, 2] > 0
    tri, n = tri[keep], n[keep]
    order = np.argsort(tri[:, :, 2].mean(1))
    light = np.array([0.3, 0.4, 1.0]); light /= np.linalg.norm(light)
    shade = np.clip(0.18 + 0.82 * np.clip(n[order] @ light, 0, 1), 0, 1)
    ax.add_collection(PolyCollection(tri[order][:, :, :2], facecolors=np.repeat(shade[:, None], 3, 1),
                                     edgecolors='none', antialiased=False))
    ax.set_aspect('equal'); ax.autoscale_view(); ax.axis('off')
