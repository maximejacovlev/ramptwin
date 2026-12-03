"""Tiny z-buffer software renderer (numpy) for clean CAD images, with correct
occlusion (matplotlib's 3D painter algorithm gets wooden frames wrong)."""
import numpy as np


def look_at(eye, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, u, -f])


def render(meshes, eye, target, size=(1600, 1100), fov=35.0, light=(0.3, -0.5, 0.8),
           bg=(1, 1, 1), edge=True):
    """meshes: list of (triangles (n,3,3), rgb). Returns an (H, W, 3) image."""
    Wp, Hp = size
    eye = np.asarray(eye, float)
    Rm = look_at(eye, target)
    L = np.asarray(light, float); L /= np.linalg.norm(L)
    f = 0.5 * Hp / np.tan(np.radians(fov) / 2)
    img = np.ones((Hp, Wp, 3)) * np.asarray(bg)
    zbuf = np.full((Hp, Wp), np.inf)
    idbuf = np.full((Hp, Wp), -1, int)
    tid = 0
    for T, rgb in meshes:
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
        cam = (T - eye) @ Rm.T                     # camera coords, looking down -z
        depth = -cam[..., 2]
        px = Wp / 2 + f * cam[..., 0] / depth
        py = Hp / 2 - f * cam[..., 1] / depth
        shade = 0.35 + 0.65 * np.abs(n @ L)
        col = np.clip(np.asarray(rgb)[None] * shade[:, None], 0, 1)
        for i in range(len(T)):
            if (depth[i] <= 0.01).any():
                continue
            xs, ys, zs = px[i], py[i], depth[i]
            x0, x1 = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), Wp - 1))
            y0, y1 = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), Hp - 1))
            if x0 > x1 or y0 > y1:
                continue
            X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
            if abs(d) < 1e-12:
                continue
            a = ((ys[1] - ys[2]) * (X - xs[2]) + (xs[2] - xs[1]) * (Y - ys[2])) / d
            b = ((ys[2] - ys[0]) * (X - xs[2]) + (xs[0] - xs[2]) * (Y - ys[2])) / d
            c = 1 - a - b
            inside = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6)
            if not inside.any():
                continue
            z = 1 / (a / zs[0] + b / zs[1] + c / zs[2])
            sub = zbuf[y0:y1 + 1, x0:x1 + 1]
            m = inside & (z < sub)
            sub[m] = z[m]
            img[y0:y1 + 1, x0:x1 + 1][m] = col[i]
            idbuf[y0:y1 + 1, x0:x1 + 1][m] = tid
        tid += 1
    if edge:   # outline between different parts and depth discontinuities
        zb = np.where(np.isfinite(zbuf), zbuf, 1e3)
        e = np.zeros_like(zb, bool)
        for ax in (0, 1):
            dz = np.abs(np.diff(zb, axis=ax)) > 0.03
            di = np.diff(idbuf, axis=ax) != 0
            ee = dz | di
            if ax == 0:
                e[1:] |= ee
            else:
                e[:, 1:] |= ee
        img[e] = img[e] * 0.35
    return img
