"""2D finite-element model of the ramp deck as an orthotropic laminated plate.

Level 2 of the verification pyramid (1D beam -> 2D plate -> 3D solid).

Kirchhoff plate, bending stiffness matrix D from Classical Lamination Theory
(materials.Laminate), discretised with the Morley triangle (scikit-fem).
The deck panel is continuous over a grid of line supports:
  - studs  (lisses)  : lines x = i * stud_spacing      (w = 0)
  - ribs   (couples) : lines y = j * rib_spacing       (w = 0)
The curved deck is unrolled (radius >> stud spacing).

Load: wheel contact patches (pressure), by default the two wheels of one
truck (truck axle along y) at the centre of the central bay.
"""

import numpy as np
from scipy.sparse.linalg import spsolve, eigsh
from skfem import (MeshTri, Basis, ElementTriMorley, BilinearForm,
                   LinearForm, asm, condense, solve)

# Skateboard geometry (assumptions, see docs/sources.md "Assumptions")
TRUCK_TRACK = 0.22      # distance between wheel centres on one truck [m]
WHEELBASE = 0.36        # distance between the two trucks [m]
PATCH_X, PATCH_Y = 0.020, 0.030   # wheel contact patch [m]


def graded_axis(L, lines, refine_centres, h_far=0.03, h_near=0.006,
                r_near=0.06, extra=()):
    """1D grid on [0, L] that contains every support line and patch edge,
    is fine (h_near) within r_near of each load centre and coarse elsewhere."""
    pts = set(np.round(np.concatenate([[0, L], lines, list(extra)]), 9))
    x = 0.0
    while x < L:
        d = min([abs(x - c) for c in refine_centres] + [1e9])
        h = h_near if d < r_near else min(h_far, h_near + 0.5 * (d - r_near))
        x += h
        if x < L:
            pts.add(round(x, 9))
    pts = np.array(sorted(pts))
    keep = np.concatenate([[True], np.diff(pts) > 1e-4])
    return pts[keep]


def wheel_patches(xc, yc, layout="truck_y"):
    """Centres of loaded wheels.  'truck_y': 2 wheels of one truck, axle
    along y. 'board_x': 4 wheels, board along x. 'board_y': board along y."""
    if layout == "truck_y":
        return [(xc, yc - TRUCK_TRACK / 2), (xc, yc + TRUCK_TRACK / 2)]
    if layout == "board_x":
        return [(xc + sx * WHEELBASE / 2, yc + sy * TRUCK_TRACK / 2)
                for sx in (-1, 1) for sy in (-1, 1)]
    if layout == "board_y":
        return [(xc + sx * TRUCK_TRACK / 2, yc + sy * WHEELBASE / 2)
                for sx in (-1, 1) for sy in (-1, 1)]
    raise ValueError(layout)


class DeckPlate:
    def __init__(self, lam, stud_spacing, width, n_ribs, n_bays_x=5,
                 load_layout="truck_y", h_far=0.03, h_near=0.006,
                 simply_supported_box=None):
        """simply_supported_box=(a, b): single simply supported a x b plate
        (used for verification against Navier)."""
        self.lam = lam
        if simply_supported_box is not None:
            a, b = simply_supported_box
            self.Lx, self.Ly = a, b
            xlines, ylines = [0, a], [0, b]
            xc, yc = a / 2, b / 2
        else:
            self.Lx = n_bays_x * stud_spacing
            self.Ly = width
            xlines = stud_spacing * np.arange(n_bays_x + 1)
            ylines = np.linspace(0, width, n_ribs)
            xc = stud_spacing * (n_bays_x // 2 + 0.5)       # mid central bay
            rib_sp = width / (n_ribs - 1)
            yc = rib_sp * ((n_ribs - 1) // 2 + 0.5) if n_ribs > 2 else width / 2
        self.xlines, self.ylines = np.asarray(xlines), np.asarray(ylines)
        self.centres = wheel_patches(xc, yc, load_layout)
        ex = sorted({c[0] + s * PATCH_X / 2 for c in self.centres for s in (-1, 1)})
        ey = sorted({c[1] + s * PATCH_Y / 2 for c in self.centres for s in (-1, 1)})
        ex = [e for e in ex if 0 < e < self.Lx]
        ey = [e for e in ey if 0 < e < self.Ly]
        x = graded_axis(self.Lx, self.xlines, [c[0] for c in self.centres],
                        h_far, h_near, extra=ex)
        y = graded_axis(self.Ly, self.ylines, [c[1] for c in self.centres],
                        h_far, h_near, extra=ey)
        self.mesh = MeshTri.init_tensor(x, y)
        self.basis = Basis(self.mesh, ElementTriMorley(), intorder=4)
        self._assemble()

    # ------------------------------------------------------------------
    def _assemble(self):
        D = self.lam.D

        @BilinearForm
        def stiff(u, v, w):
            uh, vh = u.hess, v.hess
            uxx, uyy, uxy = uh[0, 0], uh[1, 1], uh[0, 1]
            vxx, vyy, vxy = vh[0, 0], vh[1, 1], vh[0, 1]
            return (D[0, 0] * uxx * vxx + D[1, 1] * uyy * vyy
                    + D[0, 1] * (uxx * vyy + uyy * vxx)
                    + 4 * D[2, 2] * uxy * vxy)

        m_a = self.lam.mass_per_area

        @BilinearForm
        def mass(u, v, w):
            return m_a * u * v

        self.K = asm(stiff, self.basis)
        self.M = asm(mass, self.basis)

        xl, yl = self.xlines, self.ylines

        def on_support(p):
            return (np.isclose(p[0][:, None], xl[None, :], atol=1e-7).any(1)
                    | np.isclose(p[1][:, None], yl[None, :], atol=1e-7).any(1))

        self.fixed = self.basis.get_dofs(lambda p: on_support(p)).nodal["u"]
        self.free = np.setdiff1d(np.arange(self.basis.N), self.fixed)
        self.u_dofs = self.basis.nodal_dofs[0]

    def load_vector(self, P_total, centres=None):
        centres = self.centres if centres is None else centres
        q = P_total / (len(centres) * PATCH_X * PATCH_Y)

        @LinearForm
        def lf(v, w):
            x, y = w.x
            ind = np.zeros_like(x)
            for cx, cy in centres:
                ind += ((np.abs(x - cx) <= PATCH_X / 2 + 1e-9)
                        & (np.abs(y - cy) <= PATCH_Y / 2 + 1e-9))
            return q * ind * v

        return asm(lf, self.basis)

    def solve_static(self, P_total=1.0, F=None):
        F = self.load_vector(P_total) if F is None else F
        u = solve(*condense(self.K, F, D=self.fixed))
        return self.postprocess(u)

    def curvatures(self, u):
        f = self.basis.interpolate(u)
        h = f.hess                               # (2, 2, nel, nqp)
        return np.stack([h[0, 0], h[1, 1], 2 * h[0, 1]], axis=-1)  # (nel,nqp,3)

    def postprocess(self, u):
        kap = self.curvatures(u)
        fi = self.lam.failure_index(kap)
        sL, sT = self.lam.ply_stresses(kap)
        w = u[self.u_dofs]
        return dict(u=u, w=w, w_max=np.max(np.abs(w)),
                    fi_max=float(fi.max()), sL_max=float(np.abs(sL).max()),
                    sT_max=float(np.abs(sT).max()), kappa=kap,
                    reaction_sum=None)

    def modes(self, k=8):
        Kf = self.K[self.free][:, self.free]
        Mf = self.M[self.free][:, self.free]
        vals, vecs = eigsh(Kf, k=k, M=Mf, sigma=0, which="LM")
        order = np.argsort(vals)
        vals, vecs = vals[order], vecs[:, order]
        full = np.zeros((self.basis.N, k))
        full[self.free] = vecs
        return np.sqrt(np.abs(vals)) / (2 * np.pi), full

    def stud_reaction_fraction(self, u, F):
        """Share of the applied load carried by the most loaded support line
        parallel to y (a stud) -> design load of that stud."""
        R = self.K @ u - F                        # reactions at fixed dofs
        nodes = self.mesh.p
        best = 0.0
        for xl in self.xlines:
            sel = np.isclose(nodes[0], xl, atol=1e-7)
            sel &= ~np.isclose(nodes[1], 0) & ~np.isclose(nodes[1], self.Ly)
            dofs = self.u_dofs[sel]
            best = max(best, abs(R[dofs].sum()))
        return best / abs(F.sum())


# ----------------------------------------------------------------------
# Navier series for a simply supported orthotropic plate under a patch load
# ----------------------------------------------------------------------
def navier_patch(lam, a, b, P, x0, y0, c, d, xs, ys, n_terms=199):
    """Deflection and curvatures at points (xs, ys)."""
    D = lam.D
    q0 = P / (c * d)
    w = np.zeros_like(xs, dtype=float)
    kx = np.zeros_like(w); ky = np.zeros_like(w)
    for m in range(1, n_terms + 1, 1):
        am = m * np.pi / a
        for n in range(1, n_terms + 1, 1):
            bn = n * np.pi / b
            qmn = (16 * q0 / (np.pi ** 2 * m * n) * np.sin(am * x0) * np.sin(bn * y0)
                   * np.sin(am * c / 2) * np.sin(bn * d / 2))
            den = (D[0, 0] * am ** 4 + 2 * (D[0, 1] + 2 * D[2, 2]) * am ** 2 * bn ** 2
                   + D[1, 1] * bn ** 4)
            wmn = qmn / den
            s = np.sin(am * xs) * np.sin(bn * ys)
            w += wmn * s
            kx += wmn * am ** 2 * s
            ky += wmn * bn ** 2 * s
    return w, np.stack([kx, ky, np.zeros_like(kx)], axis=-1)


def navier_frequency(lam, a, b, m=1, n=1):
    D = lam.D
    am, bn = m * np.pi / a, n * np.pi / b
    om2 = (D[0, 0] * am ** 4 + 2 * (D[0, 1] + 2 * D[2, 2]) * am ** 2 * bn ** 2
           + D[1, 1] * bn ** 4) / lam.mass_per_area
    return np.sqrt(om2) / (2 * np.pi)
