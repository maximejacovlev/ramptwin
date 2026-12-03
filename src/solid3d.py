"""3D solid finite-element check of a plywood deck bay (level 3 of the
verification pyramid).

Every veneer is meshed explicitly with 27-node quadratic hexahedra
(scikit-fem ElementHex2), each with its own orthotropic 3D stiffness
(L, T in plane; R through the thickness, including the very low rolling-shear
modulus G_RT of cross plies). This checks two assumptions of the plate model:
(1) Classical Lamination Theory, (2) no transverse-shear deformation.

Quarter-symmetric model of a simply supported a x b bay loaded by the two
wheels of one truck (same case as the Navier / plate verification).
CalculiX was not available on this machine (no Homebrew formula), so the 3D
check is done with this independent solid model instead.
"""

import numpy as np
from skfem import (MeshHex, Basis, FacetBasis, ElementHex2, ElementVector,
                   BilinearForm, LinearForm, asm, condense, solve)
from scipy.sparse.linalg import spsolve
from materials import engineering_constants
from plate_fem import TRUCK_TRACK, PATCH_X, PATCH_Y


def ortho_C(c):
    E1, E2, E3 = c["E1"], c["E2"], c["E3"]
    n12, n13, n23 = c["nu12"], c["nu13"], c["nu23"]
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E3
    S[0, 1] = S[1, 0] = -n12 / E1
    S[0, 2] = S[2, 0] = -n13 / E1
    S[1, 2] = S[2, 1] = -n23 / E2
    S[3, 3], S[4, 4], S[5, 5] = 1 / c["G23"], 1 / c["G13"], 1 / c["G12"]
    return np.linalg.inv(S)          # Voigt order 11,22,33,23,13,12


def rot90_C(C):
    """Swap material axes 1 and 2 (ply rotated by 90 deg about z)."""
    p = [1, 0, 2, 4, 3, 5]
    return C[np.ix_(p, p)]


def solve_bay(lam, a, b, P_total, n_xy=(10, 14), per_ply=1, h_patch=0.005,
              shear_scale=1.0):
    """shear_scale multiplies the transverse shear moduli G13, G23 (a large
    value removes transverse-shear deformation: the Kirchhoff limit)."""
    c = engineering_constants(lam.species)
    c["G13"] *= shear_scale
    c["G23"] *= shear_scale
    C0 = ortho_C(c)
    C90 = rot90_C(C0)
    t = lam.thickness
    zint = lam.z + t / 2                       # 0 .. t
    z = np.unique(np.concatenate([np.linspace(zint[k], zint[k + 1], per_ply + 1)
                                  for k in range(lam.n_plies)]))
    xw = a / 2                                 # wheel x (on symmetry plane)
    yw = b / 2 - TRUCK_TRACK / 2               # one wheel in the quarter

    def axis(L, centre, half, n):
        base = np.linspace(0, L, n + 1)
        fine = np.arange(centre - 3 * half, centre + 3 * half + 1e-12, h_patch)
        pts = np.concatenate([base, fine, [centre - half, centre, centre + half]])
        pts = pts[(pts >= 0) & (pts <= L)]
        pts = np.unique(np.round(pts, 9))
        return pts[np.concatenate([[True], np.diff(pts) > 1e-4])]

    x = axis(a / 2, xw, PATCH_X / 2, n_xy[0])
    y = axis(b / 2, yw, PATCH_Y / 2, n_xy[1])
    mesh = MeshHex.init_tensor(x, y, z)
    e = ElementVector(ElementHex2())
    basis = Basis(mesh, e, intorder=3)

    # ply angle per element (from element centroid z)
    zc = mesh.p[2, mesh.t].mean(axis=0)
    ply = np.clip(np.searchsorted(zint, zc) - 1, 0, lam.n_plies - 1)
    is90 = np.array([lam.angles[k] % 180 == 90 for k in ply])

    def voigt(gr):
        return [gr[0, 0], gr[1, 1], gr[2, 2], gr[1, 2] + gr[2, 1],
                gr[0, 2] + gr[2, 0], gr[0, 1] + gr[1, 0]]

    @BilinearForm
    def stiff(u, v, w):
        eu, ev = voigt(u.grad), voigt(v.grad)
        flag = w["is90"]
        out = 0
        for i in range(6):
            for j in range(6):
                cij = C0[i, j] * (1 - flag) + C90[i, j] * flag
                if C0[i, j] != 0 or C90[i, j] != 0:
                    out = out + cij * eu[j] * ev[i]
        return out

    flag = np.repeat(is90[:, None].astype(float), basis.X.shape[-1], axis=1)
    K = asm(stiff, basis, is90=flag)

    # pressure on the top face patch (quarter of one patch: half in x)
    top = mesh.facets_satisfying(lambda p: np.isclose(p[2], t))
    fb = FacetBasis(mesh, e, facets=top, intorder=4)
    q = (P_total / 2) / (PATCH_X * PATCH_Y)      # one wheel carries P/2

    @LinearForm
    def load(v, w):
        X, Y = w.x[0], w.x[1]
        ind = ((np.abs(X - xw) <= PATCH_X / 2 + 1e-9)
               & (np.abs(Y - yw) <= PATCH_Y / 2 + 1e-9))
        return -q * ind * v[2]

    F = asm(load, fb)

    # boundary conditions
    D = np.concatenate([
        basis.get_dofs(lambda p: np.isclose(p[0], 0)).all("u^3"),     # SS x=0
        basis.get_dofs(lambda p: np.isclose(p[1], 0)).all("u^3"),     # SS y=0
        basis.get_dofs(lambda p: np.isclose(p[0], a / 2)).all("u^1"),  # sym
        basis.get_dofs(lambda p: np.isclose(p[1], b / 2)).all("u^2"),  # sym
    ])
    u = solve(*condense(K, F, D=np.unique(D)), solver=lambda A, f: spsolve(A, f))

    # deflection under the wheel at mid-plane and max ply stress along grain
    uz = u[basis.nodal_dofs[2]]
    pts = mesh.p
    sel = np.isclose(pts[0], xw) & np.isclose(pts[1], yw)
    zmid = pts[2][sel]
    w_wheel = -uz[sel][np.argmin(np.abs(zmid - t / 2))]

    # stress along grain in the bottom face ply (tension), evaluated at qp
    f = basis.interpolate(u)
    g = f.grad                                      # (3,3,nel,nqp)
    eps = np.array(voigt(g))                        # (6,nel,nqp)
    sig = (np.einsum("ij,jeq->ieq", C0, eps) * (1 - flag)[None]
           + np.einsum("ij,jeq->ieq", C90, eps) * flag[None])
    sL = np.where(is90[:, None], sig[1], sig[0])
    bottom = ply == 0            # tension face ply (global bending failure)
    return dict(w_wheel=w_wheel, sL_max=float(np.abs(sL).max()),
                sL_bottom=float(np.abs(sL[bottom]).max()),
                n_dofs=basis.N, mesh=mesh, xw=xw, yw=yw)
