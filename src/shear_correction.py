"""Multi-fidelity correction of the 2D plate model with the 3D solid model.

Why: the 3D check showed that the Kirchhoff plate (no transverse-shear
deformation) underestimates the deflection and the face-ply stress of thick
plywood made of species with a very low rolling-shear modulus G_RT. For
example, Sitka spruce has G_RT / E_L = 0.003.

How: on a set of single deck bays (species, thickness, stud spacing a, rib
spacing b) we run both the 3D solid model (every veneer meshed) and the
Navier solution of the same plate. A Gaussian process learns the ratios
    c_w = w_3D / w_plate      and     c_s = sigma_bottom_3D / sigma_plate
(bottom = tension face ply, which governs global bending failure). The design
model multiplies its deck deflection and deck stress by these factors. The
correction is calibrated on simply supported single bays and applied to the
continuous deck, which is an approximation stated in the report.
"""
from pathlib import Path
import numpy as np
import joblib

from materials import SPECIES_ORDER

MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "shear_correction.joblib"
_MODEL = None


def bay_features(species, t, a, b):
    oh = [1.0 if s == species else 0.0 for s in SPECIES_ORDER]
    return np.array(oh + [t * 1e3, a, b])


def run_bay(args):
    """One 3D + Navier evaluation. args = (species, t, a, b)."""
    from materials import Laminate
    from solid3d import solve_bay
    from plate_fem import navier_patch, PATCH_X, PATCH_Y, TRUCK_TRACK
    species, t, a, b = args
    lam = Laminate(species, t)
    xw, yw = a / 2, b / 2 - TRUCK_TRACK / 2
    w, k = 0.0, 0.0
    for yy in (yw, b - yw):
        wi, ki = navier_patch(lam, a, b, 500.0, xw, yy, PATCH_X, PATCH_Y,
                              np.array([xw]), np.array([yw]), 149)
        w += wi; k += ki
    s_plate = float(np.abs(lam.ply_stresses(k)[0]).max())
    r = solve_bay(lam, a, b, 1000.0, n_xy=(4, 6), per_ply=1, h_patch=0.015)
    return dict(species=species, t=t, a=a, b=b, w_plate=float(w[0]), w_3d=r["w_wheel"],
                s_plate=s_plate, s_3d_bottom=r["sL_bottom"], s_3d_max=r["sL_max"],
                c_w=r["w_wheel"] / float(w[0]), c_s=r["sL_bottom"] / s_plate)


def load():
    global _MODEL
    if _MODEL is None:
        _MODEL = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else False
    return _MODEL


def factors(species, t, a, b):
    """(c_w, c_s) for one bay; (1, 1) if no correction model has been built."""
    m = load()
    if not m:
        return 1.0, 1.0
    x = bay_features(species, t, a, b)[None]
    return (float(np.exp(m["w"].predict(x))[0]), float(np.exp(m["s"].predict(x))[0]))
