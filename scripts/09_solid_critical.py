"""3D solid check of the critical deck bay of the conventional and the
recommended designs (one bay between two studs and two ribs, simply
supported, two wheels of one truck at mid-bay).
Compares 3D solid (every ply meshed) vs 2D plate FEM vs Navier series.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from common import record, load_results
from design import Design, REFERENCE, W
from materials import Laminate
from plate_fem import DeckPlate, navier_patch, PATCH_X, PATCH_Y, TRUCK_TRACK
from solid3d import solve_bay
import shear_correction

best = load_results()["optimisation"]["recommended"]
REC = Design(best["species"], best["t_deck"], best["stud_spacing"], int(best["n_ribs"]), best["stud_depth"])
out = {}
for name, d in [("conventional", REFERENCE), ("recommended", REC)]:
    lam = Laminate(d.species, d.t_deck)
    a, b = d.stud_spacing, W / (d.n_ribs - 1)
    xw, yw = a / 2, b / 2 - TRUCK_TRACK / 2
    w_nav, k_nav = 0, 0
    for yy in (yw, b - yw):
        wi, ki = navier_patch(lam, a, b, 500.0, xw, yy, PATCH_X, PATCH_Y, np.array([xw]), np.array([yw]), 199)
        w_nav += wi; k_nav += ki
    sL_nav = float(np.abs(lam.ply_stresses(k_nav)[0]).max())
    p = DeckPlate(lam, None, None, None, simply_supported_box=(a, b))
    r2 = p.solve_static(1000.0)
    i = np.argmin((p.mesh.p[0] - xw) ** 2 + (p.mesh.p[1] - yw) ** 2)
    t0 = time.time()
    r3 = solve_bay(lam, a, b, 1000.0, n_xy=(8, 12), per_ply=1, h_patch=0.0075)
    out[name] = dict(bay=[a, b], n_plies=lam.n_plies,
                     w_navier_mm=float(w_nav[0] * 1e3), w_plate_mm=float(r2["w"][i] * 1e3),
                     w_solid_mm=float(r3["w_wheel"] * 1e3), sL_navier=sL_nav, sL_solid=r3["sL_max"],
                     solid_dofs=int(r3["n_dofs"]), solid_seconds=time.time() - t0,
                     shear_softening_pct=float((r3["w_wheel"] / w_nav[0] - 1) * 100),
                     stress_diff_pct=float((r3["sL_max"] / sL_nav - 1) * 100),
                     sL_solid_bottom=r3["sL_bottom"])
    c_w, c_s = shear_correction.factors(d.species, d.t_deck, a, b)
    out[name].update(c_w=c_w, c_s=c_s,
                     corrected_w_residual_pct=float((r3["w_wheel"] / (c_w * w_nav[0]) - 1) * 100),
                     corrected_s_residual_pct=float((r3["sL_bottom"] / (c_s * sL_nav) - 1) * 100))
    print(name, out[name])
record("solid_check", out)
