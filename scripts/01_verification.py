"""Verification pyramid: 1D beam -> 2D plate -> 3D solid, plus the
time integration of the impact model.

Outputs: data/verification.json (via results.json), figures/fig_verification.png
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import matplotlib.pyplot as plt
from common import FIG, COLORS, style, record
from materials import Laminate
from deck_fem import solve_deck
from plate_fem import DeckPlate, navier_patch, navier_frequency, PATCH_X, PATCH_Y, TRUCK_TRACK
from solid3d import solve_bay
from design import REFERENCE
from evaluate import evaluate, DESIGN_CASE

style()
res = {}

# ---------------------------------------------------------------- level 1
E, t, b, L, P = 10e9, 0.018, 0.3, 0.6, 1000.0
r1 = solve_deck(E, t, b, L, n_spans=1, load=P, load_span=0, elements_per_span=40)
I = b * t ** 3 / 12
res["beam_defl_error_pct"] = abs(r1["deflection_max"] / (P * L ** 3 / (48 * E * I)) - 1) * 100
res["beam_stress_error_pct"] = abs(r1["sigma_max"] / ((P * L / 4) * (t / 2) / I) - 1) * 100
print("1D beam vs textbook:", res["beam_defl_error_pct"], res["beam_stress_error_pct"])

# ---------------------------------------------------------------- level 2
lam = Laminate("yellow_birch", 0.018)
a, bb = 0.40, 0.60
xw, yw = a / 2, bb / 2 - TRUCK_TRACK / 2
X, Y = np.array([xw]), np.array([yw])
w_nav, k_nav = 0, 0
for yy in (yw, bb / 2 + TRUCK_TRACK / 2):
    wi, ki = navier_patch(lam, a, bb, 500.0, xw, yy, PATCH_X, PATCH_Y, X, Y, n_terms=299)
    w_nav += wi; k_nav += ki
w_nav = float(w_nav[0]); sL_nav = float(np.abs(lam.ply_stresses(k_nav)[0]).max())
fi_nav = float(lam.failure_index(k_nav).max())
f_nav = navier_frequency(lam, a, bb)
conv = []
for hf, hn in [(0.06, 0.02), (0.04, 0.012), (0.03, 0.006), (0.02, 0.004), (0.01, 0.002), (0.006, 0.0015)]:
    t0 = time.time()
    p = DeckPlate(lam, None, None, None, simply_supported_box=(a, bb), h_far=hf, h_near=hn)
    r = p.solve_static(1000.0)
    i = np.argmin((p.mesh.p[0] - xw) ** 2 + (p.mesh.p[1] - yw) ** 2)
    f, _ = p.modes(2)
    conv.append(dict(h_near=hn, dofs=int(p.basis.N), w=float(r["w"][i]),
                     fi=r["fi_max"], f1=float(f[0]), time=time.time() - t0))
    print("plate", conv[-1])
res["plate_vs_navier"] = conv
res["navier"] = dict(w=w_nav, fi=fi_nav, sL=sL_nav, f1=f_nav)
prod = [c for c in conv if c["h_near"] == 0.006][0]
fine = conv[-1]
res["plate_prod_w_error_pct"] = abs(prod["w"] / w_nav - 1) * 100
res["plate_prod_fi_error_pct"] = abs(prod["fi"] / fi_nav - 1) * 100
res["plate_fine_w_error_pct"] = abs(fine["w"] / w_nav - 1) * 100
res["plate_fine_fi_error_pct"] = abs(fine["fi"] / fi_nav - 1) * 100
res["plate_prod_f1_error_pct"] = abs(prod["f1"] / f_nav - 1) * 100

# ---------------------------------------------------------------- level 3
solid = []
for n_xy, per_ply, hp in [((4, 6), 1, 0.015), ((6, 8), 1, 0.01), ((8, 12), 1, 0.0075)]:
    t0 = time.time()
    r = solve_bay(lam, a, bb, 1000.0, n_xy=n_xy, per_ply=per_ply, h_patch=hp)
    solid.append(dict(dofs=int(r["n_dofs"]), w=float(r["w_wheel"]), sL=r["sL_max"],
                      per_ply=per_ply, time=time.time() - t0))
    print("solid", solid[-1])
rk = solve_bay(lam, a, bb, 1000.0, n_xy=(8, 12), per_ply=1, h_patch=0.0075, shear_scale=1e3)
res["solid"] = solid
res["solid_kirchhoff_limit"] = dict(w=float(rk["w_wheel"]), sL=rk["sL_max"])
res["solid_vs_navier_w_pct"] = (solid[-1]["w"] / w_nav - 1) * 100
res["solid_vs_navier_sL_pct"] = (solid[-1]["sL"] / sL_nav - 1) * 100
res["solid_stiffG_vs_navier_w_pct"] = (rk["w_wheel"] / w_nav - 1) * 100
print("3D shear effect", res["solid_vs_navier_w_pct"], "Kirchhoff-limit", res["solid_stiffG_vs_navier_w_pct"])

# ---------------------------------------------------------------- 1D vs 2D
# Beam strip of the whole bay width (what the original 1D model assumed)
p = DeckPlate(lam, None, None, None, simply_supported_box=(a, bb))
r2 = p.solve_static(1000.0)
s1d = solve_deck(lam.Ex_bending, 0.018, bb, a, 1, 1000.0, load_span=0, elements_per_span=40)
res["beam_strip_vs_plate_stress_ratio"] = (s1d["sigma_max"] / lam.Ex_bending
                                           * Laminate("yellow_birch", 0.018).c["E1"]) / r2["sL_max"]
res["beam_strip_vs_plate_defl_ratio"] = s1d["deflection_max"] / r2["w_max"]
print("1D strip / plate stress", res["beam_strip_vs_plate_stress_ratio"])

# ---------------------------------------------------------------- impact time integration
o, m = evaluate(REFERENCE, return_model=True)
imp = m["imp"]
dts, fis = [4e-5, 2e-5, 1e-5, 5e-6], []
for dt in dts:
    r = imp.run(DESIGN_CASE["h"], DESIGN_CASE["m"], DESIGN_CASE["k"], dt=dt)
    fis.append(float(r["fi"][0]))
res["impact_dt"] = dict(dt=dts, fi=fis)
res["impact_dt_change_pct"] = abs(fis[-2] / fis[-1] - 1) * 100
nm_res = []
from evaluate import evaluate as ev
for nm in (4, 8, 12, 20):
    oo = ev(REFERENCE, n_modes=nm)
    nm_res.append(dict(n_modes=nm, fi=oo["fi_deck_design"], w=oo["w_design"]))
res["impact_modes"] = nm_res
print(nm_res)
record("verification", res)

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(10, 3.1))
d = np.array([c["dofs"] for c in conv])
ax[0].loglog(d, [abs(c["w"] / w_nav - 1) * 100 for c in conv], "o-", label="deflection")
ax[0].loglog(d, [abs(c["fi"] / fi_nav - 1) * 100 for c in conv], "s-", label="max ply stress")
ax[0].loglog(d, [abs(c["f1"] / f_nav - 1) * 100 for c in conv], "^-", label="1st frequency")
ax[0].set_xlabel("degrees of freedom"); ax[0].set_ylabel("error vs Navier [%]")
ax[0].set_title("2D plate FEM converges to Navier"); ax[0].legend()
sd = [s["dofs"] for s in solid]
ax[1].plot(sd, [s["w"] * 1e3 for s in solid], "o-", color=COLORS["blue"], label="3D solid (all plies)")
ax[1].axhline(w_nav * 1e3, color=COLORS["accent"], ls="--", label="Kirchhoff plate (Navier)")
ax[1].axhline(rk["w_wheel"] * 1e3, color=COLORS["grey"], ls=":", label="3D, shear made rigid")
ax[1].set_xscale("log"); ax[1].set_xlabel("degrees of freedom"); ax[1].set_ylabel("deflection under wheel [mm]")
ax[1].set_title("3D check: rolling shear softens the deck"); ax[1].legend(fontsize=7)
ref_fi = nm_res[-1]["fi"]
ax[2].semilogx([n["n_modes"] for n in nm_res], [100 * (n["fi"] / ref_fi - 1) for n in nm_res], "o-", label="peak stress index")
ax[2].set_xlabel("number of modes kept"); ax[2].set_ylabel("peak stress vs 20 modes [%]")
ax[2].set_ylim(-0.01, 0.01)
ax[2].set_title("Modal truncation (with residual correction)")
fig.tight_layout(); fig.savefig(FIG / "fig_verification.png"); print("saved")
