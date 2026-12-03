"""Landing dynamics and vibration modes of the deck.

figures/fig_impact.png, figures/fig_modes.png, figures/impact.gif
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import imageio.v2 as imageio
from common import FIG, COLORS, style, record
from design import Design, REFERENCE
from evaluate import evaluate, DESIGN_CASE
from impact_model import rigid_ground_peak, K_LEG_RANGE

style()
out = {}

# ---- (a) rigid ground: consistency with the ollie landing data
h = np.linspace(0.1, 2.0, 40)
lo = rigid_ground_peak(h, 75.0, K_LEG_RANGE[0])
hi = rigid_ground_peak(h, 75.0, K_LEG_RANGE[1])
mid = rigid_ground_peak(h, 75.0, DESIGN_CASE["k"])
out["rigid_bw_at_0.3m"] = [float(rigid_ground_peak(0.3, 75.0, k)) for k in K_LEG_RANGE]
out["rigid_bw_at_1.0m"] = [float(rigid_ground_peak(1.0, 75.0, k)) for k in K_LEG_RANGE]

# ---- (b) coupled landing on two decks
soft = Design("yellow_birch", 0.012, 0.40, 2, 0.064)
runs = {}
for name, d in [("conventional", REFERENCE), ("thin deck, wide studs", soft)]:
    o, m = evaluate(d, return_model=True)
    r = m["imp"].run(DESIGN_CASE["h"], DESIGN_CASE["m"], DESIGN_CASE["k"], keep=True)
    t = np.array([x[0] for x in r["hist"]])
    Fc = np.array([x[2][0] for x in r["hist"]])
    q = np.array([x[1][0] for x in r["hist"]])
    w = q @ m["imp"].g + Fc * m["imp"].w_res
    runs[name] = dict(t=t, F=Fc, w=w, o=o, m=m)
    qs = o["F_design"] * o["fi_static_per_kN"] / 1e3 / o["c_s"]   # same (uncorrected) plate basis as r["fi"]
    out[name] = dict(F_peak_bw=float(r["F_bw"][0]), w_peak_mm=float(r["w"][0] * 1e3),
                     fi_dyn=float(r["fi"][0]), fi_quasi_static=float(qs),
                     dynamic_factor=float(r["fi"][0] / qs), f1=o["f1"], k_deck=o["k_deck"])
    print(name, out[name])

fig, ax = plt.subplots(1, 3, figsize=(11, 3.0))
ax[0].fill_between(h, lo, hi, color=COLORS["blue"], alpha=0.2, label="leg stiffness range")
ax[0].plot(h, mid, color=COLORS["blue"], label="design leg stiffness")
OLLIE_BW = 4.74   # Frederick et al. 2006, J Appl Biomech 22(1):33-40, abstract: Ollie Down landing impact peak 4.74 +/- 0.46 BW (n = 7, 45.7 cm platform). Verified.
ax[0].axhline(OLLIE_BW, color=COLORS["accent"], ls="--", lw=1,
              label="ollie landing peak (Frederick 2006)")
ax[0].set_xlabel("drop height [m]"); ax[0].set_ylabel("peak force / body weight")
ax[0].set_title("Leg model on rigid ground"); ax[0].legend(fontsize=7)
for (name, r), c in zip(runs.items(), [COLORS["ink"], COLORS["accent"]]):
    ax[1].plot(r["t"] * 1e3, r["F"] / (75 * 9.81), color=c, label=name)
    ax[2].plot(r["t"] * 1e3, r["w"] * 1e3, color=c, label=name)
ax[1].set_xlabel("time [ms]"); ax[1].set_ylabel("contact force / body weight")
ax[1].set_title(f"Landing from {DESIGN_CASE['h']:.1f} m, 75 kg"); ax[1].legend(fontsize=7)
ax[2].set_xlabel("time [ms]"); ax[2].set_ylabel("deck deflection under wheels [mm]")
ax[2].set_title("Deck response")
for a in ax[1:]:
    a.set_xlim(0, 120)
fig.tight_layout(); fig.savefig(FIG / "fig_impact.png")

# ---- modes of the conventional deck
m = runs["conventional"]["m"]
plate, freqs, modes = m["plate"], m["freqs"], m["modes"]
tri = mtri.Triangulation(plate.mesh.p[0], plate.mesh.p[1], plate.mesh.t.T)
fig, ax = plt.subplots(2, 3, figsize=(9, 4.6))
for i, a in enumerate(ax.ravel()):
    wv = modes[plate.u_dofs, i]
    a.tripcolor(tri, wv / np.abs(wv).max(), cmap="RdBu_r", shading="gouraud", vmin=-1, vmax=1)
    for x in plate.xlines: a.axvline(x, color="k", lw=0.4)
    for y in plate.ylines: a.axhline(y, color="k", lw=0.4)
    a.set_aspect("equal"); a.set_title(f"mode {i+1}: {freqs[i]:.0f} Hz", fontsize=8)
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
fig.suptitle("Deck vibration modes, conventional build (studs = vertical lines, ribs = horizontal)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig_modes.png")
out["modes_conventional_hz"] = [float(f) for f in freqs[:6]]

# frequency vs stud spacing (why a ramp 'sounds hollow')
fs = []
for s in [0.15, 0.2, 0.3, 0.4, 0.5]:
    o = evaluate(Design("yellow_birch", 0.018, s, 3, 0.089), n_modes=4)
    fs.append(dict(stud_spacing=s, f1=o["f1"]))
out["f1_vs_stud_spacing"] = fs
print(fs)

# ---- GIF of the conventional deck during a 1.5 m landing
o, m = evaluate(REFERENCE, return_model=True)
r = m["imp"].run(1.5, 75.0, DESIGN_CASE["k"], keep=True)
plate = m["plate"]; imp = m["imp"]
# static unit-load deflection field for the residual term
w_unit = m["st"]["u"][plate.u_dofs]
modes_v = m["modes"][plate.u_dofs][:, :imp.om.size]
w_res_field = w_unit - modes_v @ (imp.g / imp.om ** 2)
tri = mtri.Triangulation(plate.mesh.p[0], plate.mesh.p[1], plate.mesh.t.T)
hist = r["hist"][::12]
frames = []
wmax = max(abs(modes_v @ x[1][0] + x[2][0] * w_res_field).max() for x in hist)
tt = np.array([x[0] for x in r["hist"]]); FF = np.array([x[2][0] for x in r["hist"]])
for (t, q, Fc, xb) in hist:
    wv = modes_v @ q[0] + Fc[0] * w_res_field
    fig = plt.figure(figsize=(6, 2.9), dpi=80)
    a3 = fig.add_subplot(1, 2, 1, projection="3d")
    a3.plot_trisurf(tri, -wv * 1e3, cmap="magma", vmin=-wmax * 1e3, vmax=0, linewidth=0)
    a3.set_zlim(-wmax * 1e3 * 1.05, wmax * 1e3 * 0.2); a3.set_axis_off()
    a3.set_title(f"deck deflection, t = {t*1e3:5.1f} ms", fontsize=8)
    a2 = fig.add_subplot(1, 2, 2)
    a2.plot(tt * 1e3, FF / (75 * 9.81), color=COLORS["grey"])
    a2.plot([t * 1e3], [Fc[0] / (75 * 9.81)], "o", color=COLORS["accent"])
    a2.set_xlabel("time [ms]"); a2.set_ylabel("contact force / body weight")
    a2.set_title("75 kg skater landing from 1.5 m", fontsize=8); a2.set_xlim(0, 150)
    fig.tight_layout(); fig.canvas.draw()
    frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3]); plt.close(fig)
imageio.mimsave(FIG / "impact.gif", frames, duration=0.08, loop=0)
out["gif_peak_deflection_mm"] = float(wmax * 1e3)
record("impact", out)
print("done")
