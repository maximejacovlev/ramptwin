"""Parametric CAD export for the conventional and the recommended designs:
STEP assembly, STL per part, DXF rib template, PNG renders.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import cadquery as cq
import matplotlib.pyplot as plt
from common import CAD, FIG, style, load_results
from design import Design, REFERENCE
from cad import build, rib_dxf
from render import render

style()
try:
    best = load_results()["optimisation"]["recommended"]
    REC = Design(best["species"], best["t_deck"], best["stud_spacing"], int(best["n_ribs"]), best["stud_depth"])
    CASES = [("conventional", REFERENCE), ("recommended", REC)]
except (FileNotFoundError, KeyError):
    CASES = [("conventional", REFERENCE)]
COL = dict(ribs="#c98b4f", studs="#a8693a", deck="#f0cf9a", coping="#9aa0aa")


def tris(shape, tol=0.004):
    v, f = shape.val().tessellate(tol, 0.3)
    v = np.array([[p.x, p.y, p.z] for p in v]); f = np.array(f)
    return v[f]


def render_parts(parts, path, eye, title=None, hide=()):
    meshes = [(tris(sh), plt.matplotlib.colors.to_rgb(COL[k]))
              for k, sh in parts.items() if k not in hide]
    img = render(meshes, eye=eye, target=(1.0, 0.6, 0.45), size=(1500, 1000), fov=38)
    nz = np.where((img < 0.98).any(axis=2))
    pad = 30
    img = img[max(nz[0].min() - pad, 0):nz[0].max() + pad, max(nz[1].min() - pad, 0):nz[1].max() + pad]
    fig = plt.figure(figsize=(7.5, 7.5 * img.shape[0] / img.shape[1] / 0.94))
    ax = fig.add_axes([0, 0, 1, 0.94]); ax.imshow(img); ax.set_axis_off()
    if title:
        fig.suptitle(title, fontsize=10, y=0.985)
    fig.savefig(path, facecolor="white"); plt.close(fig)


for name, d in CASES:
    asm, parts = build(d)
    asm.save(str(CAD / f"quarter_pipe_{name}.step"))
    for k, sh in parts.items():
        cq.exporters.export(sh, str(CAD / f"{name}_{k}.stl"), tolerance=0.002)
    lab = (f"{d.t_deck*1e3:.0f} mm {d.species.replace('_', ' ')} deck, studs {d.stud_depth*1e3:.0f} mm "
           f"@ {d.stud_spacing*1e3:.0f} mm, {d.n_ribs} ribs")
    render_parts(parts, FIG / f"cad_{name}.png", eye=(-2.2, -2.6, 2.3), title=f"{name}: {lab}")
    render_parts(parts, FIG / f"cad_{name}_frame.png", hide=("deck",), eye=(-1.6, 3.6, 2.9),
                 title=f"{name}: frame (deck hidden)")
rib_dxf(CAD / "rib_template.dxf")
print("CAD exported")
