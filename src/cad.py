"""Parametric CAD of the quarter-pipe module (CadQuery / OpenCascade).

Every dimension is driven by a `Design`: ribs (couples) cut from 18 mm
plywood, studs (lisses) placed along the transition at the design spacing,
a curved plywood deck and a steel coping pipe.

Coordinates: x = depth (from the bottom tangent point towards the back),
y = width, z = height. The transition is an arc of radius R centred at
(0, R) in the x-z plane.
"""
import numpy as np
import cadquery as cq
from design import Design, H, W, R, PLATFORM, transition, n_studs
from materials import RIB_THICKNESS, STUD_WIDTH, COPING_OD, COPING_WALL


def rib_profile_points(n=60):
    theta, arc, depth = transition()
    a = np.linspace(0, theta, n)
    curve = [(R * np.sin(t), R - R * np.cos(t)) for t in a]
    return [(0.0, 0.0), (depth + PLATFORM, 0.0), (depth + PLATFORM, H)] + curve[::-1][:-1]


def rib(t=RIB_THICKNESS):
    pts = rib_profile_points()
    return (cq.Workplane("XZ").polyline(pts).close().extrude(-t))


def _fits(a, depth_radial, width_tangential, back):
    corners = [((R + dr) * np.sin(a + da), R - (R + dr) * np.cos(a + da))
               for dr in (0, depth_radial) for da in (-width_tangential / 2 / R, width_tangential / 2 / R)]
    return all(cz >= 0 and cx <= back for cx, cz in corners)


def stud_positions(spacing, deck_t, stud_depth, with_kind=False):
    """Stud centres just under the deck, every `spacing` along the arc.
    Near the bottom, where the rib is shallower than the stud, the stud is
    laid flat (38 mm deep, resting on the floor), or ripped to the local
    height (>= 15 mm), so that the deck keeps the same support spacing.
    Where less than 15 mm remains, the deck bears on a floor shim / kicker
    plate. Returns (x, z, angle_deg[, kind[, radial_depth]]) of each stud."""
    theta, arc, depth = transition()
    ns = n_studs(spacing)
    s_vals = np.linspace(0, (ns - 1) * spacing, ns)
    s_vals = np.clip(s_vals + 0.5 * (arc - s_vals[-1]), 0.03, arc - 0.03)
    out = []
    for s in s_vals:
        a = s / R
        avail = R / np.cos(a - STUD_WIDTH / 2 / R) - R - 0.002     # height left under the deck
        options = [("upright", stud_depth, STUD_WIDTH), ("flat", STUD_WIDTH, stud_depth)]
        if avail >= 0.015:
            options.append(("ripped", float(min(avail, stud_depth)), STUD_WIDTH))
        for kind, dr, wt in options:
            if _fits(a, dr, wt, depth + PLATFORM):
                r_c = R + dr / 2
                item = (r_c * np.sin(a), R - r_c * np.cos(a), np.degrees(a))
                out.append(item + (kind, dr) if with_kind else item)
                break
    return out


def build(d: Design):
    theta, arc, depth = transition()
    parts = {}
    # ribs
    ys = np.linspace(0, W - RIB_THICKNESS, d.n_ribs)
    ribs = None
    for y in ys:
        r = rib().translate((0, y, 0))
        ribs = r if ribs is None else ribs.union(r)
    parts["ribs"] = ribs
    # studs between ribs
    studs = None
    for (x, z, ang, kind, dr) in stud_positions(d.stud_spacing, d.t_deck, d.stud_depth, with_kind=True):
        bw, bd = {"upright": (STUD_WIDTH, d.stud_depth), "flat": (d.stud_depth, STUD_WIDTH),
                  "ripped": (STUD_WIDTH, dr)}[kind]
        for y0, y1 in zip(ys[:-1], ys[1:]):
            L = (y1 - y0) - RIB_THICKNESS
            b = (cq.Workplane("XY").box(bw, L, bd)
                 .rotate((0, 0, 0), (0, 1, 0), -ang)
                 .translate((x, y0 + RIB_THICKNESS + L / 2, z)))
            studs = b if studs is None else studs.union(b)
    parts["studs"] = studs
    # curved deck: thin shell above the arc
    a0, a1 = 0.0, theta
    pts_out = [((R) * np.sin(a), R - (R) * np.cos(a)) for a in np.linspace(a0, a1, 50)]
    pts_in = [((R - d.t_deck) * np.sin(a), R - (R - d.t_deck) * np.cos(a)) for a in np.linspace(a1, a0, 50)]
    # the deck sits ON the ribs: ribs end at radius R, deck from R to R - t (towards centre)
    deck = (cq.Workplane("XZ").polyline(pts_out + pts_in).close().extrude(-W))
    platform = (cq.Workplane("XY").box(PLATFORM, W, d.t_deck)
                .translate((depth + PLATFORM / 2, W / 2, H + d.t_deck / 2)))
    deck = deck.union(platform)
    parts["deck"] = deck
    # platform studs (front one behind the coping, back one at the rear edge)
    for xp in (depth + 0.08, depth + PLATFORM - STUD_WIDTH / 2):
        for y0, y1 in zip(ys[:-1], ys[1:]):
            L = (y1 - y0) - RIB_THICKNESS
            b = (cq.Workplane("XY").box(STUD_WIDTH, L, d.stud_depth)
                 .translate((xp, y0 + RIB_THICKNESS + L / 2, H - d.stud_depth / 2)))
            studs = studs.union(b)
    parts["studs"] = studs
    # coping at the top edge
    cx, cz = R * np.sin(theta), R - R * np.cos(theta)
    coping = (cq.Workplane("XZ").center(cx, cz + COPING_OD / 2 - 0.01)
              .circle(COPING_OD / 2).circle(COPING_OD / 2 - COPING_WALL).extrude(-W))
    parts["coping"] = coping
    asm = cq.Assembly(name="quarter_pipe")
    colors = dict(ribs=(0.85, 0.65, 0.45), studs=(0.75, 0.55, 0.35),
                  deck=(0.93, 0.80, 0.60), coping=(0.6, 0.6, 0.65))
    for k, v in parts.items():
        asm.add(v, name=k, color=cq.Color(*colors[k]))
    return asm, parts


def rib_dxf(path):
    cq.exporters.export(cq.Workplane("XY").polyline(rib_profile_points(120)).close(), str(path))
