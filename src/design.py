"""Design definition, quarter-pipe geometry, mass and wood volume.

Design variables (the vector the optimiser and the surrogate work on):
  species       deck plywood species (categorical, materials.SPECIES_ORDER)
  t_deck        deck thickness [m]                      9 - 27 mm
  stud_spacing  distance between studs along the curve  0.15 - 0.50 m
  n_ribs        number of ribs across the 1.2 m width   2, 3 or 4
  stud_depth    depth of the 38 mm-wide studs [m]       64 - 140 mm

Fixed module geometry (assumption, a common small quarter pipe):
  height H = 1.2 m, width W = 1.2 m, transition radius R = 1.8 m,
  0.5 m platform behind the coping.
"""

from dataclasses import dataclass, asdict
import numpy as np
from materials import (SPECIES_ORDER, density, STUD_SPECIES, STUD_WIDTH,
                       RIB_SPECIES, RIB_THICKNESS, STEEL_DENSITY, COPING_OD,
                       COPING_WALL)

H, W, R = 1.2, 1.2, 1.8
PLATFORM = 0.5

BOUNDS = dict(t_deck=(0.009, 0.027), stud_spacing=(0.15, 0.50),
              stud_depth=(0.064, 0.140))
N_RIBS = (2, 3, 4)
STANDARD_T = [0.009, 0.012, 0.015, 0.018, 0.021, 0.024, 0.027]
STANDARD_STUD = [0.064, 0.089, 0.140]     # 2x3, 2x4, 2x6 actual depths


@dataclass
class Design:
    species: str = "yellow_birch"
    t_deck: float = 0.018
    stud_spacing: float = 0.20
    n_ribs: int = 3
    stud_depth: float = 0.089

    def as_dict(self):
        return asdict(self)

    def vector(self):
        """Numeric encoding used by the surrogate (one-hot species)."""
        oh = [1.0 if s == self.species else 0.0 for s in SPECIES_ORDER]
        return np.array(oh + [self.t_deck * 1e3, self.stud_spacing,
                              float(self.n_ribs), self.stud_depth * 1e3])


# Conventional reference design: what common DIY build guides use for a 4-ft
# quarter pipe: ~3/4 in (18 mm) birch plywood deck, 2x4 studs at 8 in (0.20 m)
# centres, 3 ribs.  (Practice, not a standard -- see docs/sources.md.)
REFERENCE = Design("yellow_birch", 0.018, 0.20, 3, 0.089)


def transition():
    theta = np.arccos(1 - H / R)          # angle of the arc
    arc = R * theta                        # deck length along the curve
    depth = R * np.sin(theta)              # footprint length
    return theta, arc, depth


def rib_area():
    """Area of one rib: region under the transition curve
    y(x) = R - sqrt(R^2 - x^2), 0 <= x <= depth."""
    _, _, d = transition()
    x = np.linspace(0, d, 2001)
    y = R - np.sqrt(R ** 2 - x ** 2)
    return np.trapezoid(y, x) + PLATFORM * H


def n_studs(stud_spacing):
    _, arc, _ = transition()
    return int(np.floor(arc / stud_spacing)) + 1


def bill_of_quantities(d: Design):
    theta, arc, depth = transition()
    ns = n_studs(d.stud_spacing) + 2          # + 2 platform studs
    stud_len = W - d.n_ribs * RIB_THICKNESS
    v_deck = (arc + PLATFORM) * W * d.t_deck
    v_studs = ns * STUD_WIDTH * d.stud_depth * stud_len
    v_ribs = d.n_ribs * rib_area() * RIB_THICKNESS
    v_coping = np.pi / 4 * (COPING_OD ** 2 - (COPING_OD - 2 * COPING_WALL) ** 2) * W
    m_deck = v_deck * density(d.species)
    m_studs = v_studs * density(STUD_SPECIES)
    m_ribs = v_ribs * density(RIB_SPECIES)
    m_coping = v_coping * STEEL_DENSITY
    return dict(arc_length=arc, footprint=depth, n_studs=ns, stud_length=stud_len,
                v_deck=v_deck, v_studs=v_studs, v_ribs=v_ribs,
                wood_volume=v_deck + v_studs + v_ribs,
                m_deck=m_deck, m_studs=m_studs, m_ribs=m_ribs, m_coping=m_coping,
                mass=m_deck + m_studs + m_ribs + m_coping)


BOQ_KEYS = ["arc_length", "footprint", "n_studs", "stud_length", "v_deck", "v_studs",
            "v_ribs", "wood_volume", "m_deck", "m_studs", "m_ribs", "m_coping", "mass"]


def refresh_boq(df):
    """Recompute the purely geometric columns of a results table (so that
    every table uses the current geometry definition)."""
    import pandas as pd
    rows = [bill_of_quantities(Design(r.species, r.t_deck, r.stud_spacing, int(r.n_ribs), r.stud_depth))
            for r in df.itertuples()]
    new = pd.DataFrame(rows, index=df.index)
    for k in BOQ_KEYS:
        df[k] = new[k]
    return df
