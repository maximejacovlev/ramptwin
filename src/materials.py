"""Wood properties and plywood laminate mechanics.

All clear-wood values are from the USDA Forest Products Laboratory *Wood
Handbook* (FPL-GTR-282, 2021), chapter 5 "Mechanical Properties of Wood"
(Senalik & Farber), at 12 % moisture content. Every value below was checked
line by line against the printed tables (PDF of chapter 5, Treesearch 62244)
on 2026-12-03; all matched, none was changed:
  - Table 5-3a (p. 5-4 birch, 5-6 yellow-poplar, 5-7 Douglas-fir coast,
    5-8 Sitka spruce), "12%" rows: specific gravity, MOE, MOR, tension
    perpendicular to grain;
  - Table 5-1 (p. 5-2): elastic ratios E_T/E_L, E_R/E_L, G_LR/E_L, G_LT/E_L, G_RT/E_L;
  - Table 5-2 (p. 5-3): Poisson ratios mu_LR, mu_LT;
  - Table 5-6 (p. 5-26): average coefficients of variation (MOR 16 %, MOE 22 %);
  - Table 5-17 (p. 5-41): fatigue (see FATIGUE_* below).
Tables 5-1 and 5-2 list "Douglas-fir" without a variety; we pair them with the
Coast Douglas-fir row of Table 5-3a. E_L is taken equal to the tabulated
bending MOE (which includes shear deflection); the Table 5-3a footnote c and the
Table 5-1 footnote say the true E_L is about 10 % higher. Not applying that
+10 % is a stated (stiffness-conservative) assumption. Keys refer to
docs/sources.md.

Plywood is modelled with Classical Lamination Theory (CLT): a stack of odd
number of rotary-cut veneers, alternately 0 deg (face grain) and 90 deg.
For a rotary-cut veneer the in-plane directions are L (grain) and T
(tangential); the thickness direction is R (radial). Hence:
  E1 = E_L, E2 = E_T, G12 = G_LT, nu12 = mu_LT,  E3 = E_R, G13 = G_LR, G23 = G_RT.
"""

from dataclasses import dataclass, field
import numpy as np

# --------------------------------------------------------------------------
# Clear wood, 12 % MC  (Wood Handbook FPL-GTR-282)
# --------------------------------------------------------------------------
SPECIES = {
    "yellow_birch": dict(
        label="Yellow birch",
        SG=0.62, E_L=13.9e9, MOR=114e6, t_perp=6.3e6,
        ratios=dict(ET=0.050, ER=0.078, GLR=0.074, GLT=0.068, GRT=0.017),
        mu_LR=0.426, mu_LT=0.451, source="WH-5-3a;WH-5-1;WH-5-2",
    ),
    "yellow_poplar": dict(
        label="Yellow-poplar",
        SG=0.42, E_L=10.9e9, MOR=70e6, t_perp=3.5e6,
        ratios=dict(ET=0.043, ER=0.092, GLR=0.075, GLT=0.069, GRT=0.011),
        mu_LR=0.318, mu_LT=0.392, source="WH-5-3a;WH-5-1;WH-5-2",
    ),
    "douglas_fir": dict(
        label="Douglas-fir",
        SG=0.48, E_L=13.4e9, MOR=85e6, t_perp=2.3e6,
        ratios=dict(ET=0.050, ER=0.068, GLR=0.064, GLT=0.078, GRT=0.007),
        mu_LR=0.292, mu_LT=0.449, source="WH-5-3a;WH-5-1;WH-5-2",
    ),
    "sitka_spruce": dict(
        label="Sitka spruce",
        SG=0.40, E_L=10.8e9, MOR=70e6, t_perp=2.6e6,
        ratios=dict(ET=0.043, ER=0.078, GLR=0.064, GLT=0.061, GRT=0.003),
        mu_LR=0.372, mu_LT=0.467, source="WH-5-3a;WH-5-1;WH-5-2",
    ),
}
SPECIES_ORDER = list(SPECIES)

# Wood Handbook Table 5-6, p. 5-26 (static bending). Footnote: based on green
# wood of ~50 species; values at 12 % MC "may be assumed to be approximately of
# the same magnitude".
COV_MOE = 0.22
COV_MOR = 0.16

# Fatigue: Wood Handbook Table 5-17 "Summary of reported results on cyclic
# fatigue", p. 5-41 (bending, clear straight grain, maximum stress per cycle in
# % of estimated static strength, initial MC 12-15 %):
#   cantilever,   range ratio -1.0, 30 Hz : 30 % at 30e6 cycles
#   rotational,   range ratio -1.0        : 28 % at 30e6 cycles   <- used here
#   cantilever,   range ratio  0  , 30 Hz : 40 % at 30e6 cycles
# We use a log-linear S-N line through (N=1, 1.0) and (N=3e7, 0.28). Skating
# loads are zero-to-max (range ratio ~0), for which the table gives 40 %, so
# 0.28 is conservative.
FATIGUE_N_REF = 3.0e7
FATIGUE_RATIO_REF = 0.28

VENEER_THICKNESS = 1.5e-3   # typical rotary-cut birch veneer [m] (assumption, see sources)


def density(species):
    """Density at 12 % MC [kg/m3]: SG is based on oven-dry mass and volume at
    12 % MC, so rho = SG * rho_water * (1 + MC)."""
    return SPECIES[species]["SG"] * 1000.0 * 1.12


def engineering_constants(species, E_L=None):
    s = SPECIES[species]
    EL = s["E_L"] if E_L is None else E_L
    r = s["ratios"]
    ET, ER = r["ET"] * EL, r["ER"] * EL
    nu_LT = s["mu_LT"]
    return dict(E1=EL, E2=ET, E3=ER, G12=r["GLT"] * EL, G13=r["GLR"] * EL,
                G23=r["GRT"] * EL, nu12=nu_LT, nu13=s["mu_LR"],
                # nu23 = mu_TR. ASSUMPTION: 0.40 for all species, kept to match
                # the frozen 3D results. WH Table 5-2 (p. 5-3) does tabulate
                # mu_TR: birch 0.426, yellow-poplar 0.329, Douglas-fir 0.374,
                # Sitka spruce 0.245. Using those changes the 3D shear factors
                # by < 0.1 % (c_w) and < 1 % (c_s) on the worst bay of each
                # species (checked 2026-12-03, see docs/sources.md).
                nu23=0.40)


def ply_Q(c):
    """Reduced (plane-stress) stiffness of a ply in its material axes."""
    E1, E2, G12, nu12 = c["E1"], c["E2"], c["G12"], c["nu12"]
    nu21 = nu12 * E2 / E1
    d = 1 - nu12 * nu21
    return np.array([[E1 / d, nu12 * E2 / d, 0],
                     [nu12 * E2 / d, E2 / d, 0],
                     [0, 0, G12]])


def rotate_Q(Q, theta_deg):
    """Q-bar for a ply rotated by 0 or 90 deg (only those occur in plywood)."""
    if theta_deg % 180 == 0:
        return Q.copy()
    if theta_deg % 180 == 90:
        P = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
        return P @ Q @ P
    raise ValueError("only 0/90 plies supported")


def n_plies_for(thickness):
    n = max(3, int(round(thickness / VENEER_THICKNESS)))
    if n % 2 == 0:
        n += 1
    return n


@dataclass
class Laminate:
    species: str
    thickness: float
    n_plies: int = None
    E_L: float = None          # overrides the mean E_L (Monte Carlo)
    angles: list = field(default=None)

    def __post_init__(self):
        if self.n_plies is None:
            self.n_plies = n_plies_for(self.thickness)
        if self.angles is None:
            self.angles = [0 if i % 2 == 0 else 90 for i in range(self.n_plies)]
        self.c = engineering_constants(self.species, self.E_L)
        Q = ply_Q(self.c)
        tp = self.thickness / self.n_plies
        self.z = -self.thickness / 2 + tp * np.arange(self.n_plies + 1)
        self.Qbar = [rotate_Q(Q, a) for a in self.angles]
        self.A = sum(Qb * (self.z[k + 1] - self.z[k]) for k, Qb in enumerate(self.Qbar))
        self.D = sum(Qb * (self.z[k + 1] ** 3 - self.z[k] ** 3) / 3
                     for k, Qb in enumerate(self.Qbar))
        self.rho = density(self.species)
        self.mass_per_area = self.rho * self.thickness

    # Effective bending moduli (what a beam test along x or y would measure)
    @property
    def Ex_bending(self):
        return 12 * self.D[0, 0] / self.thickness ** 3

    @property
    def Ey_bending(self):
        return 12 * self.D[1, 1] / self.thickness ** 3

    def ply_stresses(self, kappa):
        """kappa: (..., 3) curvatures [kx, ky, kxy] (strain = -z kappa).
        Returns per ply, at its outer face, the stress along the grain and
        across the grain (material axes), arrays of shape (n_plies, ...)."""
        kappa = np.asarray(kappa)
        sL, sT = [], []
        for k, (Qb, a) in enumerate(zip(self.Qbar, self.angles)):
            zk = self.z[k] if abs(self.z[k]) > abs(self.z[k + 1]) else self.z[k + 1]
            eps = -zk * kappa
            sig = eps @ Qb.T                     # global [sx, sy, txy]
            if a % 180 == 0:
                sL.append(sig[..., 0]); sT.append(sig[..., 1])
            else:
                sL.append(sig[..., 1]); sT.append(sig[..., 0])
        return np.array(sL), np.array(sT)

    def failure_index(self, kappa, MOR=None):
        """Max-stress first-ply failure index along the grain: |sigma_L| / MOR.
        (Cross-grain stresses are reported separately; they cause veneer
        checking, not collapse.)"""
        MOR = SPECIES[self.species]["MOR"] if MOR is None else MOR
        sL, _ = self.ply_stresses(kappa)
        return np.max(np.abs(sL), axis=0) / MOR


# --------------------------------------------------------------------------
# Studs (lisses) and ribs (couples)
# --------------------------------------------------------------------------
STUD_SPECIES = "douglas_fir"     # framing lumber
STUD_WIDTH = 0.038               # 2x lumber actual thickness 38 mm (1.5 in)
RIB_SPECIES = "yellow_birch"     # ribs cut from plywood
RIB_THICKNESS = 0.018
STEEL_DENSITY = 7850.0
COPING_OD, COPING_WALL = 0.0603, 0.0039   # 2-in schedule 40 pipe (ASME B36.10)
