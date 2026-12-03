"""Full-physics evaluation of one ramp design (the 'expensive model' that the
surrogate learns).

Chain:  laminate (CLT)  ->  2D plate FEM (static + modes)  ->  coupled
transient landing on a grid of (drop height, body mass, leg stiffness)  ->
studs  ->  lifetime reliability (strength variability, load variability,
number of landings)  ->  Miner fatigue damage.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import norm, lognorm, truncnorm

from materials import (Laminate, SPECIES, COV_MOR, FATIGUE_N_REF,
                       FATIGUE_RATIO_REF, STUD_SPECIES, STUD_WIDTH)
from plate_fem import DeckPlate
from impact_model import CoupledImpact, K_LEG_RANGE
from design import Design, W, bill_of_quantities
import shear_correction

# ---------------------------------------------------------------- scenario
# (all assumptions -- see docs/sources.md "Assumptions" and the sensitivity
#  study in scripts/07_sensitivity.py)
N_LANDINGS = 150_000          # 10 years x 150 sessions x 100 landings in the critical zone
H_MEDIAN, H_SIGMA_LN, H_MIN, H_MAX = 0.5, 0.5, 0.1, 2.0   # equivalent drop height [m]
M_MEAN, M_SD, M_MIN, M_MAX = 75.0, 12.0, 45.0, 120.0      # skater mass [kg]
DESIGN_CASE = dict(h=1.0, m=75.0, k=17.5e3)                 # deterministic check
BETA_TARGET = 3.8             # EN 1990 Annex C, RC2 (reference value)
W_LIMIT = 0.003               # deflection limit under the design case [m]

GRID_H = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
GRID_M = np.array([45.0, 75.0, 120.0])
GRID_K = np.array([10e3, 17.5e3, 25e3])


def _quadrature(h_median=H_MEDIAN, h_max=H_MAX):
    """Probability weights on a fine (h, m, k) grid covering the bounded
    support of the load distribution."""
    h = np.linspace(H_MIN, h_max, 120)
    m = np.linspace(M_MIN, M_MAX, 40)
    k = np.linspace(*K_LEG_RANGE, 15)
    ph = lognorm.pdf(h, s=H_SIGMA_LN, scale=h_median)
    pm = norm.pdf(m, M_MEAN, M_SD)
    pk = np.ones_like(k)
    w = ph[:, None, None] * pm[None, :, None] * pk[None, None, :]
    w /= w.sum()
    H_, M_, K_ = np.meshgrid(h, m, k, indexing="ij")
    return np.stack([np.sqrt(H_), M_, K_], -1).reshape(-1, 3), w.ravel()


QUAD_PTS, QUAD_W = _quadrature()


def lifetime_reliability(fi, weights, n_landings=N_LANDINGS, cov=COV_MOR):
    """fi: per-landing failure index (stress / mean strength) on the load
    quadrature.  Strength ratio r ~ lognormal(mean 1, CoV).  Returns the
    probability that the max of n landings exceeds the strength."""
    s_ln = np.sqrt(np.log(1 + cov ** 2))
    mu_ln = -0.5 * s_ln ** 2
    order = np.argsort(fi)
    x, cdf = fi[order], np.cumsum(weights[order])
    r = np.exp(mu_ln + s_ln * np.linspace(-9, 3, 4000))
    pr = norm.pdf(np.linspace(-9, 3, 4000))
    F_r = np.interp(r, x, cdf, left=0.0, right=1.0)
    surv_max = np.exp(n_landings * np.log(np.clip(F_r, 1e-300, 1.0)))
    pf = np.trapezoid(pr * (1 - surv_max), np.linspace(-9, 3, 4000))
    return float(np.clip(pf, 1e-15, 1.0))


def miner_damage(fi, weights, n_landings=N_LANDINGS):
    """Palmgren-Miner damage with a log-linear S-N line through
    (1 cycle, 1.0 MOR) and (3e7 cycles, 0.28 MOR)."""
    slope = (1 - FATIGUE_RATIO_REF) / np.log10(FATIGUE_N_REF)
    logN = np.where(fi < 1, (1 - fi) / slope, 0.0)
    return float(n_landings * np.sum(weights / 10 ** logN))


def evaluate(d: Design, n_modes=12, n_crit=300, h_far=0.03, h_near=0.006,
             return_model=False):
    lam = Laminate(d.species, d.t_deck)
    plate = DeckPlate(lam, d.stud_spacing, W, d.n_ribs, n_bays_x=5,
                      h_far=h_far, h_near=h_near)
    F_unit = plate.load_vector(1.0)
    st = plate.solve_static(F=F_unit)
    fi_static = lam.failure_index(st["kappa"]).ravel()
    crit = np.argsort(fi_static)[-n_crit:]
    kap_static = st["kappa"].reshape(-1, 3)[crit]
    w_static_unit = float(F_unit @ st["u"])
    stud_frac = plate.stud_reaction_fraction(st["u"], F_unit)
    freqs, modes = plate.modes(n_modes)
    kap_modes = np.stack([plate.curvatures(modes[:, i]).reshape(-1, 3)[crit]
                          for i in range(n_modes)])
    imp = CoupledImpact(freqs, modes, F_unit, kap_modes, lam,
                        kap_static, w_static_unit, n_modes=n_modes)

    Hg, Mg, Kg = np.meshgrid(GRID_H, GRID_M, GRID_K, indexing="ij")
    res = imp.run(Hg.ravel(), Mg.ravel(), Kg.ravel())
    shape = Hg.shape

    # multi-fidelity correction calibrated on the 3D solid model (rolling shear)
    c_w, c_s = shear_correction.factors(d.species, d.t_deck, d.stud_spacing, W / (d.n_ribs - 1))
    res["fi"] = res["fi"] * c_s
    res["w"] = res["w"] * c_w

    # studs: simply supported between ribs, point load at mid-span
    L_stud = W / (d.n_ribs - 1)
    stud = SPECIES[STUD_SPECIES]
    Z = STUD_WIDTH * d.stud_depth ** 2 / 6
    I_s = STUD_WIDTH * d.stud_depth ** 3 / 12
    P_stud = stud_frac * res["F"]
    fi_stud = P_stud * L_stud / 4 / Z / stud["MOR"]
    w_stud = P_stud * L_stud ** 3 / (48 * stud["E_L"] * I_s)
    w_tot = res["w"] + w_stud

    axes = (np.sqrt(GRID_H), GRID_M, GRID_K)
    interp = {key: RegularGridInterpolator(axes, np.log(val.reshape(shape)))
              for key, val in [("fi", res["fi"]), ("fi_stud", fi_stud),
                               ("F", res["F"]), ("w", w_tot)]}
    fi_q = np.exp(interp["fi"](QUAD_PTS))
    fis_q = np.exp(interp["fi_stud"](QUAD_PTS))
    pf_deck = lifetime_reliability(fi_q, QUAD_W)
    pf_stud = lifetime_reliability(fis_q, QUAD_W)
    pf = 1 - (1 - pf_deck) * (1 - pf_stud)
    beta = float(min(-norm.ppf(pf), 8.0))

    dc = np.array([[np.sqrt(DESIGN_CASE["h"]), DESIGN_CASE["m"], DESIGN_CASE["k"]]])
    fi_dc = float(np.exp(interp["fi"](dc))[0])
    fis_dc = float(np.exp(interp["fi_stud"](dc))[0])
    out = dict(d.as_dict())
    out.update(bill_of_quantities(d))
    out.update(dict(
        n_plies=lam.n_plies, Ex_bend=lam.Ex_bending, Ey_bend=lam.Ey_bending,
        f1=float(freqs[0]), f2=float(freqs[1]),
        k_deck=1.0 / (w_static_unit * c_w), stud_frac=stud_frac, c_w=c_w, c_s=c_s,
        F_design=float(np.exp(interp["F"](dc))[0]),
        F_design_bw=float(np.exp(interp["F"](dc))[0] / (75 * 9.81)),
        w_design=float(np.exp(interp["w"](dc))[0]),
        fi_design=max(fi_dc, fis_dc), fi_deck_design=fi_dc, fi_stud_design=fis_dc,
        sf_design=1.0 / max(fi_dc, fis_dc),
        pf_deck=pf_deck, pf_stud=pf_stud, pf=pf, beta=beta,
        D_fatigue=miner_damage(fi_q, QUAD_W) + miner_damage(fis_q, QUAD_W),
        fi_static_per_kN=float(fi_static.max() * 1e3 * c_s),
    ))
    if return_model:
        return out, dict(lam=lam, plate=plate, imp=imp, st=st, freqs=freqs,
                         modes=modes, crit=crit, interp=interp, grid=res)
    return out


def reliability(interp, n_landings=N_LANDINGS, h_median=H_MEDIAN, h_max=H_MAX,
                cov=COV_MOR, knockdown=1.0):
    """Re-compute beta from a design's response surfaces under another
    scenario (sensitivity study). knockdown < 1 scales the strength of the
    deck and studs (e.g. real plywood / lumber vs clear wood)."""
    if h_max > H_MAX + 1e-9:
        raise ValueError("response surface only covers h <= %.1f m" % H_MAX)
    pts, w = _quadrature(h_median, h_max)
    fi = np.exp(interp["fi"](pts)) / knockdown
    fis = np.exp(interp["fi_stud"](pts)) / knockdown
    pf = 1 - (1 - lifetime_reliability(fi, w, n_landings, cov)) * \
             (1 - lifetime_reliability(fis, w, n_landings, cov))
    return float(min(-norm.ppf(pf), 8.0))
