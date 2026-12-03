"""Automatic checks of the mechanics against closed-form solutions.
Run:  pytest -q
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
from scipy.stats import norm

from materials import Laminate, ply_Q, engineering_constants
from deck_fem import solve_deck
from plate_fem import DeckPlate, navier_patch, navier_frequency, PATCH_X, PATCH_Y, TRUCK_TRACK
from evaluate import lifetime_reliability
from impact_model import rigid_ground_peak
from design import REFERENCE, bill_of_quantities


def test_beam_simply_supported_point_load():
    E, t, b, L, P = 10e9, 0.018, 0.3, 0.6, 1000.0
    r = solve_deck(E, t, b, L, n_spans=1, load=P, load_span=0, elements_per_span=40)
    I = b * t ** 3 / 12
    assert r["deflection_max"] == pytest.approx(P * L ** 3 / (48 * E * I), rel=1e-6)
    assert r["sigma_max"] == pytest.approx(P * L / 4 * (t / 2) / I, rel=1e-6)


def test_beam_two_equal_spans_reaction_free_check():
    # two equal spans, load at mid-span of span 1: max deflection = 0.015 P L^3 / EI
    E, t, b, L, P = 10e9, 0.018, 0.3, 0.5, 1000.0
    r = solve_deck(E, t, b, L, n_spans=2, load=P, load_span=0, elements_per_span=80)
    I = b * t ** 3 / 12
    assert r["deflection_max"] == pytest.approx(0.015 * P * L ** 3 / (E * I), rel=0.01)


def test_clt_single_ply_is_homogeneous_plate():
    lam = Laminate("yellow_birch", 0.01, n_plies=1)
    Q = ply_Q(lam.c)
    assert lam.D[0, 0] == pytest.approx(Q[0, 0] * 0.01 ** 3 / 12, rel=1e-12)


def test_clt_symmetric_layup_has_no_coupling():
    lam = Laminate("yellow_birch", 0.018)
    assert lam.D[0, 2] == 0 and lam.D[1, 2] == 0
    assert lam.Ex_bending > lam.Ey_bending          # face grain along x


@pytest.fixture(scope="module")
def plate_case():
    lam = Laminate("yellow_birch", 0.018)
    a, b = 0.4, 0.6
    p = DeckPlate(lam, None, None, None, simply_supported_box=(a, b))
    return lam, a, b, p


def test_plate_matches_navier_deflection(plate_case):
    lam, a, b, p = plate_case
    r = p.solve_static(1000.0)
    xw, yw = a / 2, b / 2 - TRUCK_TRACK / 2
    w = sum(navier_patch(lam, a, b, 500.0, xw, yy, PATCH_X, PATCH_Y,
                         np.array([xw]), np.array([yw]), n_terms=99)[0]
            for yy in (yw, b / 2 + TRUCK_TRACK / 2))
    i = np.argmin((p.mesh.p[0] - xw) ** 2 + (p.mesh.p[1] - yw) ** 2)
    assert r["w"][i] == pytest.approx(float(w[0]), rel=0.02)


def test_plate_matches_navier_frequency(plate_case):
    lam, a, b, p = plate_case
    f, _ = p.modes(2)
    assert f[0] == pytest.approx(navier_frequency(lam, a, b), rel=0.02)


def test_reliability_deterministic_load_is_lognormal_cdf():
    cov = 0.16
    s = np.sqrt(np.log(1 + cov ** 2)); mu = -0.5 * s ** 2
    c = 0.6
    pf = lifetime_reliability(np.full(10, c), np.full(10, 0.1), n_landings=1000, cov=cov)
    assert pf == pytest.approx(norm.cdf((np.log(c) - mu) / s), rel=0.02)


def test_more_landings_never_safer():
    rng = np.random.default_rng(0)
    fi = rng.uniform(0.1, 0.5, 2000); w = np.full(2000, 1 / 2000)
    assert lifetime_reliability(fi, w, 1e5) >= lifetime_reliability(fi, w, 1e3)


def test_leg_model_elastic_limit_matches_energy_balance():
    # with restitution e = 1 the legs are a linear spring: m g (h + x) = k x^2 / 2
    h, m, k = 0.5, 75.0, 20e3
    bw = 1 + np.sqrt(1 + 2 * h * k / (m * 9.81))
    assert rigid_ground_peak(h, m, k, dt=5e-6, e=1.0) == pytest.approx(bw, rel=2e-3)


def test_leg_model_monotonic():
    p = rigid_ground_peak(np.array([0.3, 0.6, 1.2]), 75.0, 15e3)
    assert np.all(np.diff(p) > 0)


def test_bill_of_quantities_is_consistent():
    q = bill_of_quantities(REFERENCE)
    assert q["mass"] == pytest.approx(q["m_deck"] + q["m_studs"] + q["m_ribs"] + q["m_coping"])
    assert 50 < q["mass"] < 250
