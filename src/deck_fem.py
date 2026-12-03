"""Finite-element model of a ramp deck strip.

The deck of a quarter pipe is a plywood surface screwed onto ribs ("couples").
Between two ribs, a strip of deck works like a beam. We model a strip of width
`b` as a continuous Euler-Bernoulli beam resting on simple supports (the ribs),
spaced `s` apart, and we apply the skater's landing force as a point load in
the middle of a central span.

Simplifications (to be stated in the report):
- the curved deck is unrolled into a straight beam (radius >> rib spacing);
- 2D beam theory, linear elastic, static load (dynamics are handled in
  impact_model.py, which gives the peak force);
- plywood layers are glued, so the deck acts as one solid section.

Outputs: maximum deflection, maximum bending stress, safety factor and the
deck stiffness k = P / deflection under the load (used by impact_model.py).
"""

import numpy as np


def beam_element_stiffness(E, I, L):
    """4x4 stiffness matrix of a 2D Euler-Bernoulli beam element.
    Degrees of freedom per node: vertical displacement w, rotation theta."""
    k = E * I / L**3
    return k * np.array([
        [12,      6 * L,     -12,     6 * L],
        [6 * L,   4 * L**2,  -6 * L,  2 * L**2],
        [-12,    -6 * L,      12,    -6 * L],
        [6 * L,   2 * L**2,  -6 * L,  4 * L**2],
    ])


def solve_deck(E, thickness, width, rib_spacing, n_spans, load,
               elements_per_span=20, load_span=None):
    """Solve the continuous beam and return a dict of results.

    E            modulus of elasticity [Pa]
    thickness    total deck thickness [m]
    width        width of the strip that carries the load [m]
    rib_spacing  distance between two ribs [m]
    n_spans      number of spans (number of ribs - 1)
    load         point load [N], applied at mid-span of `load_span`
    """
    if load_span is None:
        load_span = n_spans // 2          # central span by default

    I = width * thickness**3 / 12          # second moment of area [m4]
    n_el = n_spans * elements_per_span
    le = rib_spacing / elements_per_span   # element length
    n_nodes = n_el + 1
    n_dof = 2 * n_nodes

    # Assemble the global stiffness matrix
    K = np.zeros((n_dof, n_dof))
    ke = beam_element_stiffness(E, I, le)
    for e in range(n_el):
        dofs = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        K[np.ix_(dofs, dofs)] += ke

    # Load vector: point load at the middle of the chosen span
    F = np.zeros(n_dof)
    load_node = load_span * elements_per_span + elements_per_span // 2
    F[2 * load_node] = -load

    # Boundary conditions: w = 0 at every rib
    rib_nodes = [i * elements_per_span for i in range(n_spans + 1)]
    fixed = [2 * n for n in rib_nodes]
    free = np.setdiff1d(np.arange(n_dof), fixed)

    u = np.zeros(n_dof)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    w = u[0::2]

    # Bending moments: end forces of each element, f = ke . u_e.
    # With loads only at nodes, the moment is linear inside each element,
    # so its maximum is at a node and these end moments are exact.
    m_max = 0.0
    for e in range(n_el):
        f = ke @ u[2 * e: 2 * e + 4]
        m_max = max(m_max, abs(f[1]), abs(f[3]))

    sigma_max = m_max * (thickness / 2) / I
    deflection_max = np.max(np.abs(w))
    deflection_load = abs(w[load_node])

    return {
        "x": np.arange(n_nodes) * le,
        "w": w,
        "deflection_max": deflection_max,
        "sigma_max": sigma_max,
        "stiffness": load / deflection_load,
        "I": I,
    }


def _check_against_textbook():
    """Single simply supported span with a central load:
    textbook deflection = P L^3 / (48 E I), moment = P L / 4."""
    E, t, b, L, P = 10e9, 0.018, 0.3, 0.6, 1000.0
    res = solve_deck(E, t, b, L, n_spans=1, load=P, load_span=0,
                     elements_per_span=40)
    I = b * t**3 / 12
    d_ref = P * L**3 / (48 * E * I)
    s_ref = (P * L / 4) * (t / 2) / I
    print("Validation on one simply supported span")
    print(f"  deflection FEM {res['deflection_max']*1e3:.3f} mm"
          f" | textbook {d_ref*1e3:.3f} mm")
    print(f"  stress     FEM {res['sigma_max']/1e6:.2f} MPa"
          f" | textbook {s_ref/1e6:.2f} MPa")


if __name__ == "__main__":
    _check_against_textbook()
