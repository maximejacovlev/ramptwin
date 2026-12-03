"""Landing impact of a skater on the flexible ramp deck.

Two models:

1. `landing_force` (original quick model, kept for the 1D chain): body mass on
   a leg spring-damper landing on a single-DOF deck spring.

2. `CoupledImpact` (used for design): the skater is a body mass m on a
   unilateral, Hunt-Crossley leg spring (legs + shoes + board + wheels in
   series):  F = k_leg * x * (1 + 3/2 * (1 - e) * xdot / v0)  with a
   coefficient of restitution e = 0 (the skater does not bounce). Unlike a
   linear dashpot this force starts at zero at touchdown, as measured force
   plates show. The deck is the modal model of the 2D plate (first n modes,
   modal damping zeta_s), with an optional rigidly attached lower mass. The deck stress is
   recovered by modal superposition at the most stressed points.

Everything is vectorised over a batch of landings (drop height h, body mass
m, leg stiffness k) and integrated with classical RK4.

Biomechanical parameters are assumptions bracketed by the literature (see
docs/sources.md): the model is *checked* against the landing force reported
for a skateboard ollie (Frederick et al., 2006), not fitted to it.
"""

import numpy as np
from scipy.integrate import solve_ivp

G = 9.81

# Default biomechanical parameters (assumptions, see docs/sources.md)
M_LOWER = 0.0            # unsprung mass rigidly attached to the deck [kg]
LEG_RESTITUTION = 0.0    # skater lands without bouncing
K_LEG_RANGE = (10e3, 25e3)   # effective leg stiffness range [N/m] (bracketed so
                             # that ollie-height drops give ~4-7 body weights)
STRUCT_ZETA = 0.02       # modal damping of the timber deck


def landing_force(drop_height, k_deck, body_mass=75.0, deck_mass=8.0,
                  k_leg=20e3, damping_ratio=0.3, t_end=0.4):
    """Quick 2-mass model. Return (peak deck force [N], in body weights, series)."""
    v0 = np.sqrt(2 * G * drop_height)
    c_leg = 2 * damping_ratio * np.sqrt(k_leg * body_mass)

    def rhs(t, y):
        xb, vb, xd, vd = y
        f_leg = max(k_leg * (xb - xd) + c_leg * (vb - vd), 0.0)
        return [vb, G - f_leg / body_mass, vd, G + (f_leg - k_deck * xd) / deck_mass]

    sol = solve_ivp(rhs, (0, t_end), [0.0, v0, 0.0, 0.0], max_step=1e-4, rtol=1e-8)
    xb, vb, xd, vd = sol.y
    f_leg = np.maximum(k_leg * (xb - xd) + c_leg * (vb - vd), 0.0)
    f_deck = k_deck * xd
    peak = f_deck.max()
    return peak, peak / (body_mass * G), (sol.t, f_leg, f_deck)


def leg_force(k_leg, x, xdot, v0, e=LEG_RESTITUTION):
    return np.maximum(k_leg * x * (1 + 1.5 * (1 - e) * xdot / v0), 0.0)


def rigid_ground_peak(h, m, k_leg, dt=2e-5, t_end=0.3, e=LEG_RESTITUTION):
    """Peak ground reaction (body weights) on a rigid floor, vectorised."""
    h, m, k_leg = np.broadcast_arrays(np.asarray(h, float), np.asarray(m, float),
                                      np.asarray(k_leg, float))
    v0 = np.sqrt(2 * G * h)
    x = np.zeros_like(v0); v = v0.copy()
    peak = np.zeros_like(v0)
    for _ in range(int(t_end / dt)):
        f = leg_force(k_leg, x, v, v0, e)
        v = v + (G - f / m) * dt; x = x + v * dt
        peak = np.maximum(peak, f)
    return peak / (m * G)


class CoupledImpact:
    def __init__(self, freqs, modes_full, F_unit, crit_kappa_modes, lam,
                 kappa_static_unit, w_static_unit,
                 n_modes=12, zeta_s=STRUCT_ZETA, m_lower=M_LOWER):
        """freqs [Hz], modes_full (ndof, k) mass-normalised, F_unit: load
        vector of a unit total load, crit_kappa_modes: (n_modes, npts, 3)
        curvature of each mode at the critical points.
        kappa_static_unit (npts, 3), w_static_unit: static response to a unit
        load, used for the mode-acceleration (residual flexibility)
        correction of the truncated modes - without it the local stress under
        a wheel would be badly under-predicted by a dozen modes."""
        n = min(n_modes, len(freqs))
        self.om = 2 * np.pi * np.asarray(freqs[:n])
        self.g = modes_full[:, :n].T @ F_unit           # generalised load / displacement
        self.kap = crit_kappa_modes[:n]
        self.lam = lam
        self.zs = zeta_s
        self.ml = m_lower
        # modal mass matrix with the board rigidly attached
        self.Mm = np.eye(n) + m_lower * np.outer(self.g, self.g)
        self.Minv = np.linalg.inv(self.Mm)
        # residual (truncated-mode) static response per unit contact force
        self.kap_res = kappa_static_unit - np.einsum("n,npc->pc", self.g / self.om ** 2, self.kap)
        self.w_res = w_static_unit - np.sum(self.g ** 2 / self.om ** 2)

    def run(self, h, m, k_leg, dt=None, t_end=0.15, keep=False):
        h, m, k_leg = [np.atleast_1d(np.asarray(a, float)) for a in
                       np.broadcast_arrays(h, m, k_leg)]
        S = h.size
        n = self.om.size
        if dt is None:
            dt = min(2e-5, 0.15 / self.om.max())
        mu = m - self.ml
        v0 = np.sqrt(2 * G * h)
        # inelastic board-deck contact: Mm qd0 = m_lower g v0
        qd = (self.Minv @ (self.ml * self.g))[None, :] * v0[:, None]
        q = np.zeros((S, n))
        xb = np.zeros(S); vb = v0.copy()
        g, om, zs, Minv, ml = self.g, self.om, self.zs, self.Minv, self.ml
        gravity_lower = ml * G

        def acc(q, qd, xb, vb):
            w = q @ g; wd = qd @ g
            f = leg_force(k_leg, xb - w, vb - wd, v0)
            rhs = (f + gravity_lower)[:, None] * g[None, :] - 2 * zs * om * qd - om ** 2 * q
            qdd = rhs @ Minv.T
            ab = G - f / mu
            return qdd, ab, f

        n_steps = int(t_end / dt)
        fi_max = np.zeros(S); f_max = np.zeros(S); w_max = np.zeros(S)
        hist = [] if keep else None
        for it in range(n_steps):
            k1q, k1xb = qd, vb
            a1, ab1, f1 = acc(q, qd, xb, vb)
            k2q = qd + 0.5 * dt * a1; k2xb = vb + 0.5 * dt * ab1
            a2, ab2, _ = acc(q + 0.5 * dt * k1q, k2q, xb + 0.5 * dt * k1xb, k2xb)
            k3q = qd + 0.5 * dt * a2; k3xb = vb + 0.5 * dt * ab2
            a3, ab3, _ = acc(q + 0.5 * dt * k2q, k3q, xb + 0.5 * dt * k2xb, k3xb)
            k4q = qd + dt * a3; k4xb = vb + dt * ab3
            a4, ab4, _ = acc(q + dt * k3q, k4q, xb + dt * k3xb, k4xb)
            q = q + dt / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
            qd = qd + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
            xb = xb + dt / 6 * (k1xb + 2 * k2xb + 2 * k3xb + k4xb)
            vb = vb + dt / 6 * (ab1 + 2 * ab2 + 2 * ab3 + ab4)
            if it % 2 == 0:
                # contact force deck <- board = f + m_l g - m_l * acc(load point)
                Fc = f1 + gravity_lower - ml * (a1 @ g)
                kap = (np.einsum("sn,npc->spc", q, self.kap)
                       + Fc[:, None, None] * self.kap_res[None])
                fi = self.lam.failure_index(kap).max(axis=1)
                fi_max = np.maximum(fi_max, fi)
                w_max = np.maximum(w_max, q @ g + Fc * self.w_res)
                f_max = np.maximum(f_max, Fc)
                if keep:
                    hist.append((it * dt, q.copy(), Fc.copy(), xb.copy()))
        out = dict(fi=fi_max, F=f_max, w=w_max, F_bw=f_max / (m * G))
        if keep:
            out["hist"] = hist
        return out


if __name__ == "__main__":
    for k_deck in (2e5, 1e6, 5e6):
        for h in (0.5, 1.0, 1.5):
            peak, bw, _ = landing_force(h, k_deck)
            print(f"k_deck={k_deck:8.0e} N/m  drop={h:.1f} m  "
                  f"peak={peak:7.0f} N  ({bw:.1f} x body weight)")
