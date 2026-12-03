"""Multi-objective optimisation on the surrogate (NSGA-II, pymoo), closed by
full-physics verification of the proposed designs.

Objectives : minimise mass, minimise wood volume (cost proxy), maximise beta
Constraints (conservative, GP mean -/+ 1.645 std):
    beta_lower >= 3.8 ; deflection_upper <= 3 mm ; Miner damage_upper <= 1
Run once per (species, number of ribs); the Pareto sets are merged.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from common import DATA, FIG, COLORS, SPECIES_COLORS, style, record, evaluate_many
from design import Design, BOUNDS, N_RIBS, REFERENCE, STANDARD_T, STANDARD_STUD, bill_of_quantities
from materials import SPECIES_ORDER, SPECIES
from surrogate import features
from evaluate import BETA_TARGET, W_LIMIT, evaluate

Z = 1.645
models = joblib.load(DATA / "surrogates.joblib")


def predict(df):
    X = features(df)
    b, bs = models["beta"].predict(X, return_std=True)
    w, ws = models["log_w"].predict(X, return_std=True)
    D, Ds = models["log_D"].predict(X, return_std=True)
    return b, bs, w, ws, D, Ds


class RampProblem(Problem):
    def __init__(self, species, n_ribs):
        self.sp, self.nr = species, n_ribs
        lo = [BOUNDS[k][0] for k in ("t_deck", "stud_spacing", "stud_depth")]
        hi = [BOUNDS[k][1] for k in ("t_deck", "stud_spacing", "stud_depth")]
        super().__init__(n_var=3, n_obj=3, n_ieq_constr=3, xl=np.array(lo), xu=np.array(hi))

    def _evaluate(self, x, out, *a, **k):
        df = pd.DataFrame(dict(species=self.sp, t_deck=x[:, 0], stud_spacing=x[:, 1],
                               n_ribs=self.nr, stud_depth=x[:, 2]))
        b, bs, w, ws, D, Ds = predict(df)
        boq = [bill_of_quantities(Design(self.sp, *r[:2], self.nr, r[2])) for r in x]
        mass = np.array([q["mass"] for q in boq]); vol = np.array([q["wood_volume"] for q in boq])
        out["F"] = np.column_stack([mass, vol, -np.minimum(b, 8.0)])
        out["G"] = np.column_stack([BETA_TARGET - (b - Z * bs),
                                    (w + Z * ws) - np.log10(W_LIMIT),
                                    (D + Z * Ds) - 0.0])


def snap(d: Design):
    """Round to purchasable sizes, always on the safe side."""
    t = min([s for s in STANDARD_T if s >= d.t_deck - 1e-9] or [STANDARD_T[-1]])
    h = min([s for s in STANDARD_STUD if s >= d.stud_depth - 1e-9] or [STANDARD_STUD[-1]])
    s = np.floor(d.stud_spacing / 0.025) * 0.025
    return Design(d.species, t, float(round(s, 3)), d.n_ribs, h)


def ok(r):
    return r["beta"] >= BETA_TARGET and r["w_design"] <= W_LIMIT and r["D_fatigue"] <= 1.0


if __name__ == "__main__":
    style()
    fronts = []
    rerun = "--rerun" in sys.argv
    cached_f = (DATA / "pareto_all.csv").exists() and not rerun
    cached_v = (DATA / "pareto_verified.csv").exists() and not rerun
    for sp in ([] if cached_f else SPECIES_ORDER):
        for nr in N_RIBS:
            res = minimize(RampProblem(sp, nr), NSGA2(pop_size=80), ("n_gen", 60), seed=1, verbose=False)
            if res.X is None:
                continue
            X = np.atleast_2d(res.X); F = np.atleast_2d(res.F)
            fronts.append(pd.DataFrame(dict(species=sp, n_ribs=nr, t_deck=X[:, 0], stud_spacing=X[:, 1],
                                            stud_depth=X[:, 2], mass=F[:, 0], wood_volume=F[:, 1], beta_pred=-F[:, 2])))
    if cached_f:
        allf = pd.read_csv(DATA / "pareto_all.csv")
    else:
        allf = pd.concat(fronts, ignore_index=True)
        allf.to_csv(DATA / "pareto_all.csv", index=False)
    pareto = allf.iloc[NonDominatedSorting().do(np.column_stack([allf["mass"], allf["wood_volume"], -allf["beta_pred"]]),
                                                 only_non_dominated_front=True)].reset_index(drop=True)
    pareto.to_csv(DATA / "pareto_surrogate.csv", index=False)
    print("pareto designs:", len(pareto))

    # ---- verify: the lightest feasible design of each (species, ribs) + a spread of the front
    picks = allf.loc[allf.groupby(["species", "n_ribs"])["mass"].idxmin()]
    spread = pareto.sort_values("mass").iloc[np.linspace(0, len(pareto) - 1, 20).astype(int)]
    cand = pd.concat([picks, spread]).drop_duplicates(subset=["species", "n_ribs", "t_deck", "stud_spacing", "stud_depth"])
    designs = [Design(r.species, r.t_deck, r.stud_spacing, int(r.n_ribs), r.stud_depth) for r in cand.itertuples()]
    if cached_v:
        ver = pd.read_csv(DATA / "pareto_verified.csv")
    else:
        ver = pd.DataFrame(evaluate_many(designs))
        ver["beta_pred"] = cand["beta_pred"].to_numpy()
        ver.to_csv(DATA / "pareto_verified.csv", index=False)
    from design import refresh_boq
    ver = refresh_boq(ver)
    feas = ver[[ok(r) for _, r in ver.iterrows()]]
    print("verified feasible:", len(feas), "/", len(ver))

    # ---- purchasable catalogue: standard thicknesses and stud sizes, spacing on a
    # 25 mm grid. Screen every combination with the GP (conservative), then
    # verify the lightest / least-wood candidates with the full physics.
    import itertools
    cat = pd.DataFrame([dict(species=sp, t_deck=t, stud_spacing=round(sv, 3), n_ribs=nr, stud_depth=h)
                        for sp, t, h, nr, sv in itertools.product(SPECIES_ORDER, STANDARD_T, STANDARD_STUD, N_RIBS,
                                                                  np.arange(0.15, 0.5001, 0.025))])
    b, bs, w, ws, D, Ds = predict(cat)
    cat["gp_ok"] = (b - Z * bs >= BETA_TARGET) & (w + Z * ws <= np.log10(W_LIMIT)) & (D + Z * Ds <= 0)
    boqs = [bill_of_quantities(Design(r.species, r.t_deck, r.stud_spacing, int(r.n_ribs), r.stud_depth)) for r in cat.itertuples()]
    cat["mass"] = [q["mass"] for q in boqs]; cat["wood_volume"] = [q["wood_volume"] for q in boqs]
    ok_cat = cat[cat.gp_ok]
    shortlist = pd.concat([ok_cat.nsmallest(12, "mass"), ok_cat.nsmallest(8, "wood_volume")]).drop_duplicates()
    sl_designs = [Design(r.species, r.t_deck, r.stud_spacing, int(r.n_ribs), r.stud_depth) for r in shortlist.itertuples()]
    sl = pd.DataFrame(evaluate_many(sl_designs))
    sl.to_csv(DATA / "catalogue_verified.csv", index=False)
    sl_ok = sl[[ok(r) for _, r in sl.iterrows()]]
    best = sl_ok.sort_values("mass").iloc[0].to_dict()
    least_wood = sl_ok.sort_values("wood_volume").iloc[0].to_dict()
    print("catalogue:", len(cat), "GP-feasible:", int(cat.gp_ok.sum()), "verified:", len(sl), "feasible:", len(sl_ok))
    ref = evaluate(REFERENCE)

    # ---- "same safety, less weight": lightest catalogue design whose verified
    # reliability is at least that of the conventional build
    eq_cat = cat[(b - Z * bs >= ref["beta"]) & (w + Z * ws <= np.log10(W_LIMIT)) & (D + Z * Ds <= 0)]
    eq_short = eq_cat.nsmallest(10, "mass")
    eq_ver = pd.DataFrame(evaluate_many([Design(r.species, r.t_deck, r.stud_spacing, int(r.n_ribs), r.stud_depth)
                                         for r in eq_short.itertuples()]))
    eq_ver.to_csv(DATA / "equal_reliability_verified.csv", index=False)
    eq_ok = eq_ver[[ok(r) and r["beta"] >= ref["beta"] for _, r in eq_ver.iterrows()]]
    equal_rel = {k: (v.item() if hasattr(v, "item") else v) for k, v in eq_ok.sort_values("mass").iloc[0].to_dict().items()}
    print("equal reliability:", {k: equal_rel[k] for k in ("species", "t_deck", "stud_spacing", "n_ribs", "stud_depth", "mass", "beta")})
    pd.DataFrame([ref, best, least_wood]).to_csv(DATA / "recommended_vs_reference.csv", index=False)

    err = ver["beta"] - ver["beta_pred"]
    best = {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()}
    least_wood = {k: (v.item() if hasattr(v, "item") else v) for k, v in least_wood.items()}
    summary = dict(
        n_pareto=len(pareto), n_verified=len(ver), n_verified_feasible=len(feas),
        verify_beta_mae=float(np.mean(np.abs(err))), verify_beta_max_abs=float(np.max(np.abs(err))),
        # recommended = same (or better) reliability than the conventional build,
        # lighter: robust to the clear-wood assumption like the conventional build
        reference=ref, recommended=equal_rel, lightest=best,
        mass_saving_pct=100 * (1 - equal_rel["mass"] / ref["mass"]),
        wood_saving_pct=100 * (1 - equal_rel["wood_volume"] / ref["wood_volume"]),
        lightest_mass_saving_pct=100 * (1 - best["mass"] / ref["mass"]),
        lightest_wood_saving_pct=100 * (1 - best["wood_volume"] / ref["wood_volume"]),
        least_wood=least_wood, equal_rel=equal_rel,
        equal_rel_mass_saving_pct=100 * (1 - equal_rel["mass"] / ref["mass"]),
        equal_rel_wood_saving_pct=100 * (1 - equal_rel["wood_volume"] / ref["wood_volume"]),
        n_equal_rel_verified=len(eq_ver),
        least_wood_mass_saving_pct=100 * (1 - least_wood["mass"] / ref["mass"]),
        least_wood_wood_saving_pct=100 * (1 - least_wood["wood_volume"] / ref["wood_volume"]),
        n_catalogue=len(cat), n_catalogue_gp_feasible=int(cat.gp_ok.sum()),
        n_catalogue_verified=len(sl), n_catalogue_verified_feasible=len(sl_ok),
    )
    record("optimisation", summary)
    print({k: v for k, v in summary.items() if k not in ("reference", "recommended")})
    print("REF", {k: ref[k] for k in ("mass", "wood_volume", "beta", "w_design", "sf_design")})
    print("BEST", {k: best[k] for k in ("species", "t_deck", "stud_spacing", "n_ribs", "stud_depth", "mass", "wood_volume", "beta", "w_design", "sf_design")})

    # ---- figure: Pareto front
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for sp in SPECIES_ORDER:
        s = pareto[pareto.species == sp]
        ax[0].scatter(s["mass"], s["beta_pred"], s=10, color=SPECIES_COLORS[sp], alpha=0.75, label=SPECIES[sp]["label"])
    ax[0].scatter(ver["mass"], ver["beta"], s=28, facecolors="none", edgecolors=COLORS["ink"], lw=0.8, label="verified by physics")
    ax[0].scatter([ref["mass"]], [ref["beta"]], marker="s", s=60, color=COLORS["ink"], label="conventional build")
    ax[0].scatter([equal_rel["mass"]], [equal_rel["beta"]], marker="*", s=200, color=COLORS["accent"], edgecolor="k", lw=0.5, label="recommended (same β, lighter)")
    ax[0].scatter([best["mass"]], [best["beta"]], marker="^", s=60, color=COLORS["gold"], edgecolor="k", lw=0.5, label="lightest meeting target")
    ax[0].scatter([least_wood["mass"]], [least_wood["beta"]], marker="D", s=50, color=COLORS["green"], edgecolor="k", lw=0.5, label="least wood")
    ax[0].axhline(BETA_TARGET, color=COLORS["grey"], ls="--", lw=0.8)
    ax[0].set_xlabel("ramp mass [kg]"); ax[0].set_ylabel(r"lifetime reliability index $\beta$")
    ax[0].legend(fontsize=6.5, loc="lower right"); ax[0].set_title("Pareto front (surrogate) and physics checks")
    # map of beta over t, s for the recommended species / ribs / studs
    tt = np.linspace(*BOUNDS["t_deck"], 80); ss = np.linspace(*BOUNDS["stud_spacing"], 80)
    T, S = np.meshgrid(tt, ss)
    df = pd.DataFrame(dict(species=equal_rel["species"], t_deck=T.ravel(), stud_spacing=S.ravel(),
                           n_ribs=equal_rel["n_ribs"], stud_depth=equal_rel["stud_depth"]))
    b = models["beta"].predict(features(df)).reshape(T.shape)
    cs = ax[1].contourf(T * 1e3, S, np.clip(b, -2, 8), levels=20, cmap="RdYlGn")
    ax[1].contour(T * 1e3, S, b, levels=[BETA_TARGET], colors="k", linewidths=1.2)
    ax[1].plot(equal_rel["t_deck"] * 1e3, equal_rel["stud_spacing"], "*", ms=14, color=COLORS["accent"], mec="k")
    ax[1].contour(T * 1e3, S, b, levels=[ref["beta"]], colors="k", linewidths=0.8, linestyles="--")
    ax[1].set_xlabel("deck thickness [mm]"); ax[1].set_ylabel("stud spacing [m]")
    ax[1].set_title(fr"$\beta$ map ({SPECIES[equal_rel['species']]['label']}, {equal_rel['n_ribs']} ribs, {equal_rel['stud_depth']*1e3:.0f} mm studs)", fontsize=8)
    fig.colorbar(cs, ax=ax[1], label=r"$\beta$")
    ax[1].grid(False)
    fig.tight_layout(); fig.savefig(FIG / "fig_pareto.png")
