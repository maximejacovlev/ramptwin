"""Build the 3D-calibrated shear correction (multi-fidelity step).

Runs the 3D solid model and the Navier plate solution on Latin-hypercube deck
bays, fits a GP to log(c_w) and log(c_s), and checks it on held-out bays.
Outputs data/shear_bays.csv, data/shear_correction.joblib,
figures/fig_shear_correction.png.
"""
import sys, os, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import qmc
from common import DATA, FIG, COLORS, SPECIES_COLORS, style, record
from materials import SPECIES_ORDER, SPECIES
from design import W, BOUNDS
from shear_correction import run_bay, bay_features, MODEL_PATH
from surrogate import GP

N_TRAIN, N_TEST = 96, 24

if __name__ == "__main__":
    style()
    path = DATA / "shear_bays.csv"
    if path.exists():
        df = pd.read_csv(path)
    else:
        u = qmc.LatinHypercube(d=4, seed=11).random(N_TRAIN + N_TEST)
        ribs_b = [W / (n - 1) for n in (2, 3, 4)]
        args = []
        for r in u:
            sp = SPECIES_ORDER[min(int(r[0] * 4), 3)]
            t = BOUNDS["t_deck"][0] + r[1] * (BOUNDS["t_deck"][1] - BOUNDS["t_deck"][0])
            a = BOUNDS["stud_spacing"][0] + r[2] * (BOUNDS["stud_spacing"][1] - BOUNDS["stud_spacing"][0])
            b = ribs_b[min(int(r[3] * 3), 2)]
            args.append((sp, float(t), float(a), float(b)))
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[v] = "1"
        t0 = time.time()
        with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as ex:
            rows = list(ex.map(run_bay, args))
        df = pd.DataFrame(rows)
        df["split"] = ["train"] * N_TRAIN + ["test"] * N_TEST
        df.to_csv(path, index=False)
        print("3D runs:", len(df), "in", round(time.time() - t0), "s")

    X = np.array([bay_features(r.species, r.t, r.a, r.b) for r in df.itertuples()])
    tr, te = (df.split == "train").to_numpy(), (df.split == "test").to_numpy()
    out = {}
    models = {}
    for key, col in (("w", "c_w"), ("s", "c_s")):
        y = np.log(df[col].to_numpy())
        gp = GP().fit(X[tr], y[tr])
        pred = np.exp(gp.predict(X[te]))
        err = np.abs(pred / df[col].to_numpy()[te] - 1) * 100
        out[key] = dict(test_mean_err_pct=float(err.mean()), test_max_err_pct=float(err.max()),
                        min=float(df[col].min()), max=float(df[col].max()))
        models[key] = GP().fit(X, y)          # final model on all bays
    joblib.dump(models, MODEL_PATH)
    by = df.groupby("species")[["c_w", "c_s"]].max()
    out["max_by_species"] = {s: dict(c_w=float(by.loc[s, "c_w"]), c_s=float(by.loc[s, "c_s"])) for s in by.index}
    out["n_bays"] = len(df)
    record("shear_correction", out)
    print(out)

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.0))
    for sp in SPECIES_ORDER:
        s = df[df.species == sp]
        ax[0].scatter(s.t * 1e3 / s.a, s.c_w, s=12, color=SPECIES_COLORS[sp], label=SPECIES[sp]["label"])
        ax[1].scatter(s.t * 1e3 / s.a, s.c_s, s=12, color=SPECIES_COLORS[sp])
    ax[0].set_ylabel(r"$w_{3D} / w_{plate}$"); ax[1].set_ylabel(r"$\sigma_{3D} / \sigma_{plate}$ (tension ply)")
    for a in ax:
        a.set_xlabel("thickness / stud spacing [mm/m]"); a.axhline(1, color=COLORS["ink"], lw=0.7)
    ax[0].legend(fontsize=7)
    fig.suptitle("3D solid vs Kirchhoff plate: rolling shear in the cross plies", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "fig_shear_correction.png")
