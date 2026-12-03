"""Final surrogate models: GP vs gradient boosting on the independent test set.
Trains on every non-test simulation (random + active sets).
Saves data/surrogates.joblib and figures/fig_parity.png.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from common import DATA, FIG, COLORS, style, record, load_set
from surrogate import GP, GBM, TARGETS, features, clean
from evaluate import BETA_TARGET

LABELS = {"beta": r"reliability index $\beta$", "log_w": r"$\log_{10}$ deflection [m]",
          "f1": "first frequency [Hz]", "log_D": r"$\log_{10}$ Miner damage"}

if __name__ == "__main__":
    style()
    test = load_set("test_set")
    train = pd.concat([load_set("random_set"), load_set("active_set")], ignore_index=True)
    Xtr, Xte = features(train), features(test)
    models, out = {}, {}
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    for ax, (name, fn) in zip(axes, TARGETS.items()):
        ytr, yte = fn(train), fn(test)
        t0 = time.time(); gp = GP().fit(Xtr, ytr); t_gp = time.time() - t0
        gb = GBM().fit(Xtr, ytr)
        mu, sd = gp.predict(Xte, return_std=True)
        pg = gb.predict(Xte)
        t0 = time.time(); gp.predict(Xte[:1]); t_pred = time.time() - t0
        cover = float(np.mean(np.abs(yte - mu) <= 1.96 * sd))
        out[name] = dict(gp_r2=r2_score(yte, mu), gbm_r2=r2_score(yte, pg),
                         gp_rmse=float(np.sqrt(np.mean((mu - yte) ** 2))),
                         gbm_rmse=float(np.sqrt(np.mean((pg - yte) ** 2))),
                         gp_95_coverage=cover, gp_fit_s=t_gp, gp_predict_ms=1e3 * t_pred)
        if name == "beta":
            out[name]["gp_class_acc"] = float(np.mean((mu >= BETA_TARGET) == (yte >= BETA_TARGET)))
            out[name]["gbm_class_acc"] = float(np.mean((pg >= BETA_TARGET) == (yte >= BETA_TARGET)))
        models[name] = gp
        models[name + "_gbm"] = gb
        lo, hi = min(yte.min(), mu.min()), max(yte.max(), mu.max())
        ax.plot([lo, hi], [lo, hi], color=COLORS["ink"], lw=0.8)
        ax.scatter(yte, pg, s=6, color=COLORS["grey"], alpha=0.6, label=f"boosting R²={out[name]['gbm_r2']:.3f}")
        ax.errorbar(yte, mu, yerr=1.96 * sd, fmt="o", ms=2.5, color=COLORS["accent"], ecolor="#f4b6a5",
                    elinewidth=0.6, label=f"GP R²={out[name]['gp_r2']:.3f}")
        ax.set_xlabel("physics: " + LABELS[name]); ax.set_ylabel("surrogate")
        ax.legend(fontsize=6.5, loc="upper left")
        print(name, out[name])
    fig.tight_layout(); fig.savefig(FIG / "fig_parity.png")
    joblib.dump(models, DATA / "surrogates.joblib")
    n_phys = sum(len(pd.read_csv(DATA / f)) for f in ["test_set.csv", "random_set.csv", "active_set.csv"])
    record("surrogates", dict(metrics=out, n_train=len(train), n_test=len(test),
                              n_physics_total_sets=n_phys))
