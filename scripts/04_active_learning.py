"""Active learning of the reliability surrogate.

The GP tells us where it is unsure. We spend physics simulations where a
wrong answer matters most: designs whose predicted reliability index is close
to the target (beta = 3.8) relative to the GP uncertainty (U-criterion of
AK-MCS, Echard et al. 2011). Compared with passive Latin-hypercube sampling
at equal numbers of simulations, on the independent test set.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, FIG, COLORS, style, record, evaluate_many, lhs_designs, load_set
from surrogate import GP, features, clean
from evaluate import BETA_TARGET
from design import Design

N_INIT, BATCH, N_MAX = 60, 20, 400
SIZES = list(range(N_INIT, N_MAX + 1, 40))


def scores(train, test):
    gp = GP().fit(features(train), train["beta"].to_numpy())
    mu = gp.predict(features(test))
    y = test["beta"].to_numpy()
    rmse = float(np.sqrt(np.mean((mu - y) ** 2)))
    acc = float(np.mean((mu >= BETA_TARGET) == (y >= BETA_TARGET)))
    near = np.abs(y - BETA_TARGET) < 1.5
    rmse_near = float(np.sqrt(np.mean((mu[near] - y[near]) ** 2)))
    return dict(rmse=rmse, acc=acc, rmse_near=rmse_near)


if __name__ == "__main__":
    style()
    test = load_set("test_set")
    rnd = load_set("random_set")
    path = DATA / "active_set.csv"
    if path.exists():
        al = pd.read_csv(path)
    else:
        al = pd.DataFrame(evaluate_many(lhs_designs(N_INIT, 4)))
        pool = pd.DataFrame([d.as_dict() for d in lhs_designs(4000, 3)])
        Xp = features(pool)
        while len(al) < N_MAX:
            alc = clean(al)
            gp = GP().fit(features(alc), alc["beta"].to_numpy())
            mu, sd = gp.predict(Xp, return_std=True)
            U = np.abs(mu - BETA_TARGET) / np.maximum(sd, 1e-6)
            Xs = gp.xs.transform(Xp)
            chosen = []
            for i in np.argsort(U):
                if all(np.linalg.norm(Xs[i] - Xs[j]) > 0.5 for j in chosen):
                    chosen.append(i)
                if len(chosen) == BATCH:
                    break
            new = pd.DataFrame(evaluate_many([Design(**pool.iloc[i][["species", "t_deck", "stud_spacing", "n_ribs", "stud_depth"]].to_dict()) for i in chosen]))
            pool = pool.drop(index=pool.index[chosen]).reset_index(drop=True)
            Xp = features(pool)
            al = pd.concat([al, new], ignore_index=True)
            print(len(al), "min U", float(U.min()))
        al.to_csv(path, index=False)

    al = load_set("active_set")
    curve = []
    for n in SIZES:
        a = scores(al.iloc[:n], test)
        r = scores(rnd.iloc[:n], test)
        curve.append(dict(n=n, al=a, rnd=r))
        print(n, a, r)
    record("active_learning", dict(curve=curve, n_active=len(al)))

    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.9))
    ns = [c["n"] for c in curve]
    ax[0].plot(ns, [c["rnd"]["rmse_near"] for c in curve], "o-", color=COLORS["grey"], label="Latin hypercube")
    ax[0].plot(ns, [c["al"]["rmse_near"] for c in curve], "o-", color=COLORS["accent"], label="active learning")
    ax[0].set_xlabel("physics simulations used for training"); ax[0].set_ylabel(r"RMSE of $\beta$ near the target")
    ax[0].legend()
    ax[1].plot(ns, [100 * c["rnd"]["acc"] for c in curve], "o-", color=COLORS["grey"])
    ax[1].plot(ns, [100 * c["al"]["acc"] for c in curve], "o-", color=COLORS["accent"])
    ax[1].set_xlabel("physics simulations used for training"); ax[1].set_ylabel("safe / unsafe correctly classified [%]")
    fig.tight_layout(); fig.savefig(FIG / "fig_active_learning.png")
