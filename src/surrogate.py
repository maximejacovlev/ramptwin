"""Surrogate models (the 'digital twin') of the full-physics evaluation.

Inputs : one-hot species (4), deck thickness [mm], stud spacing [m],
         number of ribs, stud depth [mm]
Outputs: beta (lifetime reliability index), log10 deflection under the design
         landing, first natural frequency, log10 Miner damage.

Gaussian process (anisotropic Matern 5/2 + noise) gives a prediction AND its
uncertainty, which drives active learning and a conservative optimisation.
Gradient boosting is the comparison model.
"""
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from materials import SPECIES_ORDER

FEATURES = [f"sp_{s}" for s in SPECIES_ORDER] + ["t_mm", "stud_spacing", "n_ribs", "stud_depth_mm"]
TARGETS = {
    "beta": lambda df: df["beta"].to_numpy(),
    "log_w": lambda df: np.log10(df["w_design"].to_numpy()),
    "f1": lambda df: df["f1"].to_numpy(),
    "log_D": lambda df: np.log10(np.clip(df["D_fatigue"].to_numpy(), 1e-8, None)),
}


def features(df):
    X = pd.DataFrame({f"sp_{s}": (df["species"] == s).astype(float) for s in SPECIES_ORDER})
    X["t_mm"] = df["t_deck"].to_numpy() * 1e3
    X["stud_spacing"] = df["stud_spacing"].to_numpy()
    X["n_ribs"] = df["n_ribs"].to_numpy().astype(float)
    X["stud_depth_mm"] = df["stud_depth"].to_numpy() * 1e3
    return X[FEATURES].to_numpy()


class GP:
    def __init__(self, seed=0):
        self.xs = StandardScaler()
        self.seed = seed

    def fit(self, X, y):
        Xs = self.xs.fit_transform(X)
        self.ym, self.ysd = y.mean(), y.std() + 1e-12
        k = (ConstantKernel(1.0, (1e-2, 1e2))
             * Matern(length_scale=np.ones(X.shape[1]), length_scale_bounds=(1e-2, 1e3), nu=2.5)
             + WhiteKernel(1e-4, (1e-8, 1e-1)))
        self.gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=2,
                                           random_state=self.seed)
        self.gp.fit(Xs, (y - self.ym) / self.ysd)
        return self

    def predict(self, X, return_std=False):
        mu, sd = self.gp.predict(self.xs.transform(X), return_std=True)
        mu = mu * self.ysd + self.ym
        return (mu, sd * self.ysd) if return_std else mu

    def export(self):
        """Everything needed to evaluate the GP mean and std in JavaScript."""
        k = self.gp.kernel_
        const = k.k1.k1.constant_value
        ls = np.atleast_1d(k.k1.k2.length_scale)
        noise = k.k2.noise_level
        return dict(x_mean=self.xs.mean_.tolist(), x_scale=self.xs.scale_.tolist(),
                    X=self.gp.X_train_.tolist(), alpha=self.gp.alpha_.ravel().tolist(),
                    L=self.gp.L_.tolist(), const=float(const), ls=ls.tolist(),
                    noise=float(noise), y_mean=float(self.ym), y_sd=float(self.ysd))


class GBM:
    def fit(self, X, y):
        self.m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05,
                                               max_leaf_nodes=15, min_samples_leaf=5,
                                               random_state=0).fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X)


def clean(df):
    return df[df.get("error", pd.Series(index=df.index, dtype=object)).isna()].reset_index(drop=True)
