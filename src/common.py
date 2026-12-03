"""Paths, plotting style, parallel evaluation and result bookkeeping."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
DOCS = ROOT / "docs"
CAD = ROOT / "cad"
REPORT = ROOT / "report"
for p in (DATA, FIG, DOCS, CAD, REPORT):
    p.mkdir(exist_ok=True)

RESULTS_JSON = DATA / "results.json"

# Visual identity shared by every figure
COLORS = dict(ink="#1d2433", accent="#e4572e", blue="#2e86ab", green="#3bb273",
              grey="#8d99ae", gold="#f3a712", light="#edf2f4")
SPECIES_COLORS = {"yellow_birch": "#e4572e", "yellow_poplar": "#3bb273",
                  "douglas_fir": "#2e86ab", "sitka_spruce": "#f3a712"}


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": COLORS["ink"], "axes.labelcolor": COLORS["ink"],
        "xtick.color": COLORS["ink"], "ytick.color": COLORS["ink"],
        "axes.grid": True, "grid.color": "#dde3ea", "grid.linewidth": 0.6,
        "axes.prop_cycle": mpl.cycler(color=[COLORS["accent"], COLORS["blue"],
                                             COLORS["green"], COLORS["gold"],
                                             COLORS["grey"]]),
        "legend.frameon": False,
    })


def record(section, values):
    """Store numbers produced by a script in data/results.json (the single
    source for RESULTS.md and the report)."""
    data = json.loads(RESULTS_JSON.read_text()) if RESULTS_JSON.exists() else {}
    data.setdefault(section, {}).update(values)
    RESULTS_JSON.write_text(json.dumps(data, indent=2, default=float))


def load_results():
    return json.loads(RESULTS_JSON.read_text())


def _eval_one(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from evaluate import evaluate
    from design import Design
    d = Design(**args)
    try:
        return evaluate(d)
    except Exception as exc:          # keep the sweep going, log the failure
        out = dict(args); out["error"] = repr(exc)
        return out


def evaluate_many(designs, n_jobs=None):
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    args = [d.as_dict() for d in designs]
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"          # inherited by the worker processes
    with ProcessPoolExecutor(n_jobs) as ex:
        return list(ex.map(_eval_one, args, chunksize=1))


def lhs_designs(n, seed):
    """Latin-hypercube sample of the design space (species and rib count
    drawn in balanced proportions)."""
    import numpy as np
    from scipy.stats import qmc
    from design import Design, BOUNDS, N_RIBS
    from materials import SPECIES_ORDER
    u = qmc.LatinHypercube(d=5, seed=seed).random(n)
    out = []
    for row in u:
        sp = SPECIES_ORDER[min(int(row[0] * len(SPECIES_ORDER)), len(SPECIES_ORDER) - 1)]
        nr = N_RIBS[min(int(row[1] * len(N_RIBS)), len(N_RIBS) - 1)]
        t = BOUNDS["t_deck"][0] + row[2] * (BOUNDS["t_deck"][1] - BOUNDS["t_deck"][0])
        s = BOUNDS["stud_spacing"][0] + row[3] * (BOUNDS["stud_spacing"][1] - BOUNDS["stud_spacing"][0])
        h = BOUNDS["stud_depth"][0] + row[4] * (BOUNDS["stud_depth"][1] - BOUNDS["stud_depth"][0])
        out.append(Design(sp, float(t), float(s), int(nr), float(h)))
    return out


def load_set(name):
    """Read a results table, drop failed rows, refresh geometric columns."""
    import pandas as pd
    from design import refresh_boq
    df = pd.read_csv(DATA / f"{name}.csv")
    if "error" in df:
        df = df[df["error"].isna()].reset_index(drop=True)
    return refresh_boq(df)
