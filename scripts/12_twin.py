"""Export the GP surrogates to a self-contained interactive page:
docs/twin.html (no external library, works offline).
"""
import sys, json, base64
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import joblib
from common import DATA, DOCS, load_results, load_set
from design import transition, rib_area, W, PLATFORM, REFERENCE, BOUNDS, bill_of_quantities
from materials import SPECIES, SPECIES_ORDER, density, STUD_SPECIES, STUD_WIDTH, RIB_SPECIES, RIB_THICKNESS
from evaluate import BETA_TARGET, W_LIMIT, N_LANDINGS

models = joblib.load(DATA / "surrogates.joblib")
res = load_results()


def b64(a):
    return base64.b64encode(np.asarray(a, dtype=np.float32).ravel().tobytes()).decode()


gps = {}
for name in ("beta", "log_w", "f1", "log_D"):
    e = models[name].export()
    g = dict(n=len(e["X"]), d=len(e["X"][0]), X=b64(e["X"]), alpha=b64(e["alpha"]),
             const=e["const"], ls=e["ls"], noise=e["noise"], x_mean=e["x_mean"],
             x_scale=e["x_scale"], y_mean=e["y_mean"], y_sd=e["y_sd"])
    if name == "beta":
        g["L"] = b64(e["L"])
    gps[name] = g

theta, arc, depth = transition()
const = dict(arc=arc, rib_area=rib_area(), W=W, platform=PLATFORM, stud_w=STUD_WIDTH,
             rib_t=RIB_THICKNESS, rho_stud=density(STUD_SPECIES), rho_rib=density(RIB_SPECIES),
             m_coping=bill_of_quantities(REFERENCE)["m_coping"],
             rho={s: density(s) for s in SPECIES_ORDER},
             labels={s: SPECIES[s]["label"] for s in SPECIES_ORDER},
             species=SPECIES_ORDER, beta_target=BETA_TARGET, w_limit=W_LIMIT,
             n_landings=N_LANDINGS, bounds=BOUNDS)
opt = res["optimisation"]
keep = ["species", "t_deck", "stud_spacing", "n_ribs", "stud_depth", "mass", "beta", "w_design", "f1"]
ver = pd.read_csv(DATA / "pareto_verified.csv")
from design import refresh_boq
ver = refresh_boq(ver)
points = ver[keep].to_dict(orient="records")
payload = dict(gp=gps, const=const, reference={k: opt["reference"][k] for k in keep},
               recommended={k: opt["recommended"][k] for k in keep}, verified=points,
               metrics=res["surrogates"]["metrics"], n_phys=res["surrogates"]["n_physics_total_sets"])

html = (Path(__file__).resolve().parents[1] / "src" / "twin_template.html").read_text()
html = html.replace("/*__PAYLOAD__*/", "const PAYLOAD = " + json.dumps(payload, default=float) + ";")
(DOCS / "twin.html").write_text(html)
print("docs/twin.html written,", round(len(html) / 1e6, 2), "MB")
