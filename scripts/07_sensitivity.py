"""How much do the conclusions depend on the assumptions?

Recomputes the lifetime reliability index of the conventional and the
recommended designs while varying one scenario assumption at a time:
number of landings, typical drop height, strength scatter, and a strength
knock-down for real plywood / lumber (defects) versus clear wood.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import matplotlib.pyplot as plt
from common import FIG, COLORS, style, record, load_results
from design import Design, REFERENCE
from evaluate import evaluate, reliability, BETA_TARGET, N_LANDINGS, H_MEDIAN

style()
best = load_results()["optimisation"]["lightest"]
rec = Design(best["species"], best["t_deck"], best["stud_spacing"], int(best["n_ribs"]), best["stud_depth"])
eq = load_results()["optimisation"]["recommended"]
EQ = Design(eq["species"], eq["t_deck"], eq["stud_spacing"], int(eq["n_ribs"]), eq["stud_depth"])
cases = {"conventional": REFERENCE, "recommended": EQ, "lightest": rec}
CASE_COLORS = {"conventional": COLORS["grey"], "recommended": COLORS["accent"], "lightest": COLORS["gold"]}
studies = {
    "n_landings": ("landings over the life", np.logspace(4, 6.3, 9), "n_landings"),
    "h_median": ("median drop height [m]", np.linspace(0.3, 0.9, 7), "h_median"),
    "cov": ("strength CoV", np.linspace(0.10, 0.30, 5), "cov"),
    "knockdown": ("strength knock-down vs clear wood", np.linspace(0.4, 1.0, 7), "knockdown"),
}
out = {}
fig, axes = plt.subplots(1, 4, figsize=(11, 2.7))
for name, d in cases.items():
    _, m = evaluate(d, return_model=True)
    out[name] = {}
    for ax, (key, (label, vals, arg)) in zip(axes, studies.items()):
        b = [reliability(m["interp"], **{arg: v}) for v in vals]
        out[name][key] = dict(values=list(map(float, vals)), beta=b)
        ax.plot(vals, b, "o-", ms=3, color=CASE_COLORS[name], label=name)
        ax.axhline(BETA_TARGET, color=COLORS["ink"], ls="--", lw=0.7)
        ax.set_xlabel(label); ax.set_ylabel(r"$\beta$")
        if key == "n_landings":
            ax.set_xscale("log")
axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig_sensitivity.png")

# knock-down at which the recommended design falls to the target
def critical(name):
    kd = out[name]["knockdown"]
    v, b = np.array(kd["values"]), np.array(kd["beta"])
    return float(np.interp(BETA_TARGET, b, v)) if b.min() < BETA_TARGET < b.max() else None


crit = critical("recommended")
out["recommended_critical_knockdown"] = crit
out["conventional_critical_knockdown"] = critical("conventional")
out["lightest_critical_knockdown"] = critical("lightest")
record("sensitivity", out)
print("critical knockdown:", crit)
