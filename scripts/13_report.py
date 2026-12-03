"""Generate docs/RESULTS.md and the LaTeX report (report/ramptwin.tex -> PDF)
from data/results.json only. No number is typed by hand.
"""
import sys, json, shutil, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import ROOT, DOCS, REPORT, FIG, load_results
from materials import SPECIES
from evaluate import N_LANDINGS, BETA_TARGET, W_LIMIT

R = load_results()
V, S, O, AL, IM, SC, SE = (R["verification"], R["surrogates"], R["optimisation"],
                            R["active_learning"], R["impact"], R["solid_check"], R["sensitivity"])
SH, FI = R["shear_correction"], R["first_iteration"]
ref, rec, lw, lt = O["reference"], O["recommended"], O["least_wood"], O["lightest"]
n_phys_sets = S["n_physics_total_sets"]
n_ver = O["n_verified"]
n_total = n_phys_sets + n_ver + O["n_catalogue_verified"] + O["n_equal_rel_verified"]


def f(x, n=1):
    return f"{x:,.{n}f}"


NICE = {"yellow_birch": "yellow birch", "yellow_poplar": "yellow-poplar",
        "douglas_fir": "Douglas-fir", "sitka_spruce": "Sitka spruce"}


def design_str(d):
    return (f"{d['t_deck']*1e3:.0f} mm {NICE[d['species']]} deck, "
            f"{d['stud_depth']*1e3:.0f} mm studs at {d['stud_spacing']*1e3:.0f} mm, {int(d['n_ribs'])} ribs")


al_last = AL["curve"][-1]
mb = S["metrics"]["beta"]
macros = {
    "NTotal": f"{n_total:,}", "NTrain": f"{S['n_train']:,}", "NTest": f"{S['n_test']:,}",
    "NVerified": str(n_ver), "NPareto": str(O["n_pareto"]),
    "BeamErr": f(V["beam_defl_error_pct"], 3), "PlateWErr": f(V["plate_fine_w_error_pct"], 2),
    "PlateFIErr": f(V["plate_fine_fi_error_pct"], 2), "PlateProdWErr": f(V["plate_prod_w_error_pct"], 1),
    "PlateProdFIErr": f(V["plate_prod_fi_error_pct"], 1), "PlateFErr": f(V["plate_prod_f1_error_pct"], 1),
    "SolidShear": f(V["solid_vs_navier_w_pct"], 1), "SolidKirch": f(V["solid_stiffG_vs_navier_w_pct"], 1),
    "SolidStress": f(V["solid_vs_navier_sL_pct"], 1),
    "StripRatio": f(V["beam_strip_vs_plate_stress_ratio"], 2),
    "DtChange": f"{V['impact_dt_change_pct']:.0e}",
    "GPRbeta": f(mb["gp_r2"], 3), "GBMRbeta": f(mb["gbm_r2"], 3),
    "GPRMSEbeta": f(mb["gp_rmse"], 2), "GBMRMSEbeta": f(mb["gbm_rmse"], 2),
    "GPAcc": f(100 * mb["gp_class_acc"], 1), "GBMAcc": f(100 * mb["gbm_class_acc"], 1),
    "GPCover": f(100 * mb["gp_95_coverage"], 0), "GPms": f(mb["gp_predict_ms"], 1),
    "ALnear": f(al_last["al"]["rmse_near"], 2), "RNDnear": f(al_last["rnd"]["rmse_near"], 2),
    "ALacc": f(100 * al_last["al"]["acc"], 1), "RNDacc": f(100 * al_last["rnd"]["acc"], 1),
    "ALn": str(al_last["n"]),
    "VerMAE": f(O["verify_beta_mae"], 2), "VerMax": f(O["verify_beta_max_abs"], 2),
    "RefMass": f(ref["mass"], 1), "RecMass": f(rec["mass"], 1),
    "RefVol": f(ref["wood_volume"] * 1e3, 0), "RecVol": f(rec["wood_volume"] * 1e3, 0),
    "RefBeta": f(min(ref["beta"], 8), 1), "RecBeta": f(min(rec["beta"], 8), 1),
    "RefW": f(ref["w_design"] * 1e3, 2), "RecW": f(rec["w_design"] * 1e3, 2),
    "RefF": f(ref["f1"], 0), "RecF": f(rec["f1"], 0),
    "RefSF": f(ref["sf_design"], 1), "RecSF": f(rec["sf_design"], 1),
    "RefD": f"{ref['D_fatigue']:.1e}", "RecD": f"{rec['D_fatigue']:.1e}",
    "MassSave": f(O["mass_saving_pct"], 0), "WoodSave": f(O["wood_saving_pct"], 0),
    "RefDesign": design_str(ref), "RecDesign": design_str(rec), "LWDesign": design_str(lw),
    "LWMass": f(lw["mass"], 1), "LWVol": f(lw["wood_volume"] * 1e3, 0), "LWBeta": f(min(lw["beta"], 8), 1),
    "LWW": f(lw["w_design"] * 1e3, 2), "LWF": f(lw["f1"], 0), "LWSF": f(lw["sf_design"], 1), "LWD": f"{lw['D_fatigue']:.1e}",
    "LightDesign": design_str(lt), "LightMass": f(lt["mass"], 1), "LightVol": f(lt["wood_volume"] * 1e3, 0),
    "LightBeta": f(min(lt["beta"], 8), 1), "LightW": f(lt["w_design"] * 1e3, 2), "LightSF": f(lt["sf_design"], 1),
    "LightD": f"{lt['D_fatigue']:.1e}", "LightF": f(lt["f1"], 0),
    "LightMassSave": f(O["lightest_mass_saving_pct"], 0), "LightWoodSave": f(O["lightest_wood_saving_pct"], 0),
    "NEqVer": str(O["n_equal_rel_verified"]),
    "CritKDRef": f(SE["conventional_critical_knockdown"], 2), "CritKDLight": f(SE["lightest_critical_knockdown"], 2),
    "LWMassSave": f(O["least_wood_mass_saving_pct"], 0), "LWWoodSave": f(O["least_wood_wood_saving_pct"], 0),
    "NCat": f"{O['n_catalogue']:,}", "NCatOK": f"{O['n_catalogue_gp_feasible']:,}", "NCatVer": str(O["n_catalogue_verified"]),
    "FBW": f(IM["conventional"]["F_peak_bw"], 1), "DynFactorRef": f(IM["conventional"]["dynamic_factor"], 2),
    "DynFactorSoft": f(IM["thin deck, wide studs"]["dynamic_factor"], 2),
    "RefFone": f(IM["modes_conventional_hz"][0], 0),
    "NLand": f"{N_LANDINGS:,}", "BetaT": f(BETA_TARGET, 1), "WLim": f(W_LIMIT * 1e3, 0),
    "CritKD": f(SE["recommended_critical_knockdown"], 2) if SE.get("recommended_critical_knockdown") else "below 0.4",
    "FirstSolidW": f(FI["solid_w_pct"], 0), "NBays": str(SH["n_bays"]),
    "CwErr": f(SH["w"]["test_mean_err_pct"], 1), "CsErr": f(SH["s"]["test_mean_err_pct"], 1),
    "RefResW": f(abs(SC["conventional"]["corrected_w_residual_pct"]), 1),
    "RecResW": f(abs(SC["recommended"]["corrected_w_residual_pct"]), 1),
    "SolidRefShear": f(SC["conventional"]["shear_softening_pct"], 1),
    "SolidRecShear": f(SC["recommended"]["shear_softening_pct"], 1),
}
fs = {round(x["stud_spacing"], 3): x["f1"] for x in IM["f1_vs_stud_spacing"]}
macros["FcloseStuds"], macros["FwideStuds"] = f(fs[0.15], 0), f(fs[0.5], 0)
_tpl = ROOT / "src" / "defense_kit_template_FR.md"  # private interview-prep kit, git-ignored
if _tpl.exists():
    kit = _tpl.read_text()
    for k, v in macros.items():
        kit = kit.replace("{{" + k + "}}", v)
    assert "{{" not in kit, "unfilled placeholder in the defense kit"
    (DOCS / "defense_kit_FR.md").write_text(kit)

tex_macros = "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items())

# ------------------------------------------------------------------ RESULTS.md
md = f"""# Key results (generated — do not edit by hand)

_Generated by `scripts/13_report.py` from `data/results.json`. Each line names the script that produced the number._

## Headline numbers for the CV / SOP

| Claim | Value | Produced by |
|---|---|---|
| Full-physics simulations run (plate FEM + transient landing + reliability) | **{macros['NTotal']}** | 03, 04, 06 |
| Recommended design | {macros['RecDesign']} | 06_optimize.py |
| Conventional build (reference) | {macros['RefDesign']} | design.py / 06 |
| Mass: recommended vs conventional (at equal or higher β) | {macros['RecMass']} kg vs {macros['RefMass']} kg (**{macros['MassSave']} % lighter**) | 06_optimize.py |
| Wood volume: recommended vs conventional | {macros['RecVol']} L vs {macros['RefVol']} L (**{macros['WoodSave']} % less wood**) | 06_optimize.py |
| Lightest design meeting the target β = {macros['BetaT']} (less margin: see sensitivity) | {macros['LightDesign']}: {macros['LightMass']} kg ({macros['LightMassSave']} % lighter), β = {macros['LightBeta']} | 06_optimize.py |
| Alternative Pareto design (least wood) | {macros['LWDesign']}: **{macros['LWWoodSave']} % less wood** and {macros['LWMassSave']} % lighter, β = {macros['LWBeta']} | 06_optimize.py |
| Purchasable catalogue screened by the twin | {macros['NCat']} combinations in seconds, {macros['NCatOK']} predicted safe, {macros['NCatVer']} re-checked with physics | 06_optimize.py |
| Lifetime reliability index β (target {macros['BetaT']}, clear-wood strength) | recommended {macros['RecBeta']}, conventional {macros['RefBeta']} | 06_optimize.py |
| Deflection under the design landing (limit {macros['WLim']} mm) | recommended {macros['RecW']} mm, conventional {macros['RefW']} mm | 06_optimize.py |
| Miner fatigue damage over {macros['NLand']} landings | recommended {macros['RecD']}, conventional {macros['RefD']} | 06_optimize.py |
| Surrogate accuracy on {macros['NTest']} held-out designs (β) | GP R² = {macros['GPRbeta']}, safe/unsafe correct {macros['GPAcc']} % (boosting: R² {macros['GBMRbeta']}, {macros['GBMAcc']} %) | 05_surrogates.py |
| Surrogate vs physics on the {macros['NVerified']} optimised designs | mean abs. error on β = {macros['VerMAE']} (max {macros['VerMax']}) | 06_optimize.py |
| Surrogate speed | {macros['GPms']} ms per design (vs seconds for the physics) | 05_surrogates.py |
| Active learning vs Latin hypercube at {macros['ALn']} simulations | RMSE of β near the target {macros['ALnear']} vs {macros['RNDnear']}; classification {macros['ALacc']} % vs {macros['RNDacc']} % | 04_active_learning.py |

## Verification

| Check | Result | Script |
|---|---|---|
| 1D beam FEM vs textbook (P L³/48EI) | {macros['BeamErr']} % error | 01_verification.py |
| 2D laminated-plate FEM vs Navier series (finest mesh) | deflection {macros['PlateWErr']} %, max ply stress {macros['PlateFIErr']} % | 01_verification.py |
| Same, mesh used in the design study | deflection {macros['PlateProdWErr']} %, stress {macros['PlateProdFIErr']} %, 1st frequency {macros['PlateFErr']} % | 01_verification.py |
| 3D solid (every ply meshed) vs Kirchhoff plate | +{macros['SolidShear']} % deflection (transverse / rolling shear); with shear made rigid: {macros['SolidKirch']} % | 01_verification.py |
| 3D vs uncorrected plate, critical bays | conventional +{macros['SolidRefShear']} %, recommended +{macros['SolidRecShear']} % deflection | 09_solid_critical.py |
| Iteration 1 (no shear correction) recommended a spruce deck that the 3D model showed to be | +{macros['FirstSolidW']} % softer than predicted → correction added | 09_solid_critical.py (archived run) |
| 3D-calibrated shear correction ({macros['NBays']} bays), held-out error | deflection {macros['CwErr']} %, stress {macros['CsErr']} % | 02_shear_correction.py |
| Corrected plate vs 3D, critical bays | conventional {macros['RefResW']} %, recommended {macros['RecResW']} % (deflection) | 09_solid_critical.py |
| Old 1D strip model vs plate (stress) | ratio {macros['StripRatio']} → the 1D model is not adequate for wheel loads | 01_verification.py |
| Time step halving (impact) | {macros['DtChange']} % change in peak stress | 01_verification.py |

## Sensitivity (what could change the conclusion)

- Strength knock-down (real plywood / lumber vs clear wood) at which each design falls to β = {macros['BetaT']}: conventional **{macros['CritKDRef']}**, recommended **{macros['CritKD']}**, lightest **{macros['CritKDLight']}** (07_sensitivity.py). The absolute β values assume clear wood and are not a certification; the robust claim is the comparison with the conventional build.
- See `figures/fig_sensitivity.png` for the number of landings, drop height and strength scatter.

## Suggested CV line (fill-in only with the numbers above)

> Simulation-driven design of a modular skate ramp: built a verified chain of models (laminated-plate FEM, 3D solid check, transient landing dynamics, reliability analysis) and ran {macros['NTotal']} simulations; trained a Gaussian-process digital twin with active learning and found a design {macros['MassSave']} % lighter, using {macros['WoodSave']} % less wood, than a conventional build at equal or higher lifetime reliability.
"""
(DOCS / "RESULTS.md").write_text(md)

# ------------------------------------------------------------------ README block
block = f"""<!--RESULTS-->
| | Conventional build | **RampTwin recommendation** |
|---|---|---|
| Design | {macros['RefDesign']} | **{macros['RecDesign']}** |
| Mass | {macros['RefMass']} kg | **{macros['RecMass']} kg ({macros['MassSave']} % lighter)** |
| Wood volume | {macros['RefVol']} L | **{macros['RecVol']} L ({macros['WoodSave']} % less)** |
| Lifetime reliability β (target {macros['BetaT']}) | {macros['RefBeta']} | **{macros['RecBeta']}** |
| Deflection, 1 m landing (limit {macros['WLim']} mm) | {macros['RefW']} mm | **{macros['RecW']} mm** |

Other points on the Pareto front: {macros['LWDesign']} uses {macros['LWWoodSave']} % less wood (β = {macros['LWBeta']}); the lightest design meeting β = {macros['BetaT']} is {macros['LightMassSave']} % lighter, but with less margin if real plywood is weaker than clear wood (see the sensitivity study).

{macros['NTotal']} full-physics simulations · GP surrogate R² = {macros['GPRbeta']} on {macros['NTest']} held-out designs, {macros['GPAcc']} % correct safe/unsafe calls, {macros['GPms']} ms per prediction.
<!--/RESULTS-->"""
readme = (ROOT / "README.md").read_text()
a, b = readme.index("<!--RESULTS-->"), readme.index("<!--/RESULTS-->") + len("<!--/RESULTS-->")
(ROOT / "README.md").write_text(readme[:a] + block + readme[b:])

# ------------------------------------------------------------------ LaTeX
src = (ROOT / "src" / "report_template.tex").read_text()
(REPORT / "macros.tex").write_text(tex_macros + "\n")
(REPORT / "ramptwin.tex").write_text(src)
for p in FIG.glob("*.png"):
    shutil.copy(p, REPORT / p.name)
engine = shutil.which("tectonic")
if engine:
    subprocess.run([engine, "ramptwin.tex"], cwd=REPORT, check=True)
    print("report/ramptwin.pdf built")
else:
    print("tectonic not found: LaTeX source written, PDF not built")
