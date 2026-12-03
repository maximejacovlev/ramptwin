# RampTwin — simulation-driven, reliability-based design of a modular skate ramp

<p align="center"><img src="figures/cad_recommended.png" width="49%"> <img src="figures/impact.gif" width="49%"></p>

**Question.** How light and how cheap can a wooden quarter pipe be while staying safe over thousands of landings?

**Approach.** I built a verified chain of physics models, corrected it with a 3D solid model where it was wrong, ran it on more than a thousand designs, trained a Gaussian-process *digital twin* with active learning, optimised it with a multi-objective genetic algorithm, and re-checked every proposed design with the full physics.

<!--RESULTS-->
| | Conventional build | **RampTwin recommendation** |
|---|---|---|
| Design | 18 mm yellow birch deck, 89 mm studs at 200 mm, 3 ribs | **21 mm yellow birch deck, 140 mm studs at 375 mm, 2 ribs** |
| Mass | 119.6 kg | **109.4 kg (8 % lighter)** |
| Wood volume | 175 L | **159 L (9 % less)** |
| Lifetime reliability β (target 3.8) | 4.9 | **5.0** |
| Deflection, 1 m landing (limit 3 mm) | 1.07 mm | **2.34 mm** |

Other points on the Pareto front: 18 mm yellow birch deck, 64 mm studs at 275 mm, 3 ribs uses 13 % less wood (β = 4.2); the lightest design meeting β = 3.8 is 14 % lighter, but with less margin if real plywood is weaker than clear wood (see the sensitivity study).

1,161 full-physics simulations · GP surrogate R² = 0.997 on 300 held-out designs, 99.7 % correct safe/unsafe calls, 0.7 ms per prediction.
<!--/RESULTS-->

## What is inside

| Layer | What it does | Code |
|---|---|---|
| Parametric CAD | The quarter pipe (ribs, studs, curved deck, platform, coping) is generated from the design vector, with STEP, STL, a 1:1 DXF rib template and renders | `src/cad.py`, `scripts/10_cad.py` |
| Materials | Clear-wood properties of 4 species (USDA *Wood Handbook*); plywood modelled veneer by veneer with Classical Lamination Theory | `src/materials.py` |
| 1D model | Continuous Euler–Bernoulli beam (the first model, kept as level 1 of the verification) | `src/deck_fem.py` |
| 2D model | Orthotropic laminated Kirchhoff plate (Morley elements) on the stud and rib grid, loaded by wheel contact patches; static and modal analysis | `src/plate_fem.py` |
| 3D model | Solid model with every veneer meshed (27-node hexahedra), including rolling shear in the cross plies | `src/solid3d.py` |
| Multi-fidelity correction | 120 deck bays run in 3D and in 2D; a GP learns the 3D/2D ratios (rolling shear) and every design evaluation applies them | `src/shear_correction.py`, `scripts/02_shear_correction.py` |
| Landing dynamics | Skater on a Hunt–Crossley leg spring coupled to the deck modes, with a mode-acceleration correction; vectorised RK4 | `src/impact_model.py` |
| Reliability | Lifetime probability of failure (strength scatter × skater mass × drop height × leg stiffness × number of landings) → reliability index β; Miner fatigue | `src/evaluate.py` |
| Digital twin | Gaussian process (Matérn 5/2, anisotropic) vs gradient boosting; active learning (AK-MCS criterion) | `src/surrogate.py`, `scripts/04–05` |
| Optimisation | NSGA-II (pymoo) on mass, wood volume and β with conservative constraints, then physics verification and rounding to purchasable sizes | `scripts/06_optimize.py` |
| Interactive twin | Self-contained web page: move the sliders and the GP answers live, with its uncertainty | `docs/twin.html` |
| Fabrication | Bill of materials, cut list, stud positions | `docs/fabrication.md` |

## Verification pyramid

![verification](figures/fig_verification.png)

- **1D**: the beam FEM matches the textbook formula.
- **2D**: the plate FEM converges to the Navier series for an orthotropic plate (deflection, ply stress, frequency).
- **3D**: the solid model shows how much transverse (rolling) shear softens the deck. When shear is made rigid, it recovers the plate solution, which validates lamination theory independently.
- **What the 3D check changed**: my first optimisation, run on the uncorrected plate, chose a thick spruce deck. The 3D model showed that deck to be much softer than predicted, because spruce has very low rolling shear. I added a 3D-calibrated correction (below) and re-ran the whole pipeline. The first-iteration results are archived in `data/iteration1/`.

![shear](figures/fig_shear_correction.png)

## Results

| | |
|---|---|
| ![pareto](figures/fig_pareto.png) | ![parity](figures/fig_parity.png) |
| ![impact](figures/fig_impact.png) | ![sensitivity](figures/fig_sensitivity.png) |

The full write-up (a 6–8 page paper) is in [`report/ramptwin.pdf`](report/ramptwin.pdf). Every number is in [`docs/RESULTS.md`](docs/RESULTS.md).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py        # all data, figures, CAD, docs and the report (~1 h on 10 cores)
pytest -q tests          # closed-form checks of the mechanics
```
Then open `docs/twin.html` in a browser.

## Honesty notes

- Every number in the report and in `docs/RESULTS.md` is written by a script from `data/results.json`. None is typed by hand.
- Material data are cited in [`docs/sources.md`](docs/sources.md). The values still to be checked against the printed tables, and every modelling assumption, are listed there. The most influential assumptions are tested in `scripts/07_sensitivity.py`.
- This is a design study, not a structural certification. Real plywood and lumber are weaker than clear wood. The sensitivity study shows how much margin is left.
- Tools: Python (NumPy, SciPy, scikit-fem, scikit-learn, pymoo, CadQuery), built with the help of an AI coding assistant. The engineering choices and assumptions are documented in `docs/`.
