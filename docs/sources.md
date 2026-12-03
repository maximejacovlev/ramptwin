# Sources, assumptions and verification log

Every input of the model falls into one of three categories:
1. **Sourced**: taken from a cited reference.
2. **Assumed**: a modelling choice. It is stated here, and the main ones are tested in the sensitivity study (`scripts/07_sensitivity.py`).
3. **Verified**: a sourced value re-checked against the original document (table, page). The verification log is at the end of this file. As of 2026-12-03, every sourced numeric input has been checked; none had to be changed.

## References

| Key | Reference | Used for |
|---|---|---|
| WH | Forest Products Laboratory (2021). *Wood Handbook — Wood as an Engineering Material*. General Technical Report FPL-GTR-282. Madison, WI: USDA Forest Service. Chapter 5: Senalik C.A., Farber B., *Mechanical Properties of Wood* (PDF: https://research.fs.usda.gov/treesearch/62244). Page numbers below are the printed chapter pages (5–n). | Clear-wood properties of the 4 species |
| WH-5-1 | WH, Table 5-1, p. 5-2: elastic ratios for various species at approximately 12 % MC | E_T/E_L, E_R/E_L, G_LR/E_L, G_LT/E_L, G_RT/E_L |
| WH-5-2 | WH, Table 5-2, p. 5-3: Poisson's ratios for various species at approximately 12 % MC | μ_LR, μ_LT |
| WH-5-3a | WH, Table 5-3a: strength properties of some commercially important woods grown in the United States (metric), "12%" rows; yellow birch p. 5-4, yellow-poplar p. 5-6, Douglas-fir (Coast) p. 5-7, Sitka spruce p. 5-8 | specific gravity, MOE, MOR, tension perpendicular to grain |
| WH-5-6 | WH, Table 5-6, p. 5-26: average coefficients of variation for some mechanical properties of clear wood (footnote: green wood, ~50 species; 12 % MC values "approximately of the same magnitude") | CoV MOR 16 %, CoV MOE 22 % |
| WH-5-17 | WH, Table 5-17, p. 5-41: summary of reported results on cyclic fatigue | S–N line: 28 % of static strength at 30·10⁶ cycles (bending, clear straight grain, rotational, range ratio −1.0) |
| FRE06 | Frederick E.C., Determan J.J., Whittlesey S.N., Hamill J. (2006). Biomechanics of skateboarding: kinetics of the Ollie. *Journal of Applied Biomechanics* 22(1), 33–40. doi:10.1123/jab.22.1.33 (PMID 16760565). | Order of magnitude of the landing force of an ollie (consistency check of the leg model) |
| FAR91 | Farley C.T., Blickhan R., Saito J., Taylor C.R. (1991). Hopping frequency in humans: a test of how springs set stride frequency in bouncing gaits. *Journal of Applied Physiology* 71(6), 2127–2132. doi:10.1152/jappl.1991.71.6.2127. | Order of magnitude of human leg stiffness (10⁴ N/m) |
| HC75 | Hunt K.H., Crossley F.R.E. (1975). Coefficient of restitution interpreted as damping in vibroimpact. *Journal of Applied Mechanics* 42(2), 440–445. doi:10.1115/1.3423596. | Leg contact law |
| RED04 | Reddy J.N. (2004). *Mechanics of Laminated Composite Plates and Shells*, 2nd ed. CRC Press. | Classical Lamination Theory, Navier solution of orthotropic plates |
| MOR71 | Morley L.S.D. (1971). The constant-moment plate-bending element. *Journal of Strain Analysis* 6(1), 20–24. doi:10.1243/03093247V061020. (Previously listed with the wrong year, 1968.) | 2D plate element |
| SKF20 | Gustafsson T., McBain G.D. (2020). scikit-fem: a Python package for finite element assembly. *Journal of Open Source Software* 5(52), 2369. doi:10.21105/joss.02369. | FEM library (2D and 3D) |
| EN1990 | EN 1990:2002, *Eurocode — Basis of structural design*, Annex C, Table C2 (target reliability index for RC2 members). | Reference target reliability β = 3.8 (ultimate limit states, RC2, 50-year reference period; 4.7 for 1 year) |
| MIN45 | Miner M.A. (1945). Cumulative damage in fatigue. *Journal of Applied Mechanics* 12(3), A159–A164. doi:10.1115/1.4009458. | Fatigue damage rule |
| RW06 | Rasmussen C.E., Williams C.K.I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. | Surrogate model |
| ECH11 | Echard B., Gayton N., Lemaire M. (2011). AK-MCS: an active learning reliability method combining Kriging and Monte Carlo simulation. *Structural Safety* 33(2), 145–154. doi:10.1016/j.strusafe.2011.01.002. | Active-learning criterion U |
| DEB02 | Deb K., Pratap A., Agarwal S., Meyarivan T. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Trans. Evolutionary Computation* 6(2), 182–197. | Optimiser |
| BD20 | Blank J., Deb K. (2020). pymoo: Multi-Objective Optimization in Python. *IEEE Access* 8, 89497–89509. doi:10.1109/ACCESS.2020.2990567. | Optimiser library |
| PS20 | NIST Voluntary Product Standard PS 20 (American Softwood Lumber Standard). | 2x3, 2x4, 2x6 dry dressed sizes 1½ × 2½ / 3½ / 5½ in (38 × 64 / 89 / 140 mm) |
| B36 | ASME B36.10M, *Welded and Seamless Wrought Steel Pipe*. | Coping: 2 in (NPS 2) schedule 40 pipe, OD 2.375 in = 60.3 mm, wall 0.154 in = 3.91 mm (code uses 3.9 mm) |

## Clear-wood values used (12 % moisture content), all from WH — verified 2026-12-03, all identical to the printed tables

| Species | SG | E_L [GPa] | MOR [MPa] | t⊥ [MPa] | E_T/E_L | E_R/E_L | G_LR/E_L | G_LT/E_L | G_RT/E_L | μ_LR | μ_LT |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Yellow birch | 0.62 | 13.9 | 114 | 6.3 | 0.050 | 0.078 | 0.074 | 0.068 | 0.017 | 0.426 | 0.451 |
| Yellow-poplar | 0.42 | 10.9 | 70 | 3.5 | 0.043 | 0.092 | 0.075 | 0.069 | 0.011 | 0.318 | 0.392 |
| Douglas-fir (Coast in 5-3a; "Douglas-fir" in 5-1, 5-2) | 0.48 | 13.4 | 85 | 2.3 | 0.050 | 0.068 | 0.064 | 0.078 | 0.007 | 0.292 | 0.449 |
| Sitka spruce | 0.40 | 10.8 | 70 | 2.6 | 0.043 | 0.078 | 0.064 | 0.061 | 0.003 | 0.372 | 0.467 |

Density = SG × 1000 × 1.12 kg/m³: Table 5-3a footnote b says specific gravity is based on oven-dry weight and volume at 12 % MC, so the mass at 12 % MC is 1.12 × the oven-dry mass.

## Verification log (2026-12-03)

Checked against the PDF of WH chapter 5 (2021) and the PubMed/Crossref records. "Was" is the value used before the check; nothing was changed in the model.

| Input | Was | Verified value | Source (table / page) | Status |
|---|---|---|---|---|
| SG, MOE, MOR, t⊥ of the 4 species (12 % MC) | table above | identical (e.g. yellow birch 0.62 / 13,900 MPa / 114,000 kPa / 6,300 kPa; Sitka spruce 0.40 / 10,800 / 70,000 / 2,600) | WH Table 5-3a, pp. 5-4, 5-6, 5-7, 5-8 | verified |
| E_T/E_L … G_RT/E_L of the 4 species | table above | identical | WH Table 5-1, p. 5-2 | verified |
| μ_LR, μ_LT of the 4 species | table above | identical | WH Table 5-2, p. 5-3 | verified |
| CoV of MOR / MOE | 16 % / 22 % | 16 % / 22 % (green wood, ~50 species) | WH Table 5-6, p. 5-26 | verified |
| Fatigue ratio at 3·10⁷ cycles | 0.28 | 28 % (rotational bending, range ratio −1.0, 30·10⁶ cycles); cantilever R = −1.0: 30 %; cantilever R = 0: 40 % | WH Table 5-17, p. 5-41 | verified; 0.28 is the lowest bending line, conservative for R ≈ 0 skating loads |
| Ollie landing peak | ≈ 4.7 BW | 4.74 ± 0.46 BW, impact peak within 30–80 ms, 7 skaters (BW 713 ± 83 N), Ollie Down from a 45.7 cm platform | FRE06, abstract (PubMed 16760565) | verified (consistency check only) |
| Leg stiffness range 10–25 kN/m | FAR91 order of magnitude | FAR91 abstract gives no stiffness value (only spring-mass behaviour, preferred hopping frequency 2.2 hops/s); full text not accessible | FAR91 | **not verified → assumption** |
| β target | 3.8 | 3.8 (RC2, ULS, 50 years; 4.7 for 1 year) | EN 1990 Annex C, Table C2 (checked via secondary sources quoting the table, not the official text) | verified (secondary) |
| Lumber sizes | 38 × 64 / 89 / 140 mm | 1½ × 2½ / 3½ / 5½ in dry dressed (2x4 = 38.1 × 88.9 mm stated in a NIST PS 20 document); PS 20 table number not re-checked | PS20 | verified (2x4); 2x3 / 2x6 standard sizes, table not re-checked |
| Coping pipe | OD 60.3 mm, wall 3.91 mm | OD 2.375 in (60.3 mm), wall 0.154 in (3.91 mm) | ASME B36.10M (via pipe charts based on it) | verified (secondary) |
| Bibliographic details of all references | — | all matched Crossref, except Morley: 1971, not 1968 (key renamed MOR71) | Crossref | fixed |
| Chapter 5 author | Kretschmann | Senalik & Farber (2021 edition; Kretschmann wrote the 2010 chapter) | WH ch. 5, p. 5-1 | fixed |

## Assumptions (not sourced, stated and tested)

| Assumption | Value | Where | Tested? |
|---|---|---|---|
| Module geometry | H = 1.2 m, W = 1.2 m, R = 1.8 m, 0.5 m platform | `design.py` | no (fixed brief) |
| Conventional reference build | 18 mm birch deck, 2x4 studs at 200 mm, 3 ribs | `design.py` | represents common DIY practice (8-in stud centres, ¾-in plywood), not a standard |
| Veneer thickness | 1.5 mm (odd number of plies) | `materials.py` | — |
| ν_TR (through-thickness, 3D model only) | 0.40 for all species. WH Table 5-2 does give μ_TR (birch 0.426, yellow-poplar 0.329, Douglas-fir 0.374, Sitka spruce 0.245); re-running the worst 3D bay of each species with those values changed c_w by < 0.1 % and c_s by < 1 % | `materials.py` | 3D check only; kept so the frozen 3D results stay consistent |
| Plywood = clear-wood veneers, perfect glue lines | — | CLT | **sensitivity: strength knock-down 0.4–1.0** |
| E_L = tabulated bending MOE (not increased by the 10 % shear-deflection correction of WH Table 5-3a footnote c / Table 5-1 footnote a) | — | `materials.py` | conservative for stiffness |
| CoV of MOR at 12 % MC equal to the green-wood value | 16 % | `materials.py` | WH Table 5-6 footnote says "approximately of the same magnitude" |
| Lumber studs = clear Douglas-fir | — | `evaluate.py` | covered by the same knock-down |
| Deck = single plywood layer; Skatelite/riding surface not modelled | — | — | stated limitation |
| Rolling-shear correction calibrated on simply supported single bays, applied to the continuous deck | ratios c_w, c_s | `shear_correction.py` | 3D re-check of the final designs (`09_solid_critical.py`) |
| Supports: deck rests on a rigid grid of studs and ribs (stud flexibility added to deflection afterwards) | — | `plate_fem.py`, `evaluate.py` | — |
| Load: the 2 wheels of one truck at mid-bay, contact patch 20 × 30 mm, truck track 220 mm | — | `plate_fem.py` | conservative position |
| Vertical "equivalent drop" landing on the lower transition | — | `impact_model.py` | conservative vs. tangential re-entry |
| Leg model: Hunt-Crossley, e = 0, k_leg ∈ [10, 25] kN/m (**assumption**; FAR91 cited only for the spring-mass idea, its numbers were not verified) | — | `impact_model.py` | checked against FRE06 (4.74 ± 0.46 BW) |
| Structural damping | 2 % per mode | `impact_model.py` | — |
| Drop height distribution | lognormal, median 0.5 m, σ_ln 0.5, truncated to [0.1, 2.0] m | `evaluate.py` | **sensitivity: median 0.3–0.9 m** |
| Skater mass | normal 75 ± 12 kg, truncated to [45, 120] kg | `evaluate.py` | — |
| Service life | 150,000 landings in the critical zone (10 years × 150 sessions × 100) | `evaluate.py` | **sensitivity: 10⁴–2·10⁶** |
| Target reliability | β ≥ 3.8 over the life (EN 1990 reference value used as a benchmark) | `evaluate.py` | — |
| Deflection limit | 3 mm under the design landing (1.0 m, 75 kg) | `evaluate.py` | — |
| Moisture | 12 % MC (indoor ramp); outdoor use lowers stiffness and strength | — | stated limitation |
| Cost | not modelled in euros (no reliable price source); wood volume is used as a cost proxy | — | — |
