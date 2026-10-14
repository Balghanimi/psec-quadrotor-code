# PSEC quadrotor attitude control: code and data for the revised manuscript

This folder contains the simulation code, controller parameters, tuning and holdout protocols, and recorded
numerical results that support the revised version of

> A. Al-Ghanimi and J. Zheng, "A phase-space energy-coupled sliding surface for quadrotor attitude control:
> well-posedness conditions and a dual-regime evaluation", manuscript actuators-4574737 (MDPI *Actuators*),
> revised version, under review.

**Release tag:** `actuators-4574737-r1`. The files in this folder are fixed at that tag.

**Relation to the rest of this repository.** The files outside this folder (`sim/`, `results/`) are the original
code and results of the first submission. They are kept unchanged for the record. The revised manuscript does
**not** use them, because the revision changed the implementation and the evaluation:
- the attitude loop uses the exact Euler kinematics (the original loop identified Euler rates with body rates);
- the switching gain is η_att = 3.5 (the original value 3 did not satisfy the reaching condition);
- every surface family, PSEC included, is tuned by one documented procedure;
- results come from a prospective holdout of 20 disturbance phases that were not used for tuning or selection.

Every number in the revised manuscript comes from the files in this folder.

## Contents

| Folder | Content |
|---|---|
| `src/sim/` | Simulation and controller code, exactly as used for the revised results (see "Code" below) |
| `src/requirements.txt` | Pinned Python packages |
| `configs/` | Exact parameter vectors of all evaluated controllers |
| `protocols/` | The frozen tuning protocol (opt-v1.0) and holdout protocol (holdout-6Bb-v1.0), with their SHA-256 records |
| `data/frozen/` | Recorded simulation runs and their analysis: holdout runs, tuning campaign, model selection, exact-kinematics checks |
| `data/exports/`, `data/publication_tables/`, `data/claims/`, `data/theory/` | Tables and CSV files derived from the recorded runs: manuscript Tables 1–3, the numbers behind each statement, and the analytic reaching-condition tables |
| `scripts/` | Commands that regenerate the tables and analyses from the recorded runs and check them |
| `figures/` | Figure-generation scripts and their data, reference images, and the figure PDFs used in the manuscript |
| `SHA256SUMS.txt` | SHA-256 of every file in this folder |

## Quick start: reproduce the reported results

Requirements: Linux or macOS, Python 3.13 (the results were produced with 3.13.16).

```
cd actuators-4574737-r1
python3.13 -m venv venv
. venv/bin/activate
pip install -r src/requirements.txt
PYTHON=python scripts/reproduce.sh            # about 15 s
PYTHON=python scripts/reproduce.sh --replay   # also re-simulates 25 recorded holdout runs (about 1.5 min on 4 cores)
```

The script does the following:
1. checks every file against `SHA256SUMS.txt` and against the frozen manifests;
2. regenerates the holdout analysis from the raw run records, including the switching-gain and disturbance-bound
   calculations;
3. regenerates the CSV exports, the manuscript Tables 1–3, the 124 checked numerical statements and the analytic
   tables;
4. regenerates the data figures;
5. compares every regenerated file with the copy shipped here.

With `--replay` it also re-simulates a random sample of recorded holdout runs with the code in `src/sim/` and
compares them field by field with the record. The expected last line is
`REPRODUCTION: ALL COMPARISONS IDENTICAL`.

Byte-identical figure comparison needs matplotlib 3.11.2, as pinned. Figure 1 is the exception: it was produced
with matplotlib 3.10.8 (see `figures/README.md`).

## Running the simulations from scratch

The recorded runs can be regenerated in full with the drivers in `src/sim/`. This takes much longer: the recorded
worker CPU time is about 27 h for the tuning campaign and about 20 h for the holdout and focused studies, run on
4 worker processes. These full re-runs were not repeated for this release. The 25-run replay above checks that
the code reproduces the recorded runs exactly.

```
cd src/sim
# tuning campaign (protocol opt-v1.0): training for all families and seeds, then model selection
python run_campaign.py ../../protocols/tuning_opt-v1.0/opt_protocol_v1.0.json <campaign_dir> train-all
python run_campaign.py ../../protocols/tuning_opt-v1.0/opt_protocol_v1.0.json <campaign_dir> ms-all
# holdout (protocol holdout-6Bb-v1.0): main grid and the focused studies
python run_holdout.py ../../protocols/holdout_6Bb-v1.0/holdout_protocol_6Bb_v1.0.json <holdout_dir> all
# analysis of a holdout directory
python ../../scripts/holdout_tools/analyze_6bb.py ../../protocols/holdout_6Bb-v1.0/holdout_protocol_6Bb_v1.0.json <holdout_dir> analysis.json
```

Both drivers are resumable. They stop with exit code 3 at a time or batch limit; run the same command again to
continue. Each run is one JSON line, keyed by a deterministic run identifier.

## Code

The following modules in `src/sim/` produce the revised results.

| Module | Role |
|---|---|
| `psec_surface.py` | The PSEC surface (and the constant-slope surface). Enforces α > β/8 and β√a < 4 at construction |
| `baselines.py` | Terminal and nonsingular-terminal surfaces behind the same interface |
| `exact_kinematics.py` | Exact Euler-kinematics attitude law, τ = ω×Jω + J W⁻¹[Θ̈_d − Ẇω + Λ⁻¹B] (manuscript eq. (28)) |
| `controller.py` | Outer position loop (PD, K_p = 6, K_d = 4), nominal parameters, RK4 step |
| `benchmark.py` | Benchmark disturbance, its bound D = (1.8, 1.5, 0.4) rad/s², set-point |
| `opt_eval.py`, `campaign_eval.py`, `run_campaign.py` | Tuning: evaluator and campaign driver for protocol opt-v1.0 |
| `run_rebaseline.py`, `holdout_sim.py`, `run_holdout.py` | Holdout: run traces and metrics, and the driver for protocol holdout-6Bb-v1.0 |
| `run_kinematics_check.py` | Exact versus approximate kinematics check at fixed upsets and step sizes |
| `validate.py` | Scalar checks: parameter conditions, the coupling bound, proof–code correspondence on the scalar plant, and the reaching condition η > (1+μ)D_i |

The folder is published exactly as it was frozen for the holdout. Its SHA-256 values are in the holdout protocol
and in `data/frozen/manifests/MANIFEST_v6bb_step6bb.txt`. It therefore also contains earlier scripts that the
revised manuscript does not use.

**Not used for the revised results:** `make_tables.py`, `make_figures.py`, `run_benchmark.py`, `tune.py`,
`verify_tuned.py`, `verify_chatter_matched.py`, `check_consistency.py`, `check_unweighted_params.py`,
`run_opt_pilot.py`, `run_opt_addendum.py`, `run_phase_audit.py`, `run_robustness_check.py`, `run_fairness_audit.py`,
`run_chatter_validation.py`.

These scripts belong to the original evaluation or to exploratory steps. Some of them use the original approximate
inner loop, the differential-evolution tuning or the withdrawn chattering index. Their outputs, for example the
percentage printed by check D of `validate.py`, are **not** results of the revised manuscript. The withdrawn claims
(the 58 % torque reduction, the chattering index and the matched-chattering comparison) are not supported by this
release.

## Controller configurations

All parameters are in `configs/selected_controllers.csv`. Every evaluated design, including the alternatives
selected by the procedure, is in `configs/all_42_designs_parameters.csv`.

| Name in the manuscript | Identifier in the data | α | β | γ | a | μ = β√a/4 | α + β |
|---|---|---|---|---|---|---|---|
| Reference PSEC configuration | `ref:PSEC` | 8 | 16 | 168 | 1/25 | 0.8 | 24 |
| PSEC-R | `PSEC_R:s11:1189` | 17.5003 | 6.49706 | 1788.67 | 0.0950649 | 0.5008 | 23.997 |
| PSEC-U | `PSEC_U:s11:1056` | 3.04523 | 22.3081 | 2159.99 | 0.00131939 | 0.2026 | 25.353 |

The table rounds the values. Use the full-precision values in the CSV files for any computation.

Comparison surfaces:
- **Constant slopes:** c = 8, 14, 24, 28.5 and 54 (from an 87-point grid; `data/exports/linear_grid_S1_model_selection.csv`).
- **Reference terminal designs**, fixed before the tuning procedure:
  - tuned terminal surface: gain 7.0979, exponent 0.5082, ∂σ/∂e capped at 24;
  - textbook terminal surface: gain 10, exponent 5/7, ∂σ/∂e capped at 24;
  - tuned nonsingular terminal surface: gain 19.7137, q/p = 1.0559, λ ≥ 1/24.
- **Terminal designs selected by the procedure:** listed in the same CSV files.

## Numerical settings

Common settings:
- Control law and gains: exact Euler-kinematics law; K_att = 5, η_att = 3.5, φ_s = 0.05; outer PD gains K_p = 6, K_d = 4.
- Sampling: sampling period T_s = 0.5 ms, zero-order hold, one fourth-order Runge–Kutta plant step per sample.
- Disturbance: two-tone sinusoidal disturbance on the body angular accelerations, shifted by the phase δ, with bound D = (1.8, 1.5, 0.4) rad/s².

Scenarios:

| Scenario | Plant | Measurement noise |
|---|---|---|
| S1 | Nominal | None |
| S2 | Inertia +30 %; the controller keeps the nominal model | None |
| S4 | Nominal | Independent Gaussian samples at every controller sample: 1 mrad on the Euler angles, 5 mrad/s on the body rates |

The S4 noise levels are illustrative simulation assumptions, not measurements from a specific sensor. S4 was
also repeated with the noise halved and doubled.

Metrics:
- **Peak torque:** maximum over the three axes of the commanded torque on [0, 3] s.
- **Accuracy:** steady-state RMS of the true attitude error on [10, 15) s, from the e₀ = 0.3 rad runs.
- **Settling time:** the last sample with |e| > 2 % of |e(0)|, plus one sample.
- **High-frequency content:** band RMS above 10 Hz and 50 Hz on [11, 15) s.
- **Noise-induced torque:** standard deviation of the commanded torque minus the same law evaluated on the true state, pooled over the axes (S4 only).

Tuning, protocol opt-v1.0:
- **Families and seeds:** families Linear, PSEC-R, PSEC-U, terminal and nonsingular terminal, with seeds 10 and 11.
- **Search:** per seed, 384 valid scrambled Sobol candidates (scipy `qmc.Sobol`, seed 30000 + s), then two local refinement rounds of 192 valid candidates (seeds 40000 + 100 s + k).
- **Objectives:** the Pareto fronts of peak torque and log₁₀ RMS for each e₀ ∈ {0.1, 0.2, 0.3, 0.5} rad.
- **Constraint:** settling within 3 s at every e₀.
- **Training phases:** 0.2π and 1.1π.
- **Model selection:** S1 at 0.6π, π and 1.4π; S2 at 0.6π; S4 at 0.6π with seeds 101–103.

Holdout, protocol holdout-6Bb-v1.0, frozen before any holdout run:
- 20 disturbance phases, 6°–168° and 192°–354° in steps of 18°;
- noise seeds 200–219;
- 10,080 runs in the main grid and 2,630 runs in the focused studies: sampling period, noise amplitude, PD gains, disturbance-bound scale and PSEC parameter sensitivity.

Units: torque in mN·m, angle in rad, RMS error in mrad, time in s.

## Commanded torque, not actuator torque

All torques in the code, the data and the manuscript are the **commanded body torques** U₂–U₄ produced by the
controller. The simulation has no motor allocation, rotor, electronic-speed-controller or actuator-saturation model.
The reported torque reductions are therefore controller-level results, not measured or validated actuator-level
benefits.

## Software

| Package | Version |
|---|---|
| Python | 3.13.16 |
| numpy | 2.5.3 |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 (3.10.8 for Figure 1) |
| opensmc | 2.0.0 (PyPI). Provides the six-degree-of-freedom quadrotor plant `opensmc.plants.quadrotor.Quadrotor6DOF`; the file used has SHA-256 `4c6fd3eb…77968e5871` |

## Limitations of this release

- **Simulation only.** The study and this release contain simulation results only, with no experimental data.
- **Full re-simulation not repeated.** It needs tens of CPU-hours. Reproduction from the recorded runs, and a random replay of 25 runs, were checked instead (see `VERIFICATION.md`).
- **Recorded checks without scripts.** The symbolic check of the exact closed-loop law (`data/frozen/v2_step2_exact/_step2_evidence/out/derivation_check.txt`) is included as a recorded result. Its sympy script is not part of this release.
- **Figure 2** (controller architecture) is a LaTeX diagram in the manuscript source and has no data.
- **File and key names** refer to the stages of the research workflow: `6Ba` is the tuning campaign and `6Bb` the holdout. For example, `ref:PSEC` is the reference PSEC configuration.

## Licence

MIT, as for the rest of this repository (see `LICENSE` at the repository root).
