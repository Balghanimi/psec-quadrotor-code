# Controller parameters

| File | Content |
|---|---|
| `selected_controllers.csv` | The 18 designs discussed in the manuscript, with exact parameters, derived quantities (μ = β√a/4, α + β, transition radius, monotonicity margin) and the admissible tilt of the attitude reaching condition |
| `all_42_designs_parameters.csv` | All 42 designs evaluated on the holdout: 37 designs selected by the tuning procedure, 4 reference surfaces and 1 invalid diagnostic (the textbook nonsingular terminal surface, q/p < 1) |
| `design_parameters.csv` | The same parameters in the export format used by `data/exports/` |

The reference PSEC configuration is `ref:PSEC` (α = 8, β = 16, γ = 168, a = 1/25). PSEC-R is `PSEC_R:s11:1189` and PSEC-U is `PSEC_U:s11:1056`.

The following settings are common to all designs:
- K_att = 5, η_att = 3.5, φ_s = 0.05;
- outer PD gains K_p = 6, K_d = 4;
- T_s = 0.5 ms.

The terminal surfaces use ∂σ/∂e capped at 24; the nonsingular terminal surfaces use λ ≥ 1/24.
