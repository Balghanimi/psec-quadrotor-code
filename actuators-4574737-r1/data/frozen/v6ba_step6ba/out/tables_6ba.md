### T1. Evaluation accounting (training)

| Family | Search | Proposed | Invalid | Valid simulations | Cache hits | Non-finite | Settle > 3.0 / 2.0 / 1.5 s | Feasible | Worker CPU (h) | Job wall (h) |
|---|---|---|---|---|---|---|---|---|---|---|
| Linear | grid | 87 | 0 | 87 | 0 | 0 | 0 / 1 / 3 | 87 | 0.36 | 0.09 |
| PSEC-R | s10 | 1511 | 743 | 768 | 0 | 0 | 12 / 45 / 94 | 756 | 3.40 | 0.87 |
| PSEC-R | s11 | 1454 | 686 | 768 | 0 | 0 | 12 / 83 / 139 | 756 | 3.27 | 0.84 |
| PSEC-U | s10 | 1130 | 362 | 768 | 0 | 0 | 3 / 15 / 27 | 765 | 3.48 | 0.89 |
| PSEC-U | s11 | 1089 | 321 | 768 | 0 | 0 | 8 / 29 / 41 | 760 | 3.34 | 0.85 |
| modified TSM | s10 | 774 | 0 | 768 | 6 | 0 | 39 / 216 / 281 | 729 | 3.27 | 0.84 |
| modified TSM | s11 | 771 | 0 | 768 | 3 | 0 | 41 / 186 / 252 | 727 | 3.10 | 0.79 |
| NTSM (ref.) | s10 | 768 | 0 | 768 | 0 | 0 | 25 / 68 / 107 | 743 | 3.26 | 0.83 |
| NTSM (ref.) | s11 | 768 | 0 | 768 | 0 | 0 | 23 / 88 / 138 | 745 | 3.07 | 0.78 |
| **Total** | | 8352 | 2112 | 6231 | 9 | | | | 26.54 | 6.79 |

Invalid-candidate reasons (first listed violation counted per violation):

- PSEC-R: slope bound alpha + beta <= # violated (1123); alpha > beta/# violated: dsigma/de is not strictly positive everywhere (311)
- PSEC-U: slope bound alpha + beta <= # violated (393); alpha > beta/# violated: dsigma/de is not strictly positive everywhere (290)

### T2. Independent-seed comparison (training fronts, mean rule)

| Family | e0 | Front size s10 / s11 | Share of pooled front s10 / s11 | IGD to pooled front s10 / s11 | HV(S_B) s10 / s11 |
|---|---|---|---|---|---|
| PSEC-R | 0.1 | 21 / 18 | 0.56 / 0.44 | 0.0162 / 0.0446 | 492.6 / 490.5 |
| PSEC-R | 0.2 | 30 / 22 | 0.62 / 0.38 | 0.012 / 0.0362 | 480.5 / 478.7 |
| PSEC-R | 0.3 | 33 / 23 | 0.67 / 0.33 | 0.0101 / 0.0376 | 468.7 / 467.2 |
| PSEC-R | 0.5 | 31 / 30 | 0.59 / 0.41 | 0.0147 / 0.0316 | 451.3 / 450.3 |
| PSEC-U | 0.1 | 28 / 20 | 0.29 / 0.71 | 0.0343 / 0.0212 | 822.9 / 824.8 |
| PSEC-U | 0.2 | 45 / 29 | 0.51 / 0.49 | 0.0164 / 0.0122 | 796.6 / 798.1 |
| PSEC-U | 0.3 | 42 / 38 | 0.46 / 0.54 | 0.0158 / 0.0117 | 770.9 / 771.9 |
| PSEC-U | 0.5 | 45 / 46 | 0.50 / 0.50 | 0.0146 / 0.00849 | 730.8 / 731.1 |
| modified TSM | 0.1 | 100 / 94 | 0.55 / 0.45 | 0.00586 / 0.00586 | 2547.3 / 2547.8 |
| modified TSM | 0.2 | 97 / 85 | 0.57 / 0.43 | 0.00622 / 0.00656 | 2485.1 / 2485.8 |
| modified TSM | 0.3 | 97 / 86 | 0.57 / 0.43 | 0.00624 / 0.00653 | 2429.0 / 2429.1 |
| modified TSM | 0.5 | 97 / 86 | 0.57 / 0.43 | 0.0063 / 0.0065 | 2363.7 / 2364.0 |
| NTSM (ref.) | 0.1 | 30 / 40 | 0.44 / 0.56 | 0.0216 / 0.00874 | 195.4 / 201.2 |
| NTSM (ref.) | 0.2 | 26 / 37 | 0.43 / 0.57 | 0.027 / 0.0113 | 208.7 / 216.6 |
| NTSM (ref.) | 0.3 | 14 / 34 | 0.33 / 0.67 | 0.0371 / 0.0154 | 216.4 / 224.7 |
| NTSM (ref.) | 0.5 | 28 / 43 | 0.40 / 0.60 | 0.0158 / 0.0119 | 235.6 / 238.4 |

### T3. Pooled training fronts (mean rule): size and extent

| Family | e0 | Front size | Peak range (mN·m) | RMS range (mrad) | Worst-rule front size |
|---|---|---|---|---|---|
| Linear | 0.1 | 87 | 41.7 – 317.8 | 0.2712 – 1.529 | 87 |
| Linear | 0.2 | 87 | 67.9 – 653.1 | 0.2712 – 1.529 | 87 |
| Linear | 0.3 | 87 | 93.1 – 1000.2 | 0.2712 – 1.529 | 87 |
| Linear | 0.5 | 87 | 131.0 – 1637.5 | 0.2712 – 1.529 | 87 |
| PSEC-R | 0.1 | 25 | 38.1 – 141.4 | 0.6123 – 1.243 | 25 |
| PSEC-R | 0.2 | 34 | 58.3 – 279.2 | 0.6123 – 1.243 | 34 |
| PSEC-R | 0.3 | 36 | 77.7 – 420.5 | 0.6123 – 1.243 | 36 |
| PSEC-R | 0.5 | 39 | 105.2 – 674.8 | 0.6123 – 1.243 | 39 |
| PSEC-U | 0.1 | 24 | 38.2 – 375.6 | 0.2714 – 1.194 | 24 |
| PSEC-U | 0.2 | 45 | 58.4 – 481.9 | 0.2714 – 1.381 | 45 |
| PSEC-U | 0.3 | 56 | 77.8 – 610.0 | 0.2714 – 1.381 | 56 |
| PSEC-U | 0.5 | 70 | 105.2 – 885.2 | 0.2714 – 1.381 | 70 |
| modified TSM | 0.1 | 170 | 38.3 – 679.0 | 0.004117 – 1.104 | 175 |
| modified TSM | 0.2 | 164 | 56.9 – 925.4 | 0.004117 – 0.482 | 164 |
| modified TSM | 0.3 | 164 | 73.3 – 1291.7 | 0.004117 – 0.482 | 164 |
| modified TSM | 0.5 | 164 | 93.9 – 1912.0 | 0.004117 – 0.482 | 164 |
| NTSM (ref.) | 0.1 | 68 | 167.2 – 757.3 | 0.6263 – 1.615 | 68 |
| NTSM (ref.) | 0.2 | 61 | 168.9 – 723.2 | 0.6263 – 1.615 | 61 |
| NTSM (ref.) | 0.3 | 42 | 158.7 – 757.5 | 0.6263 – 1.615 | 42 |
| NTSM (ref.) | 0.5 | 60 | 159.1 – 996.2 | 0.6263 – 1.615 | 60 |

### T4. Parameter-bound activity of pooled training-front members (within 2 % of a box edge)

- Linear (87 members): c: lower 3, upper 2
- PSEC-R (45 members): alpha: lower 10, upper 0; beta: lower 1, upper 0; log10_gamma: lower 0, upper 7; mu: lower 2, upper 2; alpha_plus_beta_near_cap 12; alpha_near_beta_over_8 8; mu above Euler-system limit at 0.3 / 0.5 rad: 0.09 / 0.29
- PSEC-U (87 members): alpha: lower 11, upper 0; beta: lower 0, upper 31; log10_gamma: lower 0, upper 19; mu: lower 8, upper 3; alpha_plus_beta_near_cap 18; alpha_near_beta_over_8 13; mu above Euler-system limit at 0.3 / 0.5 rad: 0.09 / 0.45
- modified TSM (177 members): log10_beta: lower 117, upper 0; r: lower 38, upper 0
- NTSM (ref.) (93 members): log10_beta: lower 0, upper 0; q_over_p: lower 74, upper 0

### T5. Phase sensitivity in training (|peak at 1.1π / peak at 0.2π − 1|)

| Family | e0 | All feasible: > 1 % | > 5 % | max | Front members: > 1 % | max | Peak at t = 0 (0.2π / 1.1π) |
|---|---|---|---|---|---|---|---|
| Linear | 0.1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.00 / 1.00 |
| Linear | 0.2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.00 / 1.00 |
| Linear | 0.3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.00 / 1.00 |
| Linear | 0.5 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.00 / 1.00 |
| PSEC-R | 0.1 | 0.005 | 0.000 | 0.020 | 0.000 | 0.000 | 0.91 / 0.91 |
| PSEC-R | 0.2 | 0.005 | 0.000 | 0.020 | 0.000 | 0.000 | 0.96 / 0.96 |
| PSEC-R | 0.3 | 0.003 | 0.000 | 0.023 | 0.000 | 0.000 | 0.96 / 0.96 |
| PSEC-R | 0.5 | 0.001 | 0.001 | 0.077 | 0.000 | 0.000 | 0.97 / 0.97 |
| PSEC-U | 0.1 | 0.090 | 0.081 | 0.243 | 0.333 | 0.206 | 0.92 / 0.89 |
| PSEC-U | 0.2 | 0.055 | 0.049 | 0.237 | 0.207 | 0.185 | 0.94 / 0.93 |
| PSEC-U | 0.3 | 0.026 | 0.020 | 0.187 | 0.138 | 0.187 | 0.97 / 0.96 |
| PSEC-U | 0.5 | 0.007 | 0.003 | 0.090 | 0.000 | 0.000 | 0.98 / 0.98 |
| modified TSM | 0.1 | 0.181 | 0.045 | 0.100 | 0.215 | 0.092 | 0.82 / 0.80 |
| modified TSM | 0.2 | 0.024 | 0.008 | 0.080 | 0.000 | 0.000 | 0.96 / 0.95 |
| modified TSM | 0.3 | 0.008 | 0.003 | 0.067 | 0.000 | 0.000 | 0.98 / 0.98 |
| modified TSM | 0.5 | 0.002 | 0.000 | 0.049 | 0.000 | 0.000 | 1.00 / 0.99 |
| NTSM (ref.) | 0.1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.00 / 1.00 |
| NTSM (ref.) | 0.2 | 0.000 | 0.000 | 0.001 | 0.000 | 0.000 | 0.99 / 0.99 |
| NTSM (ref.) | 0.3 | 0.001 | 0.000 | 0.011 | 0.000 | 0.000 | 0.96 / 0.96 |
| NTSM (ref.) | 0.5 | 0.022 | 0.001 | 0.057 | 0.022 | 0.043 | 0.89 / 0.90 |

### T6. Model selection: generalisation from training (overfitting check)

| Family | MS candidates | MS-feasible | RMS train→MS max / p95 rel. | RMS Spearman | Peak train→MS > 1 % (e0 0.1/0.2/0.3/0.5) | max | Front retention (e0 0.1/0.2/0.3/0.5) |
|---|---|---|---|---|---|---|---|
| Linear | 87 | 87 | 7.7e-06 / 7.6e-06 | 1.0000 | 0.00 / 0.00 / 0.00 / 0.00 | 0.000 | 87/87 / 87/87 / 87/87 / 87/87 |
| PSEC-R | 77 | 77 | 7e-05 / 7.4e-06 | 1.0000 | 0.00 / 0.00 / 0.00 / 0.00 | 0.002 | 25/25 / 34/34 / 36/36 / 39/39 |
| PSEC-U | 130 | 130 | 7.7e-06 / 7.2e-06 | 1.0000 | 0.28 / 0.16 / 0.08 / 0.00 | 0.055 | 24/24 / 45/45 / 56/56 / 70/70 |
| modified TSM | 204 | 204 | 0.033 / 0.019 | 1.0000 | 0.06 / 0.00 / 0.00 / 0.00 | 0.026 | 163/170 / 158/164 / 158/164 / 158/164 |
| NTSM (ref.) | 112 | 112 | 0.0041 / 0.00089 | 0.9999 | 0.00 / 0.00 / 0.00 / 0.04 | 0.037 | 68/68 / 61/61 / 42/42 / 57/60 |

### T7. Matched-level selections (model-selection data, NOT validated)


**e0 = 0.3 rad**: MS-mean peak (mN·m) / MS-mean RMS (mrad); — = level unattainable

| Level | Linear[U] | Linear[R] | PSEC_R | PSEC_U | TSM | NTSM |
|---|---|---|---|---|---|---|
| rms<=1.2062 | 194.7 / 1.18 | 194.7 / 1.18 | 77.8 / 1.17 | 78.0 / 1.2 | 73.3 / 0.481 | 676.8 / 0.632 |
| rms<=0.9101 | 280.8 / 0.91 | 280.8 / 0.91 | 89.3 / 0.895 | 102.0 / 0.838 | 73.3 / 0.481 | 676.8 / 0.632 |
| rms<=0.617 | 437.2 / 0.617 | 437.2 / 0.617 | 336.8 / 0.616 | 109.9 / 0.59 | 73.3 / 0.481 | — |
| rms<=0.5431 | 507.5 / 0.535 | — | — | 116.4 / 0.53 | 73.3 / 0.481 | — |
| rms<=0.3 | 906.4 / 0.3 | — | — | 160.8 / 0.292 | 73.6 / 0.3 | — |
| rms<=0.1 | — | — | — | — | 74.1 / 0.0994 | — |
| rms<=0.03 | — | — | — | — | 74.4 / 0.0281 | — |
| rms<=0.01 | — | — | — | — | 76.3 / 0.00974 | — |
| peak<=c8 | 186.9 / 1.21 | 186.9 / 1.21 | 117.1 / 0.618 | 183.7 / 0.282 | 160.4 / 0.0052 | 185.1 / 1.61 |
| peak<=c14 | 280.8 / 0.91 | 280.8 / 0.91 | 117.1 / 0.618 | 258.2 / 0.271 | 267.6 / 0.00486 | 280.5 / 1.57 |
| peak<=c24 | 437.2 / 0.617 | 437.2 / 0.617 | 420.5 / 0.612 | 350.3 / 0.271 | 358.0 / 0.00468 | 367.8 / 1.53 |

**e0 = 0.1 rad**: MS-mean peak (mN·m) / MS-mean RMS (mrad); — = level unattainable

| Level | Linear[U] | Linear[R] | PSEC_R | PSEC_U | TSM | NTSM |
|---|---|---|---|---|---|---|
| rms<=1.2062 | 72.6 / 1.18 | 72.6 / 1.18 | 38.2 / 1.17 | 38.2 / 1.19 | 38.3 / 1.1 | 740.6 / 0.653 |
| rms<=0.9101 | 98.8 / 0.91 | 98.8 / 0.91 | 42.2 / 0.896 | 45.6 / 0.65 | 38.4 / 0.481 | 740.6 / 0.653 |
| rms<=0.617 | 146.4 / 0.617 | 146.4 / 0.617 | 120.0 / 0.616 | 47.9 / 0.59 | 38.4 / 0.481 | — |
| rms<=0.5431 | 167.8 / 0.535 | — | — | 52.2 / 0.448 | 38.4 / 0.481 | — |
| rms<=0.3 | 289.2 / 0.3 | — | — | 66.0 / 0.292 | 38.8 / 0.3 | — |
| rms<=0.1 | — | — | — | — | 39.6 / 0.0994 | — |
| rms<=0.03 | — | — | — | — | 40.2 / 0.0281 | — |
| rms<=0.01 | — | — | — | — | 42.7 / 0.00974 | — |
| peak<=c8 | 70.3 / 1.21 | 70.3 / 1.21 | 51.8 / 0.618 | 66.0 / 0.292 | 67.9 / 0.00556 | — |
| peak<=c14 | 98.8 / 0.91 | 98.8 / 0.91 | 51.8 / 0.618 | 92.3 / 0.274 | 90.7 / 0.0052 | — |
| peak<=c24 | 146.4 / 0.617 | 146.4 / 0.617 | 141.4 / 0.612 | 100.5 / 0.271 | 138.5 / 0.00486 | — |

**e0 = 0.5 rad**: MS-mean peak (mN·m) / MS-mean RMS (mrad); — = level unattainable

| Level | Linear[U] | Linear[R] | PSEC_R | PSEC_U | TSM | NTSM |
|---|---|---|---|---|---|---|
| rms<=1.2062 | 299.8 / 1.18 | 299.8 / 1.18 | 105.2 / 1.17 | 105.3 / 1.2 | 93.9 / 0.481 | 638.3 / 0.842 |
| rms<=0.9101 | 442.7 / 0.91 | 442.7 / 0.91 | 124.0 / 0.895 | 132.7 / 0.838 | 93.9 / 0.481 | 638.3 / 0.842 |
| rms<=0.617 | 702.4 / 0.617 | 702.4 / 0.617 | 534.3 / 0.616 | 158.5 / 0.59 | 93.9 / 0.481 | — |
| rms<=0.5431 | 819.3 / 0.535 | — | — | 168.3 / 0.53 | 93.9 / 0.481 | — |
| rms<=0.3 | 1481.6 / 0.3 | — | — | 242.0 / 0.292 | 94.1 / 0.3 | — |
| rms<=0.1 | — | — | — | — | 94.2 / 0.0994 | — |
| rms<=0.03 | — | — | — | — | 94.3 / 0.0281 | — |
| rms<=0.01 | — | — | — | — | 96.5 / 0.00974 | — |
| peak<=c8 | 286.8 / 1.21 | 286.8 / 1.21 | 170.0 / 0.618 | 279.4 / 0.282 | 205.0 / 0.0052 | 278.8 / 1.54 |
| peak<=c14 | 442.7 / 0.91 | 442.7 / 0.91 | 369.9 / 0.618 | 401.8 / 0.271 | 419.6 / 0.00475 | 423.3 / 1.45 |
| peak<=c24 | 702.4 / 0.617 | 702.4 / 0.617 | 674.8 / 0.612 | 502.1 / 0.271 | 474.5 / 0.00468 | 693.1 / 0.644 |

**e0 = 0.2 rad**: MS-mean peak (mN·m) / MS-mean RMS (mrad); — = level unattainable

| Level | Linear[U] | Linear[R] | PSEC_R | PSEC_U | TSM | NTSM |
|---|---|---|---|---|---|---|
| rms<=1.2062 | 133.5 / 1.18 | 133.5 / 1.18 | 58.4 / 1.17 | 58.7 / 1.2 | 56.9 / 0.481 | 695.7 / 0.655 |
| rms<=0.9101 | 189.0 / 0.91 | 189.0 / 0.91 | 66.2 / 0.895 | 74.1 / 0.65 | 56.9 / 0.481 | 695.7 / 0.655 |
| rms<=0.617 | 289.9 / 0.617 | 289.9 / 0.617 | 226.3 / 0.616 | 79.1 / 0.59 | 56.9 / 0.481 | — |
| rms<=0.5431 | 335.3 / 0.535 | — | — | 84.1 / 0.53 | 56.9 / 0.481 | — |
| rms<=0.3 | 592.6 / 0.3 | — | — | 112.7 / 0.292 | 57.3 / 0.3 | — |
| rms<=0.1 | — | — | — | — | 57.9 / 0.0994 | — |
| rms<=0.03 | — | — | — | — | 58.4 / 0.0281 | — |
| rms<=0.01 | — | — | — | — | 60.1 / 0.00974 | — |
| peak<=c8 | 128.5 / 1.21 | 128.5 / 1.21 | 84.1 / 0.618 | 128.1 / 0.282 | 126.9 / 0.0052 | — |
| peak<=c14 | 189.0 / 0.91 | 189.0 / 0.91 | 84.1 / 0.618 | 177.0 / 0.271 | 183.5 / 0.00492 | 174.7 / 1.61 |
| peak<=c24 | 289.9 / 0.617 | 289.9 / 0.617 | 279.2 / 0.612 | 279.0 / 0.271 | 276.7 / 0.00468 | 289.4 / 1.57 |

### T8. Cross-family dominance on model-selection fronts (points of A dominated by B's front)

- e0 = 0.1: Linear points dominated by PSEC_R: 45/87; Linear points dominated by PSEC_U: 86/87; PSEC_R points dominated by Linear: 0/25; PSEC_R points dominated by TSM: 22/25; PSEC_R points dominated by NTSM: 0/25; PSEC_U points dominated by Linear: 1/24; PSEC_U points dominated by TSM: 23/24; PSEC_U points dominated by NTSM: 0/24; TSM points dominated by PSEC_R: 0/167; TSM points dominated by PSEC_U: 0/167; NTSM points dominated by PSEC_R: 68/68; NTSM points dominated by PSEC_U: 68/68
- e0 = 0.2: Linear points dominated by PSEC_R: 45/87; Linear points dominated by PSEC_U: 86/87; PSEC_R points dominated by Linear: 0/34; PSEC_R points dominated by TSM: 34/34; PSEC_R points dominated by NTSM: 0/34; PSEC_U points dominated by Linear: 0/46; PSEC_U points dominated by TSM: 46/46; PSEC_U points dominated by NTSM: 0/46; TSM points dominated by PSEC_R: 0/162; TSM points dominated by PSEC_U: 0/162; NTSM points dominated by PSEC_R: 61/61; NTSM points dominated by PSEC_U: 61/61
- e0 = 0.3: Linear points dominated by PSEC_R: 45/87; Linear points dominated by PSEC_U: 86/87; PSEC_R points dominated by Linear: 0/36; PSEC_R points dominated by TSM: 36/36; PSEC_R points dominated by NTSM: 0/36; PSEC_U points dominated by Linear: 0/56; PSEC_U points dominated by TSM: 56/56; PSEC_U points dominated by NTSM: 0/56; TSM points dominated by PSEC_R: 0/162; TSM points dominated by PSEC_U: 0/162; NTSM points dominated by PSEC_R: 42/42; NTSM points dominated by PSEC_U: 42/42
- e0 = 0.5: Linear points dominated by PSEC_R: 45/87; Linear points dominated by PSEC_U: 86/87; PSEC_R points dominated by Linear: 0/39; PSEC_R points dominated by TSM: 39/39; PSEC_R points dominated by NTSM: 0/39; PSEC_U points dominated by Linear: 0/70; PSEC_U points dominated by TSM: 70/70; PSEC_U points dominated by NTSM: 0/70; TSM points dominated by PSEC_R: 0/162; TSM points dominated by PSEC_U: 0/162; NTSM points dominated by PSEC_R: 58/58; NTSM points dominated by PSEC_U: 58/58

### T9. Screens and designs proposed for Step 6B-b (NOT run)

- Linear [U]: ordered unique selections 6, screened 6, excluded 0 ; proposed for 6B-b: ['grid:13', 'grid:24', 'grid:44', 'grid:53', 'grid:80', 'grid:12']
- Linear [R]: ordered unique selections 4, screened 4, excluded 0 ; proposed for 6B-b: ['grid:13', 'grid:24', 'grid:44', 'grid:12']
- PSEC-R [R]: ordered unique selections 7, screened 7, excluded 0 ; proposed for 6B-b: ['s10:1452', 's11:1362', 's11:1189', 's11:1392', 's10:1117', 's11:1324', 's10:1262']
- PSEC-U [U]: ordered unique selections 12, screened 12, excluded 0 ; proposed for 6B-b: ['s11:932', 's10:1046', 's11:1056', 's10:1062', 's11:847', 's11:1011', 's11:961', 's10:446']
- modified TSM [U]: ordered unique selections 12, screened 12, excluded 0 ; proposed for 6B-b: ['s10:705', 's11:744', 's11:691', 's11:579', 's10:656', 's10:615', 's11:656', 's10:667']
- NTSM (ref.) [U]: ordered unique selections 11, screened 11, excluded 0 ; proposed for 6B-b: ['s10:547', 's11:612', 's10:579', 's11:402', 's10:713', 's10:115', 's11:696', 's11:624']

### T10. Front attributes (training fronts)

| Family | Cap/floor active fraction (min / median / max) | Effective slope (∂σ/∂e)/λ q0/50/90/100 | HF50 q0/50/90/100 (mN·m) | HF50 > 0.1 mN·m | Min RMS (mrad) |
|---|---|---|---|---|---|
| Linear | [0.0, 0.0, 0.0] | [2.0, 23.5, 51.4, 60.0] | [0.0, 0.0, 0.0, 0.0] | 0.00 | 0.2712 |
| PSEC-R | [0.0, 0.0, 0.0] | [7.41, 18.79, 24.13, 25.03] | [0.0, 0.0, 0.0, 0.0] | 0.00 | 0.6123 |
| PSEC-U | [0.0, 0.0, 0.0] | [5.01, 49.23, 59.44, 59.96] | [0.0, 0.0, 0.0, 0.0] | 0.00 | 0.2714 |
| modified TSM | [0.027, 1.0, 1.0] | [24.0, 24.0, 24.0, 24.0] | [0.0305, 0.5036, 5.747, 6.8175] | 0.79 | 0.004117 |
| NTSM (ref.) | [0.0, 0.871, 1.0] | [5.01, 24.0, 24.0, 24.0] | [0.0005, 0.0016, 0.0205, 0.0765] | 0.00 | 0.6263 |
