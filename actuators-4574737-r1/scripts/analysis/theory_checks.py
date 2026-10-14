"""Analytic checks for the full-attitude reaching condition (no simulation).

usage: python theory_checks.py <out_dir>
D~_i(phi, theta) = sum_j |W_ij| D_j  with W the ZYX Euler-rate matrix and D = (1.8, 1.5, 0.4) rad/s^2 (benchmark bound).
Sufficient condition (ideal switching): eta > (1 + mu) * max_i D~_i over the attitude set; boundary-layer entry/invariance:
eta + K*phi_s > (1 + mu) * max_i D~_i. Roll is the binding axis; on the box |phi|, |theta| <= b the roll row is maximal at
the corner phi = theta = b (monotone for |phi| < 1.31 rad), so the box value equals the diagonal value used in the protocol.
Outputs: dtilde_table.csv (unrounded), certificate_thresholds.csv (largest box half-width b* per design).
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
D = np.array([1.8, 1.5, 0.4]); ETA, K, PHI = 3.5, 5.0, 0.05


def W(ph, th):
    return np.array([[1, math.sin(ph) * math.tan(th), math.cos(ph) * math.tan(th)],
                     [0, math.cos(ph), -math.sin(ph)],
                     [0, math.sin(ph) / math.cos(th), math.cos(ph) / math.cos(th)]])


def dt(ph, th):
    return np.abs(W(ph, th)) @ D


def box_max(b, n=201):
    g = np.linspace(-b, b, n)
    return max(dt(p, t).max() for p in g for t in g)


rows = []
for t in (0.0, 0.1, 0.2, 0.3, 0.5):
    d = dt(t, t); bm = box_max(t) if t > 0 else d.max()
    rows.append(dict(equal_angle_tilt_rad=t, Dtilde_roll=d[0], Dtilde_pitch=d[1], Dtilde_yaw=d[2], box_max_over_axes=bm,
                     mu_max_eta3p5=ETA / d[0] - 1, mu_max_layer_form=(ETA + K * PHI) / d[0] - 1,
                     margin_published_mu0p8=ETA - 1.8 * d[0], margin_eta3p0_mu0p8=3.0 - 1.8 * d[0]))
with open(OUT / "dtilde_table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
DES = {"published PSEC (mu 0.8)": 0.8, "PSEC-R s11:1189": 0.500802753516473, "PSEC-U s11:1056": 0.20257617640309034,
       "PSEC-R s11:1362": 0.5455564168281853, "PSEC-U s10:1046": 0.3623083650600165, "PSEC-U s11:847": 0.8, "Linear / ideal TSM (lambda = 1)": 0.0}
rows2 = []
for name, mu in DES.items():
    f_th = lambda b: ETA - (1 + mu) * dt(b, b)[0]
    f_ly = lambda b: ETA + K * PHI - (1 + mu) * dt(b, b)[0]
    bth = brentq(f_th, 0.0, 1.3) if f_th(0) > 0 and f_th(1.3) < 0 else (float("nan") if f_th(0) <= 0 else 1.3)
    bly = brentq(f_ly, 0.0, 1.3) if f_ly(0) > 0 and f_ly(1.3) < 0 else (float("nan") if f_ly(0) <= 0 else 1.3)
    rows2.append(dict(design=name, mu=mu, b_star_theorem_rad=bth, b_star_layer_rad=bly,
                      margin_at_0p2=f_th(0.2), margin_at_0p3=f_th(0.3), margin_at_0p5=f_th(0.5)))
with open(OUT / "certificate_thresholds.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows2[0])); w.writeheader(); w.writerows(rows2)
for r in rows:
    print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
for r in rows2:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
