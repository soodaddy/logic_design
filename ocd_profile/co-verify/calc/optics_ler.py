"""Q5 optics: 26.6 deg sidewall LER/roughness - coherent (mean-field) CD bias and an upper bound of
incoherent depolarisation.

(a) Coherent part: line-edge roughness with rms sigma, averaged over the spot, acts on the specular
    (zero-order) beam like a graded edge (mean-field / EMT; Germer, JOSA A 24, 696 (2007);
    Bergner, Germer, Suleski, Proc. SPIE 7638 (2010); Kato et al., PTB, Meas. Sci. Technol. 2012).
    1D lamellar Si fin (P 28, W 10.8, H 27, Franta Si 220-850 nm, nv2 = Li rule, Mx 12, 0.25 nm
    voxels): sharp edges vs Gaussian-graded edges (Si fraction = Phi((W/2-|x|)/sigma)), then
    least-squares refit of (W, H) of the sharp model -> W bias and residual in noise sigma.
(b) Incoherent part (estimate): TIS-type bound (4 pi sigma / lambda)^2 times the fraction of the
    roughness PSD inside the light cone for a Gaussian correlation length xi (1D):
    f ~ erf(pi xi / lambda) restricted to |q| < 2 pi / lambda (here f = 1 - exp(-(pi xi/lambda)^2)).
Run: .venv/bin/python co-verify/calc/optics_ler.py -> optics_ler.json
"""
import json
import os
import sys
import time
from math import erf

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
import optics_common as oc  # noqa: E402
from ocdvox import materials as mat, rcwa, spectra  # noqa: E402

WL = np.linspace(220.0, 850.0, 36)
EPS_SI = oc.nk_interp("Si_Franta-300K.yml", WL) ** 2
EPS_OX = mat.eps("SiO2", WL)
P, NX, MX = 28.0, 112, 12
SUB = 20
xs = (np.arange(NX * SUB) + 0.5) * P / (NX * SUB) - P / 2
Phi = np.vectorize(lambda z: 0.5 * (1 + erf(z / np.sqrt(2))))


def fin_frac(w, s):
    if s == 0:
        f = (np.abs(xs) <= w / 2).astype(float)
    else:
        f = Phi((w / 2 - np.abs(xs)) / s)
    return f.reshape(NX, SUB).mean(1)


def spec(w=10.8, h=27.0, s=0.0):
    em = np.stack([np.ones_like(EPS_SI), EPS_SI, EPS_OX], 1)
    f1 = np.zeros((1, NX, 3))
    si = fin_frac(w, s)
    f1[0, :, 1] = si
    f1[0, :, 0] = 1 - si
    f2 = np.zeros((1, NX, 3))
    a = fin_frac(13.0, 0.0)
    f2[0, :, 1] = a
    f2[0, :, 2] = 1 - a
    J = rcwa.reflect_zero_order_multi(WL, np.stack([f1, f2]), np.array([h, 100.0]), em, 1.0, EPS_SI, P, 10.0,
                                      angles=((0.0, 0.0), (65.0, 0.0)), harmonics=(MX, 0),
                                      factorization="nv2", symmetry=True)
    return spectra.jones_to_channels(J[0], J[1])


t0 = time.process_time()
S0 = spec()
sig = spectra.noise_sigma(S0)
JW = (spec(w=10.9) - spec(w=10.7)) / 0.2 / sig
JH = (spec(h=27.5) - spec(h=26.5)) / 1.0 / sig
A = np.stack([JW.ravel(), JH.ravel()], 1)
res = {"coherent": {}}
for s in (0.5, 1.0, 1.5):
    dS = (spec(s=s) - S0) / sig
    a, *_ = np.linalg.lstsq(A, dS.ravel(), rcond=None)
    r = dS.ravel() - A @ a
    res["coherent"][f"sigma_{s}nm"] = dict(max_diff_sigma=round(float(np.abs(dS).max()), 2),
                                           W_bias_nm=round(float(a[0]), 3), H_bias_nm=round(float(a[1]), 3),
                                           resid_max_sigma=round(float(np.abs(r).max()), 2),
                                           resid_rms_sigma=round(float(np.sqrt(np.mean(r ** 2))), 3))
    print(s, res["coherent"][f"sigma_{s}nm"], flush=True)
inc = {}
for s in (1.0, 1.5):
    for xi in (20.0, 50.0):
        row = {}
        for lam in (150.0, 190.0, 250.0, 400.0, 800.0):
            tis = (4 * np.pi * s / lam) ** 2
            f = 1 - np.exp(-(np.pi * xi / lam) ** 2)
            row[f"{lam:g}"] = float(f"{tis * f:.1e}")
        inc[f"sigma{s}_xi{xi:g}"] = row
res["incoherent_upper_bound_TIS_x_conefraction"] = inc
res["cpu_s"] = round(time.process_time() - t0, 1)
print(json.dumps(inc), res["cpu_s"])
with open(os.path.join(HERE, "optics_ler.json"), "w") as f:
    json.dump(res, f, indent=1)
