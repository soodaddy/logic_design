"""OPT clue 1 (geometry): is d(spectrum)/d(H_fin) really ~0 after TiN/W fill + recess?

Dossier §2 #1 treats the metal as a blanket 40-80 nm film ("round-trip < 0.01 %").  In the BCAT
array the metal is a set of WL lines (pitch 28 nm, width 14 nm) separated by Si (AA) / SiO2 (STI):
a sub-wavelength wire grid.  This script computes, with our RCWA (ocdvox.rcwa, NV factorisation,
symmetry=True), the noise-normalised Jacobian |dS/dH_fin| for a simplified 2D-periodic 1a-like
cell in (a) Window A (open trench, air) and (b) post metal (W fill, SiN cap), same geometry.

Cell (x = across WL, Px = 28; y = across AA, Py = 28, AA 12 nm / STI 16 nm, AA as y-lines -
the 26.6 deg tilt is ignored, as in SPEC D1):
  0-40 nm      cap    : WL region SiN (b) / air (a);  outside: AA Si, STI SiO2
  40-115 nm    gate   : WL region W  (b) / air (a)
  115-115+H    fin    : WL&AA Si (saddle fin), WL&STI W (b) / air (a)
  -250 nm      body   : AA Si, STI SiO2;   substrate Si
Channels / noise: ocdvox.spectra (Rxx_0, Ryy_0, N/C/S 65 deg; sigma = 0.15 % R + 5e-4, 1.5e-3 NCS).
Run: .venv/bin/python co-verify/calc/optics_postmetal.py -> optics_postmetal.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from ocdvox import materials as mat, rcwa, spectra  # noqa: E402

NAMES = ("air", "Si", "SiO2", "Si3N4", "W", "TiN")
PX = PY = 28.0
NXY = 28
WL = np.linspace(250.0, 850.0, 31)


def masks():
    x = (np.arange(NXY) + 0.5) * PX / NXY - PX / 2
    y = (np.arange(NXY) + 0.5) * PY / NXY - PY / 2
    X, Y = np.meshgrid(x, y)           # (ny, nx)
    wl_ = np.abs(X) < 7.0              # WL trench 14 nm
    aa = np.abs(Y) < 6.0               # AA 12 nm
    return wl_, aa


def onehot(idx_map):
    f = np.zeros(idx_map.shape + (len(NAMES),))
    for m in range(len(NAMES)):
        f[..., m] = idx_map == m
    return f


def build(h_fin, metal, d_act=115.0, d_bot=250.0, cap=40.0):
    wlm, aa = masks()
    A, SI, OX, SIN = 0, 1, 2, 3
    MET = {"air": 0, "W": 4, "TiN": 5}[metal]
    capm = SIN if metal != "air" else A
    base = np.where(aa, SI, OX)
    l_cap = np.where(wlm, capm, base)
    l_gate = np.where(wlm, MET, base)
    l_fin = np.where(wlm & ~aa, MET, base)
    layers = [onehot(l_cap), onehot(l_gate), onehot(l_fin), onehot(base)]
    th = [cap, d_act - cap, h_fin, d_bot - d_act - h_fin]
    return np.stack(layers), np.array(th)


def spectrum(h_fin, metal, harm=(3, 3), fact="nv"):
    fl, th = build(h_fin, metal)
    em = np.stack([mat.eps(n, WL) for n in NAMES], axis=1)
    J = rcwa.reflect_zero_order_multi(WL, fl, th, em, 1.0, mat.eps("Si", WL), PX, PY,
                                      angles=((0.0, 0.0), (65.0, 0.0)), harmonics=harm,
                                      factorization=fact, symmetry=True)
    return spectra.jones_to_channels(J[0], J[1])


def jac(metal, harm, h0=27.0, dh=1.0):
    s0 = spectrum(h0, metal, harm)
    s1 = spectrum(h0 + dh, metal, harm)
    sig = spectra.noise_sigma(s0)
    J = (s1 - s0) / dh / sig
    return s0, J


out = {"cell": "Px=Py=28 nm, WL 14 nm, AA 12 nm, d_act 115, H_fin 27 nm, cap 40 nm, gate 75 nm above fin",
       "wl_nm": [250, 850, 31]}
t0 = time.process_time()
for harm in ((3, 3), (5, 5)):
    for metal in ("air", "W", "TiN"):
        s0, J = jac(metal, harm)
        ch = {c: dict(max_sigma_per_nm=round(float(np.abs(J[i]).max()), 2),
                      rms_sigma_per_nm=round(float(np.sqrt(np.mean(J[i] ** 2))), 3))
              for i, c in enumerate(spectra.CHANNELS)}
        # where (lambda) does the sensitivity live for the metal case
        lam_peak = float(WL[np.argmax(np.abs(J).max(axis=0))])
        out[f"{metal}_{harm[0]}{harm[1]}"] = dict(
            norm_sigma_per_nm=round(float(np.linalg.norm(J)), 2), per_channel=ch,
            lam_of_max_nm=lam_peak,
            Rxx_mean=round(float(s0[0].mean()), 4), Ryy_mean=round(float(s0[1].mean()), 4))
        print(harm, metal, "||J||", out[f"{metal}_{harm[0]}{harm[1]}"]["norm_sigma_per_nm"],
              {c: v["max_sigma_per_nm"] for c, v in ch.items()}, "peak at", lam_peak, flush=True)
out["cpu_s"] = round(time.process_time() - t0, 1)
for h in ("33", "55"):
    out[f"ratio_W_over_air_{h}"] = round(out[f"W_{h}"]["norm_sigma_per_nm"] / out[f"air_{h}"]["norm_sigma_per_nm"], 3)
    out[f"ratio_TiN_over_air_{h}"] = round(out[f"TiN_{h}"]["norm_sigma_per_nm"] / out[f"air_{h}"]["norm_sigma_per_nm"], 3)
print({k: v for k, v in out.items() if k.startswith("ratio")}, out["cpu_s"])
with open(os.path.join(HERE, "optics_postmetal.json"), "w") as f:
    json.dump(out, f, indent=1)
