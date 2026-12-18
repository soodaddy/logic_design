"""Dossier 'Bloch-mode slot attenuation' / VUV role: can 150-290 nm light reach the saddle-fin top at
D_act = 105-115 nm, at the bottom of a 12-16 nm wide WL slot in Si whose Re(eps) < 0?

1D slot (air gap w between two Si half-spaces), exact modal dispersion (Franta 2017 Si):
  TM (E across the slot, gap-plasmon-like, no cutoff): tanh(kd w/2) = -(eps_d km)/(eps_m kd)
  TE (E along the slot walls): tan-type even mode; for w << lambda it is cut off -> evanescent.
Intensity 1/e length L = 1/(2 Im beta); round-trip transmission to depth D: exp(-2D/L).
Note: in the real 2D cell half of the slot wall is SiO2 (STI), so this is the AA-wall limit.
Run: .venv/bin/python co-verify/calc/optics_slot.py -> optics_slot.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optics_common as oc  # noqa: E402


def kz(b, e, k0):
    k = np.sqrt(b * b - e * k0 * k0 + 0j)
    return k if k.real >= 0 else -k


def solve(f, b0):
    b = complex(b0)
    for _ in range(200):
        h = 1e-7 * (abs(b) + 1e-3)
        fb = f(b)
        d = (f(b + h) - fb) / h
        step = fb / d
        b -= step
        if abs(step) < 1e-13 * abs(b):
            break
    return b


def tm_mode(w, em, k0, ed=1.0):
    f = lambda b: np.tanh(kz(b, ed, k0) * w / 2) * em * kz(b, ed, k0) + ed * kz(b, em, k0)  # noqa: E731
    b0 = -2 * ed / (em * w)
    if b0.real < k0:
        b0 = complex(1.2 * k0, 0.1 * k0)
    return solve(f, b0)


def te_mode(w, em, k0, ed=1.0):
    # even TE: kd tanh(kd w/2) = -km   (fields E_y); search near cutoff-like evanescent branch
    f = lambda b: kz(b, ed, k0) * np.tanh(kz(b, ed, k0) * w / 2) + kz(b, em, k0)  # noqa: E731
    best = None
    for g in (0.2j, 0.5j, 1j, 0.3 + 0.3j, 0.05 + 0.2j):
        try:
            b = solve(f, k0 * g)
            if abs(f(b)) < 1e-8 and b.imag > 0 and (best is None or b.imag < best.imag):
                best = b
        except Exception:
            pass
    return best


out = {}
for lam in (150.0, 170.0, 190.0, 220.0, 250.0, 280.0, 400.0):
    em = complex((oc.nk_interp("Si_Franta-300K.yml", lam) ** 2)[0])
    k0 = 2 * np.pi / lam
    row = {"eps_Si": [round(em.real, 2), round(em.imag, 2)]}
    for w in (12.0, 14.0, 16.0):
        b = tm_mode(w, em, k0)
        L = 1 / (2 * b.imag)
        bt = te_mode(w, em, k0)
        Lt = 1 / (2 * bt.imag) if bt is not None else None
        row[f"w{w:g}"] = dict(TM_neff=[round(b.real / k0, 2), round(b.imag / k0, 3)], TM_Lint_nm=round(L, 1),
                              TM_roundtrip_115nm=float(f"{np.exp(-230 / L):.1e}"),
                              TE_Lint_nm=round(Lt, 1) if Lt else None,
                              TE_roundtrip_115nm=float(f"{np.exp(-230 / Lt):.1e}") if Lt else None)
    out[f"{lam:g}"] = row
    print(lam, json.dumps(row), flush=True)
with open(os.path.join(HERE, "optics_slot.json"), "w") as f:
    json.dump(out, f, indent=1)
