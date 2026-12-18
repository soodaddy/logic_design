"""OPT clue 5 + Q5 optics: EMT regime, same-fill-fraction shape identifiability, and the bias that
unmodelled native oxide / stress (piezo-optic) Si eps shifts project onto W_Si.

Part A  P/lambda and n_Si*P/lambda for P = 22/25/28 nm, 150-1700 nm (Franta 2017 Si).
Part B  2D RCWA (ocdvox.rcwa, NV, symmetry=True), 1b cell 25 x 25 nm, 30 nm tall Si posts on Si in
        air, four in-plane shapes of IDENTICAL area 144 nm^2 (fill 0.2304): square 12x12,
        rounded square (r = 3 nm, same area), circle, rectangle 9x16.  Difference in noise sigma,
        then least-squares re-fit with the square model (side, height free): residual and
        equivalent side bias -> how much of the shape detail survives beyond the EMT moments.
Part C  1D lamellar fin (P 28, W_Si 10.8, H_fin 27 Si/air over 100 nm AA Si 13 nm / SiO2), nv2
        (Li rule), Mx 12: Jacobians for W_Si, H_fin, native oxide t_ox (conformal, Si consumed
        0.44 t, oxide 2.27x the consumed Si), Si E-critical-point shift dE (stress, piezo-optic
        proxy: eps_fin(E) = eps_Si(E - dE)).  Unmodelled t_ox / dE -> (W_Si, H_fin) fit bias.
Channels/noise: ocdvox.spectra (Rxx_0, Ryy_0, N/C/S 65 deg).
Run: .venv/bin/python co-verify/calc/optics_emt_identifiability.py -> optics_emt_identifiability.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
import optics_common as oc  # noqa: E402
from ocdvox import materials as mat, rcwa, spectra  # noqa: E402

out = {}
t0 = time.process_time()
# ------------------------------------------------------------------ Part A
wl = np.array([150, 190, 250, 300, 357, 400, 500, 633, 800, 1000, 1700.])
nsi = oc.nk_interp("Si_Franta-300K.yml", wl).real
out["A_P_over_lambda"] = {f"P{P}": {f"{w:g}": [round(P / w, 4), round(nsi[i] * P / w, 3)]
                                    for i, w in enumerate(wl)} for P in (22, 25, 28)}
out["A_note"] = "[P/lambda, n_Si*P/lambda]; claim 'P/lambda < 0.07' holds only for lambda > P/0.07 = 357 nm (P=25)"

# ------------------------------------------------------------------ Part B
WLB = np.linspace(150.0, 850.0, 29)
EPSB = oc.nk_interp("Si_Franta-300K.yml", WLB) ** 2
EMB = np.stack([np.ones_like(EPSB), EPSB], axis=1)
PB, NG, SS = 25.0, 50, 6
u = (np.arange(NG * SS) + 0.5) * PB / (NG * SS) - PB / 2
UX, UY = np.meshgrid(u, u)


def shape_frac(kind, s=12.0):
    if kind == "square":
        m = (np.abs(UX) <= s / 2) & (np.abs(UY) <= s / 2)
    elif kind == "rect":
        m = (np.abs(UX) <= 4.5 * s / 12) & (np.abs(UY) <= 8.0 * s / 12)
    elif kind == "circle":
        m = UX ** 2 + UY ** 2 <= (s * 6.770 / 12) ** 2
    elif kind == "rounded":
        r = 3.0
        a = np.sqrt(144 + (4 - np.pi) * r ** 2) * s / 12
        ax, ay = np.abs(UX) - (a / 2 - r), np.abs(UY) - (a / 2 - r)
        m = (np.abs(UX) <= a / 2) & (np.abs(UY) <= a / 2) & ~((ax > 0) & (ay > 0) & (ax ** 2 + ay ** 2 > r ** 2))
    f_si = m.reshape(NG, SS, NG, SS).mean(axis=(1, 3))
    fr = np.stack([1 - f_si, f_si], -1)[None]
    return fr


def specB(kind, s=12.0, h=30.0, harm=(5, 5)):
    fl = shape_frac(kind, s)
    J = rcwa.reflect_zero_order_multi(WLB, fl, np.array([h]), EMB, 1.0, EPSB, PB, PB,
                                      angles=((0.0, 0.0), (65.0, 0.0)), harmonics=harm,
                                      factorization="nv", symmetry=True)
    return spectra.jones_to_channels(J[0], J[1])


def refit(dS, Js):
    """LSQ dS ~ Js @ a (noise-normalised). Returns a, max residual, rms residual."""
    A = np.stack([j.ravel() for j in Js], 1)
    a, *_ = np.linalg.lstsq(A, dS.ravel(), rcond=None)
    r = dS.ravel() - A @ a
    return a, float(np.abs(r).max()), float(np.sqrt(np.mean(r ** 2)))


B = {}
for harm in ((5, 5), (7, 7)):
    S0 = specB("square", harm=harm)
    sig = spectra.noise_sigma(S0)
    Js = (specB("square", s=12.2, harm=harm) - S0) / 0.2 / sig
    Jh = (specB("square", h=30.5, harm=harm) - S0) / 0.5 / sig
    rB = {"J_side_norm_sigma_per_nm": round(float(np.linalg.norm(Js)), 1)}
    for k in ("rounded", "circle", "rect"):
        dS = (specB(k, harm=harm) - S0) / sig
        a, rmax, rrms = refit(dS, [Js, Jh])
        rB[k] = dict(max_diff_sigma=round(float(np.abs(dS).max()), 2),
                     rms_diff_sigma=round(float(np.sqrt(np.mean(dS ** 2))), 3),
                     refit_side_bias_nm=round(float(a[0]), 3), refit_height_bias_nm=round(float(a[1]), 3),
                     refit_resid_max_sigma=round(rmax, 2), refit_resid_rms_sigma=round(rrms, 3))
    B[f"harm{harm[0]}{harm[1]}"] = rB
    print("B", harm, json.dumps(rB), flush=True)
out["B_same_fill_shapes_1b_P25"] = B

# ------------------------------------------------------------------ Part C
WLC = np.linspace(220.0, 850.0, 36)
EC = oc.HC / WLC
nS = oc.nk_interp("Si_Franta-300K.yml", WLC)
EPS_SI = nS ** 2
EPS_OX = mat.eps("SiO2", WLC)
PC, NXC, MXC = 28.0, 112, 12
xe = np.linspace(-PC / 2, PC / 2, NXC + 1)


def seg(w):
    lo, hi = np.maximum(xe[:-1], -w / 2), np.minimum(xe[1:], w / 2)
    return np.clip(hi - lo, 0, None) / (xe[1] - xe[0])


def eps_shift(dE):
    if dE == 0:
        return EPS_SI
    n2 = oc.nk_interp("Si_Franta-300K.yml", oc.HC / (EC - dE))
    return n2 ** 2


def specC(w=10.8, h=27.0, tox=0.0, dE=0.0):
    # materials: air, Si(fin, possibly stressed), SiO2, Si(bulk)
    em = np.stack([np.ones_like(EPS_SI), eps_shift(dE), EPS_OX, EPS_SI], 1)
    cons = 0.44 * tox
    w_core = w - 2 * cons
    w_out = w_core + 2 * tox
    layers, th = [], []
    if tox > 0:                                    # top oxide cap
        f = np.zeros((1, NXC, 4))
        o = seg(w_core)
        f[0, :, 2] = o
        f[0, :, 0] = 1 - o
        layers.append(f)
        th.append(tox)
    f = np.zeros((1, NXC, 4))
    c, o = seg(w_core), seg(w_out)
    f[0, :, 1] = c
    f[0, :, 2] = o - c
    f[0, :, 0] = 1 - o
    layers.append(f)
    th.append(h - cons)
    f = np.zeros((1, NXC, 4))
    a = seg(13.0)
    f[0, :, 3] = a
    f[0, :, 2] = 1 - a
    layers.append(f)
    th.append(100.0)
    J = rcwa.reflect_zero_order_multi(WLC, np.stack(layers), np.array(th), em, 1.0, EPS_SI, PC, 10.0,
                                      angles=((0.0, 0.0), (65.0, 0.0)), harmonics=(MXC, 0),
                                      factorization="nv2", symmetry=True)
    return spectra.jones_to_channels(J[0], J[1])


S0 = specC()
sig = spectra.noise_sigma(S0)
JW = (specC(w=10.9) - specC(w=10.7)) / 0.2 / sig
JH = (specC(h=27.5) - specC(h=26.5)) / 1.0 / sig
C = {"J_W_norm_sigma_per_nm": round(float(np.linalg.norm(JW)), 1),
     "J_H_norm_sigma_per_nm": round(float(np.linalg.norm(JH)), 1),
     "cos_JW_JH": round(float(JW.ravel() @ JH.ravel() / np.linalg.norm(JW) / np.linalg.norm(JH)), 3)}
for lbl, kw in (("native_ox_0.3nm", dict(tox=0.3)), ("native_ox_0.6nm", dict(tox=0.6)),
                ("stress_dE_10meV", dict(dE=-0.010)), ("stress_dE_30meV", dict(dE=-0.030))):
    dS = (specC(**kw) - S0) / sig
    a, rmax, rrms = refit(dS, [JW, JH])
    aw = float(JW.ravel() @ dS.ravel() / (JW.ravel() @ JW.ravel()))
    C[lbl] = dict(max_diff_sigma=round(float(np.abs(dS).max()), 2),
                  cos_with_JW=round(float(JW.ravel() @ dS.ravel() / np.linalg.norm(JW) / np.linalg.norm(dS)), 3),
                  W_bias_1param_nm=round(aw, 3),
                  W_bias_2param_nm=round(float(a[0]), 3), H_bias_2param_nm=round(float(a[1]), 3),
                  resid_max_sigma=round(rmax, 2), resid_rms_sigma=round(rrms, 3))
    print("C", lbl, C[lbl], flush=True)
out["C_hidden_effects_1D_fin"] = C
out["cpu_s"] = round(time.process_time() - t0, 1)
print("cpu", out["cpu_s"], C["J_W_norm_sigma_per_nm"], C["J_H_norm_sigma_per_nm"], C["cos_JW_JH"])
with open(os.path.join(HERE, "optics_emt_identifiability.json"), "w") as f:
    json.dump(out, f, indent=1)
