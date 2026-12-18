"""OPT clue 7a: RCWA z-staircase on a tapered wall (the proposal criticises voxel staircasing but
uses 5-10 nm slices on the 'straight' WL walls).

1a WL trench (air) in Si, pitch 28 nm, CD_top 16.5, CD_bot 12.2, depth 115 nm (SWA 88.93 deg),
pseudo-1D (ny = 1, My = 0), lateral area-exact partial voxels (nx = 112, 0.25 nm), nv2 (= Li's
inverse rule for lamellar layers), Mx = 12.  The trench width of each slice is taken at the slice
mid-depth (standard RCWA staircase).  Reference = 1 nm slices (115 layers).
Metrics (ocdvox.spectra channels and noise sigma; Si: Franta 2017 150-850 nm):
  * max |S_Ns - S_ref| / sigma
  * d S / d(SWA) by central FD (CD_bot +-0.2 nm at fixed CD_top) : cos and |J| error vs reference
  * d S / d(CD_bot): same
Run: .venv/bin/python co-verify/calc/optics_slicing.py -> optics_slicing.json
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
from ocdvox import rcwa, spectra  # noqa: E402

P, NX, MX = 28.0, 112, 12
D = 115.0
WL = np.linspace(150.0, 850.0, 36)
EPS_SI = oc.nk_interp("Si_Franta-300K.yml", WL) ** 2
EM = np.stack([np.ones_like(EPS_SI), EPS_SI], axis=1)   # air, Si
xe = np.linspace(-P / 2, P / 2, NX + 1)


def col_frac(w):
    lo, hi = np.maximum(xe[:-1], -w / 2), np.minimum(xe[1:], w / 2)
    a = np.clip(hi - lo, 0, None) / (xe[1] - xe[0])
    f = np.zeros((1, NX, 2))
    f[0, :, 0] = a
    f[0, :, 1] = 1 - a
    return f


def layers(ns, cd_top=16.5, cd_bot=12.2):
    z = (np.arange(ns) + 0.5) / ns
    w = cd_top + (cd_bot - cd_top) * z
    return np.stack([col_frac(x) for x in w]), np.full(ns, D / ns)


def spec(ns, mx=None, **kw):
    fl, th = layers(ns, **kw)
    J = rcwa.reflect_zero_order_multi(WL, fl, th, EM, 1.0, EPS_SI, P, 10.0,
                                      angles=((0.0, 0.0), (65.0, 0.0)), harmonics=(mx or MX, 0),
                                      factorization="nv2", symmetry=True)
    return spectra.jones_to_channels(J[0], J[1])


t0 = time.process_time()
NS = [1, 2, 4, 8, 12, 23, 46, 115]
ref = spec(115)
sig = spectra.noise_sigma(ref)
hcd = 0.2


def swa(cd_top, cd_bot):
    return np.degrees(np.arctan2(D, (cd_top - cd_bot) / 2))


J_ref = (spec(115, cd_bot=12.2 + hcd) - spec(115, cd_bot=12.2 - hcd)) / (2 * hcd) / sig
dSWA = swa(16.5, 12.2 + hcd) - swa(16.5, 12.2 - hcd)
res = {"structure": "1a WL trench air/Si, P28, CDtop16.5, CDbot12.2, D115, SWA %.2f deg" % swa(16.5, 12.2),
       "dSWA_per_FD_step_deg": round(dSWA, 4), "rows": []}
for ns in NS:
    s = spec(ns)
    J = (spec(ns, cd_bot=12.2 + hcd) - spec(ns, cd_bot=12.2 - hcd)) / (2 * hcd) / sig
    err = np.abs(s - ref) / sig
    cosv = float(J.ravel() @ J_ref.ravel() / np.linalg.norm(J) / np.linalg.norm(J_ref))
    nerr = float(np.linalg.norm(J) / np.linalg.norm(J_ref) - 1)
    # equivalent CD_bot bias that the staircase error projects onto (least squares, 1 parameter)
    bias_nm = float((J_ref.ravel() @ ((s - ref) / sig).ravel()) / (J_ref.ravel() @ J_ref.ravel()))
    row = dict(n_slices=ns, slice_nm=round(D / ns, 2), max_err_sigma=round(float(err.max()), 2),
               max_err_sigma_lam_ge_250=round(float(err[:, WL >= 250].max()), 2),
               cos_dS_dCDbot=round(cosv, 5), norm_err_pct=round(100 * nerr, 2),
               equiv_CDbot_bias_nm=round(bias_nm, 3))
    res["rows"].append(row)
    print(row, flush=True)
res["J_ref_norm_sigma_per_nm_CDbot"] = round(float(np.linalg.norm(J_ref)), 2)
# Mx convergence check of the reference itself (115 slices, Mx 12 vs 16 with nx 112 limit 27)
ref20 = spec(115, mx=15)
res["ref_Mx12_vs_Mx15_max_sigma"] = round(float((np.abs(ref20 - ref) / sig).max()), 2)
res["cpu_s"] = round(time.process_time() - t0, 1)
print("Mx12 vs Mx15", res["ref_Mx12_vs_Mx15_max_sigma"], "cpu", res["cpu_s"])
with open(os.path.join(HERE, "optics_slicing.json"), "w") as f:
    json.dump(res, f, indent=1)
