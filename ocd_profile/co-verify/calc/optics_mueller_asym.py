"""OPT clue 6: are the Mueller off-diagonal blocks (M13, M14, M23, M24, M31, M32, M41, M42) a
"background-free" channel for the 26.6 deg saddle?  They vanish iff r_sp = r_ps = 0, i.e. iff the
structure is mirror-symmetric about the plane of incidence.  ANY asymmetry (pattern rotation,
sidewall asymmetry, layer-to-layer shift/overlay) feeds the same channel.

Toy DRAM-like cell (ocdvox.rcwa, NV, symmetry=False, (3,3), 1 nm voxels):
  Px = 28 (x, across WL), Py = 28 (y, across AA), WL trench 14 nm at x-centre,
  L1 0-60 nm   WL trench air; outside AA Si / STI SiO2
  L2 60-87 nm  saddle level: WL&AA Si fin, WL&STI air pocket; outside Si/SiO2
  L3 87-200 nm AA Si / STI SiO2;  substrate Si
Perturbations (each ~1 nm or ~2 deg):
  swa   : right WL wall of L1 moved +1 nm at the bottom half (sidewall-angle asymmetry, x)
  ovl   : L1 trench shifted +1 nm in x relative to L2/L3 (WL-to-saddle/AA overlay, x)
  rot   : AA centre-line rotated by 2 deg (y_c = tan(2 deg) x) in all layers (in-plane tilt)
  pkt   : saddle pocket depth +2 nm on the +y side only (fin asymmetry, y)
Incidence 65 deg at phi = 90 (plane yz: mirror x -> -x), phi = 0 and phi = 26.6.
Output: off-diagonal Mueller signatures, their pairwise cosines (identifiability within the channel),
and the symmetric-baseline off-diagonal level at phi = 26.6 deg (geometric background).
Run: .venv/bin/python co-verify/calc/optics_mueller_asym.py -> optics_mueller_asym.json
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from ocdvox import materials as mat, rcwa  # noqa: E402

NAMES = ("air", "Si", "SiO2")
P = 28.0
NG = 28
WL = np.linspace(250.0, 850.0, 25)
HARM = (3, 3)
xc = (np.arange(NG) + 0.5) * P / NG - P / 2
X, Y = np.meshgrid(xc, xc)


def frac_from(mask_air, mask_si):
    f = np.zeros(X.shape + (3,))
    f[..., 0] = mask_air
    f[..., 1] = mask_si * (1 - mask_air)
    f[..., 2] = 1 - f[..., 0] - f[..., 1]
    return f


def soft_band(u, lo, hi):
    """area fraction of [lo, hi] inside each 1 nm voxel centred at u (exact for 1D)."""
    h = P / NG
    return np.clip(np.minimum(u + h / 2, hi) - np.maximum(u - h / 2, lo), 0, h) / h


def build(kind=None):
    tilt = np.tan(np.radians(2.0)) if kind == "rot" else 0.0
    aa = soft_band(Y - tilt * X, -6.0, 6.0)
    sh = 1.0 if kind == "ovl" else 0.0
    wl_top = soft_band(X - sh, -7.0, 7.0)
    wl_bot_half = soft_band(X - sh, -7.0, 8.0 if kind == "swa" else 7.0)
    wl_fin = soft_band(X, -7.0, 7.0)
    L1a = frac_from(wl_top, aa)                   # 0-30
    L1b = frac_from(wl_bot_half, aa)              # 30-60
    pocket = wl_fin * (1 - aa)
    L2 = frac_from(pocket, aa)                    # 60-87 saddle level
    layers = [L1a, L1b, L2]
    th = [30.0, 30.0, 27.0]
    if kind == "pkt":                             # extra 2 nm pocket on +y side only
        pk = wl_fin * (1 - aa) * (Y > 0)
        layers.append(frac_from(pk, aa))
        th.append(2.0)
        layers.append(frac_from(np.zeros_like(X), aa))
        th.append(111.0)
    else:
        layers.append(frac_from(np.zeros_like(X), aa))
        th.append(113.0)
    return np.stack(layers), np.array(th)


A = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1j, -1j, 0]])
Ainv = np.linalg.inv(A)


def mueller(J):
    """J (W,2,2) [[r_ss, r_sp],[r_ps, r_pp]] -> normalised Mueller (W,4,4) in the (p, s) basis."""
    Jp = np.stack([np.stack([J[:, 1, 1], J[:, 1, 0]], -1), np.stack([J[:, 0, 1], J[:, 0, 0]], -1)], -2)
    K = np.einsum("wij,wkl->wikjl", Jp, Jp.conj()).reshape(-1, 4, 4)
    M = np.real(A @ K @ Ainv)
    return M / M[:, :1, :1]


OFF = [(0, 2), (0, 3), (1, 2), (1, 3), (2, 0), (2, 1), (3, 0), (3, 1)]
LBL = ["M13", "M14", "M23", "M24", "M31", "M32", "M41", "M42"]


def offdiag(kind, phi):
    fl, th = build(kind)
    em = np.stack([mat.eps(n, WL) for n in NAMES], axis=1)
    J = rcwa.reflect_zero_order(WL, fl, th, em, 1.0, mat.eps("Si", WL), P, P, 65.0, phi,
                                harmonics=HARM, factorization="nv", symmetry=False)
    M = mueller(J)
    return np.stack([M[:, i, j] for i, j in OFF])   # (8, W)


t0 = time.process_time()
res = {}
kinds = [None, "swa", "ovl", "rot", "pkt"]
for phi in (90.0, 0.0, 26.6):
    sig = {}
    for k in kinds:
        sig[str(k)] = offdiag(k, phi)
    base = sig["None"]
    r = {"baseline_max_abs_offdiag": float(f"{np.abs(base).max():.2e}")}
    vecs = {}
    for k in kinds[1:]:
        d = sig[k] - base
        vecs[k] = d.ravel()
        r[f"{k}_max_abs_delta_offdiag"] = float(f"{np.abs(d).max():.2e}")
    cos = {}
    ks = kinds[1:]
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = vecs[ks[i]], vecs[ks[j]]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            cos[f"{ks[i]}~{ks[j]}"] = round(float(a @ b / (na * nb)), 3) if na > 1e-12 and nb > 1e-12 else None
    r["pairwise_cos_of_offdiag_signatures"] = cos
    res[f"phi_{phi:g}"] = r
    print(phi, json.dumps(r), flush=True)
res["cpu_s"] = round(time.process_time() - t0, 1)
res["note"] = ("|cos| near 1 => two different asymmetry causes give the same off-diagonal signature "
               "(not separable from this channel without a model of every asymmetry). Thresholds: "
               "MMSE repeatability ~1e-3 (dossier floor 5e-4).")
with open(os.path.join(HERE, "optics_mueller_asym.json"), "w") as f:
    json.dump(res, f, indent=1)
print("cpu", res["cpu_s"])
