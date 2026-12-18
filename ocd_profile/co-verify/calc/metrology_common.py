"""Shared helpers for the metrology co-verify calculations (MET findings).

DRAM BCAT Jacobian at NOMINAL is reconstructed exactly from results/dram/sensitivity.json
(sens_spectra = dS/dp x (range/10) / sigma_noise) -- verified to reproduce full13.crb_3sigma to 4 digits.
Nuisance (instrument-systematic) derivatives AOI / wavelength-calibration / cone (NA) are simulated with
ocdvox.dram_spectra (RCWA nv2, harmonics (2,2)) and cached in co-verify/calc/metrology_nuisance_cache.npz.
Read-only use of the project code; nothing outside co-verify/ is written.
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

CACHE = os.path.join(os.path.dirname(__file__), "metrology_nuisance_cache.npz")


def load_dram_jacobian():
    d = json.load(open(os.path.join(ROOT, "results/dram/sensitivity.json")))
    names = d["full13"]["param_names"]
    rng = np.array([d["param_range"][n] for n in names])
    S0 = np.array(d["nominal_spectrum"])
    sig = np.array(d["noise_sigma"])
    J = np.stack([np.array(d["sens_spectra"]["values"][n]) * sig / (rng[i] / 10.0) for i, n in enumerate(names)], -1)
    p0 = np.array(d["full13"]["params"])
    return dict(names=list(names), J=J, S0=S0, sig=sig, p0=p0, range=rng,
                crb_ref=np.array(d["full13"]["crb_3sigma"]))


def noise_cov(S0, level=1.0):
    from ocdvox import spectra
    return spectra.noise_cov(S0, level)


def nuisance_derivs(p0, recompute=False):
    """dS/dAOI [per deg], dS/dlambda_shift [per nm], d2S/dAOI2 [per deg^2] at 65 deg (normal-incidence channels
    are unaffected by the AOI terms). Cached."""
    if os.path.exists(CACHE) and not recompute:
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    from ocdvox import dram_spectra as ds
    from ocdvox.spectra import jones_to_channels
    t0 = time.time()
    wl = ds.WAVELENGTHS

    def spec(aoi=65.0, dl=0.0):
        J = ds.jones_params(p0, angles=((0.0, 0.0), (aoi, 0.0)), wl=wl + dl)
        return jones_to_channels(J[0], J[1])

    s0 = spec()
    h = 0.1
    sp, sm = spec(65.0 + h), spec(65.0 - h)
    dA = (sp - sm) / (2 * h)
    H = 1.0
    sP, sM = spec(65.0 + H), spec(65.0 - H)
    d2A = (sP + sM - 2 * s0) / H ** 2
    dl = 0.25
    lp, lm = spec(dl=dl), spec(dl=-dl)
    dL = (lp - lm) / (2 * dl)
    out = dict(s0=s0, dAOI=dA, d2AOI=d2A, dLam=dL, time_s=np.array(time.time() - t0))
    np.savez(CACHE, **out)
    return out


def crb(Jf, C, prior_prec=None):
    Ci = np.linalg.inv(C)
    F = Jf.T @ Ci @ Jf
    if prior_prec is not None:
        F = F + np.diag(prior_prec)
    cov = np.linalg.inv(F)
    sd = np.sqrt(np.diag(cov))
    return F, cov, sd, cov / np.outer(sd, sd)


def dump(path, obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv, ensure_ascii=False)
