"""Shared helpers for the optics co-verify scripts (ocd-optics-expert, 2026-12-19).

Data files in co-verify/calc/optics_data/ (public domain, downloaded 2026-12-19):
  * refractiveindex.info database (CC0), github.com/polyanskiy/refractiveindex.info-database,
    database/data/main/<mat>/nk/<file>.yml:
      Si_Franta-300K.yml  D. Franta et al., Appl. Surf. Sci. 421, 405 (2017)  (float-zone c-Si,
                          300 K, wide-range KK-consistent model, covers VUV-IR)
      Si_Aspnes.yml       Aspnes & Studna, PRB 27, 985 (1983) (206-826 nm)
      Si_Green-2008.yml   Green, SEMSC 92, 1305 (2008) (250-1450 nm)
      W_Weaver.yml        Weaver, Olson, Lynch, PRB 12, 1293 (1975) (crystalline W)
      W_Werner.yml        Werner et al., JPCRD 38, 1013 (2009) (REELS)
      TiN_Pfluger.yml     Pflueger & Fink, PRB 30, 1155 (1984) / Palik II (bulk-like TiN, EELS)
      TiN_Beliaev-ALD.yml Beliaev et al., ACS AOM 2, 88 (2023) (ALD TiN, annealed)
  * CXRO / Henke atomic scattering factors (henke.lbl.gov/optical_constants/sf/si.nff, o.nff):
      B. L. Henke, E. M. Gullikson, J. C. Davis, At. Data Nucl. Data Tables 54, 181 (1993),
      CXRO update.  Atomic (no chemical shift / near-edge fine structure).
"""
from __future__ import annotations

import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "optics_data")
HC = 1239.84193  # eV nm


def load_yml_nk(fname):
    """Return (wl_nm, n, k) arrays from a refractiveindex.info tabulated nk yml file."""
    rows = []
    started = False
    with open(os.path.join(DATA, fname)) as f:
        for line in f:
            s = line.strip()
            if s.startswith("data:"):
                started = True
                continue
            if started:
                parts = s.split()
                if len(parts) == 3:
                    try:
                        rows.append([float(p) for p in parts])
                    except ValueError:
                        break
                elif s.startswith("-") or s.startswith("SPECS") or s.startswith("CONDITIONS"):
                    break
    a = np.array(rows)
    o = np.argsort(a[:, 0])
    a = a[o]
    return a[:, 0] * 1e3, a[:, 1], a[:, 2]


def nk_interp(fname, wl_nm):
    wl, n, k = load_yml_nk(fname)
    wl_nm = np.atleast_1d(np.asarray(wl_nm, float))
    E, En = HC / wl_nm, HC / wl[::-1]
    nn = np.interp(E, En, n[::-1], left=np.nan, right=np.nan)
    kk = np.interp(E, En, k[::-1], left=np.nan, right=np.nan)
    return nn + 1j * kk


def load_nff(el):
    a = np.loadtxt(os.path.join(DATA, f"{el}.nff"), skiprows=1)
    return a[:, 0], a[:, 1], a[:, 2]


NA = 6.02214076e23
R_E = 2.8179403262e-13  # cm


def delta_beta(E_eV, comp, rho_gcc):
    """Henke: n = 1 - delta + i beta = 1 - r_e lambda^2/(2 pi) sum_j n_j (f1 - i f2)
    (exp(-iwt): absorbing -> +i beta).  comp = {'si':1,'o':2}; rho in g/cm3."""
    mass = {"si": 28.0855, "o": 15.999}
    M = sum(mass[e] * c for e, c in comp.items())
    nmol = rho_gcc / M * NA  # molecules / cm3
    lam_cm = HC / E_eV * 1e-7
    f1s = 0.0
    f2s = 0.0
    for e, c in comp.items():
        Ee, f1, f2 = load_nff(e)
        ok = f1 > -9000
        f1s = f1s + c * np.interp(E_eV, Ee[ok], f1[ok])
        f2s = f2s + c * np.interp(E_eV, Ee, f2)
    pref = R_E * lam_cm ** 2 / (2 * np.pi) * nmol
    return pref * f1s, pref * f2s


def electron_density(rho_gcc, comp):
    Z = {"si": 14, "o": 8}
    mass = {"si": 28.0855, "o": 15.999}
    M = sum(mass[e] * c for e, c in comp.items())
    Zt = sum(Z[e] * c for e, c in comp.items())
    return rho_gcc / M * NA * Zt * 1e-24  # e / A^3
