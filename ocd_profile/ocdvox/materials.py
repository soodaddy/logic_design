"""Optical constants (complex permittivity) of the demo materials.

Conventions (SPEC section 3): time dependence exp(-i*omega*t), complex refractive index
N = n + i*k with k >= 0, permittivity eps = N**2 (so Im(eps) >= 0 for absorbing media).

Sources
-------
Si (crystalline, 300 K)
    * 250-1450 nm (used: 250-910 nm): M. A. Green, "Self-consistent optical parameters of
      intrinsic silicon at 300 K including temperature coefficients",
      Sol. Energy Mater. Sol. Cells 92, 1305-1310 (2008), doi:10.1016/j.solmat.2008.06.009
      (10 nm table; k is band-to-band absorption).
    * < 250 nm (only 206-243 nm points, needed for the 240-250 nm margin):
      D. E. Aspnes and A. A. Studna, Phys. Rev. B 27, 985 (1983), doi:10.1103/PhysRevB.27.985.
    Both tables taken from the public-domain refractiveindex.info database
    (database/data/main/Si/nk/Green-2008.yml and Aspnes.yml).
    Interpolation: PCHIP (shape preserving, C1) on n and k separately versus photon energy
    E = 1239.84193/lambda_nm [eV]; no overshoot at the sharp E1 (3.4 eV) / E2 (4.3 eV) features.
    Representative points (Green 2008): 633 nm n=3.874 k=0.0161; E1 region 370 nm n=6.89 k=2.17;
    E2 peak ~285 nm k~5.3. (Aspnes & Studna 632.8 nm: n=3.882, k=0.019 - Green's k is
    slightly lower because it excludes free-carrier / surface effects.)
SiO2 (fused silica, 20 C)
    I. H. Malitson, J. Opt. Soc. Am. 55, 1205 (1965), 3-term Sellmeier, valid 0.21-3.71 um, k = 0.
Si3N4 (LPCVD-like stoichiometric nitride)
    H. R. Philipp, J. Electrochem. Soc. 120, 295 (1973), as fitted by T. Baak, Appl. Opt. 21,
    1069 (1982):  n^2 - 1 = 2.8939 lambda^2 / (lambda^2 - 0.13967^2)  (lambda in um),
    valid 0.207-1.24 um, k = 0 (absorption edge of Si3N4 is < ~250 nm; weak UV absorption
    neglected - documented simplification).  Philipp is used instead of Luke et al. 2015
    because Luke's fit is only valid above 310 nm.
air
    eps = 1.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

MATERIALS = ("air", "Si", "SiO2", "Si3N4")
HC_EV_NM = 1239.84193  # h*c in eV*nm

# --- Si table: (lambda_um, n, k) ------------------------------------------------------------
# Aspnes & Studna 1983 (only points below Green's first wavelength)
_SI_ASPNES_UV = np.array([
    [0.2066, 1.010, 2.909],
    [0.2101, 1.083, 2.982],
    [0.2138, 1.133, 3.045],
    [0.2175, 1.186, 3.120],
    [0.2214, 1.247, 3.206],
    [0.2254, 1.340, 3.302],
    [0.2296, 1.471, 3.366],
    [0.2339, 1.579, 3.353],
    [0.2384, 1.589, 3.354],
    [0.2431, 1.571, 3.429],
])
# Green 2008, 250-910 nm (10 nm step)
_SI_GREEN = np.array([
    [0.250, 1.6650, 3.6650], [0.260, 1.7570, 4.0840], [0.270, 2.0680, 4.6800],
    [0.280, 2.9590, 5.2870], [0.290, 4.3560, 5.2860], [0.300, 4.9760, 4.2340],
    [0.310, 5.1210, 3.5980], [0.320, 5.1120, 3.3030], [0.330, 5.1950, 3.1000],
    [0.340, 5.3010, 2.9770], [0.350, 5.4940, 2.9380], [0.360, 6.0260, 2.9660],
    [0.370, 6.8910, 2.1710], [0.380, 6.6160, 9.4600e-01], [0.390, 6.0390, 4.4500e-01],
    [0.400, 5.6130, 2.9600e-01], [0.410, 5.3300, 2.2700e-01], [0.420, 5.1190, 1.7600e-01],
    [0.430, 4.9490, 1.3800e-01], [0.440, 4.8120, 1.0700e-01], [0.450, 4.6910, 8.6302e-02],
    [0.460, 4.5870, 7.1381e-02], [0.470, 4.4970, 6.2086e-02], [0.480, 4.4190, 5.5004e-02],
    [0.490, 4.3500, 4.9131e-02], [0.500, 4.2940, 4.4165e-02], [0.510, 4.2410, 3.9367e-02],
    [0.520, 4.1930, 3.6415e-02], [0.530, 4.1510, 3.3108e-02], [0.540, 4.1120, 3.0295e-02],
    [0.550, 4.0770, 2.7968e-02], [0.560, 4.0450, 2.5758e-02], [0.570, 4.0150, 2.4131e-02],
    [0.580, 3.9880, 2.2524e-02], [0.590, 3.9630, 2.1081e-02], [0.600, 3.9400, 1.9934e-02],
    [0.610, 3.9180, 1.8446e-02], [0.620, 3.8980, 1.7367e-02], [0.630, 3.8790, 1.6444e-02],
    [0.640, 3.8610, 1.5432e-02], [0.650, 3.8440, 1.4431e-02], [0.660, 3.8280, 1.3498e-02],
    [0.670, 3.8130, 1.2743e-02], [0.680, 3.7980, 1.1905e-02], [0.690, 3.7840, 1.1201e-02],
    [0.700, 3.7720, 1.0528e-02], [0.710, 3.7590, 1.0057e-02], [0.720, 3.7480, 9.6257e-03],
    [0.730, 3.7370, 8.9461e-03], [0.740, 3.7270, 8.3620e-03], [0.750, 3.7170, 7.8185e-03],
    [0.760, 3.7080, 7.1970e-03], [0.770, 3.6990, 6.7402e-03], [0.780, 3.6910, 6.3933e-03],
    [0.790, 3.6830, 5.8340e-03], [0.800, 3.6750, 5.4113e-03], [0.810, 3.6680, 4.9955e-03],
    [0.820, 3.6610, 4.6134e-03], [0.830, 3.6540, 4.2734e-03], [0.840, 3.6470, 3.9439e-03],
    [0.850, 3.6410, 3.6120e-03], [0.860, 3.6350, 3.2781e-03], [0.870, 3.6300, 2.9839e-03],
    [0.880, 3.6240, 2.6821e-03], [0.890, 3.6190, 2.4293e-03], [0.900, 3.6140, 2.1701e-03],
    [0.910, 3.6090, 1.9625e-03],
])
_SI_TABLE = np.concatenate([_SI_ASPNES_UV, _SI_GREEN], axis=0)
_SI_WL_RANGE_NM = (_SI_TABLE[0, 0] * 1e3, _SI_TABLE[-1, 0] * 1e3)

# interpolators in photon energy (ascending energy)
_E_si = HC_EV_NM / (_SI_TABLE[::-1, 0] * 1e3)
_si_n = PchipInterpolator(_E_si, _SI_TABLE[::-1, 1], extrapolate=False)
_si_k = PchipInterpolator(_E_si, _SI_TABLE[::-1, 2], extrapolate=False)


def _as_wl(wl_nm):
    return np.atleast_1d(np.asarray(wl_nm, dtype=np.float64))


def nk_si(wl_nm):
    """Complex refractive index N = n + ik of crystalline Si (Green 2008 / Aspnes-Studna 1983)."""
    wl = _as_wl(wl_nm)
    if np.any(wl < _SI_WL_RANGE_NM[0] - 1e-9) or np.any(wl > _SI_WL_RANGE_NM[1] + 1e-9):
        raise ValueError(f"Si table covers {_SI_WL_RANGE_NM[0]:.1f}-{_SI_WL_RANGE_NM[1]:.1f} nm")
    E = HC_EV_NM / wl
    return _si_n(E) + 1j * _si_k(E)


def nk_sio2(wl_nm):
    """Malitson 1965 fused-silica Sellmeier (k = 0)."""
    l2 = (_as_wl(wl_nm) * 1e-3) ** 2
    n2 = (1.0 + 0.6961663 * l2 / (l2 - 0.0684043 ** 2)
          + 0.4079426 * l2 / (l2 - 0.1162414 ** 2)
          + 0.8974794 * l2 / (l2 - 9.896161 ** 2))
    return np.sqrt(n2) + 0j


def nk_si3n4(wl_nm):
    """Philipp 1973 Si3N4 (Baak 1982 single-term Sellmeier), k = 0."""
    l2 = (_as_wl(wl_nm) * 1e-3) ** 2
    n2 = 1.0 + 2.8939 * l2 / (l2 - 0.13967 ** 2)
    return np.sqrt(n2) + 0j


def nk(name, wl_nm):
    """Complex refractive index N = n + ik (k >= 0) of a named material."""
    if name == "air":
        return np.ones_like(_as_wl(wl_nm)) + 0j
    if name == "Si":
        return nk_si(wl_nm)
    if name == "SiO2":
        return nk_sio2(wl_nm)
    if name == "Si3N4":
        return nk_si3n4(wl_nm)
    raise KeyError(f"unknown material {name!r}; known: {MATERIALS}")


def eps(name, wl_nm):
    """Complex permittivity eps = N^2 (Im >= 0, exp(-i w t) convention). Shape (W,)."""
    return nk(name, wl_nm) ** 2


def eps_table(wl_nm, names=MATERIALS):
    """(W, n_mat) complex permittivity table, columns in the order of `names`."""
    return np.stack([eps(nm, wl_nm) for nm in names], axis=1)


def nk_table(wl_nm, names=MATERIALS):
    """(W, n_mat) complex refractive-index table."""
    return np.stack([nk(nm, wl_nm) for nm in names], axis=1)
