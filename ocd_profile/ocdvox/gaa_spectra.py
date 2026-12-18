"""Measured-spectrum model of the GAA nanosheet gate (SPEC v2.0 G1/G3/G4, owner: OCD expert).

Same instrument as the contact-hole demo (SPEC 4, G1): the channels, wavelengths and the
instrument-noise model are imported unchanged from ocdvox.spectra:

    WAVELENGTHS = linspace(250, 850, 49) nm
    CHANNELS    = ("Rxx_0", "Ryy_0", "N_65", "C_65", "S_65")  -> spectrum array (5, W)
    Rxx_0 = |r_pp|^2, Ryy_0 = |r_ss|^2 at normal incidence, p == x (CPP / gate-pitch direction),
    s == y (sheet-stack pitch direction).  N, C, S at theta = 65 deg, phi = 0 (plane of incidence
    = x-z, i.e. across the gate lines).
    noise: spectra.add_noise / noise_sigma / noise_cov (R: 0.15 % rel + 5e-4 white, 0.1 % + 0.05 %
    correlated gain; NCS: 1.5e-3 white, 8e-4 + 5e-4 correlated offset/tilt) - see spectra.py.

Structure -> RCWA layers (G4)
-----------------------------
    frac (NZ=48, NY=32, NX=32, 5)  materials gaa_geometry.MATERIALS = (air, Si, SiO2, Si3N4, SiGe)
      -> gaa_voxel.optical_layers(frac) -> (frac_layers (L, NY, NX, 5), thick_nm (L,))
      -> rcwa.reflect_zero_order_multi(angles ((0,0), (65,0)), harmonics=HARMONICS, factorization "nv",
                                       symmetry=SYMMETRY (v2.2: mirror-sector reduction, exact ~2e-14))
    superstrate air, substrate Si (semi-infinite below Z_BOT = -20 nm; STI is cut at the grid bottom).
    simulate_exact(params) uses gaa_voxel.exact_layers(params) instead (parameter-defined exact
    interface split, the verification reference of the voxel -> optical-layer path).

HARMONICS is the single switch for the RCWA truncation (Mx along x = CPP 48 nm, My along y = 64 nm);
it is fixed by the manager from the optics expert's GAA convergence table.  The DB, the
measurement, the ML closure, the classic library and the regressions all use the default.

Public API
----------
    WAVELENGTHS, CHANNELS, N_CH, ANGLE_SE, FACTORIZATION, HARMONICS, MATERIALS, LAYERING
    simulate_layers(frac_layers, thick_nm, harmonics=None) -> (5, W)
    simulate_spectrum(frac, harmonics=None) -> (5, W) float64     voxel path (optical_layers)
    simulate_params(params, harmonics=None) -> (5, W)              voxelize -> simulate_spectrum
    simulate_exact(params, harmonics=None) -> (5, W)               exact_layers path (verification)
    add_noise, noise_sigma, noise_cov, noise_basis, jones_to_channels   (from ocdvox.spectra)
"""
from __future__ import annotations

import importlib

import numpy as np

from ocdvox import gaa_geometry as G
from ocdvox import materials, rcwa, spectra

WAVELENGTHS = spectra.WAVELENGTHS
CHANNELS = spectra.CHANNELS
N_CH = spectra.N_CH
ANGLE_SE = spectra.ANGLE_SE
ANGLES = ((0.0, 0.0), (ANGLE_SE, 0.0))
FACTORIZATION = "nv"
# RCWA truncation (Mx, My).  Manager decision from the optics expert's GAA convergence table;
# change ONLY here (DB, classic library and regressions read it).
HARMONICS = (3, 2)
# SPEC v2.2: mirror-symmetry sector reduction in rcwa (exact to ~2e-14 in J for mirror-symmetric voxel maps,
# which all GAA structures are). Default for DB / measurement / library / regression.
SYMMETRY = True
MATERIALS = G.MATERIALS

add_noise = spectra.add_noise
noise_sigma = spectra.noise_sigma
noise_cov = spectra.noise_cov
noise_basis = spectra.noise_basis
jones_to_channels = spectra.jones_to_channels

_EPS_CACHE: dict = {}
_GV = None


def gaa_voxel():
    """ocdvox.gaa_voxel (imported lazily: the module is owned by the voxel expert)."""
    global _GV
    if _GV is None:
        _GV = importlib.import_module("ocdvox.gaa_voxel")
    return _GV


voxel_module = gaa_voxel   # structure-generic name (gaa_database / voxel_ocd_recipe)


def layering() -> str:
    """Identifier of the voxel -> optical-layer model (stored in the DB / classic library)."""
    sym = "+sym" if SYMMETRY else ""
    try:
        gv = gaa_voxel()
    except ImportError:
        return "gaa_voxel.optical_layers/unavailable" + sym
    mode = getattr(gv, "OPTICAL_LAYERS_MODE", getattr(gv, "VERSION", None))
    if mode is None:   # no explicit version: tag with the layer-model constants
        mode = ",".join(f"{k}={getattr(gv, k)}" for k in ("TAU_EPS", "BETA_EPS", "T_DROP") if hasattr(gv, k)) or "default"
    return "gaa_voxel.optical_layers/" + str(mode) + sym


def _eps_tables(wl):
    key = (wl.size, float(wl[0]), float(wl[-1]))
    if key not in _EPS_CACHE:
        e = materials.eps_table(wl, names=MATERIALS)            # (W, 5)
        _EPS_CACHE[key] = (e, np.ones(wl.size, np.complex128), materials.eps("Si", wl))
    return _EPS_CACHE[key]


def _harm(harmonics):
    return tuple(int(h) for h in (HARMONICS if harmonics is None else harmonics))


def simulate_jones_layers(frac_layers, thick_nm, harmonics=None, wl=WAVELENGTHS, **kw):
    """(J0, J65) zero-order Jones matrices (W, 2, 2) of an optical layer stack
    frac_layers (L, NY, NX, 5) top -> bottom, thick_nm (L,)."""
    fl = np.asarray(frac_layers, np.float64)
    if fl.ndim != 4 or fl.shape[-1] != len(MATERIALS):
        raise ValueError(f"frac_layers must be (L, NY, NX, {len(MATERIALS)}), got {fl.shape}")
    wl = np.asarray(wl, np.float64)
    kw.setdefault("factorization", FACTORIZATION)
    kw.setdefault("symmetry", SYMMETRY)
    eps_mat, eps_sup, eps_sub = _eps_tables(wl)
    J = rcwa.reflect_zero_order_multi(wl, fl, np.asarray(thick_nm, np.float64), eps_mat, eps_sup, eps_sub,
                                      G.PX, G.PY, angles=ANGLES, harmonics=_harm(harmonics), **kw)
    return J[0], J[1]


def jones_params(params, angles=ANGLES, harmonics=None, wl=WAVELENGTHS, **kw) -> np.ndarray:
    """Zero-order Jones matrices (n_angles, W, 2, 2) [[r_ss, r_sp], [r_ps, r_pp]] of voxelize(params) for arbitrary
    (theta, phi) incidences (voxel / optical_layers path; symmetry used where the mirror is kept, e.g. phi = 90
    keeps the x mirror).  Used by the measurement-configuration CRB study (gaa_recipe.config_jacobians)."""
    gv = gaa_voxel()
    fl, th = gv.optical_layers(gv.voxelize(np.asarray(params, np.float64)))
    kw.setdefault("factorization", FACTORIZATION)
    kw.setdefault("symmetry", SYMMETRY)
    wl = np.asarray(wl, np.float64)
    eps_mat, eps_sup, eps_sub = _eps_tables(wl)
    return rcwa.reflect_zero_order_multi(wl, np.asarray(fl, np.float64), np.asarray(th, np.float64), eps_mat, eps_sup,
                                         eps_sub, G.PX, G.PY, angles=tuple(angles), harmonics=_harm(harmonics), **kw)


def simulate_layers(frac_layers, thick_nm, harmonics=None, wl=WAVELENGTHS, **kw) -> np.ndarray:
    """Noise-free spectrum (5, W) of an optical layer stack."""
    J0, J65 = simulate_jones_layers(frac_layers, thick_nm, harmonics=harmonics, wl=wl, **kw)
    return jones_to_channels(J0, J65)


def simulate_spectrum(frac, harmonics=None, wl=WAVELENGTHS, **kw) -> np.ndarray:
    """Noise-free spectrum (5, W) float64 of a GAA voxel structure frac (NZ, NY, NX, 5)
    through gaa_voxel.optical_layers (G4)."""
    frac = np.asarray(frac, np.float64)
    if frac.ndim != 4 or frac.shape[-1] != len(MATERIALS):
        raise ValueError(f"frac must be (NZ, NY, NX, {len(MATERIALS)}), got {frac.shape}")
    fl, th = gaa_voxel().optical_layers(frac)
    return simulate_layers(fl, th, harmonics=harmonics, wl=wl, **kw)


def simulate_params(params, harmonics=None, wl=WAVELENGTHS, **kw) -> np.ndarray:
    """voxelize(params) -> simulate_spectrum (the DB / measurement / regression path)."""
    return simulate_spectrum(gaa_voxel().voxelize(np.asarray(params, np.float64)), harmonics=harmonics, wl=wl, **kw)


def simulate_exact(params, harmonics=None, wl=WAVELENGTHS, **kw) -> np.ndarray:
    """Spectrum from the parameter-defined exact layer split gaa_voxel.exact_layers(params)
    (verification reference of the voxel path)."""
    fl, th = gaa_voxel().exact_layers(np.asarray(params, np.float64))
    return simulate_layers(fl, th, harmonics=harmonics, wl=wl, **kw)


def n_optical_layers(frac) -> int:
    """Number of optical sub-layers of a voxel structure (cost indicator)."""
    return int(len(gaa_voxel().optical_layers(np.asarray(frac, np.float64))[1]))
