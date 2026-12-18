"""Measured-spectrum model of the DRAM BCAT WL-trench cell (SPEC v3.0 D1/D2, owner: OCD expert).

Same instrument as the contact hole and the GAA gate (SPEC D1): channels, wavelengths and the
instrument-noise model are imported unchanged from ocdvox.spectra:

    WAVELENGTHS = linspace(250, 850, 49) nm
    CHANNELS    = ("Rxx_0", "Ryy_0", "N_65", "C_65", "S_65")  -> spectrum array (5, W)
    Rxx_0 = |r_pp|^2, Ryy_0 = |r_ss|^2 at normal incidence, p == x (WL pitch direction, across the WL
    trenches), s == y (along the WL: AA / STI alternation).  N, C, S at theta = 65 deg, phi = 0 (plane of
    incidence x-z, across the WL trenches).
    noise: spectra.add_noise / noise_sigma / noise_cov (R: 0.15 % rel + 5e-4 white, 0.1 % + 0.05 %
    correlated gain; NCS: 1.5e-3 white, 8e-4 + 5e-4 correlated offset/tilt) - see spectra.py.

Structure -> RCWA layers
------------------------
    frac (NZ=50, NY=32, NX=32, 4)  materials dram_geometry.MATERIALS = (air, Si, SiO2, Si3N4)
      -> dram_voxel.optical_layers(frac, ref_eps) -> (frac_layers (L, NY, NX, 4), thick_nm (L,))  (~82-108 layers)
      -> rcwa.reflect_zero_order_multi(angles ((0,0), (65,0)), harmonics=HARMONICS, factorization FACTORIZATION ("nv2", SPEC D3),
                                       symmetry=SYMMETRY (x / y mirror-sector reduction, exact for the
                                       mirror-symmetric DRAM cell))
    cell PX 40 (x) x PY 32 (y) nm, superstrate air, substrate Si (semi-infinite below Z_BOT = -200 nm;
    the STI bottom is cut at the grid bottom - dram_geometry docstring / reports/dram_expert.md 8.3).

    ref_eps (voxel expert, reports/dram_voxel_expert.md): the optical-layer reference-column gate.
    Generator ("true") voxels: default (REF_EPS_TRUE = None -> dram_voxel default 0, exact and smooth).
    Predicted (ML) voxels: REF_EPS_PRED = 0.04 (default 0 would split noisy columns into ~700 layers).
    simulate_spectrum(frac, predicted=True) selects it; DB / measurement / library / regressions use the
    generator path.

    simulate_exact(params) uses dram_voxel.exact_layers(params) (parameter-defined exact layer split,
    ~174-307 layers: verification reference of the voxel -> optical-layer path, worst 1.40 sigma / 44).

HARMONICS / SYMMETRY are the single switches for the RCWA truncation (Mx along x = 40 nm, My along y =
32 nm); fixed by the manager from the optics expert's DRAM convergence table.  SPEC D3 (2026-12-17): factorization
"nv2", harmonics (2, 2), symmetry=True (~1.5 s/sample; reports/dram_optics_expert.md, verification_dram_round0.md).  The DB, the measurement, the ML closure, the classic library and the
regressions all read these constants (change ONLY here).

Public API (same as gaa_spectra)
--------------------------------
    WAVELENGTHS, CHANNELS, N_CH, ANGLE_SE, ANGLES, FACTORIZATION, HARMONICS, SYMMETRY, MATERIALS, PX, PY
    REF_EPS_TRUE, REF_EPS_PRED, layering(), voxel_module() (= dram_voxel())
    simulate_layers(frac_layers, thick_nm, harmonics=None) -> (5, W)
    simulate_spectrum(frac, harmonics=None, predicted=False, ref_eps=None) -> (5, W) float64   voxel path
    simulate_params(params, harmonics=None) -> (5, W)              voxelize -> simulate_spectrum
    simulate_exact(params, harmonics=None) -> (5, W)               exact_layers path (verification)
    jones_params(params, angles, harmonics=None) -> (n_angles, W, 2, 2)   (measurement-configuration CRB)
    add_noise, noise_sigma, noise_cov, noise_basis, jones_to_channels   (from ocdvox.spectra)
"""
from __future__ import annotations

import importlib

import numpy as np

from ocdvox import dram_geometry as D
from ocdvox import materials, rcwa, spectra

WAVELENGTHS = spectra.WAVELENGTHS
CHANNELS = spectra.CHANNELS
N_CH = spectra.N_CH
ANGLE_SE = spectra.ANGLE_SE
ANGLES = ((0.0, 0.0), (ANGLE_SE, 0.0))
FACTORIZATION = "nv2"   # SPEC D3 (매니저): 광학 보고 — 거울선 법선장 결함 수정판, 감도 cos 0.92–0.99
# RCWA truncation (Mx, My) and mirror-sector reduction.  Manager decision from the optics expert's DRAM
# convergence table; change ONLY here (DB, classic library and regressions read it).
HARMONICS = (2, 2)      # SPEC D3 (매니저): nv2 (2,2) 1.5 s, nv (3,2)보다 감도 방향·절대 오차 모두 우수
SYMMETRY = True
MATERIALS = D.MATERIALS
PX, PY = D.PX, D.PY
REF_EPS_TRUE = None     # generator voxels: dram_voxel.optical_layers default
REF_EPS_PRED = 0.04     # predicted (noisy) voxels: voxel expert's recommendation

add_noise = spectra.add_noise
noise_sigma = spectra.noise_sigma
noise_cov = spectra.noise_cov
noise_basis = spectra.noise_basis
jones_to_channels = spectra.jones_to_channels

_EPS_CACHE: dict = {}
_DV = None


def dram_voxel():
    """ocdvox.dram_voxel (imported lazily: the module is owned by the voxel expert)."""
    global _DV
    if _DV is None:
        _DV = importlib.import_module("ocdvox.dram_voxel")
    return _DV


voxel_module = dram_voxel   # structure-generic name (gaa_database / voxel_ocd_recipe)


def layering() -> str:
    """Identifier of the voxel -> optical-layer model (stored in the DB / classic library)."""
    sym = "+sym" if SYMMETRY else ""
    try:
        dv = dram_voxel()
    except ImportError:
        return "dram_voxel.optical_layers/unavailable" + sym
    mode = getattr(dv, "OPTICAL_LAYERS_MODE", getattr(dv, "VERSION", None))
    if mode is None:   # no explicit version: tag with the layer-model constants
        keys = ("TAU_EPS", "REF_EPS", "PLR_EPS", "CUT_TOL", "NSUB_TRENCH", "NSUB_ROUND")
        mode = ",".join(f"{k}={getattr(dv, k)}" for k in keys if hasattr(dv, k)) or "default"
    return "dram_voxel.optical_layers/" + str(mode) + sym


def _eps_tables(wl):
    key = (wl.size, float(wl[0]), float(wl[-1]))
    if key not in _EPS_CACHE:
        e = materials.eps_table(wl, names=MATERIALS)            # (W, 4)
        _EPS_CACHE[key] = (e, np.ones(wl.size, np.complex128), materials.eps("Si", wl))
    return _EPS_CACHE[key]


def _harm(harmonics):
    return tuple(int(h) for h in (HARMONICS if harmonics is None else harmonics))


def _rcwa(fl, th, angles, harmonics, wl, kw):
    fl = np.asarray(fl, np.float64)
    if fl.ndim != 4 or fl.shape[-1] != len(MATERIALS):
        raise ValueError(f"frac_layers must be (L, NY, NX, {len(MATERIALS)}), got {fl.shape}")
    wl = np.asarray(wl, np.float64)
    kw.setdefault("factorization", FACTORIZATION)
    kw.setdefault("symmetry", SYMMETRY)
    eps_mat, eps_sup, eps_sub = _eps_tables(wl)
    return rcwa.reflect_zero_order_multi(wl, fl, np.asarray(th, np.float64), eps_mat, eps_sup, eps_sub,
                                         PX, PY, angles=tuple(angles), harmonics=_harm(harmonics), **kw)


def simulate_jones_layers(frac_layers, thick_nm, harmonics=None, wl=WAVELENGTHS, **kw):
    """(J0, J65) zero-order Jones matrices (W, 2, 2) of an optical layer stack
    frac_layers (L, NY, NX, 4) top -> bottom, thick_nm (L,)."""
    J = _rcwa(frac_layers, thick_nm, ANGLES, harmonics, wl, kw)
    return J[0], J[1]


def _layers(frac, predicted=False, ref_eps=None):
    frac = np.asarray(frac, np.float64)
    if frac.ndim != 4 or frac.shape[-1] != len(MATERIALS):
        raise ValueError(f"frac must be (NZ, NY, NX, {len(MATERIALS)}), got {frac.shape}")
    if ref_eps is None:
        ref_eps = REF_EPS_PRED if predicted else REF_EPS_TRUE
    return dram_voxel().optical_layers(frac, ref_eps=ref_eps)


def jones_params(params, angles=ANGLES, harmonics=None, wl=WAVELENGTHS, **kw) -> np.ndarray:
    """Zero-order Jones matrices (n_angles, W, 2, 2) [[r_ss, r_sp], [r_ps, r_pp]] of voxelize(params) for arbitrary
    (theta, phi) incidences (voxel / optical_layers path; phi = 90 keeps both mirrors of this cell).  Used by the
    measurement-configuration CRB study (dram_recipe.config_jacobians)."""
    dv = dram_voxel()
    fl, th = _layers(dv.voxelize(np.asarray(params, np.float64)))
    return _rcwa(fl, th, angles, harmonics, wl, kw)


def simulate_layers(frac_layers, thick_nm, harmonics=None, wl=WAVELENGTHS, **kw) -> np.ndarray:
    """Noise-free spectrum (5, W) of an optical layer stack."""
    J0, J65 = simulate_jones_layers(frac_layers, thick_nm, harmonics=harmonics, wl=wl, **kw)
    return jones_to_channels(J0, J65)


def simulate_spectrum(frac, harmonics=None, wl=WAVELENGTHS, predicted: bool = False, ref_eps=None, **kw) -> np.ndarray:
    """Noise-free spectrum (5, W) float64 of a DRAM voxel structure frac (NZ, NY, NX, 4) through
    dram_voxel.optical_layers.  predicted=True: ML / noisy voxels (ref_eps = REF_EPS_PRED)."""
    fl, th = _layers(frac, predicted, ref_eps)
    return simulate_layers(fl, th, harmonics=harmonics, wl=wl, **kw)


def simulate_params(params, harmonics=None, wl=WAVELENGTHS, **kw) -> np.ndarray:
    """voxelize(params) -> simulate_spectrum (the DB / measurement / regression path)."""
    return simulate_spectrum(dram_voxel().voxelize(np.asarray(params, np.float64)), harmonics=harmonics, wl=wl, **kw)


def simulate_exact(params, harmonics=None, wl=WAVELENGTHS, **kw) -> np.ndarray:
    """Spectrum from the parameter-defined exact layer split dram_voxel.exact_layers(params)
    (verification reference of the voxel path)."""
    fl, th = dram_voxel().exact_layers(np.asarray(params, np.float64))
    return simulate_layers(fl, th, harmonics=harmonics, wl=wl, **kw)


def n_optical_layers(frac, predicted: bool = False) -> int:
    """Number of optical sub-layers of a voxel structure (cost indicator)."""
    return int(len(_layers(frac, predicted)[1]))
