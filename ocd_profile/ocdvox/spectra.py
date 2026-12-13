"""Measured-spectrum model of the Voxel-OCD demo (SPEC section 4).

Channels (binding, SPEC 4)
--------------------------
    WAVELENGTHS = linspace(250, 850, 49) nm
    CHANNELS    = ("Rxx_0", "Ryy_0", "N_65", "C_65", "S_65")  -> spectrum array (5, W)

* Rxx_0 = |r_pp|^2, Ryy_0 = |r_ss|^2 at normal incidence (theta = 0, phi = 0, where
  p == x and s == y polarisation, SPEC 3) - a polarised normal-incidence reflectometer.
* theta = 65 deg, phi = 0 (plane of incidence = x-z plane): rho = r_pp / r_ss =
  tan(Psi) e^{i Delta};  N = cos 2Psi, C = sin 2Psi cos Delta, S = sin 2Psi sin Delta
  (standard rotating-compensator ellipsometer NCS; the off-diagonal Jones terms are zero
  by mirror symmetry of the structure about the plane of incidence).

Structure -> RCWA layers
------------------------
SPEC v1.3/v1.4 (verifier F2): the voxel slices are split into optical sub-layers by
voxel.optical_layers(frac) (two-phase column model, default mode "material"; ~26-34 layers):
a film interface inside a 5 nm slice is placed at its voxel-defined height instead of being
linearly eps-mixed over the slice (that mixing caused up to ~50 sigma errors for p-pol).
Superstrate air, substrate Si (the semi-infinite Si below Z_BOT = -10 nm).  Uniform top (air) and bottom
(Si) slices are dropped automatically by ocdvox.rcwa (identical to super/substrate).  Both
incidences share the angle-independent preprocessing (rcwa.reflect_zero_order_multi, angles
((0,0),(65,0))).  SPEC v1.2: factorization="nv" (normal-vector method) is passed explicitly,
harmonics (2,2).

Instrument-noise model (add_noise, noise_cov)
---------------------------------------------
Modelled on production OCD tools (polarised normal-incidence reflectometer + spectroscopic
rotating-compensator ellipsometer), in "1 sigma per measurement" terms, level = 1:

  Reflectance channels (Rxx_0, Ryy_0)
    * white (detector shot/read noise, per wavelength, independent):
          sigma_w = REL_R * R + ABS_R,        REL_R = 0.15 %,  ABS_R = 5e-4
      Typical spectroscopic reflectometers quote 0.1-0.3 % relative repeatability of the
      calibrated reflectance; the absolute floor (5e-4) represents dark / stray-light residuals
      that dominate at low R (UV, anti-reflection dips).
    * wavelength-correlated multiplicative gain error (lamp drift / reference-wafer
      calibration between sample and reference measurements), common to both polarisations:
          R -> R (1 + g0 + g1 x),  x = (lambda - 550)/300 in [-1, 1],
          g0 ~ N(0, GAIN0 = 0.1 %), g1 ~ N(0, GAIN1 = 0.05 %)
  Ellipsometric channels (N, C, S at 65 deg)
    * white: sigma = ABS_NCS = 1.5e-3 per channel (RCE precision is typically 1e-3 - 2e-3
      in N, C, S over the UV-NIR with a few-second acquisition)
    * wavelength-correlated offset/tilt per channel (residual polariser/compensator azimuth
      and retardance calibration, small angle-of-incidence error):
          c0 + c1 x,   c0 ~ N(0, CORR0 = 8e-4), c1 ~ N(0, CORR1 = 5e-4)
  Total per-point sigma ~ 0.2 % R + 5e-4 (R) and ~1.7e-3 - 1.8e-3 (NCS), i.e. the SPEC 4 nominal
  "R relative 0.2 % + 0.0005, NCS 0.002".  The correlated components are low-rank (2 per R
  channel pair, 2 per NCS channel) and are included exactly in noise_cov (used for chi2 /
  CRB whitening in ocdvox.recipe).  `level` scales every component (level = 0 -> no noise).

Public API
----------
    WAVELENGTHS, CHANNELS, ANGLE_SE
    simulate_spectrum(frac, harmonics=(2,2)) -> (5, W) float64
    simulate_params(params, harmonics=(2,2)) -> (5, W)
    add_noise(spec, rng, level=1.0) -> (5, W) or (B, 5, W)
    noise_sigma(spec, level=1.0) -> per-point total std, same shape as spec
    noise_cov(spec, level=1.0) -> (5W, 5W) full covariance (white + correlated low-rank)
"""
from __future__ import annotations

import numpy as np

from ocdvox import materials, rcwa, voxel

WAVELENGTHS = np.linspace(250.0, 850.0, 49)
CHANNELS = ("Rxx_0", "Ryy_0", "N_65", "C_65", "S_65")
N_CH = len(CHANNELS)
ANGLE_SE = 65.0
FACTORIZATION = "nv"   # SPEC v1.2: normal-vector Fourier factorisation (Laurent does not converge here)
HARMONICS = (2, 2)
# SPEC v1.3/v1.4 (F2): voxel slices -> optical sub-layers with voxel.optical_layers (two-phase column
# model, mode "material"), instead of one linearly eps-mixed 5 nm layer per slice
LAYERING = "optical_layers/" + str(getattr(voxel, "OPTICAL_LAYERS_MODE", "material"))

# ---- noise-model constants (1 sigma, level = 1)
REL_R = 1.5e-3     # white relative reflectance noise
ABS_R = 5.0e-4     # white absolute reflectance floor
GAIN0 = 1.0e-3     # correlated multiplicative gain offset (common to Rxx, Ryy)
GAIN1 = 5.0e-4     # correlated multiplicative gain tilt across the band
ABS_NCS = 1.5e-3   # white N, C, S noise
CORR0 = 8.0e-4     # correlated N/C/S offset (per channel)
CORR1 = 5.0e-4     # correlated N/C/S tilt (per channel)

_EPS_CACHE: dict = {}


def _eps_tables(wl):
    key = (wl.size, float(wl[0]), float(wl[-1]))
    if key not in _EPS_CACHE:
        e = materials.eps_table(wl, voxel.MATERIALS)            # (W, 4)
        _EPS_CACHE[key] = (e, np.ones(wl.size, np.complex128), materials.eps("Si", wl))
    return _EPS_CACHE[key]


def _xnorm(wl=WAVELENGTHS):
    wl = np.asarray(wl, np.float64)
    return (wl - 0.5 * (wl[0] + wl[-1])) / (0.5 * (wl[-1] - wl[0]))


def jones_to_channels(J0, J65) -> np.ndarray:
    """J0, J65: (W,2,2) Jones matrices [[r_ss, r_sp],[r_ps, r_pp]] -> (5, W) channels."""
    rxx = np.abs(J0[:, 1, 1]) ** 2
    ryy = np.abs(J0[:, 0, 0]) ** 2
    rho = J65[:, 1, 1] / J65[:, 0, 0]
    a = np.abs(rho) ** 2
    N = (1.0 - a) / (1.0 + a)
    C = 2.0 * rho.real / (1.0 + a)
    S = 2.0 * rho.imag / (1.0 + a)
    return np.stack([rxx, ryy, N, C, S]).astype(np.float64)


def simulate_jones(frac, harmonics=(2, 2), wl=WAVELENGTHS, **kw):
    """(J0, J65) zero-order Jones matrices (W,2,2) for a voxel structure frac (NZ,NY,NX,4)."""
    frac = np.asarray(frac, dtype=np.float64)
    if frac.ndim != 4 or frac.shape[-1] != len(voxel.MATERIALS):
        raise ValueError(f"frac must be (NZ,NY,NX,4), got {frac.shape}")
    wl = np.asarray(wl, np.float64)
    kw.setdefault("factorization", FACTORIZATION)
    eps_mat, eps_sup, eps_sub = _eps_tables(wl)
    frac_layers, thick = voxel.optical_layers(frac)
    args = (wl, frac_layers, thick, eps_mat, eps_sup, eps_sub, voxel.PX, voxel.PY)
    multi = getattr(rcwa, "reflect_zero_order_multi", None)
    if multi is not None:
        J = multi(*args, angles=((0.0, 0.0), (ANGLE_SE, 0.0)), harmonics=harmonics, **kw)
        return J[0], J[1]
    J0 = rcwa.reflect_zero_order(*args, 0.0, 0.0, harmonics=harmonics, **kw)
    J65 = rcwa.reflect_zero_order(*args, ANGLE_SE, 0.0, harmonics=harmonics, **kw)
    return J0, J65


def simulate_spectrum(frac, harmonics=(2, 2), **kw) -> np.ndarray:
    """Noise-free spectrum (5, W) float64 of a voxel structure frac (NZ, NY, NX, 4)."""
    J0, J65 = simulate_jones(frac, harmonics=harmonics, **kw)
    return jones_to_channels(J0, J65)


def simulate_params(params, harmonics=(2, 2), **kw) -> np.ndarray:
    """voxelize(params) -> simulate_spectrum. (5, W) float64."""
    return simulate_spectrum(voxel.voxelize(np.asarray(params, np.float64)), harmonics=harmonics, **kw)


# --------------------------------------------------------------------------- noise model
def _white_sigma(spec, level=1.0):
    spec = np.asarray(spec, np.float64)
    sig = np.empty_like(spec)
    sig[..., :2, :] = REL_R * np.abs(spec[..., :2, :]) + ABS_R
    sig[..., 2:, :] = ABS_NCS
    return level * sig


def noise_basis(spec, level=1.0) -> np.ndarray:
    """Correlated (low-rank) noise basis G (..., 5, W, K): noise = sum_k G[..., k] xi_k, xi~N(0,1).
    K = 2 (R gain, common to Rxx/Ryy) + 3*2 (N, C, S offset/tilt) = 8."""
    spec = np.asarray(spec, np.float64)
    x = _xnorm(np.linspace(WAVELENGTHS[0], WAVELENGTHS[-1], spec.shape[-1]))
    G = np.zeros(spec.shape + (8,))
    R = spec[..., :2, :]
    G[..., :2, :, 0] = R * GAIN0
    G[..., :2, :, 1] = R * GAIN1 * x
    for j, c in enumerate((2, 3, 4)):
        G[..., c, :, 2 + 2 * j] = CORR0
        G[..., c, :, 3 + 2 * j] = CORR1 * x
    return level * G


def noise_sigma(spec, level=1.0) -> np.ndarray:
    """Per-point total 1-sigma (white + correlated), same shape as spec."""
    w = _white_sigma(spec, level)
    G = noise_basis(spec, level)
    return np.sqrt(w ** 2 + (G ** 2).sum(-1))


def noise_cov(spec, level=1.0) -> np.ndarray:
    """Full covariance (5W, 5W) of the noise for one spectrum (5, W) (flattened channel-major)."""
    spec = np.asarray(spec, np.float64)
    if spec.ndim != 2:
        raise ValueError("noise_cov expects a single (5, W) spectrum")
    w = _white_sigma(spec, level).ravel()
    G = noise_basis(spec, level).reshape(-1, 8)
    return np.diag(w ** 2) + G @ G.T


def add_noise(spec, rng: np.random.Generator, level: float = 1.0) -> np.ndarray:
    """Add instrument noise to (5, W) or (B, 5, W) spectra (see module docstring).
    Returns float64 array of the same shape; level scales all components (0 = no noise)."""
    spec = np.asarray(spec, np.float64)
    if spec.ndim not in (2, 3) or spec.shape[-2] != N_CH:
        raise ValueError(f"spec must be (5,W) or (B,5,W), got {spec.shape}")
    if level == 0:
        return spec.copy()
    white = _white_sigma(spec, level) * rng.standard_normal(spec.shape)
    G = noise_basis(spec, level)
    xi = rng.standard_normal(spec.shape[:-2] + (8,))
    corr = np.einsum("...cwk,...k->...cw", G, xi)
    return spec + white + corr
