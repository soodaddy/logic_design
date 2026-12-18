"""H_fin certified recipe for the DRAM BCAT WL trench (SPEC v3.2 D4, owner: OCD metrology expert).

Goal: get the saddle-fin height H_fin (= STI trench depth - Si trench depth, parameter `h_fin`, index 9) from the
OCD spectrum *with a certificate*, or say "not certifiable" and give an interval instead of a silently wrong number.

Nothing of the regression engine is re-implemented: the fits are gaa_recipe.refine bound to the DRAM ops
(dram_recipe.refine); the extended measurement (65 deg, phi = 90 N/C/S) is added by WRAPPING the ops module
(`ops_for("ext")`: the same dram_recipe module whose _sim returns 8 channels), the classic baseline is
dram_recipe.ClassicLibrary.fit, the ML start is dram_ml + dram_recipe.project_to_params.

Measurement configurations
--------------------------
    base : Rxx_0, Ryy_0, N/C/S at 65 deg phi = 0                         (5, W)  - spectra.CHANNELS
    ext  : base + N/C/S at 65 deg phi = 90 (plane of incidence along WL) (8, W)
    Forward model = dram_spectra.jones_params at angles ((0,0), (aoi,0), (aoi,90)) (same as
    dram_recipe.config_jacobians / _jones_task), channels via spectra.jones_to_channels.
    Noise: base = spectra.add_noise / noise_cov; phi = 90 N/C/S = the SAME NCS model (white 1.5e-3 + per-channel
    correlated offset / tilt), independent of phi = 0 (exactly as gaa_recipe.config_crb).  The phi = 90 noise is
    drawn with spectra.add_noise on a pseudo 5-channel array (only its N/C/S rows are used).

    Packing for the engine: refine() whitens with recipe.Whitener(meas) = spectra.noise_cov(meas).  For an (8, W)
    array noise_cov gives channels 5-7 white sigma ABS_NCS but no correlated part, so the phi = 90 rows are
    stored TRANSFORMED: y = ABS_NCS * L90^-1 vec(ncs90) (L90 = Cholesky of the constant NCS covariance block).
    The engine's division by ABS_NCS then yields L90^-1 vec(ncs90 residual) = the exact whitened residual.
    chi2 (mean over 8W points) is therefore exact; chi2_diag / gof_r2 of ext fits refer to transformed rows.

Models
------
    full13   : all 13 generator parameters, Gaussian range prior (mu = mid-range, sigma = range / sqrt 12)
    full13a  : full13 + the angle of incidence as a NUISANCE parameter (14-vector, index IA = 13), prior
               N(AOI_NOMINAL = 65.0, AOI_PRIOR_SIGMA = 0.05 deg), fit bounds +- 0.5 deg, FD step 0.02 deg.
               Both oblique incidences (phi = 0 and phi = 90) share the AOI.  Recipe v2 = full13a / ext ("M4").
               Reason: with the AOI fixed, an AOI calibration error of 0.03-0.07 deg biases ext h_fin by
               -2.86 nm/deg while 78 % of its spectral signature is absorbed by the 13 parameters, so chi2 stays
               below the gate and a WRONG value is certified (verifier defect H1; P = 0.16 at 0.04 deg).  With the
               AOI free the data determine it to 0.006 deg (ext) / 0.015 deg (base) and the h_fin bias vanishes
               (-0.04 nm/deg); 3 sigma(h_fin) grows 0.159 -> 0.168 nm (ext), 0.434 -> 0.434 nm (base).
    full13a2 : full13 + TWO AOI nuisances (phi = 0 incidence, phi = 90 incidence; 15-vector, ext only).  Needed when
               the AOI error differs between the two azimuths (local wafer tilt + wafer rotation): the shared-AOI
               model then still certifies wrong values (linear P up to 0.09 at 0.07 deg); split model <= 0.003,
               3 sigma(h_fin) 0.173 nm (scripts/hfin_04_aoi.py split_aoi; direct RCWA runs B1-B4 in aoi2.json: 4/4
               certified + covered, while full13a was biased +-0.11 nm and chi2-refused).  Recommended default.
    classic9 : dram_recipe.CLASSIC_FREE (bow = rnd = dcd_sti = 0, bow_pos NOMINAL), no prior (= M1 / S2)

Recipe (pipeline(); a generator driven by run_pipelines() - serial, or with a multiprocessing pool)
------------------------------------------------------------------------------------------------
    1. multi-start LM (one fit per start: ML projection, classic result), keep the minimum objective
       objective = sum of squared whitened data residuals (N * chi2) + prior term over the model parameters
    2. central-FD Jacobian at the solution (all configuration channels, one Jones solve per point)
       -> Fisher F, CRB 3 sigma (no prior), posterior / prior variance ratio of h_fin
    3. H_fin profile likelihood: h_fin fixed on a grid, the other model parameters re-optimised (incl. the AOI
       for full13a)
         local grid: h_hat + sigma_crb * LOCAL_GRID (default -3.5 -2 -1 1 2 3.5), warm start on the linear
                     valley p_hat + v (h - h_hat), v = -F_oo^-1 F_oh (posterior F) - mode "lm" (refine, max_nfev
                     small) or "gn" (frozen-Jacobian Gauss-Newton with step halving)
         wide grid : WIDE_GRID (15 ... 45 nm), candidates = linear valley / the other starts with h replaced,
                     best candidate then the same re-optimisation (default "gn" = linearised, recorded)
    4. certify(): (1) chi2_red <= chi2 99 % quantile / dof (dof = N - n_free, 14 for full13a),  (2) profile
       closed at Delta chi2 = 9 on both sides, locally monotone, every wide point outside the 3 sigma interval
       has Delta chi2 > 9, no point below the minimum,  (3) posterior / prior variance ratio < 0.1 (kept, but
       NON-BINDING for h_fin: fires only for post_sd > 2.74 nm; observed 1e-5 - 3e-4),  (4) >= min_starts
       gate-passing starts agree within the 1 sigma half width (recipe v2: min_starts = 2; with one start the
       criterion is untestable -> refusal, or a "single start" flag when min_starts = 1),  (5) full13a only:
       |AOI_hat - 65.0| <= AOI_SPEC = 0.15 deg (the AOI-calibration precondition, checked from the data).
       Output {certified, reasons, hfin, ci68, ci997, interval, interval_valid, crb3, ratio, chi2, aoi, ...};
       when not certified hfin_reported = None.  interval_valid = False when (1) fails: the interval was
       computed under a rejected model and is not a confidence interval (do not display it as an H_fin range).
    5. polish (stage 5, part of the recipe since v2): if refused and chi2_red <= POLISH_CHI2_FACTOR x gate,
       continue the LM from every start's end point (max_nfev POLISH_NFEV) and repeat 2-4 once.  The output
       keeps the stage-4 certificate as `first_pass` so first-pass and final rates can both be reported.

Scope of a certificate: the value is right (inside ci997 with the nominal 99.7 %) only within the model -
geometry family, optical constants, instrument model incl. the AOI within AOI_SPEC.  Systematic errors that are
neither modelled nor visible in chi2 (other instrument calibrations, n/k, out-of-family shapes) are not covered.

API
---
    angles(aoi), simulate(p, aoi, harmonics, config) -> {"base", "ncs90"}, add_noise(spec, rng), measure(p, seed, aoi)
    pack(spec, config) / unpack(arr, config), ops_for(config, model), n_points(config), chi2_gate(config, n_free)
    has_aoi(model), model_params(p, model) (13 <-> 14 vector), geom(p) (first 13), polish_eligible(cert)
    fit(meas, config, model, p0, max_nfev) ; profile_point(...) ; whitened_jacobian(...) ; certify(...)
    pipeline(meas, config, model, starts, opts) (generator) ; run_pipelines({key: gen}, pool, log) -> {key: result}
    Task(fn_name, kwargs) - picklable task description, executed by run_task in the workers
    hfin_metric(p) (voxel-based H_fin, SPEC D1), profiles(p) (CD(z) AA / STI rows, 1 nm), shape_hfin(frac)

CLI (one example structure end-to-end):
    .venv/bin/python -m ocdvox.hfin_recipe --hfin 28 --config ext --workers 6 [--profile-mode gn] [--aoi-meas 65.04] [--fixed-aoi]
"""
from __future__ import annotations

import os

if __name__ == "__main__":
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_k, "1")

import time  # noqa: E402
import traceback  # noqa: E402
import types  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402

import numpy as np  # noqa: E402

from ocdvox import dram_geometry as G  # noqa: E402
from ocdvox import dram_recipe as R  # noqa: E402
from ocdvox import dram_spectra as gs  # noqa: E402
from ocdvox import spectra as sp  # noqa: E402
from ocdvox.recipe import Whitener, gof  # noqa: E402

H = G.P_IDX["h_fin"]                     # 9
W = gs.WAVELENGTHS.size
ANGLE = gs.ANGLE_SE
CONFIGS = ("base", "ext")
N_CH = {"base": 5, "ext": 8}
MODELS = ("full13", "classic9")
LOCAL_GRID = (-3.5, -2.0, -1.0, 1.0, 2.0, 3.5)      # x sigma_crb around h_hat
WIDE_GRID = (15.0, 22.5, 30.0, 37.5, 45.0)            # nm (generator range 15-45)
MIN_LOCAL_STEP = 0.03                                 # nm: floor of sigma_crb used for the local grid
GATE_Q = 0.99
RATIO_MAX = 0.1                                       # criterion 3 - NON-BINDING for h_fin (see certify())
MONO_TOL = 0.5                                        # Delta chi2 tolerance of the local monotonicity check
# ---- AOI nuisance parameter (model "full13a" = 13 generator parameters + AOI, index IA = 13)
IA = R.NP                                             # 13: index of the AOI in the 14-vector
AOI_NOMINAL = float(ANGLE)                            # deg: tool AOI (prior mean, fixed-AOI model value)
AOI_PRIOR_SIGMA = 0.05                                # deg 1 sigma: tool AOI calibration (reports/hfin_metrology.md 7)
AOI_FIT_HALF = 0.5                                    # deg: fit bounds AOI_NOMINAL +- 0.5
AOI_STEP = 0.02                                       # deg: finite-difference step of the AOI column
AOI_SPEC = 0.15                                       # deg: criterion 5 - |AOI_hat - AOI_NOMINAL| <= 3 sigma_prior
POLISH_NFEV = 3                                       # stage 5 (polish) LM max_nfev
POLISH_CHI2_FACTOR = 1.5                              # stage 5 only for chi2_red <= factor x gate


# =============================================================================== forward model / noise
def angles(aoi: float = ANGLE, config: str = "ext"):
    a = ((0.0, 0.0), (float(aoi), 0.0))
    return a + ((float(aoi), 90.0),) if config == "ext" else a


def channels_from_jones(J) -> dict:
    """Jones (n_angles, W, 2, 2) at angles(aoi, config) -> {"base": (5, W), "ncs90": (3, W) or None}."""
    J = np.asarray(J)
    out = dict(base=sp.jones_to_channels(J[0], J[1]), ncs90=None)
    if J.shape[0] > 2:
        out["ncs90"] = sp.jones_to_channels(J[2], J[2])[2:]
    return out


def simulate(p, aoi: float = ANGLE, harmonics=None, config: str = "ext") -> dict:
    """Noise-free channels of voxelize(p) (dram voxel / optical_layers path, as the DB)."""
    return channels_from_jones(gs.jones_params(np.asarray(p, np.float64), angles=angles(aoi, config),
                                               harmonics=harmonics))


def add_noise(spec: dict, rng: np.random.Generator, level: float = 1.0) -> dict:
    """Instrument noise (spectra.add_noise model).  base first, then phi = 90 N/C/S (independent draw of the
    same NCS model) - the base part of an ext measurement equals the base measurement with the same rng."""
    out = dict(base=sp.add_noise(spec["base"], rng, level), ncs90=None)
    if spec.get("ncs90") is not None:
        pseudo = np.concatenate([spec["base"][:2], spec["ncs90"]], 0)
        out["ncs90"] = sp.add_noise(pseudo, rng, level)[2:]
    return out


def measure(p, seed, aoi: float = ANGLE, harmonics=None, jones=None) -> dict:
    """Simulated measurement of structure p: {"true": spec, "meas": spec, "aoi", "seed"}.
    seed: int or sequence (np.random.default_rng(seed)).  jones: precomputed Jones at angles(aoi)."""
    J = gs.jones_params(np.asarray(p, np.float64), angles=angles(aoi), harmonics=harmonics) if jones is None else jones
    true = channels_from_jones(J)
    return dict(true=true, meas=add_noise(true, np.random.default_rng(seed)), aoi=float(aoi),
                seed=list(np.atleast_1d(seed).tolist()))


_T = {}


def _t90():
    """(T, T^-1): y = T vec(ncs90) makes the engine's white NCS weighting exact (module docstring)."""
    if not _T:
        C = sp.noise_cov(np.zeros((5, W)), 1.0)[2 * W:, 2 * W:]
        L = np.linalg.cholesky(C)
        _T["T"] = sp.ABS_NCS * np.linalg.inv(L)
        _T["Ti"] = L / sp.ABS_NCS
    return _T["T"], _T["Ti"]


def pack(spec: dict, config: str) -> np.ndarray:
    if config == "base":
        return np.asarray(spec["base"], np.float64)
    T, _ = _t90()
    y = (T @ np.asarray(spec["ncs90"], np.float64).ravel()).reshape(3, W)
    return np.concatenate([np.asarray(spec["base"], np.float64), y], 0)


def unpack(arr, config: str) -> dict:
    arr = np.asarray(arr, np.float64)
    if config == "base":
        return dict(base=arr[:5], ncs90=None)
    _, Ti = _t90()
    return dict(base=arr[:5], ncs90=(Ti @ arr[5:8].ravel()).reshape(3, W))


def n_points(config: str) -> int:
    return N_CH[config] * W


class _ExtOps(types.ModuleType):
    """dram_recipe with an 8-channel forward model (base + transformed phi = 90 N/C/S); everything else
    (bounds, steps, feasibility, prior) is delegated to dram_recipe."""

    def __init__(self, aoi: float = ANGLE):
        super().__init__(f"{__name__}.ext_ops")
        self.aoi = float(aoi)

    def __getattr__(self, k):
        return getattr(R, k)

    def _sim(self, p, harmonics=None):
        return pack(simulate(p, self.aoi, R._harm(harmonics), "ext"), "ext")


class _AoiOps(types.ModuleType):
    """dram_recipe with the AOI as a 14th (nuisance) parameter: p14 = (13 generator parameters, AOI deg).
    Geometry hooks (feasible, ...) act on p14[:13]; _sim simulates the configuration's channels at AOI = p14[13]
    (both oblique incidences - phi = 0 and phi = 90 - use the same AOI: one goniometer / one focusing optic)."""

    def __init__(self, config: str, n_aoi: int = 1):
        super().__init__(f"{__name__}.aoi_ops_{config}_{n_aoi}")
        if n_aoi == 2 and config != "ext":
            raise ValueError("two AOI nuisances (phi = 0 / phi = 90) need the ext configuration")
        self.config, self.n_aoi = config, n_aoi
        self.NP = R.NP + n_aoi
        self.PARAM_NAMES = tuple(R.PARAM_NAMES) + (("aoi",) if n_aoi == 1 else ("aoi_phi0", "aoi_phi90"))
        rep = lambda a, v: np.append(a, [v] * n_aoi)  # noqa: E731
        self.LO = rep(R.LO, AOI_NOMINAL - AOI_FIT_HALF)
        self.HI = rep(R.HI, AOI_NOMINAL + AOI_FIT_HALF)
        self.RANGE = self.HI - self.LO
        self.FIT_LO = rep(R.FIT_LO, AOI_NOMINAL - AOI_FIT_HALF)
        self.FIT_HI = rep(R.FIT_HI, AOI_NOMINAL + AOI_FIT_HALF)
        self.NOMINAL = rep(R.NOMINAL, AOI_NOMINAL)
        self.DEFAULT_STEPS = rep(R.DEFAULT_STEPS, AOI_STEP)

    def __getattr__(self, k):
        return getattr(R, k)

    def feasible(self, p):
        return R.feasible(np.asarray(p, np.float64)[:R.NP])

    def _sim(self, p, harmonics=None):
        p = np.asarray(p, np.float64)
        if self.n_aoi == 2:
            J = gs.jones_params(p[:R.NP], angles=aoi_angles(p, "ext"), harmonics=R._harm(harmonics))
            return pack(channels_from_jones(J), "ext")
        return pack(simulate(p[:R.NP], float(p[IA]), R._harm(harmonics), self.config), self.config)


def aoi_angles(p, config: str):
    """Incidence angles of a 14-vector (shared AOI) or 15-vector (AOI at phi = 0, AOI at phi = 90)."""
    p = np.asarray(p, np.float64)
    a0 = float(p[IA])
    a90 = float(p[IA + 1]) if p.size > IA + 1 else a0
    return ((0.0, 0.0), (a0, 0.0), (a90, 90.0)) if config == "ext" else ((0.0, 0.0), (a0, 0.0))


_OPS = {}
N_AOI = {"full13a": 1, "full13a2": 2}


def has_aoi(model: str) -> bool:
    return model in N_AOI


def ops_for(config: str, model: str = "full13"):
    """Engine ops module: dram_recipe (base), 8-channel wrapper (ext); with the AOI nuisance (model 'full13a')
    the 14-parameter wrapper of the configuration."""
    if has_aoi(model):
        k = f"aoi_{config}_{N_AOI[model]}"
        if k not in _OPS:
            _OPS[k] = _AoiOps(config, N_AOI[model])
        return _OPS[k]
    if config == "base":
        return R
    if "ext" not in _OPS:
        _OPS["ext"] = _ExtOps()
    return _OPS["ext"]


def geom_ops(model: str):
    """Configuration-independent ops for bounds / steps / feasibility / repair of the model's parameter vector
    (the AOI wrappers differ between configurations only in _sim; ext admits both AOI models)."""
    return ops_for("ext", model) if has_aoi(model) else R


def n_model(model: str) -> int:
    return R.NP + N_AOI.get(model, 0)


def model_params(p, model: str, aoi: float = AOI_NOMINAL) -> np.ndarray:
    """Parameter vector of the model: 13 -> 14 / 15 (append the AOI(s)) for full13a / full13a2, -> 13 otherwise.
    A 14-vector given to full13a2 duplicates its AOI."""
    p = np.asarray(p, np.float64)
    n = n_model(model)
    if p.size == n:
        return p.copy()
    if has_aoi(model):
        a = float(p[IA]) if p.size > IA else aoi
        return np.append(p[:R.NP], [a] * (n - R.NP))
    return p[:R.NP].copy()


def geom(p) -> np.ndarray:
    """The 13 generator parameters of a 13- or 14-vector."""
    return np.asarray(p, np.float64)[:R.NP]


def sim_packed(p, config: str, harmonics=None, model: str = "full13") -> np.ndarray:
    return ops_for(config, model)._sim(np.asarray(p, np.float64), harmonics)


def chi2_gate(config: str, n_free: int, q: float = GATE_Q) -> float:
    """Upper q quantile of chi2_red = chi2_sum / (N - n_free) for a correct model."""
    from scipy.stats import chi2
    dof = n_points(config) - n_free
    return float(chi2.ppf(q, dof) / dof)


# =============================================================================== models / objective
def model_free(model: str) -> list:
    if has_aoi(model):
        return list(range(n_model(model)))
    return list(range(R.NP)) if model == "full13" else list(R.CLASSIC_FREE)


def model_prior(model: str):
    """full13: generator range prior; full13a: + AOI ~ N(AOI_NOMINAL, AOI_PRIOR_SIGMA); classic9: none."""
    if has_aoi(model):
        mu, sd = R.range_prior()
        k = N_AOI[model]
        return np.append(mu, [AOI_NOMINAL] * k), np.append(sd, [AOI_PRIOR_SIGMA] * k)
    return R.range_prior() if model == "full13" else (None, None)


def prior_term(p, model: str) -> float:
    mu, sd = model_prior(model)
    if mu is None:
        return 0.0
    idx = model_free(model)
    p = np.asarray(p, np.float64)
    return float(np.sum(((p[idx] - mu[idx]) / sd[idx]) ** 2))


def objective(chi2_mean: float, p, config: str, model: str) -> float:
    return float(n_points(config) * chi2_mean + prior_term(p, model))


def fit(meas: dict, config: str, model: str, p0, max_nfev: int = 8, harmonics=None, free_idx=None,
        ftol: float = 1e-4, xtol: float = 1e-4) -> dict:
    """RCWA LM (dram_recipe.refine = gaa_recipe engine) on the configuration's channels.
    free_idx: default model_free(model); fixed parameters are taken from p0 (classic9: bow = rnd = dcd_sti = 0)."""
    p0 = model_params(p0, model)
    free = model_free(model) if free_idx is None else list(free_idx)
    fixed = R.classic_params(p0[list(R.CLASSIC_FREE)], base=p0) if model == "classic9" else None
    mu, sd = model_prior(model)
    r = R.refine(pack(meas, config), p0, free, prior_mu=mu, prior_sigma=sd, level=1.0, max_nfev=max_nfev,
                 harmonics=harmonics, fixed=fixed, ftol=ftol, xtol=xtol, ops=ops_for(config, model))
    p = np.asarray(r["params"], np.float64)
    return dict(params=p, chi2=float(r["chi2"]), chi2_init=float(r["chi2_init"]), nsim=int(r["nsim"]),
                nfev=int(r["nfev"]), obj=objective(r["chi2"], p, config, model), time_s=float(r["time_s"]),
                sim=np.asarray(r["sim"]), status=int(r["status"]), infeasible_evals=int(r["infeasible_evals"]),
                hfin=float(p[H]), aoi=float(p[IA]) if has_aoi(model) else None)


# =============================================================================== Jacobian / Fisher
def fd_points(p, idx, model: str = "full13"):
    """Central-difference points (gaa_recipe._fd_points with DEFAULT_STEPS of the model's ops; AOI step
    AOI_STEP for full13a)."""
    M = geom_ops(model)
    return R._E._fd_points(model_params(p, model), R._E._steps(None, ops=M), list(idx), ops=M)


def whitened_jacobian(meas: dict, config: str, jones_pts, den) -> np.ndarray:
    """Jones at the FD points (+h, -h pairs, order of fd_points) -> whitened Jacobian (N, P) with the same
    whitening as refine (Whitener(pack(meas)))."""
    S = [pack(channels_from_jones(J), config) for J in jones_pts]
    Jm = np.stack([(S[2 * k] - S[2 * k + 1]) / den[k] for k in range(len(den))], -1)   # (C, W, P)
    return Whitener(pack(meas, config), 1.0)(Jm)


def fisher_info(Jw, idx, model: str):
    F = Jw.T @ Jw
    mu, sd = model_prior(model)
    Fp = F + (np.diag(1.0 / sd[list(idx)] ** 2) if mu is not None else 0.0)
    return F, Fp


def valley(Fp, idx) -> np.ndarray:
    """Linearised profile path: dp/dh_fin with the other parameters re-optimised (len(idx),), v[h] = 1."""
    idx = list(idx)
    k = idx.index(H)
    o = [i for i in range(len(idx)) if i != k]
    v = np.zeros(len(idx))
    v[k] = 1.0
    v[o] = -np.linalg.solve(Fp[np.ix_(o, o)], Fp[o, k])
    return v


# =============================================================================== profile points
def _feasible_start(q, anchor, model: str = "full13"):
    M = geom_ops(model)
    q = np.clip(model_params(q, model), M.FIT_LO, M.FIT_HI)
    if M.feasible(q):
        return q
    a = model_params(anchor, model)
    a[H] = q[H]
    if not M.feasible(a):
        a = M.NOMINAL.copy()
        a[H] = q[H]
        if has_aoi(model):
            a[IA:] = q[IA:]
    if not M.feasible(a):
        return R._E.make_feasible(q, ops=M)
    return R._E.repair(q, a, ops=M)[0]


def profile_point(meas: dict, config: str, model: str, h: float, candidates, mode: str = "lm", max_nfev: int = 2,
                  Jw=None, idx=None, p_ref=None, gn_steps: int = 2, harmonics=None) -> dict:
    """Re-optimised objective with h_fin fixed at h.  candidates: list of (NP,) warm starts (h_fin is replaced by
    h, made feasible); the best (one RCWA solve each) is re-optimised by
      mode "lm": refine over the model parameters except h_fin (max_nfev),
      mode "gn": frozen-Jacobian Gauss-Newton (Jw (N, P) at p_ref over idx; gn_steps, step halving once).
    Returns dict(h, obj, chi2, params, nsim, mode, cand_obj)."""
    t0 = time.time()
    w = Whitener(pack(meas, config), 1.0)
    y = pack(meas, config)
    nsim = [0]

    def evaluate(p):
        s = sim_packed(p, config, harmonics, model)
        nsim[0] += 1
        c = float(np.mean(w(y - s) ** 2))
        return objective(c, p, config, model), c, s

    cands = []
    for c in candidates:
        q = model_params(c, model)
        q[H] = h
        if model == "classic9":
            q = R.classic_params(q[list(R.CLASSIC_FREE)], base=q)
        cands.append(_feasible_start(q, q, model))
    evals = [evaluate(q) for q in cands]
    k = int(np.argmin([e[0] for e in evals]))
    p, (obj, c2, s) = cands[k], evals[k]
    free = [j for j in model_free(model) if j != H]
    if mode == "lm" and max_nfev > 0:
        r = fit(meas, config, model, p, max_nfev=max_nfev, harmonics=harmonics, free_idx=free)
        nsim[0] += r["nsim"]
        if r["obj"] < obj:
            p, obj, c2 = r["params"], r["obj"], r["chi2"]
    elif mode == "gn":
        idx = list(idx)
        cols = [idx.index(j) for j in free]
        Jo = np.asarray(Jw)[:, cols]
        mu, sd = model_prior(model)
        Pd = np.zeros(len(free)) if mu is None else 1.0 / sd[free] ** 2
        for _ in range(gn_steps):
            r = w(y - s)
            g = Jo.T @ r - (Pd * (p[free] - mu[free]) if mu is not None else 0.0)
            dlt = np.linalg.solve(Jo.T @ Jo + np.diag(Pd + 1e-9), g)
            ok = False
            for scale in (1.0, 0.5):
                q = p.copy()
                q[free] = p[free] + scale * dlt
                q = _feasible_start(q, p, model)
                o2, c3, s2 = evaluate(q)
                if o2 < obj:
                    p, obj, c2, s, ok = q, o2, c3, s2, True
                    break
            if not ok:
                break
    return dict(h=float(h), obj=float(obj), chi2=float(c2), params=np.asarray(p), nsim=nsim[0], mode=mode,
                cand_obj=[float(e[0]) for e in evals], time_s=time.time() - t0)


# =============================================================================== certificate
def _crossings(hs, s, h0):
    """Interval bounds where the signed root profile s(h) = sign(h - h0) sqrt(Delta chi2) crosses -/+ level:
    returns {level: (lo, hi, lo_closed, hi_closed)} for level 1 and 3 (linear interpolation, sorted points)."""
    order = np.argsort(hs)
    hs, s = np.asarray(hs)[order], np.asarray(s)[order]
    out = {}
    for lev in (1.0, 3.0):
        lo, lo_c = hs[0], False
        hi, hi_c = hs[-1], False
        i0 = int(np.argmin(np.abs(hs - h0)))
        for i in range(i0, len(hs) - 1):                    # right side: first crossing above +lev
            if s[i] < lev <= s[i + 1]:
                hi = hs[i] + (lev - s[i]) / (s[i + 1] - s[i]) * (hs[i + 1] - hs[i])
                hi_c = True
                break
        for i in range(i0, 0, -1):                          # left side: first crossing below -lev
            if s[i] > -lev >= s[i - 1]:
                lo = hs[i] + (-lev - s[i]) / (s[i - 1] - s[i]) * (hs[i - 1] - hs[i])
                lo_c = True
                break
        out[lev] = (float(lo), float(hi), lo_c, hi_c)
    return out


def certify(starts: list, profile: list | None, config: str, model: str, F, Fp, idx, wide: list | None = None,
            profile_kind: str = "lm", ratio_max: float = RATIO_MAX, q: float = GATE_Q, min_starts: int = 1,
            aoi_spec: float = AOI_SPEC) -> dict:
    """H_fin certificate.

    starts : [{name, params, obj, chi2}] final fits of the multi-start LM
    profile: [{h, obj, chi2, params}] local profile points (h_fin fixed, others re-optimised); None -> linear
             (CRB) interval only, criterion 2 marked 'linear' (not a profile certificate)
    wide   : same for the wide-range grid
    F / Fp : Fisher information without / with the model prior at the solution, over idx (with the AOI column for
             model full13a: CRB and profile then include the AOI as a free parameter)
    min_starts: gate-passing starts required for criterion 4.  1 (default, = stage-4 behaviour used for the stored
             results) -> a single start is accepted but FLAGGED (checks.single_start, starts_agree = None);
             2 (recipe v2 default, DEFAULT_OPTS) -> a single start is a refusal reason ("criterion 4 untestable").
    aoi_spec: criterion 5 (full13a only): |AOI_hat - AOI_NOMINAL| <= aoi_spec (the AOI precondition, checked
             in-line from the data).

    Criterion 3 (posterior / prior variance ratio < ratio_max) is kept but is NON-BINDING for h_fin: the range
    prior sigma is 8.66 nm, so it only fires for post_sd > 2.74 nm; observed ratios are 1e-5 - 3e-4.

    When criterion 1 (chi2 gate) fails the reported `interval` was computed under a rejected model / measurement
    and is NOT a confidence interval: interval_valid = False (and ci68 / ci997 likewise).

    Returns {certified, reasons, notes, hfin, hfin_reported, ci68, ci997, interval, interval_valid, crb3, post3,
             ratio, chi2, chi2_red, gate, start_spread, sigma68, n_free, aoi (full13a), checks{...}}"""
    idx = list(idx)
    kh = idx.index(H)
    n_free = len(idx)
    N = n_points(config)
    gate = chi2_gate(config, n_free, q)
    pts = [dict(h=float(s["params"][H]), obj=float(s["obj"]), chi2=float(s["chi2"]), params=np.asarray(s["params"]),
                src="start:" + s["name"]) for s in starts]
    for lst, tag in ((profile or [], "local"), (wide or [], "wide")):
        pts += [dict(h=float(p["h"]), obj=float(p["obj"]), chi2=float(p["chi2"]), params=np.asarray(p["params"]),
                     src=tag) for p in lst]
    best = min(pts, key=lambda d: d["obj"])
    best_start = min([p for p in pts if p["src"].startswith("start")], key=lambda d: d["obj"])
    recentred = best["src"] != best_start["src"] and best["obj"] < best_start["obj"] - 1e-6
    h0, omin = best["h"], best["obj"]
    chi2_red = best["chi2"] * N / (N - n_free)
    cov = np.linalg.pinv(F, rcond=1e-13)
    covp = np.linalg.inv(Fp)
    crb_sd = float(np.sqrt(max(cov[kh, kh], 0.0)))
    post_sd = float(np.sqrt(covp[kh, kh]))
    mu, sd = model_prior(model)
    prior_sd = float(sd[H]) if mu is not None else float(R.RANGE[H] / np.sqrt(12.0))
    ratio = (post_sd / prior_sd) ** 2
    reasons, notes, checks = [], [], {}

    # (1) chi2 gate
    checks["chi2_gate"] = bool(chi2_red <= gate)
    if not checks["chi2_gate"]:
        reasons.append(f"chi2_red {chi2_red:.3f} > gate {gate:.3f} (99 % of chi2/dof, dof {N - n_free}): "
                       "model / measurement inconsistent")

    # (2) profile likelihood
    if profile:
        # profile curve = re-optimised local points + the minimum (other LM end points are not profile values)
        loc = [p for p in pts if p["src"] == "local" or p is best]
        hs = np.array([p["h"] for p in loc])
        dch = np.array([p["obj"] - omin for p in loc])
        s = np.sign(hs - h0) * np.sqrt(np.clip(dch, 0, None))
        cr = _crossings(hs, s, h0)
        lo1, hi1, c1l, c1h = cr[1.0]
        lo3, hi3, c3l, c3h = cr[3.0]
        checks["profile_closed"] = bool(c3l and c3h)
        if not checks["profile_closed"]:
            reasons.append("profile likelihood not closed at Delta chi2 = 9 inside the local grid "
                           f"(lo closed {c3l}, hi closed {c3h}): interval wider than the grid")
        order = np.argsort(hs)
        hs_o, d_o = hs[order], dch[order]
        mono = True
        for i in range(len(hs_o) - 1):
            if hs_o[i + 1] <= h0 and d_o[i] < d_o[i + 1] - MONO_TOL:
                mono = False
            if hs_o[i] >= h0 and d_o[i + 1] < d_o[i] - MONO_TOL:
                mono = False
        checks["profile_monotone"] = bool(mono)
        if not mono:
            reasons.append("local profile not monotone away from the minimum (multimodal / not converged)")
        prof_sd = 0.5 * (hi1 - lo1) if (c1l and c1h) else np.nan
        checks["profile_sigma_over_crb"] = float(prof_sd / crb_sd) if crb_sd > 0 else np.nan
        ci68 = (lo1, hi1)
        ci997 = (lo3, hi3)
    else:
        e1, e3 = post_sd, 3 * post_sd
        ci68, ci997 = (h0 - e1, h0 + e1), (h0 - e3, h0 + e3)
        checks["profile_closed"] = None
        checks["profile_monotone"] = None
        notes.append("criterion 2 replaced by the linear (CRB) interval: no profile likelihood computed")
        prof_sd = post_sd
    if wide:
        bad = [p for p in wide if (p["h"] < ci997[0] or p["h"] > ci997[1]) and p["obj"] - omin <= 9.0]
        checks["wide_unimodal"] = not bad
        checks["wide_min_delta_outside"] = (float(min([p["obj"] - omin for p in wide
                                                       if p["h"] < ci997[0] or p["h"] > ci997[1]] or [np.inf])))
        if bad:
            reasons.append("another h_fin fits as well (wide grid Delta chi2 <= 9 at h = "
                           + ", ".join(f"{p['h']:.1f}" for p in bad) + " nm): multimodal")
    else:
        checks["wide_unimodal"] = None
    if recentred:
        notes.append(f"profile search found a lower objective than the LM fits (by {best_start['obj'] - omin:.2f}); "
                     f"solution re-centred to {best['src']}")

    # (3) data dominance
    checks["ratio"] = bool(ratio < ratio_max)
    if not checks["ratio"]:
        reasons.append(f"posterior / prior variance ratio {ratio:.3f} >= {ratio_max}: h_fin is prior-dominated")

    # (4) start agreement (starts that pass the chi2 gate)
    sig68 = 0.5 * (ci68[1] - ci68[0])
    ok_starts = [p for p in pts if p["src"].startswith("start") and p["chi2"] * N / (N - n_free) <= gate]
    spread = (max(p["h"] for p in ok_starts) - min(p["h"] for p in ok_starts)) if len(ok_starts) >= 2 else 0.0
    dev = max([abs(p["h"] - h0) for p in ok_starts] or [0.0])
    checks["n_starts_gate"] = len(ok_starts)
    checks["single_start"] = len(ok_starts) == 1
    if not ok_starts:
        checks["starts_agree"] = False
        reasons.append("no start reached the chi2 gate")
    elif len(ok_starts) == 1:
        # one start == the minimum -> |h_start - h_hat| = 0: criterion 4 is untestable, not passed
        checks["starts_agree"] = None
        if len(ok_starts) < min_starts:
            reasons.append(f"single start: only 1 start passed the chi2 gate (< {min_starts}), criterion 4 untestable")
        else:
            notes.append("SINGLE START: only one start passed the chi2 gate - criterion 4 (start agreement) "
                         "not tested")
    else:
        checks["starts_agree"] = bool(dev < sig68)
        if not checks["starts_agree"]:
            reasons.append(f"starts disagree: max |h_start - h_hat| {dev:.3f} nm >= 1 sigma {sig68:.3f} nm")
    rejected = [p["src"] for p in pts if p["src"].startswith("start") and p not in ok_starts]
    if rejected:
        notes.append("starts rejected by the chi2 gate (local minima / not converged): " + ", ".join(rejected))

    # (5) AOI nuisance inside the calibration precondition (full13a only)
    aoi = None
    for j in [j for j in idx if j >= IA]:          # AOI nuisance(s): full13a -> 13; full13a2 -> 13 (phi 0), 14 (phi 90)
        ka = idx.index(j)
        a_hat = float(best["params"][j])
        d = dict(hat=a_hat, offset=a_hat - AOI_NOMINAL, crb_sd=float(np.sqrt(max(cov[ka, ka], 0.0))),
                 post_sd=float(np.sqrt(covp[ka, ka])), prior_mu=AOI_NOMINAL, prior_sd=AOI_PRIOR_SIGMA,
                 spec=float(aoi_spec), corr_h=float(covp[kh, ka] / np.sqrt(covp[kh, kh] * covp[ka, ka])))
        ok = bool(abs(a_hat - AOI_NOMINAL) <= aoi_spec)
        if j == IA:
            aoi = d
            checks["aoi_in_spec"] = ok
        else:
            aoi["phi90"] = d
            checks["aoi_in_spec"] = bool(checks["aoi_in_spec"] and ok)
        if not ok:
            reasons.append(f"AOI nuisance {a_hat:.3f} deg is {a_hat - AOI_NOMINAL:+.3f} deg from the tool value "
                           f"(> {aoi_spec:.2f}): tool AOI calibration precondition violated - recalibrate")

    certified = not reasons
    lo_i, hi_i = ci997
    if wide:
        for p in wide:
            if p["obj"] - omin <= 9.0:
                lo_i, hi_i = min(lo_i, p["h"]), max(hi_i, p["h"])
    interval_valid = bool(checks["chi2_gate"])
    if not interval_valid:
        notes.append("INTERVAL INVALID: chi2 gate failed (model / measurement inconsistent) - ci68 / ci997 / "
                     "interval were computed under a rejected model and are NOT confidence intervals for H_fin")
    return dict(certified=certified, reasons=reasons, notes=notes, hfin=float(h0),
                hfin_reported=float(h0) if certified else None, ci68=[float(ci68[0]), float(ci68[1])],
                ci997=[float(ci997[0]), float(ci997[1])], interval=[float(lo_i), float(hi_i)],
                interval_valid=interval_valid,
                crb3=3 * crb_sd, post3=3 * post_sd, sigma68=float(sig68), profile_sigma=float(prof_sd),
                ratio=float(ratio), chi2=float(best["chi2"]), chi2_red=float(chi2_red), gate=float(gate),
                start_spread=float(spread), recentred=bool(recentred), best_src=best["src"], n_free=n_free,
                aoi=aoi, min_starts=int(min_starts),
                params=best["params"], profile_kind=profile_kind if profile else "linear", checks=checks)


# =============================================================================== task execution
@dataclass
class Task:
    fn: str
    kw: dict = field(default_factory=dict)


def _task_jones(p, aoi, config, harmonics=None):
    """Jones at angles(aoi, config); a 14-vector p (model full13a) carries its own AOI in p[13]."""
    p = np.asarray(p, np.float64)
    ang = aoi_angles(p, config) if p.size > R.NP else angles(aoi, config)
    return np.asarray(gs.jones_params(p[:R.NP], angles=ang, harmonics=harmonics))


def _task_fit(**kw):
    return fit(**kw)


def _task_profile(**kw):
    return profile_point(**kw)


def _task_project(frac, starts):
    r = R.project_to_params(np.asarray(frac, np.float64), starts=starts)
    return dict(params=np.asarray(r["params"]), cost=float(r["cost"]), time_s=float(r["time_s"]))


def _task_classic(meas_base, max_nfev=8, n_starts=1, max_retries=2, harmonics=None, lib=None):
    if lib is None:
        lib = _LIB.get("lib")
        if lib is None:
            lib = _LIB["lib"] = R.ClassicLibrary().load()
    r = lib.fit(np.asarray(meas_base, np.float64), level=1.0, max_nfev=max_nfev, n_starts=n_starts,
                harmonics=harmonics, max_retries=max_retries)
    return dict(params=np.asarray(r["params"]), chi2=float(r["chi2"]), nsim=int(r.get("nsim_total", r["nsim"])),
                time_s=float(r["time_s"]), sim=np.asarray(r["sim"]), lib_chi2=float(r["lib_chi2"]))


_LIB: dict = {}
_FN = dict(jones=_task_jones, fit=_task_fit, profile=_task_profile, project=_task_project, classic=_task_classic)


def run_task(task: Task):
    t0 = time.time()
    try:
        fn = _FN[task.fn]
        out = fn(**task.kw)
    except Exception:  # noqa: BLE001 - reported to the pipeline
        return dict(_error=traceback.format_exc(), _fn=task.fn, _time_s=time.time() - t0)
    return out


def worker_init():
    from ocdvox.database import _worker_init
    _worker_init()


def run_pipelines(pipes: dict, pool=None, log=None, poll: float = 0.25, on_done=None) -> dict:
    """Drive generator pipelines.  A pipeline yields a list of items (Task or sub-generator) and receives the
    list of their results (sub-generator -> its return value); its return value is the result.
    pool: multiprocessing pool (apply_async) or None (serial).  on_done(key, result) is called per root."""
    done = {}
    queue = []                       # (AsyncResult, node, slot)

    class Node:
        __slots__ = ("gen", "parent", "slot", "res", "pending", "key")

        def __init__(self, gen, parent=None, slot=None, key=None):
            self.gen, self.parent, self.slot, self.key = gen, parent, slot, key
            self.res, self.pending = [], 0

    stack = []                       # (node, value) to advance (iterative, avoids deep recursion)

    def deliver(node, slot, val):
        node.res[slot] = val
        node.pending -= 1
        if node.pending == 0:
            stack.append((node, node.res))

    def process():
        while stack:
            node, val = stack.pop()
            try:
                items = node.gen.send(val)
            except StopIteration as e:
                if node.parent is None:
                    done[node.key] = e.value
                    if on_done is not None:
                        on_done(node.key, e.value)
                else:
                    deliver(node.parent, node.slot, e.value)
                continue
            items = list(items)
            node.res, node.pending = [None] * len(items), len(items)
            if not items:
                stack.append((node, []))
                continue
            for i, it in enumerate(items):
                if isinstance(it, types.GeneratorType):
                    stack.append((Node(it, node, i), None))
                elif pool is None:
                    deliver(node, i, run_task(it))
                else:
                    queue.append((pool.apply_async(run_task, (it,)), node, i))

    for key, gen in pipes.items():
        stack.append((Node(gen, key=key), None))
    process()
    while queue:
        rest = []
        for ar, node, i in queue:
            if ar.ready():
                deliver(node, i, ar.get())
            else:
                rest.append((ar, node, i))
        queue[:] = rest
        process()
        if queue:
            time.sleep(poll)
    return done


# =============================================================================== the recipe pipeline
DEFAULT_OPTS = dict(max_nfev=8, profile="lm", profile_nfev=2, wide="gn", gn_steps=2, harmonics=None,
                    local_grid=LOCAL_GRID, wide_grid=WIDE_GRID, min_starts=2,
                    polish=True, polish_nfev=POLISH_NFEV, polish_chi2_factor=POLISH_CHI2_FACTOR)


def polish_eligible(cert: dict, factor: float = POLISH_CHI2_FACTOR) -> bool:
    """Stage 5 rule: refused, and chi2_red not grossly inconsistent (<= factor x gate) - a clear model /
    measurement inconsistency is not retried (more iterations cannot fix a wrong model)."""
    return (cert is not None and not cert["certified"] and cert["chi2_red"] <= factor * cert["gate"])


def _cert_summary(cert: dict) -> dict:
    keys = ("certified", "reasons", "notes", "hfin", "hfin_reported", "ci68", "ci997", "interval", "interval_valid",
            "crb3", "post3", "sigma68", "ratio", "chi2", "chi2_red", "gate", "start_spread", "aoi", "checks")
    return {k: cert.get(k) for k in keys}


def fit_stage(meas: dict, config: str, model: str, starts: dict, opts: dict | None = None, log=None, tag: str = ""):
    """Generator: one LM fit per start (parallel tasks).  Returns dict(fits=[...], t_fit)."""
    o = dict(DEFAULT_OPTS, **(opts or {}))
    t0 = time.time()
    names = list(starts)
    res = yield [Task("fit", dict(meas=meas, config=config, model=model, p0=np.asarray(starts[n], np.float64),
                                  max_nfev=o["max_nfev"], harmonics=o["harmonics"])) for n in names]
    fits = []
    for n, r in zip(names, res):
        if isinstance(r, dict) and "_error" in r:
            if log:
                log(f"{tag} fit {n} failed: {r['_error'].splitlines()[-1]}")
            continue
        fits.append(dict(r, name=n, start=np.asarray(starts[n], np.float64)))
    if log and fits:
        log(f"{tag} fits: " + "; ".join(f"{f['name']} h {f['hfin']:.3f}"
                                       + (f" aoi {f['aoi']:.4f}" if f.get("aoi") is not None else "")
                                       + f" chi2 {f['chi2_init']:.2f}->{f['chi2']:.3f} "
                                       f"nsim {f['nsim']} {f['time_s']:.0f}s" for f in fits))
    return dict(fits=fits, t_fit=time.time() - t0)


def pipeline(meas: dict, config: str, model: str, starts: dict, opts: dict | None = None, aoi_model: float = ANGLE,
             log=None, tag: str = ""):
    """Generator: the full recipe = stages 1-4 (multi-start LM -> Jacobian -> profile likelihood -> certificate)
    + stage 5 (polish: if refused and polish_eligible, continue the LM from every start's end point with
    max_nfev polish_nfev and certify again; once).  meas {"base", "ncs90"}; starts {name: (13,) or (14,)};
    opts: DEFAULT_OPTS keys (profile / wide: "lm" | "gn" | None; polish False -> stages 1-4 only).
    Returns dict(fits, cert, jac, profile, wide, timing, polished, first_pass) - `cert` is the FINAL
    certificate, first_pass the stage-4 certificate summary (first-pass vs final rates are both reportable)."""
    o = dict(DEFAULT_OPTS, **(opts or {}))
    fs = yield from fit_stage(meas, config, model, starts, o, log, tag)
    out = yield from certify_stage(meas, config, model, fs["fits"], o, aoi_model, log, tag, fs["t_fit"])
    first = _cert_summary(out["cert"]) if out.get("cert") else None
    if o["polish"] and polish_eligible(out.get("cert"), o["polish_chi2_factor"]):
        t0 = time.time()
        st = {f["name"]: f["params"] for f in out["fits"]}
        fs2 = yield from fit_stage(meas, config, model, st, dict(o, max_nfev=o["polish_nfev"]), log, tag + " polish")
        out2 = yield from certify_stage(meas, config, model, fs2["fits"], o, aoi_model, log, tag + " polish",
                                        fs2["t_fit"])
        if out2.get("cert") is not None:
            out2["timing"]["stage5_s"] = time.time() - t0
            out2["timing"]["first_pass"] = out["timing"]
            out2.update(polished=True, first_pass=first, first_fits=out["fits"])
            return out2
    out.update(polished=False, first_pass=first)
    return out


def certify_stage(meas: dict, config: str, model: str, fits: list, opts: dict | None = None,
                  aoi_model: float = ANGLE, log=None, tag: str = "", t_fit: float = 0.0):
    """Generator: Jacobian at the best fit -> profile likelihood -> certificate.  fits: fit_stage output."""
    o = dict(DEFAULT_OPTS, **(opts or {}))
    harm = o["harmonics"]
    t0 = time.time() - t_fit
    if not fits:
        return dict(error="all fits failed", fits=[], cert=None)
    best = min(fits, key=lambda d: d["obj"])
    p_hat = best["params"]
    idx = model_free(model)
    pts, den = fd_points(p_hat, idx, model)
    Js = yield [Task("jones", dict(p=q, aoi=aoi_model, config=config, harmonics=harm)) for q in pts]
    Jw = whitened_jacobian(meas, config, Js, den)
    F, Fp = fisher_info(Jw, idx, model)
    kh = idx.index(H)
    crb_sd = float(np.sqrt(max(np.linalg.pinv(F, rcond=1e-13)[kh, kh], 0.0)))
    step = max(crb_sd, MIN_LOCAL_STEP)
    v = valley(Fp, idx)
    t_jac = time.time() - t0 - t_fit

    def lin(h):
        q = p_hat.copy()
        q[idx] = p_hat[idx] + v * (h - p_hat[H])
        return q

    others = [f["params"] for f in fits if f is not best]
    prof, wide = None, None
    items, kinds = [], []
    if o["profile"]:
        for g in o["local_grid"]:
            h = float(p_hat[H] + g * step)
            items.append(Task("profile", dict(meas=meas, config=config, model=model, h=h, candidates=[lin(h)],
                                              mode=o["profile"], max_nfev=o["profile_nfev"], Jw=Jw, idx=idx,
                                              p_ref=p_hat, gn_steps=o["gn_steps"], harmonics=harm)))
            kinds.append("local")
    if o["wide"]:
        for h in o["wide_grid"]:
            if abs(h - p_hat[H]) < 3.5 * step:
                continue
            items.append(Task("profile", dict(meas=meas, config=config, model=model, h=float(h),
                                              candidates=[lin(h)] + others, mode=o["wide"],
                                              max_nfev=o["profile_nfev"], Jw=Jw, idx=idx, p_ref=p_hat,
                                              gn_steps=o["gn_steps"], harmonics=harm)))
            kinds.append("wide")
    out = yield items
    good = [(k, r) for k, r in zip(kinds, out) if not (isinstance(r, dict) and "_error" in r)]
    if o["profile"]:
        prof = [r for k, r in good if k == "local"]
    if o["wide"]:
        wide = [r for k, r in good if k == "wide"]
    cert = certify([dict(name=f["name"], params=f["params"], obj=f["obj"], chi2=f["chi2"]) for f in fits],
                   prof, config, model, F, Fp, idx, wide=wide, profile_kind=o["profile"] or "linear",
                   min_starts=o.get("min_starts", 1))
    if log:
        log(f"{tag} cert {cert['certified']} h {cert['hfin']:.3f} ci997 [{cert['ci997'][0]:.3f}, {cert['ci997'][1]:.3f}]"
            f" crb3 {cert['crb3']:.3f} chi2r {cert['chi2_red']:.3f} ({time.time() - t0:.0f}s; profile "
            f"{len(prof or [])}+{len(wide or [])} pts)")
    # voxel-based H_fin along the profile path (SPEC D1 metric) -> interval in metric units
    path = sorted([(float(p["params"][H]), hfin_metric(p["params"])) for p in (prof or [])]
                  + [(float(cert["params"][H]), hfin_metric(cert["params"]))])
    hp, hm = np.array(path).T
    cert["hfin_metric"] = float(np.interp(cert["hfin"], hp, hm)) if len(hp) > 1 else float(hm[0])
    off = cert["hfin_metric"] - cert["hfin"]
    for k in ("ci68", "ci997", "interval"):
        cert[k + "_metric"] = [float(np.interp(x, hp, hm)) if hp[0] <= x <= hp[-1] else float(x + off)
                               for x in cert[k]]
    timing = dict(fit_s=t_fit, jac_s=t_jac, profile_s=time.time() - t0 - t_fit - t_jac, total_s=time.time() - t0,
                  nsim_fit=int(sum(f["nsim"] for f in fits)), nsim_jac=len(pts),
                  nsim_profile=int(sum(r.get("nsim", 0) for _, r in good)))
    return dict(config=config, model=model, fits=fits, best=best["name"], cert=cert, profile=prof, wide=wide,
                jac=dict(F=F, Fp=Fp, idx=idx, crb_sd=crb_sd, valley=v, step=step), timing=timing)


# =============================================================================== shape-based H_fin / profiles
def hfin_metric(p) -> float:
    """SPEC D1 H_fin: dram_metrics(extract_profile(voxelize(p)))['h_fin']."""
    return float(R.metrics_of_params(geom(p))["h_fin"])


def _sdf():
    try:
        import importlib
        return importlib.import_module("ocdvox.dram_sdf")
    except Exception:  # noqa: BLE001
        return None


def shape_hfin(frac) -> dict:
    """H_fin from a voxel structure: voxel profile metric (dram_voxel.extract_profile -> dram_metrics) and, when
    ocdvox.dram_sdf provides it, the SDF level-set depth difference (hfin_from_frac)."""
    frac = np.asarray(frac)
    out = dict(voxel=float(R.metrics_of_frac(frac)["h_fin"]))
    m = _sdf()
    if m is not None and hasattr(m, "hfin_from_frac"):
        try:
            v = m.hfin_from_frac(frac)
            out["sdf"] = float(v["h_fin"] if isinstance(v, dict) else v)
        except Exception as e:  # noqa: BLE001
            out["sdf_error"] = repr(e)
    return out


Z_PROF = -np.arange(0.0, 191.0, 1.0)      # 1 nm, Si top (0) down to -190 nm


def profiles(p) -> dict:
    """Trench CD(z) of the AA (Si) row and the STI row (analytic, 1 nm) + voxel display profile (5 nm slices)."""
    p = geom(p)
    vp = R._gv().extract_profile(R._gv().voxelize(p))
    return dict(z=Z_PROF, cd_aa=G.trench_cd(p, Z_PROF, "aa"), cd_sti=G.trench_cd(p, Z_PROF, "sti"),
                z_vox=np.asarray(vp["z"]), cd_aa_vox=np.asarray(vp["cd_a"]), cd_sti_vox=np.asarray(vp["cd_s"]))


def profile_rmse(pt: dict, pp: dict) -> dict:
    """RMSE of the CD(z) curves over the depths where either structure has a trench (cd > 0)."""
    out = {}
    for k in ("cd_aa", "cd_sti"):
        a, b = np.asarray(pt[k]), np.asarray(pp[k])
        m = (a > 0) | (b > 0)
        out[k] = float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if m.any() else np.nan
    for k in ("cd_aa_vox", "cd_sti_vox"):
        a, b = np.asarray(pt[k]), np.asarray(pp[k])
        zv = np.asarray(pt["z_vox"])
        m = (zv <= 0) & np.isfinite(a) & np.isfinite(b) & ((a > 0) | (b > 0))
        out[k] = float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if m.any() else np.nan
    return out


# =============================================================================== CLI
def _cli(argv=None):
    import argparse
    import json
    ap = argparse.ArgumentParser(description="H_fin certified recipe on one example structure (NOMINAL, h_fin set)")
    ap.add_argument("--hfin", type=float, default=28.0)
    ap.add_argument("--config", default="ext", choices=CONFIGS)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-nfev", type=int, default=8)
    ap.add_argument("--profile-mode", default="lm", choices=("lm", "gn"))
    ap.add_argument("--aoi-meas", type=float, default=ANGLE, help="AOI of the simulated measurement (deg)")
    ap.add_argument("--fixed-aoi", action="store_true", help="model full13 (AOI fixed at 65) instead of full13a")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    p = R.NOMINAL.copy()
    p[H] = a.hfin
    p = R.make_feasible(p)
    m = measure(p, a.seed, aoi=a.aoi_meas)
    lib = R.ClassicLibrary().load()
    c = lib.fit(m["meas"]["base"])          # classic start (no ML needed for the CLI)
    starts = dict(classic=c["params"], nominal=R.NOMINAL.copy())
    import multiprocessing as mp
    pool = mp.get_context("spawn").Pool(a.workers, initializer=worker_init) if a.workers > 1 else None
    r = run_pipelines({"x": pipeline(m["meas"], a.config, "full13" if a.fixed_aoi else "full13a", starts,
                                     dict(max_nfev=a.max_nfev, profile=a.profile_mode))}, pool)["x"]
    cert = {k: v for k, v in r["cert"].items() if k != "params"}
    cert["truth_hfin_metric"] = hfin_metric(p)
    print(json.dumps(cert, indent=1, default=lambda x: np.asarray(x).tolist()))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(cert, f, default=lambda x: np.asarray(x).tolist())


if __name__ == "__main__":
    _cli()
