"""DRAM BCAT OCD recipe tools (SPEC v3.0 D2, owner: OCD expert).

Same API and the SAME algorithms as ocdvox.gaa_recipe (sensitivity / Cramer-Rao analysis on the 13 generator
parameters and on the DRAM metrics, classic OCD baseline = CLASSIC_FREE 9-parameter trapezoid-trench library +
LM, RCWA-in-the-loop regression with an optional Gaussian (range) prior, voxel -> 13-parameter projection,
goodness of fit, measurement-configuration CRB).  The algorithmic code is NOT duplicated: gaa_recipe is the
structure-generic engine (its functions take `ops` = structure recipe module) and this module is the DRAM
ops module - it supplies the DRAM constants / hooks and binds the engine functions with ops = this module.
Fair comparison GAA <-> DRAM therefore uses byte-identical regression / CRB / scoring code.

DRAM-specific parts defined here
--------------------------------
    constants   PARAM_NAMES (13), LO, HI, RANGE, NOMINAL (dram_geometry), CLASSIC_FREE (9: t_hm, t_pad, hm_dcd,
                cd_top, swa, d_si, h_fin, w_aa, aa_tap), CLASSIC_FIXED (bow = rnd = dcd_sti = 0),
                CLASSIC_IRRELEVANT (bow_pos at NOMINAL), DEFAULT_STEPS, FIT_LO / FIT_HI, METRIC_NAMES (18),
                KEY_METRICS, CONTROL_LIMITS (= L0), LIMIT_SETS, OBSERVABLE / PRIOR / WEAK_METRICS (from
                dram_geometry; A1 / A2 / B groups, proposed from the CRB in reports/dram_metrology_expert.md)
    hooks       feasible(p) (dram_geometry.constraint_ok), _sim(p, harmonics) (dram_spectra.simulate_params),
                metrics_of_frac(frac) = dram_metrics(dram_voxel.extract_profile(frac)), metrics_of_params(p),
                init_from_profile(prof) (analytic start from the DRAM metrics), ClassicLibrary.design (LHS over
                the 9 classic parameters), _jones_task (phi = 90 / phase configurations)

Metric conventions (SPEC D1): metrics are always dram_geometry.dram_metrics(dram_voxel.extract_profile(frac));
parameter results are voxelised first (metrics_of_params).  metric_errors() gives RMSE / bias / 3 sigma
(3 x RMSE = total |pred - true| 3 sigma incl. bias) and pass_L0 = 3 x RMSE <= CONTROL_LIMITS_L0.

Physical feasibility: dram_geometry.constraint_ok rejects process-impossible sets (Si trench CD < 8 nm, trench
CD > PX - 12, AA width outside [8, PY - 4], ...).  Regressions evaluate the spectrum at the feasible point on
the segment start -> p and add a penalty residual (gaa_recipe module docstring).

API (same names / signatures as gaa_recipe; `ops` is pre-bound)
---------------------------------------------------------------
    jacobian(params, steps=None, idx=None, workers=1, harmonics=None, pool=None) -> (5, W, P)
    metric_jacobian(params, idx=None, steps=None, source="voxel") -> dict(names, G (M, P), m0)
    profile_jacobian(params, idx=None, steps=None) -> dict(z, <key> (NZ, P))
    sensitivity_report(params=NOMINAL, level=1, J=None, workers=1, harmonics=None, free_idx=None, pool=None,
                       classic=True) -> dict (CRB 3 sigma per parameter / metric, correlations, weak params,
                       classic 9-parameter CRB + linearised model error of bow = rnd = dcd_sti = 0)
    gof(meas, sim, level=1) -> dict(chi2, chi2_diag, gof_r2, rms_by_channel)
    refine(meas, init_params, free_idx, prior_mu=None, prior_sigma=None, level=1, max_nfev=10, ...) -> dict
    range_prior() -> (mu, sigma)          generator range as Gaussian prior (A / B regressions)
    classic_params(x9, base=None) -> (13,), classic_projection(p)
    ClassicLibrary(path="data/dram/classic_lib.npz").build(n, seed, workers) / .load() / .search(meas) / .fit(meas)
    init_from_profile(prof) -> (13,), project_to_params(frac, starts=None) -> dict(params, cost, ...)
    metrics_of_params(p), metrics_of_frac(frac), metric_vector(m), metric_errors(pred, true, names=None)
    config_jacobians(params, ...), config_crb(cj, Gm, configs=None)   (+ 65 deg phi = 90 N/C/S, normal-incidence phase)
"""
from __future__ import annotations

import functools
import sys

import numpy as np

from ocdvox import dram_geometry as G
from ocdvox import dram_spectra as gs
from ocdvox import gaa_recipe as _E          # structure-generic engine
from ocdvox.recipe import Whitener, gof  # noqa: F401  (same noise weighting as the contact hole / GAA)

_SELF = sys.modules[__name__]
D = G

PARAM_NAMES = G.PARAM_NAMES
NP = G.N_PARAMS
LO = np.asarray(G.PARAM_LO, np.float64)
HI = np.asarray(G.PARAM_HI, np.float64)
RANGE = HI - LO
CLASSIC_FREE = tuple(G.CLASSIC_FREE)
CLASSIC_FIXED = tuple(G.CLASSIC_FIXED)
CLASSIC_IRRELEVANT = tuple(G.CLASSIC_IRRELEVANT)
NOMINAL = np.asarray(G.NOMINAL, np.float64).copy()   # interfaces off the 5 nm slice boundaries

# finite-difference steps (physical units, ~1-3 % of the range).  Parameters that move horizontal interfaces
# (t_hm, t_pad, d_si, h_fin) use >= 0.1 nm: the voxel -> optical_layers split changes its sub-layer structure
# when an interface moves (GAA lesson: 0.025-0.05 nm steps gave ~4 % FD jitter).
#                        t_hm t_pad hm_dcd cd_top swa  bow  bow_pos rnd  d_si h_fin dcd_sti w_aa aa_tap
DEFAULT_STEPS = np.array([0.2, 0.1, 0.1,   0.1,   0.02, 0.05, 0.01,  0.02, 0.3, 0.3,  0.05,   0.1, 0.05])
_PHYS_LO = np.array([1.0, 0.5, -5.0, 8.0, 80.5, -5.0, 0.05, 0.0, 20.0, 0.0, -5.0, 8.0, -2.0])
_PHYS_HI = np.array([45.0, 20.0, 10.0, 30.0, 92.0, 6.0, 0.95, 3.0, 190.0, 100.0, 8.0, 28.0, 10.0])
# fit bounds: generator range widened by 10 % of the range, physically clipped
FIT_LO = np.maximum(LO - 0.1 * RANGE, _PHYS_LO)
FIT_HI = np.minimum(HI + 0.1 * RANGE, _PHYS_HI)
PENALTY = 1.0e3

METRIC_NAMES = tuple(G.METRIC_NAMES)
KEY_METRICS = tuple(G.KEY_METRICS)
CONTROL_LIMITS = G.CONTROL_LIMITS
LIMIT_SETS = getattr(G, "LIMIT_SETS", {"L0": G.CONTROL_LIMITS})
WEAK_METRICS = tuple(getattr(G, "WEAK_METRICS", ()))
OBSERVABLE_METRICS = tuple(getattr(G, "OBSERVABLE_METRICS", ()))
PRIOR_METRICS = tuple(getattr(G, "PRIOR_METRICS", ()))
PROFILE_JAC_KEYS = ("a_u",) + tuple(G.PROFILE_KEYS)

CLASSIC_MODEL_ERROR_NOTE = ("linearised at the report point: truth bow ~ U(-1, 2.5), rnd ~ U(0, 1.2), dcd_sti ~ U(-1, 3) "
                            "while the classic model (flat-bottom straight trapezoid, equal Si / STI trench CD) fixes "
                            "them to 0; bias_rms = RMS metric error from absorbing them into the 9 free params; "
                            "total_3sigma = sqrt((3 bias_rms)^2 + CRB3^2)")

CONFIG_ANGLES = ((0.0, 0.0), (gs.ANGLE_SE, 0.0), (gs.ANGLE_SE, 90.0))
PHASE_SIGMAS = _E.PHASE_SIGMAS


# --------------------------------------------------------------------------- structure hooks
def _gv():
    return gs.dram_voxel()


def _harm(h):
    return tuple(int(v) for v in (gs.HARMONICS if h is None else h))


def feasible(p) -> bool:
    return bool(G.constraint_ok(np.asarray(p, np.float64)[None])[0])


def _sim(p, harmonics=None):
    return gs.simulate_params(p, harmonics=_harm(harmonics))


def _jones_task(args):
    p, harm = args[0], args[1]
    return gs.jones_params(p, angles=CONFIG_ANGLES, harmonics=harm)


def metrics_of_frac(frac) -> dict:
    """DRAM metrics of a voxel structure (SPEC D1: extract_profile -> dram_metrics)."""
    return G.dram_metrics(_gv().extract_profile(np.asarray(frac)))


def metrics_of_params(p) -> dict:
    return metrics_of_frac(_gv().voxelize(np.asarray(p, np.float64)))


def metric_vector(m: dict, names=METRIC_NAMES) -> np.ndarray:
    return np.array([float(m.get(k, np.nan)) for k in names], np.float64)


def range_prior():
    """Generator range as a Gaussian prior: mu = mid-range, sigma = range / sqrt(12) (A / B regressions)."""
    return 0.5 * (LO + HI), RANGE / np.sqrt(12.0)


# --------------------------------------------------------------------------- engine functions bound to DRAM
def _bind(f):
    @functools.wraps(f)
    def g(*a, **k):
        k.setdefault("ops", _SELF)
        return f(*a, **k)
    g.__doc__ = (f.__doc__ or "") + "\n\n    [DRAM: gaa_recipe engine bound with ops = ocdvox.dram_recipe]"
    return g


metric_group = _bind(_E.metric_group)
repair = _bind(_E.repair)
make_feasible = _bind(_E.make_feasible)
_fd_points = _bind(_E._fd_points)
_steps = _bind(_E._steps)
jacobian = _bind(_E.jacobian)
metric_jacobian = _bind(_E.metric_jacobian)
profile_jacobian = _bind(_E.profile_jacobian)
metric_errors = _bind(_E.metric_errors)
_crb_block = _bind(_E._crb_block)
_metric_table = _bind(_E._metric_table)
sensitivity_report = _bind(_E.sensitivity_report)
refine = _bind(_E.refine)
classic_params = _bind(_E.classic_params)
classic_projection = _bind(_E.classic_projection)
project_to_params = _bind(_E.project_to_params)
config_jacobians = _bind(_E.config_jacobians)
config_crb = _bind(_E.config_crb)
_sim_task = _E._sim_task
_pool = _E._pool


class ClassicLibrary(_E.ClassicLibrary):
    """Classic OCD baseline for DRAM: library of the classic model (straight trapezoid trench, flat bottom,
    no bowing, equal Si / STI trench CD) over the 9 CLASSIC_FREE parameters (Latin hypercube in the generator
    range, infeasible entries dropped), nearest-neighbour search on the whitened chi2, then RCWA-in-the-loop
    LM of the 9 parameters with diverse restarts (gaa_recipe.ClassicLibrary.fit)."""

    ops = _SELF
    default_path = "data/dram/classic_lib.npz"
    tag = "dram-classic"

    @staticmethod
    def design(n: int, seed: int = 11) -> np.ndarray:
        """Feasible classic-model parameter sets (<= n): LHS over CLASSIC_FREE."""
        from scipy.stats import qmc
        cf = list(CLASSIC_FREE)
        m = int(np.ceil(n * 1.1))
        u = qmc.LatinHypercube(d=len(cf), seed=seed).random(m)
        P = np.stack([classic_params(LO[cf] + RANGE[cf] * ui) for ui in u])
        P = P[G.constraint_ok(P)]
        return P[:n]


# --------------------------------------------------------------------------- voxel -> parameters
def _gauss_mean(u0, u1, pos):
    u = np.linspace(u0, u1, 201)
    return float(np.mean(np.exp(-0.5 * ((u - pos) / G.BOW_W) ** 2)))


def init_from_profile(prof) -> np.ndarray:
    """Analytic 13-parameter start from a voxel profile (extract_profile dict) via the DRAM metrics:
    t_hm, t_pad, d_si, h_fin direct; swa from the fitted side-wall angle; cd_top = cd_t + 2 * 8 nm * cot(swa)
    (cd_t is the mean over depth 3-13 nm); hm_dcd = cd_hm - cd_top; bow = bow_dev / c(bow_pos = NOMINAL)
    (c = bow_dev of a unit Gaussian bow); dcd_sti = cd_sti_m - cd_m; rnd = 1D match of the bottom-10 nm CD
    (cd_b10) on the analytic trench; AA width W(z) = w_aa + aa_tap z/100 through (depth 8, w_aa metric) and
    (fin mid-depth, w_fin).  NOMINAL for anything not extractable; result feasible."""
    m = G.dram_metrics(prof)
    p = NOMINAL.copy()

    def ok(*ks):
        return all(np.isfinite(m.get(k, np.nan)) for k in ks)
    if ok("t_hm"):
        p[0] = m["t_hm"]
    if ok("t_pad"):
        p[1] = m["t_pad"]
    if ok("d_si"):
        p[8] = m["d_si"]
    if ok("h_fin"):
        p[9] = max(m["h_fin"], 0.0)
    if ok("swa"):
        p[4] = m["swa"]
    cot = 1.0 / np.tan(np.deg2rad(p[4]))
    dt = 0.5 * (G.TOP_WIN[0] + G.TOP_WIN[1])
    if ok("cd_t"):
        p[3] = m["cd_t"] + 2.0 * dt * cot
    if ok("cd_hm"):
        p[2] = m["cd_hm"] - p[3]
    if ok("bow_dev"):
        d = p[8]
        gt = _gauss_mean(G.TOP_WIN[0] / d, G.TOP_WIN[1] / d, p[6])
        gb = _gauss_mean(G.BOT_WIN[0], G.BOT_WIN[1], p[6])
        gm = _gauss_mean(G.MID_WIN[0], G.MID_WIN[1], p[6])
        cb = 0.5 * (G.BOT_WIN[0] + G.BOT_WIN[1]) * d
        c = gm - (gt + (gb - gt) * (0.5 * d - dt) / (cb - dt))
        if abs(c) > 0.1:
            p[5] = m["bow_dev"] / c
    if ok("cd_sti_m", "cd_m"):
        p[10] = m["cd_sti_m"] - m["cd_m"]
    if ok("w_aa", "w_fin", "d_si", "d_sti"):
        dm = 0.5 * (m["d_si"] + m["d_sti"])
        if dm - dt > 5.0:
            p[12] = (m["w_fin"] - m["w_aa"]) / ((dm - dt) / G.AA_TAP_REF)
        p[11] = m["w_aa"] - p[12] * dt / G.AA_TAP_REF
    p = np.clip(p, FIT_LO, FIT_HI)
    if ok("cd_b10"):
        z = -p[8] + np.linspace(0.0, G.B10_WIN, 101)
        best = None
        for r in np.linspace(0.0, FIT_HI[7], 31):
            q = p.copy()
            q[7] = r
            v = float(np.mean(G.trench_cd(q, z, "aa")))
            if best is None or abs(v - m["cd_b10"]) < best[0]:
                best = (abs(v - m["cd_b10"]), r)
        p[7] = best[1]
    return make_feasible(p)
