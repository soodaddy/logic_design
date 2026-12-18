"""GAA OCD recipe tools (SPEC v2.0 G3, owner: OCD expert): sensitivity / Cramer-Rao analysis on the
15 generator parameters AND on the logic metrics, the classic OCD baseline (CLASSIC_FREE 11-parameter
trapezoid / equal-Lg model: library search + LM), generic RCWA-in-the-loop regression with an optional
Gaussian prior, voxel -> 15-parameter projection (hybrid recipe) and goodness of fit.

Noise weighting: identical to the contact hole (ocdvox.recipe.Whitener / gof, full instrument-noise
covariance of ocdvox.spectra.noise_cov: white + low-rank wavelength-correlated terms).  chi2 = mean of
the whitened squared residual over the 5 x 49 points (~1 for a perfect model).

Physical feasibility: gaa_geometry.validate_params rejects process-impossible parameter sets (Lg < 9,
inner spacer < 2.5, trench CD < 8, ...).  The regressions therefore evaluate the spectrum at the
feasible point p_f on the segment anchor -> p (bisection, anchor = feasible start) and append one
penalty residual PENALTY * ||(p - p_f)/range||; this is continuous in p and zero inside the feasible set.

Metric conventions (SPEC G1): metrics are always gaa_geometry.logic_metrics(gaa_voxel.extract_profile(frac));
parameter results are voxelised first (metrics_of_params).  metric_errors() gives RMSE / bias / 3 sigma
(3 x RMSE = total |pred - true| 3 sigma incl. bias) and pass = 3 x RMSE <= CONTROL_LIMITS.

API
---
    PARAM_NAMES, LO, HI, RANGE, NOMINAL, CLASSIC_FREE, CLASSIC_FIXED, DEFAULT_STEPS, FIT_LO, FIT_HI
    jacobian(params, steps=None, idx=None, workers=1, harmonics=None, pool=None) -> (5, W, P)
    metric_jacobian(params, idx=None, steps=None, source="voxel") -> dict(names, G (M, P), m0)
    profile_jacobian(params, idx=None, steps=None) -> dict(z, <key> (NZ, P))
    sensitivity_report(params=NOMINAL, level=1, J=None, workers=1, harmonics=None, free_idx=None,
                       pool=None, classic=True) -> dict (see docstring)
    gof(meas, sim, level=1) -> dict(chi2, chi2_diag, gof_r2, rms_by_channel)
    refine(meas, init_params, free_idx, prior_mu=None, prior_sigma=None, level=1, max_nfev=10, ...)
    classic_params(x11, base=None) -> (15,)
    ClassicLibrary(path).build(n, seed, workers) / .load() / .search(meas) / .fit(meas)
    init_from_profile(prof) -> (15,)      analytic start from a voxel profile (logic metrics)
    project_to_params(frac, starts=None)  -> dict(params, cost, ...)   voxel -> 15 params, no RCWA
    metrics_of_params(p), metrics_of_frac(frac), metric_errors(pred, true, names=None)

Structure-generic engine (SPEC v3.0 D2, DRAM reuse)
---------------------------------------------------
The algorithmic functions (FD Jacobian, CRB / sensitivity, metric error statistics, RCWA LM `refine`,
ClassicLibrary search + LM, voxel -> parameter projection, measurement-configuration CRB) take an optional
keyword `ops`: a structure recipe module that supplies the structure constants and hooks under the same names
as this module (PARAM_NAMES, NP, LO, HI, RANGE, NOMINAL, DEFAULT_STEPS, FIT_LO, FIT_HI, PENALTY, CLASSIC_FREE /
FIXED / IRRELEVANT, METRIC_NAMES, KEY_METRICS, CONTROL_LIMITS, LIMIT_SETS, OBSERVABLE / PRIOR / WEAK_METRICS,
PROFILE_JAC_KEYS, CONFIG_ANGLES, PHASE_SIGMAS, G (geometry module), gs (spectra module), feasible(p),
_sim(p, harmonics), _harm(h), _gv(), metrics_of_params(p), init_from_profile(prof), classic_params(x),
_jones_task).  ops=None -> this module (GAA, unchanged behaviour).  ocdvox.dram_recipe is the DRAM ops
module; multiprocessing tasks carry the ops module name so the workers re-import it.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

from ocdvox import gaa_geometry as G
from ocdvox import gaa_spectra as gs
from ocdvox.recipe import Whitener, gof  # noqa: F401  (same noise weighting as the contact hole)

_SELF = sys.modules[__name__]   # default structure ops module (GAA)

PARAM_NAMES = G.PARAM_NAMES
NP = G.N_PARAMS
LO = np.asarray(G.PARAM_LO, np.float64)
HI = np.asarray(G.PARAM_HI, np.float64)
RANGE = HI - LO
CLASSIC_FREE = tuple(G.CLASSIC_FREE)
CLASSIC_FIXED = tuple(G.CLASSIC_FIXED)
CLASSIC_IRRELEVANT = tuple(G.CLASSIC_IRRELEVANT)
# sensitivity / CRB nominal = logic expert's NOMINAL (its only slice-aligned interface z = 25.0 is
# handled exactly by the G4 optical-layer split; FD h vs h/2 checked in the report)
NOMINAL = np.asarray(G.NOMINAL, np.float64).copy()

# finite-difference steps (physical units, ~1-5 % of the range; voxelize is exact-area continuous).
# t_sh / t_gap use 0.1 nm: the voxel -> optical_layers split changes its sub-layer count when horizontal
# interfaces move (47/48/49 layers within +-0.05 nm), giving ~4 % FD jitter at 0.025-0.05 nm steps
# (exact_layers path: 0.01 %); 0.1 nm averages it (reports/gaa_metrology_expert.md 5, 8).
#                        t_sh t_gap w_sh w_tap h_tr cd_bot swa  foot foot_h t_spc off  tilt crv  h_sf res_w
DEFAULT_STEPS = np.array([0.1, 0.1, 0.2, 0.1, 0.2, 0.1, 0.05, 0.05, 0.1, 0.05, 0.05, 0.05, 0.05, 0.2, 0.2])
# fit bounds: generator range widened by 10 % of the range, physically clipped (res_w, h_sf >= 0 ...)
FIT_LO = np.maximum(LO - 0.1 * RANGE, [3.0, 5.0, 10.0, -1.0, 15.0, 9.0, 84.0, -3.0, 1.0, 3.0, -3.0, -1.5, -1.5,
                                       0.0, 0.0])
FIT_HI = np.minimum(HI + 0.1 * RANGE, [9.0, 13.0, 50.0, 8.0, 45.0, 25.0, 92.0, 4.0, 7.0, 9.0, 3.0, 1.5, 1.5,
                                       14.0, 14.0])
PENALTY = 1.0e3          # infeasibility penalty residual per unit range-normalised distance

METRIC_NAMES = G.METRIC_NAMES
KEY_METRICS = G.KEY_METRICS
CONTROL_LIMITS = G.CONTROL_LIMITS            # = L0 (SPEC G6 alias)
LIMIT_SETS = getattr(G, "LIMIT_SETS", {"L0": G.CONTROL_LIMITS})
WEAK_METRICS = getattr(G, "WEAK_METRICS", ())
OBSERVABLE_METRICS = getattr(G, "OBSERVABLE_METRICS", ())
PRIOR_METRICS = getattr(G, "PRIOR_METRICS", ())


def _ops(ops):
    """Structure recipe module (default: this module = GAA)."""
    return _SELF if ops is None else ops


def _ops_name(ops) -> str:
    return _ops(ops).__name__


def metric_group(k: str, ops=None) -> str:
    """SPEC G6 metric group: A1 (observable without prior), A2 (range prior needed), B (weak), '-' other."""
    M = _ops(ops)
    if k in M.OBSERVABLE_METRICS:
        return "A1"
    if k in M.PRIOR_METRICS:
        return "A2"
    if k in M.WEAK_METRICS:
        return "B"
    return "-"


def _judge(k, three_sigma, ops=None):
    """L0 / L1 judgement fields for one metric (legacy 'limit'/'pass'/'ratio' = L0)."""
    M = _ops(ops)
    d = {}
    for ln, lim in M.LIMIT_SETS.items():
        if k in lim:
            d[f"limit_{ln}"] = lim[k]
            d[f"ratio_{ln}"] = float(three_sigma) / lim[k]
            d[f"pass_{ln}"] = bool(three_sigma <= lim[k])
    if "limit_L0" in d:
        d.update(limit=d["limit_L0"], ratio=d["ratio_L0"], **{"pass": d["pass_L0"]})
    d["group"] = metric_group(k, ops)
    return d
PROFILE_JAC_KEYS = ("a_u", "lg_c", "isp_c", "w_c", "res_c", "lt_e", "sp_e", "si_c")


def _gv():
    return gs.gaa_voxel()


def _harm(h):
    return tuple(int(v) for v in (gs.HARMONICS if h is None else h))


# --------------------------------------------------------------------------- feasibility
def feasible(p) -> bool:
    return bool(G.constraint_ok(np.asarray(p, np.float64)[None])[0])


def repair(p, anchor, iters: int = 40, ops=None):
    """Feasible point on the segment anchor -> p closest to p (anchor must be feasible).
    Returns (p_feasible, range-normalised distance ||(p - p_f)/RANGE||)."""
    M = _ops(ops)
    p = np.asarray(p, np.float64)
    if M.feasible(p):
        return p.copy(), 0.0
    a = np.asarray(anchor, np.float64)
    if not M.feasible(a):
        raise ValueError("repair: anchor is not feasible")
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        t = 0.5 * (lo + hi)
        if M.feasible(a + t * (p - a)):
            lo = t
        else:
            hi = t
    q = a + lo * (p - a)
    return q, float(np.linalg.norm((p - q) / M.RANGE))


def make_feasible(p, anchor=None, ops=None):
    """Clip to the fit bounds and, if still infeasible, move towards `anchor` (default NOMINAL)."""
    M = _ops(ops)
    q = np.clip(np.asarray(p, np.float64), M.FIT_LO, M.FIT_HI)
    if M.feasible(q):
        return q
    return repair(q, M.NOMINAL if anchor is None else anchor, ops=ops)[0]


# --------------------------------------------------------------------------- simulation helpers
def _sim(p, harmonics=None):
    return gs.simulate_params(p, harmonics=_harm(harmonics))


def _sim_task(args):
    """Pool task (p, harmonics[, ops module name])."""
    p, harmonics = args[0], args[1]
    if len(args) > 2 and args[2] != __name__:
        import importlib
        return importlib.import_module(args[2])._sim(p, harmonics)
    return _sim(p, harmonics)


def _pool(workers):
    import multiprocessing as mp
    from ocdvox.database import _worker_init, set_single_thread_env
    set_single_thread_env()
    return mp.get_context("spawn").Pool(workers, initializer=_worker_init)


def _fd_points(params, steps, idx, lo=None, hi=None, ops=None):
    """Central-difference points; one-sided where p +- h leaves the fit bounds or the feasible set."""
    M = _ops(ops)
    lo = M.FIT_LO if lo is None else lo
    hi = M.FIT_HI if hi is None else hi
    pts, den = [], []
    for j in idx:
        h = steps[j]
        a = min(params[j] + h, hi[j])
        b = max(params[j] - h, lo[j])
        pp, pm = params.copy(), params.copy()
        pp[j], pm[j] = a, b
        if not M.feasible(pp):
            pp[j] = a = params[j]
        if not M.feasible(pm):
            pm[j] = b = params[j]
        if a == b:
            raise ValueError(f"no feasible FD step for {M.PARAM_NAMES[j]} at {params[j]}")
        pts += [pp, pm]
        den.append(a - b)
    return pts, np.array(den)


def _steps(steps, ops=None):
    M = _ops(ops)
    return M.DEFAULT_STEPS.copy() if steps is None else np.broadcast_to(np.asarray(steps, np.float64), (M.NP,)).copy()


def jacobian(params, steps=None, idx=None, workers: int = 1, harmonics=None, pool=None, ops=None) -> np.ndarray:
    """Central-difference Jacobian dS/dp (5, W, len(idx)) of simulate_params (RCWA, parallel)."""
    M = _ops(ops)
    p = np.asarray(params, np.float64).copy()
    idx = list(range(M.NP)) if idx is None else list(idx)
    pts, den = _fd_points(p, _steps(steps, ops), idx, ops=ops)
    tasks = [(q, M._harm(harmonics), M.__name__) for q in pts]
    if pool is not None:
        S = pool.map(_sim_task, tasks, chunksize=1)
    elif workers > 1:
        with _pool(workers) as pl:
            S = pl.map(_sim_task, tasks, chunksize=1)
    else:
        S = [_sim_task(t) for t in tasks]
    S = np.asarray(S)
    return np.moveaxis((S[0::2] - S[1::2]) / den[:, None, None], 0, -1)


# --------------------------------------------------------------------------- metrics
def metrics_of_frac(frac) -> dict:
    """Logic metrics of a voxel structure (SPEC G1: extract_profile -> logic_metrics)."""
    return G.logic_metrics(_gv().extract_profile(np.asarray(frac)))


def metrics_of_params(p) -> dict:
    return metrics_of_frac(_gv().voxelize(np.asarray(p, np.float64)))


def metric_vector(m: dict, names=METRIC_NAMES) -> np.ndarray:
    return np.array([float(m.get(k, np.nan)) for k in names], np.float64)


def metric_jacobian(params, idx=None, steps=None, source: str = "voxel", names=None, ops=None) -> dict:
    """d(metric)/dp by central differences (no RCWA).  source 'voxel': metrics(extract_profile(
    voxelize(p))) (SPEC G1 scoring path); 'true': <geometry>.true_metrics (0.05 nm analytic; its
    midpoint quantisation needs >= 0.1 nm steps, so steps are max(step, 5 % range) there)."""
    M = _ops(ops)
    names = M.METRIC_NAMES if names is None else names
    p = np.asarray(params, np.float64)
    idx = list(range(M.NP)) if idx is None else list(idx)
    st = _steps(steps, ops)
    if source == "true":
        st = np.maximum(st, 0.05 * M.RANGE)
        fm = M.G.true_metrics
    elif source == "voxel":
        fm = M.metrics_of_params
    else:
        raise ValueError(source)
    pts, den = _fd_points(p, st, idx, ops=ops)
    Mv = np.array([metric_vector(fm(q), names) for q in pts])
    return dict(names=list(names), G=((Mv[0::2] - Mv[1::2]) / den[:, None]).T, m0=metric_vector(fm(p), names),
                source=source)


def profile_jacobian(params, idx=None, steps=None, ops=None) -> dict:
    """d(extract_profile(voxelize(p)))/dp (NZ, P) per profile key (cheap, no RCWA)."""
    M = _ops(ops)
    p = np.asarray(params, np.float64)
    idx = list(range(M.NP)) if idx is None else list(idx)
    pts, den = _fd_points(p, _steps(steps, ops), idx, ops=ops)
    gv = M._gv()
    prof = [gv.extract_profile(gv.voxelize(q)) for q in pts]
    out = dict(z=M.G.z_centers())
    for k in M.PROFILE_JAC_KEYS:
        a = np.stack([np.asarray(pr[k], np.float64) for pr in prof])
        out[k] = ((a[0::2] - a[1::2]) / den[:, None]).T
    return out


def metric_errors(pred, true, names=None, limits=None, ops=None) -> dict:
    """Per-metric error statistics.  pred / true: lists of metric dicts (or (n, M) arrays in `names`
    order).  Rows where either side is non-finite are excluded (counted in n_invalid).

    rmse, bias (mean pred - true), std, three_sigma = 3 x rmse (total |error| 3 sigma incl. bias),
    three_sigma_precision = 3 x std, abs_max, limit_L0/L1, ratio_L0/L1, pass_L0/L1 (three_sigma <= limit;
    SPEC G6 LIMIT_SETS; legacy limit/ratio/pass = L0), group (A1/A2/B).  'ok_rate': fraction of predictions whose
    metric extraction succeeded (GAA: 3 sheets found)."""
    M = _ops(ops)
    names = M.METRIC_NAMES if names is None else names

    def arr(x):
        if isinstance(x, np.ndarray):
            return x.astype(np.float64)
        return np.array([metric_vector(m, names) for m in x])
    P, T = arr(pred), arr(true)
    out = {}
    for j, k in enumerate(names):
        e = P[:, j] - T[:, j]
        ok = np.isfinite(e)
        d = dict(n=int(ok.sum()), n_invalid=int((~ok).sum()))
        if ok.sum():
            ee = e[ok]
            rmse = float(np.sqrt(np.mean(ee ** 2)))
            d.update(rmse=rmse, bias=float(ee.mean()), std=float(ee.std()), three_sigma=3 * rmse,
                     three_sigma_precision=3 * float(ee.std()), abs_max=float(np.abs(ee).max()))
            d.update(_judge(k, 3 * rmse, ops))
        else:
            d["group"] = metric_group(k, ops)
        out[k] = d
    if not isinstance(pred, np.ndarray):
        out["_ok_rate"] = float(np.mean([bool(m.get("ok", False)) for m in pred])) if len(pred) else None
    for ln in M.LIMIT_SETS:
        lim = [k for k in names if f"pass_{ln}" in out[k]]
        out[f"_n_pass_{ln}"] = int(sum(out[k][f"pass_{ln}"] for k in lim))
        out[f"_n_limited_{ln}"] = len(lim)
        for grp in ("A1", "A2", "B"):
            gk = [k for k in lim if out[k]["group"] == grp]
            out[f"_pass_{ln}_{grp}"] = f"{sum(out[k][f'pass_{ln}'] for k in gk)}/{len(gk)}"
    out["_n_pass"], out["_n_limited"] = out.get("_n_pass_L0", 0), out.get("_n_limited_L0", 0)
    out["_key_pass"] = {k: out[k].get("pass") for k in M.KEY_METRICS if k in out}
    return out


# --------------------------------------------------------------------------- sensitivity / CRB
def _crb_block(J, idx, w, Gm, prior=False, ops=None):
    """Fisher / CRB for the free set idx from the whitened Jacobian. Gm: metric Jacobian (M, P)."""
    M = _ops(ops)
    Jw = w(J)                                           # (5W, P)
    F = Jw.T @ Jw
    if prior:
        F = F + np.diag(12.0 / M.RANGE[idx] ** 2)      # uniform generator range as Gaussian prior
        cov = np.linalg.inv(F)
    else:
        cov = np.linalg.pinv(F, rcond=1e-13)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    corr = cov / np.outer(np.maximum(sd, 1e-300), np.maximum(sd, 1e-300))
    Cm = Gm @ cov @ Gm.T
    msd = np.sqrt(np.clip(np.diag(Cm), 0, None))
    return F, cov, sd, corr, msd


def _metric_table(names, m3, limits=None, ops=None):
    out = {}
    for k, v in zip(names, m3):
        d = dict(crb_3sigma=float(v))
        d.update(_judge(k, float(v), ops))
        out[k] = d
    return out


def sensitivity_report(params=None, level: float = 1.0, J=None, workers: int = 1, harmonics=None,
                       free_idx=None, pool=None, classic: bool = True, weak_frac: float = 0.1,
                       corr_thr: float = 0.95, metric_source: str = "voxel", with_profile: bool = True,
                       ops=None) -> dict:
    """Noise-normalised sensitivity and Cramer-Rao analysis at `params` (default NOMINAL).

    Returns dict:
      params, param_names, free_idx, level, harmonics
      sens_norm[channel][j] : ||dS_c/dp_j / sigma|| (diagonal sigma) per channel = noise sigmas per unit
      sens_total[j]         : ||L^-1 dS/dp_j|| (full covariance);  sens_per_range = x (HI - LO)
      crb_3sigma[j]         : 3 sqrt((J^T S^-1 J)^-1)_jj, all free params floating, no prior
      crb_3sigma_single[j]  : 3 / sens_total (only p_j floating)
      crb_3sigma_prior[j]   : with the generator range as Gaussian prior (sigma = range / sqrt 12)
      corr, corr_prior      : CRB correlation matrices;  top_corr: |corr| > 0.9 pairs
      fisher_eig (range-normalised), n_unobservable_dirs (full-range change < 1 sigma), weakest_dirs
      metrics               : {metric: crb_3sigma, limit, ratio, pass} (no prior)
      metrics_prior         : same with the range prior
      weak, weak_prior      : weakly observable parameters (3 sigma > weak_frac of range, or |corr| > corr_thr)
      profile_crb_3sigma(_prior) : CRB propagated to extract_profile keys (NZ,) (with_profile)
      classic               : (classic=True) the same for the CLASSIC_FREE model, plus
                              'model_error': linearised bias of the classic model when the CLASSIC_FIXED
                              parameters follow the generator distribution (truth != 0):
                              metric bias RMS, its ratio to the control limit and the expected chi2 excess.
      J (5, W, P), spectrum (5, W), metric_jacobian (M, P)
    """
    M = _ops(ops)
    p = M.NOMINAL.copy() if params is None else np.asarray(params, np.float64).copy()
    idx = list(range(M.NP)) if free_idx is None else list(free_idx)
    harm = M._harm(harmonics)
    if J is None:
        J = jacobian(p, idx=idx, workers=workers, harmonics=harm, pool=pool, ops=ops)
    S0 = M._sim(p, harm)
    w = Whitener(S0, level)
    sigd = w.sigma
    sens_c = np.sqrt(((J / sigd[..., None]) ** 2).sum(axis=1))      # (5, P)
    Jw = w(J)
    sens_tot = np.sqrt((Jw ** 2).sum(axis=0))
    mj = metric_jacobian(p, idx=idx, source=metric_source, ops=ops)
    Gm, mnames = np.nan_to_num(mj["G"]), mj["names"]
    F, cov, sd, corr, msd = _crb_block(J, idx, w, Gm, ops=ops)
    _, cov_p, sd_p, corr_p, msd_p = _crb_block(J, idx, w, Gm, prior=True, ops=ops)
    Dn = np.diag(M.RANGE[idx])
    ev, evec = np.linalg.eigh(Dn @ F @ Dn)
    names = [M.PARAM_NAMES[j] for j in idx]
    weak, weak_prior, top = [], [], []
    for k, j in enumerate(idx):
        reasons = []
        if 3 * sd[k] > weak_frac * M.RANGE[j]:
            reasons.append(f"CRB 3sigma {3 * sd[k]:.3g} > {weak_frac:.0%} of range {M.RANGE[j]:.3g}")
        offd = np.abs(corr[k]).copy()
        offd[k] = 0
        if offd.max() > corr_thr:
            reasons.append(f"|corr| {offd.max():.3f} with {names[int(offd.argmax())]}")
        if reasons:
            weak.append(dict(name=names[k], reason="; ".join(reasons)))
        if 3 * sd_p[k] > weak_frac * M.RANGE[j]:
            weak_prior.append(dict(name=names[k], crb3=float(3 * sd_p[k]), rel_range=float(3 * sd_p[k] / M.RANGE[j])))
        for l2 in range(k + 1, len(idx)):
            if abs(corr[k, l2]) > 0.9:
                top.append(dict(a=names[k], b=names[l2], corr=float(corr[k, l2]), corr_prior=float(corr_p[k, l2])))
    top.sort(key=lambda d: -abs(d["corr"]))
    weakest = []
    for e_, v_ in zip(ev[:4], evec.T[:4]):
        comp = sorted(zip(names, v_), key=lambda t: -abs(t[1]))[:4]
        weakest.append(dict(sigma_per_range=float(np.sqrt(max(e_, 0))), components={n: float(c) for n, c in comp}))
    rep = dict(params=p.tolist(), param_names=names, free_idx=idx, level=level, harmonics=list(harm),
               sens_norm={M.gs.CHANNELS[c]: sens_c[c].tolist() for c in range(M.gs.N_CH)},
               sens_total=sens_tot.tolist(), sens_per_range=(sens_tot * M.RANGE[idx]).tolist(),
               crb_3sigma=(3 * sd).tolist(), crb_3sigma_single=(3 / np.maximum(sens_tot, 1e-30)).tolist(),
               crb_rel_range=(3 * sd / M.RANGE[idx]).tolist(), crb_3sigma_prior=(3 * sd_p).tolist(),
               corr=corr.tolist(), corr_prior=corr_p.tolist(), top_corr=top,
               fisher_eig=ev.tolist(), cond=float(ev.max() / max(ev.min(), 1e-300)),
               n_unobservable_dirs=int(np.sum(np.sqrt(np.clip(ev, 0, None)) < 1.0)), weakest_dirs=weakest,
               metrics=_metric_table(mnames, 3 * msd, ops=ops), metrics_prior=_metric_table(mnames, 3 * msd_p, ops=ops),
               metric_names=mnames, metric_source=metric_source, metric_nominal=mj["m0"].tolist(),
               weak=weak, weak_prior=weak_prior, J=J, spectrum=S0, metric_jacobian=Gm)
    if with_profile:
        try:
            Gp = profile_jacobian(p, idx, ops=ops)
            rep["profile_crb_3sigma"] = _prop_profile(Gp, cov, ops=ops)
            rep["profile_crb_3sigma_prior"] = _prop_profile(Gp, cov_p, ops=ops)
        except ImportError:
            pass
    if classic and free_idx is None:
        rep["classic"] = _classic_block(J, w, Gm, mnames, p, ops=ops)
    return rep


def _prop_profile(Gp, C, ops=None):
    out = {"z": Gp["z"].tolist()}
    for k in _ops(ops).PROFILE_JAC_KEYS:
        Gk = Gp[k]
        bad = ~np.isfinite(Gk).all(axis=1)
        G0 = np.nan_to_num(Gk)
        v = 3 * np.sqrt(np.clip(np.einsum("zi,ij,zj->z", G0, C, G0), 0, None))
        v[bad] = np.nan
        out[k] = v.tolist()
    return out


CLASSIC_MODEL_ERROR_NOTE = ("linearised at the report point: truth foot ~ U(-1.5, 2.5), isp_tilt, isp_crv ~ U(-1, 1) "
                            "while the classic model fixes them to 0; bias_rms = RMS metric error from absorbing "
                            "them into the 11 free params; total_3sigma = sqrt((3 bias_rms)^2 + CRB3^2)")


def _classic_block(J, w, Gm, mnames, p, ops=None):
    """CRB of the classic model and its linearised model error (columns of the full J)."""
    M = _ops(ops)
    cf, fx = list(M.CLASSIC_FREE), list(M.CLASSIC_FIXED)
    Jf, Jx = J[..., cf], J[..., fx]
    F, cov, sd, corr, msd = _crb_block(Jf, cf, w, Gm[:, cf], ops=ops)
    _, _, sd_p, corr_p, msd_p = _crb_block(Jf, cf, w, Gm[:, cf], prior=True, ops=ops)
    names = [M.PARAM_NAMES[j] for j in cf]
    top = []
    for a in range(len(cf)):
        for b in range(a + 1, len(cf)):
            if abs(corr[a, b]) > 0.9:
                top.append(dict(a=names[a], b=names[b], corr=float(corr[a, b])))
    top.sort(key=lambda d: -abs(d["corr"]))
    # linearised model error: truth has fixed-parameter deviations v = p_fix - 0 ~ generator distribution;
    # LS fit of the free params absorbs K v, K = (Jf' Jf)^-1 Jf' Jx (whitened); metric error =
    # Gm_f K v - Gm_x v ; residual (I - P_f) Jx v -> chi2 excess.
    Jfw, Jxw = w(Jf), w(Jx)
    K = np.linalg.lstsq(Jfw, Jxw, rcond=None)[0]                     # (n_free, n_fixed)
    A = Gm[:, cf] @ K - Gm[:, fx]                                     # (M, n_fixed)
    mu = 0.5 * (M.LO[fx] + M.HI[fx])                                  # truth mean of the fixed params
    Ev = np.outer(mu, mu) + np.diag(M.RANGE[fx] ** 2 / 12.0)          # E[v v'] (classic value 0)
    bias_rms = np.sqrt(np.clip(np.einsum("mi,ij,mj->m", A, Ev, A), 0, None))
    Rres = Jxw - Jfw @ K
    chi2_excess = float(np.trace(Rres @ Ev @ Rres.T) / Jfw.shape[0])
    per_unit = {M.PARAM_NAMES[j]: {k: float(A[m, c]) for m, k in enumerate(mnames) if k in M.KEY_METRICS}
                for c, j in enumerate(fx)}
    me = {}
    for m, k in enumerate(mnames):
        d = dict(bias_rms=float(bias_rms[m]), total_3sigma=float(np.sqrt(9 * bias_rms[m] ** 2 + (3 * msd[m]) ** 2)))
        d.update(_judge(k, d["total_3sigma"], ops))
        me[k] = d
    return dict(param_names=names, free_idx=cf, fixed_idx=fx, crb_3sigma=(3 * sd).tolist(),
                crb_3sigma_prior=(3 * sd_p).tolist(), corr=corr.tolist(), top_corr=top,
                metrics=_metric_table(mnames, 3 * msd, ops=ops), metrics_prior=_metric_table(mnames, 3 * msd_p, ops=ops),
                model_error=dict(
                    note=M.CLASSIC_MODEL_ERROR_NOTE,
                    metrics=me, chi2_excess_mean=chi2_excess, metric_per_unit_fixed=per_unit,
                    free_param_shift_per_unit={M.PARAM_NAMES[j]: dict(zip(names, K[:, c].tolist()))
                                               for c, j in enumerate(fx)}))


# --------------------------------------------------------------------------- regression
def refine(meas_spec, init_params, free_idx, prior_mu=None, prior_sigma=None, level: float = 1.0,
           max_nfev: int = 10, harmonics=None, fixed=None, steps=None, bounds=None, verbose: bool = False,
           ftol: float = 1e-4, xtol: float = 1e-4, pool=None, ops=None) -> dict:
    """Noise-weighted nonlinear least squares with RCWA in the loop (scipy least_squares TRF = bounded
    LM-type trust region), forward-difference Jacobian (DEFAULT_STEPS; residual at x cached, so one
    iteration = 1 + len(free) RCWA solves).

    meas_spec (5, W); init_params (NP,); free_idx: indices to fit, the rest stay at init_params (or
    `fixed` (NP,)).  prior_mu / prior_sigma (NP,): optional Gaussian prior (MAP) appended as
    (x - mu)/sigma for the free parameters.  Infeasible trial points: spectrum at the feasible point on
    the segment from the (feasible) start + penalty residual (module docstring).
    pool: optional multiprocessing pool -> the FD Jacobian columns are simulated in parallel
    (single-sample use; batch evaluations parallelise over samples instead).

    Returns dict(params, chi2, gof_r2, chi2_diag, chi2_init, prior_chi2, nsim, nfev, time_s, success,
    status, sim (5, W), sim_init, init_params, free_idx, cov_3sigma, infeasible_evals)."""
    from scipy.optimize import least_squares

    M = _ops(ops)
    NPm = M.NP
    meas = np.asarray(meas_spec, np.float64)
    harm = M._harm(harmonics)
    p0 = np.asarray(init_params, np.float64).copy()
    free = np.asarray(list(free_idx), int)
    if fixed is not None:
        p0 = np.where(np.isin(np.arange(NPm), free), p0, np.asarray(fixed, np.float64))
    lo, hi = (M.FIT_LO, M.FIT_HI) if bounds is None else bounds
    lo, hi = np.asarray(lo, np.float64)[free], np.asarray(hi, np.float64)[free]
    p0[free] = np.clip(p0[free], lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))
    if not M.feasible(p0):
        anchor = M.NOMINAL.copy()
        anchor[~np.isin(np.arange(NPm), free)] = p0[~np.isin(np.arange(NPm), free)]
        if not M.feasible(anchor):
            raise ValueError("refine: infeasible start and the fixed parameters do not admit NOMINAL")
        p0 = repair(p0, anchor, ops=ops)[0]
    x0 = p0[free].copy()
    st = _steps(steps, ops)[free]
    w = Whitener(meas, level)
    cache, nsim, ninf = {}, [0], [0]
    t0 = time.time()

    def full(x):
        p = p0.copy()
        p[free] = x
        return p

    def sim(x):
        key = x.tobytes()
        if key not in cache:
            pf, dist = repair(full(x), p0, ops=ops)
            if dist > 0:
                ninf[0] += 1
            cache[key] = (M._sim(pf, harm), dist)
            nsim[0] += 1
        return cache[key]

    use_prior = prior_mu is not None
    if use_prior:
        pmu = np.asarray(prior_mu, np.float64)[free]
        psd = np.asarray(prior_sigma, np.float64)[free]

    def fun(x):
        s, dist = sim(x)
        r = np.concatenate([w(meas - s), [M.PENALTY * dist]])
        return np.concatenate([r, (x - pmu) / psd]) if use_prior else r

    def jac(x):
        f0 = fun(x)
        Jm = np.empty((f0.size, free.size))
        xs_l, h_l = [], []
        for k in range(free.size):
            xs = x.copy()
            h = st[k] if x[k] + st[k] <= hi[k] else -st[k]
            xs[k] += h
            xs_l.append(xs)
            h_l.append(h)
        if pool is not None:
            todo = [xs for xs in xs_l if xs.tobytes() not in cache]
            rep = [repair(full(xs), p0, ops=ops) for xs in todo]
            S = pool.map(_sim_task, [(q, harm, M.__name__) for q, _ in rep], chunksize=1)
            for xs, (q, dist), s_ in zip(todo, rep, S):
                cache[xs.tobytes()] = (np.asarray(s_), dist)
                nsim[0] += 1
                ninf[0] += int(dist > 0)
        for k, (xs, h) in enumerate(zip(xs_l, h_l)):
            Jm[:, k] = (fun(xs) - f0) / h
        return Jm

    chi2_init = gof(meas, sim(x0)[0], whitener=w)["chi2"]
    res = least_squares(fun, x0, jac=jac, bounds=(lo, hi), method="trf", x_scale="jac",
                        max_nfev=max_nfev, ftol=ftol, xtol=xtol, verbose=2 if verbose else 0)
    s_best, dist = sim(res.x)
    pbest = repair(full(res.x), p0, ops=ops)[0]
    g = gof(meas, s_best, whitener=w)
    try:
        Jd = res.jac[:meas.size]
        cov = np.linalg.pinv(Jd.T @ Jd)
        c3 = (3 * np.sqrt(np.clip(np.diag(cov), 0, None))).tolist()
    except Exception:
        c3 = None
    prior_chi2 = float(np.sum(((res.x - pmu) / psd) ** 2)) if use_prior else 0.0
    return dict(params=pbest, chi2=g["chi2"], gof_r2=g["gof_r2"], chi2_diag=g["chi2_diag"], nsim=nsim[0],
                chi2_init=chi2_init, prior_chi2=prior_chi2, sim_init=sim(x0)[0], nfev=int(res.nfev),
                time_s=time.time() - t0, success=bool(res.success), status=int(res.status), sim=s_best,
                init_params=p0, free_idx=free.tolist(), cov_3sigma=c3, infeasible_evals=ninf[0],
                final_infeasible_dist=float(dist))


# --------------------------------------------------------------------------- classic OCD
def classic_params(x11, base=None, ops=None) -> np.ndarray:
    """Classic model: CLASSIC_FREE values -> full params with CLASSIC_FIXED = 0 and CLASSIC_IRRELEVANT at
    NOMINAL (GAA: 11 free, foot = isp_tilt = isp_crv = 0, foot_h at NOMINAL)."""
    M = _ops(ops)
    p = M.NOMINAL.copy() if base is None else np.asarray(base, np.float64).copy()
    p[list(M.CLASSIC_FIXED)] = 0.0
    p[list(M.CLASSIC_IRRELEVANT)] = M.NOMINAL[list(M.CLASSIC_IRRELEVANT)]
    p[list(M.CLASSIC_FREE)] = x11
    return p


def classic_projection(p, ops=None) -> np.ndarray:
    """The classic-model point with the same free values as p (oracle start: truth's classic projection),
    made feasible."""
    M = _ops(ops)
    q = M.classic_params(np.asarray(p, np.float64)[list(M.CLASSIC_FREE)])
    return q if M.feasible(q) else repair(q, M.classic_params(M.NOMINAL[list(M.CLASSIC_FREE)]), ops=ops)[0]


class ClassicLibrary:
    """Classic OCD baseline: library of the classic model (GAA: trapezoid trench, equal Lg in all gaps, no
    footing) over the CLASSIC_FREE parameters (Latin hypercube in the generator range, GAA: res_w = 0 for
    half of the entries like the generator, physically infeasible entries dropped), nearest-neighbour
    search on the whitened chi2, then RCWA-in-the-loop LM of the free parameters with diverse restarts.
    Subclasses set `ops` (structure recipe module) and may override `design`."""

    ops = None
    default_path = "data/gaa/classic_lib.npz"
    tag = "gaa-classic"

    def __init__(self, path: str | None = None):
        self.path = path or self.default_path
        self.params = None
        self.spectra = None

    @property
    def M(self):
        return _ops(self.ops)

    def _fingerprint(self, harmonics):
        M = self.M
        return M._sim(M.classic_params(M.NOMINAL[list(M.CLASSIC_FREE)]), harmonics)

    def is_valid(self, n: int | None = None, harmonics=None) -> bool:
        if not os.path.exists(self.path):
            return False
        d = np.load(self.path)
        if n is not None and int(d["n_requested"]) != n:
            return False
        if tuple(d["harmonics"]) != self.M._harm(harmonics) or str(d["layering"]) != self.M.gs.layering():
            return False
        return bool(np.max(np.abs(self._fingerprint(harmonics) - d["fingerprint"])) < 1e-7)

    @staticmethod
    def design(n: int, seed: int = 11) -> np.ndarray:
        """Feasible classic-model parameter sets (<= n): LHS over CLASSIC_FREE, res_w = 0 for half."""
        from scipy.stats import qmc
        cf = list(CLASSIC_FREE)
        m = int(np.ceil(n * 1.25))
        u = qmc.LatinHypercube(d=len(cf), seed=seed).random(m)
        P = np.stack([classic_params(LO[cf] + RANGE[cf] * ui) for ui in u])
        P[np.random.default_rng(seed + 1).random(m) < G.P_RES_ZERO, 14] = 0.0
        P = P[G.constraint_ok(P)]
        return P[:n]

    def build(self, n: int = 1500, seed: int = 11, workers: int = 8, harmonics=None, force: bool = False,
              verbose: bool = True, pool=None) -> "ClassicLibrary":
        M = self.M
        harm = M._harm(harmonics)
        if not force and self.is_valid(n, harm):
            self.load()
            if verbose:
                print(f"[{self.tag}] library cached: {self.path} ({len(self.params)} entries)", flush=True)
            return self
        P = self.design(n, seed)
        t0 = time.time()
        tasks = [(p, harm, M.__name__) for p in P]
        if pool is not None:
            S = pool.map(_sim_task, tasks, chunksize=2)
        elif workers > 1:
            with _pool(workers) as pl:
                S = pl.map(_sim_task, tasks, chunksize=2)
        else:
            S = [_sim_task(t) for t in tasks]
        dt = time.time() - t0
        self.params, self.spectra = P, np.asarray(S, np.float64)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        np.savez(self.path, params=P, spectra=self.spectra, seed=seed, n_requested=n, harmonics=np.array(harm),
                 factorization=np.array(M.gs.FACTORIZATION), layering=np.array(M.gs.layering()),
                 fingerprint=self._fingerprint(harm), build_s=dt)
        self.build_s = dt
        if verbose:
            print(f"[{self.tag}] built {len(P)} entries in {dt:.0f}s -> {self.path}", flush=True)
        return self

    def load(self) -> "ClassicLibrary":
        d = np.load(self.path)
        self.params, self.spectra = d["params"], d["spectra"]
        return self

    def search(self, meas, level: float = 1.0, k: int = 1):
        meas = np.asarray(meas, np.float64)
        w = Whitener(meas, level)
        chi2 = np.mean(w(self.spectra - meas[None]) ** 2, axis=1)
        order = np.argsort(chi2)[:k]
        return self.params[order], chi2[order]

    def fit(self, meas, level: float = 1.0, max_nfev: int = 8, n_starts: int = 1, harmonics=None,
            retry_chi2: float = 3.0, max_retries: int = 2, retry_nfev: int = 5, pool_k: int = 40,
            min_dist: float = 0.2) -> dict:
        """Library search + LM over the classic parameters with diverse restarts when chi2 stays >
        retry_chi2 (same logic as the contact-hole recipe.ClassicLibrary.fit)."""
        M, ops = self.M, self.ops
        t0 = time.time()
        cand, chis = self.search(meas, level, k=pool_k)
        cf = list(M.CLASSIC_FREE)
        tried = []

        def pick():
            for p0, c0 in zip(cand, chis):
                x = p0[cf] / M.RANGE[cf]
                if all(np.linalg.norm(x - t) > min_dist for t in tried):
                    tried.append(x)
                    return p0, c0
            return None

        best, nsim_tot, used = None, 0, 0
        plan = [max_nfev] * max(1, n_starts) + [retry_nfev] * max(0, max_retries)
        for k, nf in enumerate(plan):
            if k >= max(1, n_starts) and best["chi2"] <= retry_chi2:
                break
            s = pick()
            if s is None:
                break
            p0, c0 = s
            r = refine(meas, p0, M.CLASSIC_FREE, level=level, max_nfev=nf, harmonics=harmonics,
                       fixed=M.classic_params(p0[cf]), ops=ops)
            r["lib_params"], r["lib_chi2"] = p0, float(c0)
            nsim_tot += r["nsim"]
            used += 1
            if best is None or r["chi2"] < best["chi2"]:
                best = r
        if best["chi2"] > retry_chi2 and best["status"] == 0 and max_retries > 0:
            r = refine(meas, best["params"], M.CLASSIC_FREE, level=level, max_nfev=retry_nfev, harmonics=harmonics,
                       fixed=best["params"], ops=ops)
            nsim_tot += r["nsim"]
            if r["chi2"] < best["chi2"]:
                r["lib_params"], r["lib_chi2"] = best["lib_params"], best["lib_chi2"]
                best = r
        best["time_s"] = time.time() - t0
        best["n_starts_used"] = used
        best["nsim_total"] = nsim_tot
        return best


# --------------------------------------------------------------------------- voxel -> parameters
def init_from_profile(prof) -> np.ndarray:
    """Analytic 15-parameter start from a voxel profile (extract_profile dict) via the logic metrics:
    t_sh, t_gap = sheet / gap means; W(z) line through the per-sheet widths -> w_sh, w_tap; trench
    straight-line fit (swa, cd_mid) -> cd_bot; foot = foot5 / exp(-(2.5/3)^2) (foot_h = 3); t_spc
    from the trench; off_i = (Lb - Lg_gap_i)/2 -> isp_off / isp_tilt / isp_crv; h_sf from lt_e below
    z = 0; res_w.  Falls back to NOMINAL entries for anything not extractable; result feasible."""
    m = G.logic_metrics(prof)
    p = NOMINAL.copy()

    def ok(*ks):
        return all(np.isfinite(m.get(k, np.nan)) for k in ks)
    if ok("t_sh1", "t_sh2", "t_sh3"):
        p[0] = np.mean([m["t_sh1"], m["t_sh2"], m["t_sh3"]])
    if ok("t_gap1", "t_gap2", "t_gap3"):
        p[1] = np.mean([m["t_gap1"], m["t_gap2"], m["t_gap3"]])
    if ok("h_tr"):
        p[4] = m["h_tr"]
    if ok("swa"):
        p[6] = m["swa"]
    cot = 1.0 / np.tan(np.deg2rad(p[6]))
    if ok("cd_mid", "h_tr"):
        p[5] = m["cd_mid"] + 2.0 * 0.5 * m["h_tr"] * cot
    p[8] = NOMINAL[8]
    if ok("foot5"):
        p[7] = m["foot5"] / np.exp(-(2.5 / p[8]) ** 2)
    if ok("t_spc"):
        p[9] = m["t_spc"]
    Lb = m["cd_side"] if ok("cd_side") else p[5] + p[7]
    if ok("Lg_gap1", "Lg_gap2", "Lg_gap3"):
        off = 0.5 * (Lb - np.array([m["Lg_gap1"], m["Lg_gap2"], m["Lg_gap3"]]))
        p[10] = off.mean()
        p[11] = 0.5 * (off[0] - off[2])
        p[12] = off[1] - 0.5 * (off[0] + off[2])
    if ok("W_sh1", "W_sh2", "W_sh3", "z_ts"):
        per = p[0] + p[1]
        zc = np.array([(j + 1) * per - 0.5 * p[0] for j in range(3)])
        b, a = np.polyfit(zc, [m["W_sh1"], m["W_sh2"], m["W_sh3"]], 1)
        zts = 3 * per
        p[2] = a + b * zts
        p[3] = -b * zts
    if ok("res_w"):
        p[14] = max(m["res_w"], 0.0) if m["res_w"] > 0.5 else 0.0
    if "lt_e" in prof and Lb > 0:
        e = np.asarray(prof["z_edges"], np.float64)
        dz = e[:-1] - e[1:]
        zc_ = 0.5 * (e[:-1] + e[1:])
        lte = np.nan_to_num(np.asarray(prof["lt_e"], np.float64))
        below = zc_ < 0
        p[13] = float(np.sum(np.clip(lte[below] / Lb, 0, 1) * dz[below]))
    return make_feasible(p)


def project_to_params(frac_target, starts=None, max_nfev: int = 100, free_idx=None, base=None, ops=None) -> dict:
    """Project a (predicted) voxel structure onto the generator parameters, no RCWA:
    p* = argmin ||voxelize(p) - frac||^2 over the (mirror-symmetric) corner quadrant (NZ x NY/2 x NX/2 x M),
    i.e. volume-fraction L2 matching.  voxelize is exact-area continuous -> 2-point FD TRF.  Infeasible
    trial points: repaired towards the start + penalty.  free_idx (default all) / base for partial fits.
    starts: list of (NP,) (default: init_from_profile(extract_profile(frac)) and NOMINAL).
    Returns dict(params, cost (mean squared fraction residual), nfev, start_index, time_s)."""
    from scipy.optimize import least_squares

    M = _ops(ops)
    NPm = M.NP
    gv = M._gv()
    t0 = time.time()
    qy, qx = M.G.NY // 2, M.G.NX // 2
    tgt = np.asarray(frac_target, np.float64)[:, :qy, :qx, :].ravel()
    free = np.arange(NPm) if free_idx is None else np.asarray(list(free_idx), int)
    if starts is None:
        starts = [M.init_from_profile(gv.extract_profile(np.asarray(frac_target))), M.NOMINAL.copy()]
    lo, hi = M.FIT_LO[free], M.FIT_HI[free]
    best = None
    for k, s0 in enumerate(starts):
        p0 = make_feasible(s0 if base is None else np.where(np.isin(np.arange(NPm), free), s0, base), ops=ops)

        def full(x, p0=p0):
            p = p0.copy()
            p[free] = x
            return p

        def fun(x, p0=p0):
            pf, dist = repair(full(x), p0, ops=ops)
            r = gv.voxelize(pf)[:, :qy, :qx, :].astype(np.float64).ravel() - tgt
            return np.concatenate([r, [M.PENALTY * dist]])

        x0 = np.clip(p0[free], lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
        r = least_squares(fun, x0, bounds=(lo, hi), method="trf", x_scale=M.RANGE[free], diff_step=1e-4,
                          max_nfev=max_nfev, ftol=1e-10, xtol=1e-10)
        cost = float(np.mean(r.fun[:-1] ** 2))
        if best is None or cost < best["cost"]:
            best = dict(params=repair(full(r.x), p0, ops=ops)[0], cost=cost, nfev=int(r.nfev), start_index=k)
    best["time_s"] = time.time() - t0
    return best


# --------------------------------------------------------------------------- measurement-configuration CRB (G6)
CONFIG_ANGLES = ((0.0, 0.0), (gs.ANGLE_SE, 0.0), (gs.ANGLE_SE, 90.0))
PHASE_SIGMAS = (1e-3, 3e-3, 1e-2)       # rad (1 / 3 / 10 mrad), white per wavelength


def _jones_task(args):
    """Pool task (p, harmonics[, ops module name]) -> Jones (3, W, 2, 2) at CONFIG_ANGLES."""
    p, harm = args[0], args[1]
    if len(args) > 2 and args[2] != __name__:
        import importlib
        return importlib.import_module(args[2])._jones_task((p, harm))
    return gs.jones_params(p, angles=CONFIG_ANGLES, harmonics=harm)


def _ncs(J):
    """(W,2,2) Jones -> (3, W) N, C, S with rho = r_pp / r_ss."""
    return gs.jones_to_channels(J, J)[2:]


def config_jacobians(params, idx=None, steps=None, harmonics=None, pool=None, ops=None) -> dict:
    """Jacobians of the candidate channels (central FD, one RCWA solve with the 3 incidences CONFIG_ANGLES per point):
      base  (5, W, P): the measured set (Rxx_0, Ryy_0, N/C/S at 65 deg phi = 0)
      ncs90 (3, W, P): N/C/S at 65 deg, phi = 90 (plane of incidence y-z; GAA: along the gate lines)
      phase (2, W, P): arg r_xx, arg r_yy at normal incidence (complex reflectance phase, interferometric)
    plus the values at params (S0 (5,W), ncs90_0 (3,W), r0 (2,W) complex)."""
    M = _ops(ops)
    p = np.asarray(params, np.float64).copy()
    idx = list(range(M.NP)) if idx is None else list(idx)
    pts, den = _fd_points(p, _steps(steps, ops), idx, ops=ops)
    tasks = [(q, M._harm(harmonics), M.__name__) for q in [p] + pts]
    Js = pool.map(_jones_task, tasks, chunksize=1) if pool is not None else [_jones_task(t) for t in tasks]
    Js = [np.asarray(j) for j in Js]
    j0, jp = Js[0], Js[1:]

    def chans(J):
        return gs.jones_to_channels(J[0], J[1]), _ncs(J[2]), np.stack([J[0][:, 1, 1], J[0][:, 0, 0]])
    c = [chans(J) for J in jp]
    base = np.stack([(c[2 * k][0] - c[2 * k + 1][0]) / den[k] for k in range(len(idx))], -1)
    n90 = np.stack([(c[2 * k][1] - c[2 * k + 1][1]) / den[k] for k in range(len(idx))], -1)
    ph = np.stack([np.angle(c[2 * k][2] / c[2 * k + 1][2]) / den[k] for k in range(len(idx))], -1)
    S0, N90, r0 = chans(j0)
    return dict(params=p, idx=idx, base=base, ncs90=n90, phase=ph, S0=S0, ncs90_0=N90, r0=r0)


def config_crb(cj: dict, Gm, configs=None, level: float = 1.0, ops=None) -> dict:
    """CRB of the parameters and the metrics for measurement configurations built from config_jacobians.
    Noise: base = spectra.noise_cov (full); phi = 90 N/C/S = the same NCS model (white 1.5e-3 + correlated
    offset/tilt, independent of phi = 0); phase = white sigma_phi per wavelength plus, per phase channel, an
    unknown offset and an unknown 1/lambda term (reference path length) treated as free nuisance parameters
    (profiled out, no prior).  configs: {name: (use_ncs90, sigma_phi or None)}.  Returns per config: crb3 /
    crb3_prior per parameter and metric tables (_metric_table: L0/L1 judgement, group)."""
    M = _ops(ops)
    if configs is None:
        configs = {"base": (False, None), "a_phi90": (True, None)}
        for sp in M.PHASE_SIGMAS:
            configs[f"b_phase_{sp * 1e3:g}mrad"] = (False, sp)
            configs[f"c_phi90+phase_{sp * 1e3:g}mrad"] = (True, sp)
    idx = cj["idx"]
    P = len(idx)
    W = M.gs.WAVELENGTHS.size
    wb = Whitener(cj["S0"], level)
    Fb = (lambda A: A.T @ A)(wb(cj["base"]))
    C = M.gs.noise_cov(cj["S0"], level)
    ncs_i = np.arange(2 * W, 5 * W)
    Ln = np.linalg.cholesky(C[np.ix_(ncs_i, ncs_i)])
    Jn = np.linalg.solve(Ln, cj["ncs90"].reshape(3 * W, P))
    F90 = Jn.T @ Jn
    inv_l = M.gs.WAVELENGTHS.min() / M.gs.WAVELENGTHS
    Gm = np.nan_to_num(np.asarray(Gm, np.float64))
    out = {}
    for name, (use90, sp) in configs.items():
        F = Fb + (F90 if use90 else 0.0)
        nn = 0
        if sp is not None:
            # augmented Fisher [params | 4 nuisances]: phase channel c: dphi = J_c dp + a_c + b_c / lambda
            Jp = cj["phase"]                                    # (2, W, P)
            A = np.zeros((2 * W, P + 4))
            for ch in range(2):
                A[ch * W:(ch + 1) * W, :P] = Jp[ch]
                A[ch * W:(ch + 1) * W, P + 2 * ch] = 1.0
                A[ch * W:(ch + 1) * W, P + 2 * ch + 1] = inv_l
            A /= sp
            Fa = A.T @ A
            Fa[:P, :P] += F
            F, nn = Fa, 4
        prior = np.zeros(P + nn)
        prior[:P] = 12.0 / M.RANGE[idx] ** 2
        cov = np.linalg.pinv(F, rcond=1e-13)[:P, :P]
        cov_p = np.linalg.inv(F + np.diag(prior))[:P, :P]
        m3 = 3 * np.sqrt(np.clip(np.einsum("mi,ij,mj->m", Gm, cov, Gm), 0, None))
        m3p = 3 * np.sqrt(np.clip(np.einsum("mi,ij,mj->m", Gm, cov_p, Gm), 0, None))
        out[name] = dict(ncs_phi90=bool(use90), sigma_phase_rad=sp,
                         crb3={M.PARAM_NAMES[j]: float(3 * np.sqrt(max(cov[k, k], 0))) for k, j in enumerate(idx)},
                         crb3_prior={M.PARAM_NAMES[j]: float(3 * np.sqrt(cov_p[k, k])) for k, j in enumerate(idx)},
                         metrics=_metric_table(M.METRIC_NAMES, m3, ops=ops),
                         metrics_prior=_metric_table(M.METRIC_NAMES, m3p, ops=ops))
    return out
