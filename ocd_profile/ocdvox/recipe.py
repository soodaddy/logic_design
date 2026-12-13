"""OCD recipe tools (SPEC section 4): sensitivity / CRB analysis, classic trapezoid-model
library + regression (the classical OCD baseline), generic RCWA-in-the-loop regression and
goodness-of-fit.

Noise weighting
---------------
All chi2 / Jacobian normalisations use the instrument-noise covariance of
ocdvox.spectra.noise_cov(meas, level): white per-point noise + low-rank wavelength-correlated
components (R gain, NCS offset/tilt).  `Whitener(spec, level)` holds L^-1 (Cholesky of Sigma) so
that whitened residuals are iid N(0,1) for a perfect model; chi2_nu = mean(whitened r^2) ~ 1.

API
---
    DEFAULT_STEPS                                   finite-difference steps (13,) physical units
    jacobian(params, steps=None, rel=None, idx=None, workers=1) -> (5, W, P) dS/dp (central diff.)
    sensitivity_report(params, level=1.0, J=None, workers=1) -> dict (see docstring)
    gof(meas, sim, level=1.0) -> dict(chi2, chi2_diag, gof_r2, rms_by_channel)
    refine(meas_spec, init_params, free_idx, level=1.0, ...) -> dict (RCWA-in-the-loop LM / TRF)
    ClassicLibrary(path).build(n, seed, workers) / .load() / .search(meas) / .fit(meas)
"""
from __future__ import annotations

import os
import time

import numpy as np

from ocdvox import spectra, voxel

PARAM_NAMES = voxel.PARAM_NAMES
LO = np.asarray(voxel.PARAM_LO, np.float64)
HI = np.asarray(voxel.PARAM_HI, np.float64)
RANGE = HI - LO
CLASSIC_FREE = tuple(voxel.CLASSIC_FREE)

# finite-difference steps (physical units): small vs the range, large vs RCWA round-off (~1e-12)
DEFAULT_STEPS = np.array([0.25, 0.25, 0.25, 0.25, 0.004, 0.25, 0.01, 0.005, 0.1, 0.1, 0.1, 0.25, 0.002])
# fit bounds: generator range widened by 10 % of the range (a model-mismatched fit may want to
# leave the training range), physically clipped
FIT_LO = np.maximum(LO - 0.1 * RANGE, [1.0, 10.0, 0.0, 10.0, 0.2, 0.0, 0.05, 0.05, -10, -10, -10, -40, 0.7])
FIT_HI = HI + 0.1 * RANGE
# nominal structure for the sensitivity study (mid-range, moderate bow, no free-form residual).
# W4: film interfaces deliberately OFF the 5 nm slice boundaries (z = 0 Si, t_ox = 108.3,
# top = 132.9, recess bottom -3.7) so finite differences do not sit on a layering kink.
NOMINAL = np.array([24.6, 108.3, 3.7, 62.0, 0.75, 6.0, 0.35, 0.20, 0.0, 0.0, 0.0, 1.0, 1.0])


# --------------------------------------------------------------------------- noise weighting
class Whitener:
    """Whitening for one measured spectrum (5, W): r_w = L^-1 r, Sigma = L L^T."""

    def __init__(self, meas, level: float = 1.0):
        meas = np.asarray(meas, np.float64)
        self.shape = meas.shape
        self.level = float(level) if level > 0 else 1.0   # level 0 -> unit-level weights
        C = spectra.noise_cov(meas, self.level)
        self.L = np.linalg.cholesky(C)
        self.Linv = np.linalg.solve(self.L, np.eye(C.shape[0]))
        self.sigma = spectra.noise_sigma(meas, self.level)

    def __call__(self, r):
        """Whiten residual(s) (..., 5, W) or Jacobian (5, W, P)."""
        r = np.asarray(r, np.float64)
        if r.shape == self.shape:
            return self.Linv @ r.ravel()
        if r.shape[:2] == self.shape:                      # Jacobian (5, W, P)
            return self.Linv @ r.reshape(-1, r.shape[-1])
        flat = r.reshape(r.shape[:-2] + (-1,))            # batch (..., 5, W)
        return flat @ self.Linv.T


def gof(meas, sim, level: float = 1.0, whitener: Whitener | None = None) -> dict:
    """Goodness of fit of a simulated spectrum to a measured one.

    chi2      : mean of the squared whitened residual over the 5W points (full noise covariance);
                ~1 for a perfect model at the stated noise level.
    chi2_diag : same with diagonal (per-point) sigma only.
    gof_r2    : R^2-style GOF = 1 - sum(r/sigma)^2 / sum((meas - channel mean)/sigma)^2.
    rms_by_channel : plain rms residual per channel.
    """
    meas = np.asarray(meas, np.float64)
    sim = np.asarray(sim, np.float64)
    w = whitener or Whitener(meas, level)
    r = meas - sim
    rw = w(r)
    sd = w.sigma
    num = np.sum((r / sd) ** 2)
    den = np.sum(((meas - meas.mean(axis=1, keepdims=True)) / sd) ** 2)
    return dict(chi2=float(np.mean(rw ** 2)), chi2_diag=float(np.mean((r / sd) ** 2)),
                gof_r2=float(1.0 - num / den), rms_by_channel=np.sqrt(np.mean(r ** 2, axis=1)).tolist())


# --------------------------------------------------------------------------- Jacobian
def _sim(p, harmonics=(2, 2)):
    return spectra.simulate_params(p, harmonics=harmonics)


def _sim_task(args):
    p, harmonics = args
    return _sim(p, harmonics)


def _pool(workers):
    import multiprocessing as mp
    from ocdvox.database import _worker_init, set_single_thread_env
    set_single_thread_env()
    return mp.get_context("spawn").Pool(workers, initializer=_worker_init)


def _fd_points(params, steps, idx):
    pts, denom = [], []
    for j in idx:
        h = steps[j]
        a = min(params[j] + h, FIT_HI[j])
        b = max(params[j] - h, FIT_LO[j])
        pp, pm = params.copy(), params.copy()
        pp[j], pm[j] = a, b
        pts += [pp, pm]
        denom.append(a - b)
    return pts, np.array(denom)


def jacobian(params, steps=None, rel=None, idx=None, workers: int = 1, harmonics=(2, 2),
             pool=None) -> np.ndarray:
    """Central-difference Jacobian dS/dp (5, W, len(idx)) of simulate_params.

    steps: absolute steps (13,) (default DEFAULT_STEPS); rel: if given, steps = rel*(HI-LO).
    Steps are made one-sided at the fit bounds (e.g. d_rec = 0)."""
    p = np.asarray(params, np.float64).copy()
    idx = list(range(voxel.N_PARAMS)) if idx is None else list(idx)
    st = DEFAULT_STEPS.copy() if steps is None else np.broadcast_to(np.asarray(steps, np.float64), (13,)).copy()
    if rel is not None:
        st = float(rel) * RANGE
    pts, den = _fd_points(p, st, idx)
    tasks = [(q, tuple(harmonics)) for q in pts]
    if pool is not None:
        S = pool.map(_sim_task, tasks)
    elif workers > 1:
        with _pool(workers) as pl:
            S = pl.map(_sim_task, tasks)
    else:
        S = [_sim_task(t) for t in tasks]
    S = np.asarray(S)
    J = (S[0::2] - S[1::2]) / den[:, None, None]
    return np.moveaxis(J, 0, -1)


# --------------------------------------------------------------------------- sensitivity
def sensitivity_report(params=None, level: float = 1.0, J=None, workers: int = 1, harmonics=(2, 2),
                       free_idx=None, weak_frac: float = 0.1, corr_thr: float = 0.95, pool=None) -> dict:
    """Noise-normalised sensitivity and Cramer-Rao analysis at `params` (default NOMINAL).

    Returns dict with
      params, param_names, free_idx
      sens_norm[c][j]     : ||L^-1 dS_c/dp_j|| restricted to channel c (chi units per unit param)
                            -> 'how many noise sigmas a unit change produces' per channel
      sens_total[j]       : same over all channels
      sens_per_range[j]   : sens_total * (HI-LO)  (chi units for a full-range change)
      crb_3sigma[j]       : 3 sqrt((J^T Sigma^-1 J)^-1)_jj  (all free params floating)
      crb_3sigma_single[j]: 3 / sens_total (only p_j floating, others known)
      crb_rel_range[j]    : crb_3sigma / (HI-LO)
      corr                : correlation matrix of the CRB covariance (P x P)
      crb_3sigma_prior, corr_prior : same with the generator range as Gaussian prior
                            (sigma = range/sqrt(12)) - bounded, what a prior-aware estimator can reach
      profile_crb_3sigma[_prior] : CRB propagated to extract_profile quantities
                            {z, Dx, Dy, D_eq (NZ,), films (t_mask, t_ox, d_rec, top_z)}
      fisher_eig, eig_vec : eigen-decomposition of the Fisher matrix in range-normalised units;
      n_unobservable_dirs : # eigen-directions where a full-range change moves chi < 1 sigma
      weak_prior          : params whose prior-regularised CRB 3sigma still exceeds weak_frac of range
      weak                : list of {name, reason} for weakly observable parameters
                            (3sigma > weak_frac of range, or |corr| > corr_thr)
      J                   : raw Jacobian (5, W, P) (for reuse)
    """
    p = NOMINAL.copy() if params is None else np.asarray(params, np.float64).copy()
    idx = list(range(13)) if free_idx is None else list(free_idx)
    if J is None:
        J = jacobian(p, idx=idx, workers=workers, harmonics=harmonics, pool=pool)
    S0 = _sim(p, harmonics)
    w = Whitener(S0, level)
    Jw = w(J)                                       # (5W, P)
    P = len(idx)
    Wn = spectra.WAVELENGTHS.size
    # per-channel sensitivity with the diagonal sigma (channel blocks are not separable after
    # full whitening)
    Jd = J / w.sigma[..., None]
    sens_c = np.sqrt((Jd ** 2).sum(axis=1))         # (5, P)
    sens_tot = np.sqrt((Jw ** 2).sum(axis=0))       # (P,)
    F = Jw.T @ Jw
    # range-normalised Fisher for conditioning / eigen-analysis
    Dn = np.diag(RANGE[idx])
    Fn = Dn @ F @ Dn
    ev, evec = np.linalg.eigh(Fn)
    cov = np.linalg.pinv(F, rcond=1e-12)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    corr = cov / np.outer(sd, sd)
    crb3 = 3 * sd
    single3 = 3 / np.maximum(sens_tot, 1e-30)
    weak = []
    for k, j in enumerate(idx):
        reasons = []
        if crb3[k] > weak_frac * RANGE[j]:
            reasons.append(f"CRB 3sigma {crb3[k]:.3g} > {weak_frac:.0%} of range {RANGE[j]:.3g}")
        offd = np.abs(corr[k]).copy()
        offd[k] = 0
        if offd.max() > corr_thr:
            reasons.append(f"|corr| {offd.max():.3f} with {PARAM_NAMES[idx[int(offd.argmax())]]}")
        if reasons:
            weak.append(dict(name=PARAM_NAMES[j], reason="; ".join(reasons)))
    del Wn, P
    # Bayesian CRB with the generator (training) range as prior: uniform -> sigma = range/sqrt(12)
    Fp = F + np.diag(12.0 / RANGE[idx] ** 2)
    cov_p = np.linalg.inv(Fp)
    sd_p = np.sqrt(np.diag(cov_p))
    corr_p = cov_p / np.outer(sd_p, sd_p)
    # CRB propagated to the observable profile: d(profile)/dp from extract_profile(voxelize(p +- h))
    G = profile_jacobian(p, idx)

    def prop(C):
        out = {}
        for k, Gk in G.items():
            if k == "z":
                continue
            var = np.einsum("zi,ij,zj->z", np.nan_to_num(Gk), C, np.nan_to_num(Gk))
            v = 3 * np.sqrt(np.clip(var, 0, None))
            v[~np.isfinite(Gk).all(axis=1)] = np.nan
            out[k] = v.tolist()
        out["z"] = G["z"].tolist()
        return out

    n_unobs = int(np.sum(np.sqrt(np.clip(ev, 0, None)) < 1.0))
    weak_prior = []
    for k, j in enumerate(idx):
        if 3 * sd_p[k] > weak_frac * RANGE[j]:
            weak_prior.append(dict(name=PARAM_NAMES[j], crb3=float(3 * sd_p[k]), rel_range=float(3 * sd_p[k] / RANGE[j])))
    return dict(params=p.tolist(), param_names=[PARAM_NAMES[j] for j in idx], free_idx=idx, level=level,
                sens_norm={spectra.CHANNELS[c]: sens_c[c].tolist() for c in range(5)},
                sens_total=sens_tot.tolist(), sens_per_range=(sens_tot * RANGE[idx]).tolist(),
                crb_3sigma=crb3.tolist(), crb_3sigma_single=single3.tolist(),
                crb_rel_range=(crb3 / RANGE[idx]).tolist(), corr=corr.tolist(),
                crb_3sigma_prior=(3 * sd_p).tolist(), corr_prior=corr_p.tolist(),
                profile_crb_3sigma=prop(cov), profile_crb_3sigma_prior=prop(cov_p),
                fisher_eig=ev.tolist(), eig_vec=evec.T.tolist(), cond=float(ev.max() / max(ev.min(), 1e-300)),
                n_unobservable_dirs=n_unobs, weak=weak, weak_prior=weak_prior, J=J, spectrum=S0)


def profile_jacobian(params, idx=None, steps=None) -> dict:
    """d(extract_profile(voxelize(p)))/dp by central differences (cheap, no RCWA).
    Returns dict(z, Dx (NZ,P), Dy, D_eq, films (4,P) for t_mask, t_ox, d_rec, top_z)."""
    p = np.asarray(params, np.float64)
    idx = list(range(13)) if idx is None else list(idx)
    st = DEFAULT_STEPS if steps is None else np.asarray(steps)
    pts, den = _fd_points(p, st, idx)
    prof = [voxel.extract_profile(voxel.voxelize(q)) for q in pts]
    out = dict(z=voxel.z_centers())
    for k in ("Dx", "Dy", "D_eq"):
        a = np.stack([np.asarray(pr[k], np.float64) for pr in prof])
        out[k] = ((a[0::2] - a[1::2]) / den[:, None]).T
    f = np.array([[pr[k] for k in ("t_mask", "t_ox", "d_rec", "top_z")] for pr in prof])
    out["films"] = ((f[0::2] - f[1::2]) / den[:, None]).T
    return out


# --------------------------------------------------------------------------- regression
def refine(meas_spec, init_params, free_idx, level: float = 1.0, max_nfev: int = 10, harmonics=(2, 2),
           fixed=None, steps=None, bounds=None, verbose: bool = False, ftol=1e-4, xtol=1e-4,
           prior_mu=None, prior_sigma=None) -> dict:
    """Noise-weighted nonlinear least squares with RCWA in the loop (scipy least_squares, TRF =
    bounded Levenberg-Marquardt-type trust region), forward-difference Jacobian with
    DEFAULT_STEPS (the residual at x is cached, so one iteration = 1 + len(free) RCWA solves).

    meas_spec (5,W); init_params (13,); free_idx: indices to fit; the other parameters are kept at
    init_params (or `fixed` overrides (13,) for them).  Returns dict(params, chi2, gof_r2, nsim,
    nfev, time_s, success, sim (5,W) best-fit spectrum, init_params, free_idx, cov_3sigma).

    prior_mu / prior_sigma (13,): optional Gaussian prior (MAP) -> extra residuals (x - mu)/sigma
    for the free parameters, appended to the whitened spectral residual.  chi2/gof_r2 are always
    the data-only values; 'prior_chi2' is the prior term sum((x-mu)/sigma)^2, 'chi2_init' the data
    chi2 at the start point."""
    from scipy.optimize import least_squares

    meas = np.asarray(meas_spec, np.float64)
    p0 = np.asarray(init_params, np.float64).copy()
    if fixed is not None:
        p0 = np.where(np.isin(np.arange(13), free_idx), p0, np.asarray(fixed, np.float64))
    free = np.asarray(list(free_idx), int)
    lo, hi = (FIT_LO, FIT_HI) if bounds is None else bounds
    lo, hi = np.asarray(lo)[free], np.asarray(hi)[free]
    x0 = np.clip(p0[free], lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))
    st = (DEFAULT_STEPS if steps is None else np.asarray(steps))[free]
    w = Whitener(meas, level)
    cache = {}
    nsim = [0]
    t0 = time.time()

    def full(x):
        p = p0.copy()
        p[free] = x
        return p

    def sim(x):
        key = x.tobytes()
        if key not in cache:
            cache[key] = _sim(full(x), harmonics)
            nsim[0] += 1
        return cache[key]

    use_prior = prior_mu is not None
    if use_prior:
        pmu = np.asarray(prior_mu, np.float64)[free]
        psd = np.asarray(prior_sigma, np.float64)[free]

    def fun(x):
        r = w(meas - sim(x))
        return np.concatenate([r, (x - pmu) / psd]) if use_prior else r

    def jac(x):
        f0 = sim(x)
        J = np.empty((meas.size, free.size))
        for k in range(free.size):
            xs = x.copy()
            h = st[k] if x[k] + st[k] <= hi[k] else -st[k]
            xs[k] += h
            J[:, k] = -w(sim(xs) - f0) / h
        return np.vstack([J, np.diag(1.0 / psd)]) if use_prior else J

    chi2_init = gof(meas, sim(x0), whitener=w)["chi2"]

    res = least_squares(fun, x0, jac=jac, bounds=(lo, hi), method="trf", x_scale="jac",
                        max_nfev=max_nfev, ftol=ftol, xtol=xtol, verbose=2 if verbose else 0)
    pbest = full(res.x)
    sbest = sim(res.x)
    g = gof(meas, sbest, whitener=w)
    try:
        cov = np.linalg.pinv(res.jac.T @ res.jac)
        c3 = (3 * np.sqrt(np.clip(np.diag(cov), 0, None))).tolist()
    except Exception:
        c3 = None
    prior_chi2 = float(np.sum(((res.x - pmu) / psd) ** 2)) if use_prior else 0.0
    return dict(params=pbest, chi2=g["chi2"], gof_r2=g["gof_r2"], chi2_diag=g["chi2_diag"], nsim=nsim[0],
                chi2_init=chi2_init, prior_chi2=prior_chi2, sim_init=sim(x0),
                nfev=int(res.nfev), time_s=time.time() - t0, success=bool(res.success), sim=sbest,
                init_params=p0, free_idx=free.tolist(), cov_3sigma=c3, status=int(res.status))


# --------------------------------------------------------------------------- classic OCD
def classic_params(x7, base=None) -> np.ndarray:
    """Trapezoid model: 7 free values (CLASSIC_FREE order) -> 13 params with bow_amp = a2 = a3 =
    a4 = 0 (bow_pos, bow_w set to mid-range; irrelevant when bow_amp = 0)."""
    p = 0.5 * (LO + HI) if base is None else np.asarray(base, np.float64).copy()
    p[list(voxel.CLASSIC_FIXED)] = 0.0
    p[list(CLASSIC_FREE)] = x7
    return p


class ClassicLibrary:
    """Classic OCD baseline: library of the trapezoid model (bow = free-form = 0) over the 7
    CLASSIC_FREE parameters (Latin hypercube in the generator range), nearest-neighbour search
    on the noise-whitened chi2, then RCWA-in-the-loop regression of the 7 parameters."""

    def __init__(self, path: str = "data/classic_lib.npz"):
        self.path = path
        self.params = None
        self.spectra = None

    # ---- build / load
    def is_valid(self, n: int | None = None, harmonics=(2, 2)) -> bool:
        """Cached library usable? Same size (if n given), same harmonics / factorization and the
        stored fingerprint spectrum (NOMINAL trapezoid) still reproduced by the current RCWA."""
        if not os.path.exists(self.path):
            return False
        d = np.load(self.path)
        if n is not None and d["params"].shape[0] != n:
            return False
        if "fingerprint" not in d.files or tuple(d["harmonics"]) != tuple(harmonics):
            return False
        if str(d["factorization"]) != spectra.FACTORIZATION:
            return False
        if "layering" not in d.files or str(d["layering"]) != spectra.LAYERING:
            return False
        fp = _sim(classic_params(NOMINAL[list(CLASSIC_FREE)]), harmonics)
        return bool(np.max(np.abs(fp - d["fingerprint"])) < 1e-7)

    def build(self, n: int = 600, seed: int = 11, workers: int = 8, harmonics=(2, 2), force: bool = False,
              verbose: bool = True, pool=None) -> "ClassicLibrary":
        """Latin-hypercube library of the trapezoid model (cached in self.path; rebuilt if the size,
        harmonics, factorization or the RCWA fingerprint changed)."""
        if not force and self.is_valid(n, harmonics):
            self.load()
            if verbose:
                print(f"[classic] library cached: {self.path} ({n} entries)", flush=True)
            return self
        from scipy.stats import qmc
        u = qmc.LatinHypercube(d=len(CLASSIC_FREE), seed=seed).random(n)
        lo, hi = LO[list(CLASSIC_FREE)], HI[list(CLASSIC_FREE)]
        P = np.stack([classic_params(lo + (hi - lo) * ui) for ui in u])
        t0 = time.time()
        tasks = [(p, tuple(harmonics)) for p in P]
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
        fp = _sim(classic_params(NOMINAL[list(CLASSIC_FREE)]), harmonics)
        np.savez(self.path, params=P, spectra=self.spectra, seed=seed, harmonics=np.array(harmonics),
                 factorization=np.array(spectra.FACTORIZATION), layering=np.array(spectra.LAYERING),
                 fingerprint=fp, build_s=dt)
        self.build_s = dt
        if verbose:
            print(f"[classic] built library {n} entries in {dt:.0f}s ({dt / n:.3f} s/entry wall) -> {self.path}",
                  flush=True)
        return self

    def load(self) -> "ClassicLibrary":
        d = np.load(self.path)
        self.params, self.spectra = d["params"], d["spectra"]
        return self

    # ---- search / fit
    def search(self, meas, level: float = 1.0, k: int = 1):
        """k best library entries by whitened chi2. Returns (params (k,13), chi2 (k,))."""
        meas = np.asarray(meas, np.float64)
        w = Whitener(meas, level)
        rw = w(self.spectra - meas[None])            # (n, 5W)
        chi2 = np.mean(rw ** 2, axis=1)
        order = np.argsort(chi2)[:k]
        return self.params[order], chi2[order]

    def fit(self, meas, level: float = 1.0, max_nfev: int = 8, n_starts: int = 1, harmonics=(2, 2),
            retry_chi2: float = 3.0, max_retries: int = 2, retry_nfev: int = 5, pool_k: int = 40,
            min_dist: float = 0.2) -> dict:
        """Library search + LM over the 7 classic parameters (what a production OCD recipe does).

        n_starts diverse library entries are refined with max_nfev; if the best chi2 is still >
        retry_chi2 (local minimum, e.g. the t_mask/t_ox swap, or model error) up to max_retries further
        diverse starts (range-normalised distance > min_dist from all tried starts, taken in chi2
        order from the pool_k best entries) are refined with retry_nfev; if the winner is still above
        retry_chi2 and hit its iteration cap it is polished once more (retry_nfev).  Returns the best refine()
        dict plus lib_params / lib_chi2 of its start, n_starts_used and nsim_total."""
        t0 = time.time()
        cand, chis = self.search(meas, level, k=pool_k)
        cf = list(CLASSIC_FREE)
        rng_ = RANGE[cf]
        tried = []

        def pick():
            for p0, c0 in zip(cand, chis):
                x = p0[cf] / rng_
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
            r = refine(meas, p0, CLASSIC_FREE, level=level, max_nfev=nf, harmonics=harmonics,
                       fixed=classic_params(p0[cf]))
            r["lib_params"], r["lib_chi2"] = p0, float(c0)
            nsim_tot += r["nsim"]
            used += 1
            if best is None or r["chi2"] < best["chi2"]:
                best = r
        if best["chi2"] > retry_chi2 and best["status"] == 0 and max_retries > 0:
            # best start hit the iteration cap: polish it once more
            r = refine(meas, best["params"], CLASSIC_FREE, level=level, max_nfev=retry_nfev, harmonics=harmonics,
                       fixed=best["params"])
            nsim_tot += r["nsim"]
            if r["chi2"] < best["chi2"]:
                r["lib_params"], r["lib_chi2"] = best["lib_params"], best["lib_chi2"]
                best = r
        best["time_s"] = time.time() - t0
        best["n_starts_used"] = used
        best["nsim_total"] = nsim_tot
        return best


# --------------------------------------------------------------------------- ML voxel -> generator
def init_from_profile(prof) -> np.ndarray:
    """Analytic start vector from an extract_profile dict: films directly (t_mask, t_ox, d_rec),
    cd_top / cd_bot from the oxide Dx near the top / bottom, mask_dcd from the mask slices,
    ell = median Dy/Dx; bow and free-form residuals 0. Clipped to the generator range."""
    z = np.asarray(prof["z"]); Dx = np.asarray(prof["Dx"], float); Dy = np.asarray(prof["Dy"], float)
    t_mask, t_ox, d_rec = float(prof["t_mask"]), float(prof["t_ox"]), float(prof["d_rec"])
    ok = np.isfinite(Dx) & np.isfinite(Dy)
    ox = ok & (z > 2.5) & (z < t_ox - 2.5)
    mk = ok & (z > t_ox + 2.5) & (z < t_ox + t_mask - 2.5)
    p = 0.5 * (LO + HI)
    p[[5, 8, 9, 10]] = 0.0
    p[0], p[1], p[2] = t_mask, t_ox, d_rec
    if ox.sum() >= 2:
        zz, dd = z[ox], Dx[ox]
        c1, c0 = np.polyfit(zz, dd, 1)
        p[3] = c0 + c1 * t_ox                               # Dx at the oxide top
        p[4] = (c0 + c1 * 0.0) / max(p[3], 1e-6)            # cd_bot / cd_top
    if mk.any():
        p[11] = float(np.median(Dx[mk])) - p[3]
    if ok.any():
        p[12] = float(np.median(Dy[ok] / Dx[ok]))
    return np.clip(p, LO, HI)


def project_to_params(frac_target, starts=None, max_nfev: int = 150, bounds=None) -> dict:
    """Project a (predicted) voxel structure onto the 13-parameter free-form generator, no RCWA:
    p* = argmin || voxelize(p) - frac_target ||^2 over the corner quadrant (40x16x16x4, the structure
    is mirror-symmetric), i.e. L2 volume-fraction matching -- every material interface (film
    thicknesses, hole walls at every depth, recess) contributes in proportion to the displaced volume.
    voxelize is analytic and continuous in p (exact area anti-aliasing), so a 2-point FD TRF works.

    starts: list of (13,) start vectors (default: mid-range); the best final cost wins.
    Returns dict(params, cost (mean squared fraction residual), nfev, start_index)."""
    from scipy.optimize import least_squares

    qy, qx = voxel.NY // 2, voxel.NX // 2
    tgt = np.asarray(frac_target, np.float64)[:, :qy, :qx, :].ravel()
    lo, hi = (LO, HI) if bounds is None else bounds
    starts = [0.5 * (LO + HI)] if starts is None else starts

    def fun(p):
        return voxel.voxelize(p)[:, :qy, :qx, :].astype(np.float64).ravel() - tgt

    best = None
    for k, p0 in enumerate(starts):
        x0 = np.clip(np.asarray(p0, np.float64), lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo))
        r = least_squares(fun, x0, bounds=(lo, hi), method="trf", x_scale=RANGE, diff_step=1e-4,
                          max_nfev=max_nfev, ftol=1e-9, xtol=1e-9)
        cost = float(np.mean(r.fun ** 2))
        if best is None or cost < best["cost"]:
            best = dict(params=r.x.copy(), cost=cost, nfev=int(r.nfev), start_index=k)
    return best
