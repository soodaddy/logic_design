"""Surrogate bias (Step 4) and latent-Mahalanobis OOD under range aliasing (Step 6)  (co-verify, ML)

Uses the project's own DRAM BCAT RCWA Jacobian (results/dram/sensitivity.json, 13 params x 5 channels x 49
wavelengths, nv2 (2,2), NOMINAL) whitened with the full instrument-noise covariance (spectra.noise_cov), plus
two extra RCWA runs at NOMINAL with the SiO2 index shifted by +0.015 (proxy for the dossier's unmodelled STI-SOD
dn jump).  Our structure (40x32 nm cell, symmetric AA approximation, 250-850 nm, 5 channels) is NOT the dossier's
26.6 deg MMSE configuration: the numbers illustrate the mechanism, they are not a prediction for the proposal.

Part A  surrogate error e with per-point RMS = r x sigma_noise (r = 0.4 <-> dossier RMSE 2e-4 / floor 5e-4;
        r = 3.55 <-> our DRAM surrogate).  e white vs smooth (Gaussian-process in wavelength, corr. length
        30 / 100 nm, independent per channel).  Linearised MAP/LS bias b = (Jw'Jw)^-1 Jw' L^-1 e in units of the
        CRB sigma; chi2 increase ||(I-P)L^-1 e||^2 / nu.
Part B  range aliasing: anomaly signatures (SiO2 dn, and for the 9-param classic model the 3 fixed params) split
        into in-span / out-of-span parts; induced h_fin / d_sti bias; detection power (FA 1%) of
        (i) chi2 omnibus, (ii) latent Mahalanobis of the estimate, (iii) signature matched filter on the
        projected residual (I-P)r, versus anomaly amplitude.

Run: .venv/bin/python co-verify/calc/ml_surrogate_ood.py      (~15 s incl. 2 RCWA runs)
"""
import json
import os
import sys
import time

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from ocdvox import dram_recipe as R          # noqa: E402
from ocdvox import dram_spectra as DS        # noqa: E402
from ocdvox import spectra as SP             # noqa: E402

OUT = os.path.join(ROOT, "co-verify", "calc", "ml_surrogate_ood.out.json")
rng = np.random.default_rng(7)

sens = json.load(open(os.path.join(ROOT, "results/dram/sensitivity.json")))
names = sens["full13"]["param_names"]
S0_stored = np.array(sens["nominal_spectrum"])
sig = np.array(sens["noise_sigma"])
rngs = np.array([sens["param_range"][n] for n in names])
Jraw = np.stack([np.array(sens["sens_spectra"]["values"][n]) * sig * 10 / rngs[j] for j, n in enumerate(names)], -1)
J = Jraw.reshape(-1, 13)                      # (245, 13), d spectrum / d param
C = SP.noise_cov(S0_stored)
L = np.linalg.cholesky(C)
Li = np.linalg.inv(L)
Jw = Li @ J
N, P = Jw.shape
F = Jw.T @ Jw
Finv = np.linalg.inv(F)
crb = np.sqrt(np.diag(Finv))
ih, ids = names.index("h_fin"), names.index("d_si")
print("CRB 3sigma h_fin from rebuilt J:", 3 * crb[ih], " stored:", sens["full13"]["crb_3sigma"][ih])
Pj = Jw @ Finv @ Jw.T
wl = np.array(sens["sens_spectra"]["wavelengths"])
sdiag = sig.ravel()

res = {"setup": {"N": N, "P": P, "crb3_h_fin_rebuilt": round(float(3 * crb[ih]), 4),
                 "crb3_h_fin_stored": sens["full13"]["crb_3sigma"][ih]}}


# ---------------- Part A: surrogate bias ----------------
def gp_draw(n, ell):
    if ell == 0:
        return rng.standard_normal((n, 5, wl.size))
    K = np.exp(-0.5 * (wl[:, None] - wl[None, :]) ** 2 / ell ** 2) + 1e-8 * np.eye(wl.size)
    Lk = np.linalg.cholesky(K)
    return np.einsum("ij,nkj->nki", Lk, rng.standard_normal((n, 5, wl.size)))


partA = {}
for r in (0.4, 3.55):
    for ell in (0, 30, 100):
        g = gp_draw(4000, ell).reshape(4000, -1)
        g /= np.sqrt((g ** 2).mean(1, keepdims=True))          # per-draw RMS = 1 exactly
        e = r * g * sdiag                                      # per-point RMS = r sigma_noise
        ew = e @ Li.T
        b = ew @ Jw @ Finv                                     # (n, 13) parameter bias
        bz = b / crb
        dchi = (((ew - ew @ Pj) ** 2).sum(1)) / (N - P)
        inspan = ((ew @ Pj) ** 2).sum(1) / (ew ** 2).sum(1)
        partA[f"r{r}_ell{ell}"] = {
            "h_fin_bias_over_crb_sigma_median": round(float(np.median(np.abs(bz[:, ih]))), 2),
            "h_fin_bias_over_crb_sigma_p95": round(float(np.quantile(np.abs(bz[:, ih]), 0.95)), 2),
            "h_fin_bias_nm_p95": round(float(np.quantile(np.abs(b[:, ih]), 0.95)), 3),
            "max_param_bias_over_crb_sigma_median": round(float(np.median(np.abs(bz).max(1))), 2),
            "in_span_energy_fraction_median": round(float(np.median(inspan)), 3),
            "chi2red_increase_median": round(float(np.median(dchi)), 3),
        }
        print("A", r, ell, partA[f"r{r}_ell{ell}"])
res["A_surrogate_bias"] = partA


# ---------------- Part B: anomaly signatures ----------------
def sim_dn(dn):
    """NOMINAL spectrum with SiO2 index shifted by dn (all SiO2: pad oxide + STI fill)."""
    DS._EPS_CACHE.clear()
    S_ref = DS.simulate_params(R.NOMINAL) if dn == 0 else None
    if dn != 0:
        e, sup, sub = DS._eps_tables(DS.WAVELENGTHS)
        e = e.copy()
        e[:, 2] = (np.sqrt(e[:, 2]) + dn) ** 2
        key = (DS.WAVELENGTHS.size, float(DS.WAVELENGTHS[0]), float(DS.WAVELENGTHS[-1]))
        DS._EPS_CACHE[key] = (e, sup, sub)
        S_ref = DS.simulate_params(R.NOMINAL)
        DS._EPS_CACHE.clear()
    return S_ref


t0 = time.time()
S0 = sim_dn(0.0)
S1 = sim_dn(0.015)
res["setup"]["rcwa_s"] = round(time.time() - t0, 1)
res["setup"]["nominal_repro_max_abs_over_sigma"] = round(float(np.abs((S0 - S0_stored) / sig).max()), 4)
sigs = {"SiO2_dn_0.015": (S1 - S0).ravel()}
# classic 9-param model: fixed bow, rnd, dcd_sti at nominal deviation of +1/4 range
fixed = [names.index(k) for k in ("bow", "rnd", "dcd_sti")]
free9 = [j for j in range(13) if j not in fixed]
for j in fixed:
    sigs[f"unmodelled_{names[j]}_quarter_range_for9"] = J[:, j] * rngs[j] / 4


def analyse(delta, free):
    Jf = Jw[:, free]
    Ff = np.linalg.inv(Jf.T @ Jf)
    crbf = np.sqrt(np.diag(Ff))
    Pf = Jf @ Ff @ Jf.T
    dw = Li @ delta
    ins = Pf @ dw
    out_ = dw - ins
    dp = Ff @ Jf.T @ dw
    pn = [names[j] for j in free]
    # Mahalanobis of the induced shift, (a) training/generator prior range/sqrt(12), (b) in-control process
    s_gen = rngs[free] / np.sqrt(12)
    s_proc = rngs[free] / 12.0                                  # estimate: +-range/2 = 6 sigma of the in-control process
    Cm_gen = np.diag(s_gen ** 2) + Ff
    Cm_proc = np.diag(s_proc ** 2) + Ff
    d2_gen = float(dp @ np.linalg.solve(Cm_gen, dp))
    d2_proc = float(dp @ np.linalg.solve(Cm_proc, dp))
    return dict(in_span_energy_fraction=float((ins ** 2).sum() / (dw ** 2).sum()),
                total_energy_sigma2=float((dw ** 2).sum()),
                out_of_span_chi2=float((out_ ** 2).sum()), nu=int(N - len(free)),
                bias={k: float(dp[pn.index(k)]) for k in ("h_fin", "d_si", "t_pad", "t_hm") if k in pn},
                bias_over_crb={k: float(dp[pn.index(k)] / crbf[pn.index(k)]) for k in ("h_fin", "d_si") if k in pn},
                mahal2_gen=d2_gen, mahal2_proc=d2_proc, p=len(free))


def power(a, A, fa=0.01):
    """detection power at amplitude scale A (signature scaled linearly)."""
    nu, p = a["nu"], a["p"]
    lam_chi = A ** 2 * a["out_of_span_chi2"]
    thr = stats.chi2.ppf(1 - fa, nu)
    pw_chi = float(stats.ncx2.sf(thr, nu, lam_chi)) if lam_chi > 0 else fa
    pw_mf = float(stats.norm.sf(stats.norm.isf(fa / 2) - A * np.sqrt(a["out_of_span_chi2"])) +
                  stats.norm.cdf(-stats.norm.isf(fa / 2) - A * np.sqrt(a["out_of_span_chi2"])))
    out = {"chi2": pw_chi, "matched_filter": pw_mf}
    for k in ("gen", "proc"):
        lam = A ** 2 * a[f"mahal2_{k}"]
        out[f"mahal_{k}"] = float(stats.ncx2.sf(stats.chi2.ppf(1 - fa, p), p, lam))
    return out


partB = {}
for name, delta in sigs.items():
    free = list(range(13)) if name.startswith("SiO2") else free9
    if name.startswith("SiO2"):
        for lab, fr in (("model13", list(range(13))), ("model9_classic", free9)):
            a = analyse(delta, fr)
            curve = {}
            for A in (1 / 3, 2 / 3, 1.0, 4 / 3, 2.0):
                pw = power(a, A)
                curve[f"dn={0.015 * A:.3f}"] = {"h_fin_bias_nm": round(a["bias"]["h_fin"] * A, 3),
                                                **{k: round(v, 3) for k, v in pw.items()}}
            a["power_curve_FA1pct"] = curve
            # amplitude (and h_fin bias) at which each detector reaches 50 % power (FA 1 %)
            grid = np.linspace(0.005, 4.0, 1600)
            a50 = {}
            for det in ("chi2", "matched_filter", "mahal_gen", "mahal_proc", "chi2_with_model_floor"):
                for A in grid:
                    if det == "chi2_with_model_floor":
                        # estimate: in-control chi2_red ~ 1.6 from model error (dossier demo 1.62) -> baseline
                        # noncentrality 0.6 nu; gate at its 99th pct; anomaly adds A^2 * out_of_span (uncorrelated)
                        nu = a["nu"]; lam0 = 0.6 * nu
                        thr = stats.ncx2.ppf(0.99, nu, lam0)
                        pw = float(stats.ncx2.sf(thr, nu, lam0 + A ** 2 * a["out_of_span_chi2"]))
                    else:
                        pw = power(a, A)[det]
                    if pw >= 0.5:
                        a50[det] = {"dn": round(0.015 * A, 4), "h_fin_bias_nm": round(a["bias"]["h_fin"] * A, 3)}
                        break
                else:
                    a50[det] = {"dn": ">0.06", "h_fin_bias_nm": f"|.|>{abs(a['bias']['h_fin'] * 4):.2f}"}
            a["detect50_FA1pct"] = a50
            partB[f"{name}_{lab}"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items()}
            print("B", name, lab, json.dumps(partB[f"{name}_{lab}"])[:900])
    else:
        a = analyse(delta, free)
        a["power_FA1pct"] = {k: round(v, 3) for k, v in power(a, 1.0).items()}
        partB[name] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items()}
        print("B", name, json.dumps(partB[name])[:700])
res["B_range_aliasing"] = partB
with open(OUT, "w") as f:
    json.dump(res, f, indent=1)
