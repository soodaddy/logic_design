"""MET calc 1 - how far a white/low-rank-noise CRB under-states real TMU (our DRAM BCAT Jacobian).

Parts
  A  instrument systematics (AOI offset, wavelength calibration, cone/NA) : CRB inflation when they are
     (i) random per measurement (added covariance), (ii) floated nuisances, and bias when (iii) left unmodelled.
  B  model (surrogate / solver) error dM with RMS = 0.4 x per-point noise (dossier: surrogate RMSE 2e-4 vs
     MMSE noise floor 5e-4): bias = (J'S^-1J)^-1 J'S^-1 dM, smooth (GP) vs white dM; chi2 increase.
  C  range aliasing: classic-9 model (bow, rnd, dcd_sti fixed) -> largest bias that stays below a 99 % chi2 gate.
  D  Window-B-like band restriction (lambda >= 320 nm) -> CRB inflation.
  E  prior dominance on our Jacobian: |r(d_si, rnd)| = 0.93 pair, posterior corr / 3sigma / data share /
     MAP bias transfer vs prior width on rnd.
Run: .venv/bin/python co-verify/calc/metrology_crb_systematics.py   (~15 s; RCWA nuisance sims cached)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402
from scipy.stats import chi2 as CHI2  # noqa: E402

import metrology_common as M  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "metrology_crb_systematics_out.json")
KEY = ("h_fin", "d_si", "w_aa", "cd_top", "t_pad")


def main():
    d = M.load_dram_jacobian()
    names, J, S0, sig = d["names"], d["J"], d["S0"], d["sig"]
    ix = {n: i for i, n in enumerate(names)}
    Jf = J.reshape(-1, J.shape[-1])
    C = M.noise_cov(S0)
    Cw = np.diag(np.diag(C))                              # same per-point variance, no correlation
    _, cov0, sd0, corr0 = M.crb(Jf, C)
    _, _, sdw, _ = M.crb(Jf, Cw)
    out = dict(note="DRAM BCAT NOMINAL, 13 params floating, 5 ch x 49 wl (250-850 nm); 3sigma in nm",
               verify_crb3_vs_results=dict(ours=(3 * sd0).round(4), results=d["crb_ref"]))
    out["A0_lowrank_vs_diag"] = {n: dict(full=3 * sd0[ix[n]], diag_only=3 * sdw[ix[n]]) for n in KEY}

    # ---------------------------------------------------------------- A: instrument systematics
    nz = M.nuisance_derivs(d["p0"])
    g = dict(aoi=nz["dAOI"].ravel(), lam=nz["dLam"].ravel(), cone=0.5 * nz["d2AOI"].ravel())
    # 1 sigma magnitudes (estimate): AOI 0.01/0.02/0.05 deg; wavelength 0.02/0.05/0.1 nm; cone d(sigma_theta^2)
    # 0.1/0.4/1.0 deg^2 (cone half-angle ~4 deg -> <dtheta^2> ~ 4 deg^2, 10-25 % uncertainty)
    mags = dict(aoi=(0.01, 0.02, 0.05), lam=(0.02, 0.05, 0.1), cone=(0.1, 0.4, 1.0))
    Ci = np.linalg.inv(C)
    A = {}
    for lvl, tag in enumerate(("low", "mid", "high")):
        G = np.stack([g[k] * mags[k][lvl] for k in g], -1)
        # (i) random systematic per measurement -> added covariance
        _, _, sdr, corr_r = M.crb(Jf, C + G @ G.T)
        # (ii) floated nuisance (no prior)
        Ja = np.concatenate([Jf, G], 1)
        _, _, sdf, _ = M.crb(Ja, C)
        # (iii) unmodelled fixed systematic of +1 sigma each -> bias = (F^-1 J' C^-1) g
        Fi = np.linalg.inv(Jf.T @ Ci @ Jf)
        Kmat = Fi @ Jf.T @ Ci
        bias = {k: Kmat @ (g[k] * mags[k][lvl]) for k in g}
        resid_chi2 = {}
        Lc = np.linalg.cholesky(C)
        for k in g:
            dm = g[k] * mags[k][lvl]
            r = dm - Jf @ (Kmat @ dm)
            rw = np.linalg.solve(Lc, r)
            resid_chi2[k] = float(rw @ rw) / (Jf.shape[0] - Jf.shape[1])   # added chi2_red after the fit absorbs it
        rss = {n: float(np.sqrt(sum(bias[k][ix[n]] ** 2 for k in g))) for n in KEY}
        A[tag] = dict(
                      rss_bias_all_three_nm=rss,
                      rss_bias_over_sigma=({n: rss[n] / sd0[ix[n]] for n in KEY}),
                      tttm_two_tools_independent_cal_sigma_over_crb_sigma={n: float(np.sqrt(2) * rss[n] / sd0[ix[n]]) for n in KEY},
                      note_noise_scaling="bias in nm is invariant to a uniform noise rescale; at a 3x lower noise floor "
                                         "(dossier MMSE 5e-4 vs our NCS 1.5e-3) bias/sigma is ~3x larger",
magnitudes={k: mags[k][lvl] for k in g},
                      per_param={n: dict(crb3_base=3 * sd0[ix[n]], crb3_random_sys=3 * sdr[ix[n]],
                                         ratio_random=sdr[ix[n]] / sd0[ix[n]],
                                         crb3_floated=3 * sdf[ix[n]], ratio_floated=sdf[ix[n]] / sd0[ix[n]],
                                         bias_unmodelled_nm={k: float(bias[k][ix[n]]) for k in g},
                                         bias_unmodelled_over_sigma={k: float(bias[k][ix[n]] / sd0[ix[n]]) for k in g})
                                 for n in KEY},
                      added_chi2_red_after_fit=resid_chi2,
                      peak_signal_over_noise={k: float(np.max(np.abs(g[k] * mags[k][lvl]) / sig.ravel())) for k in g})
    out["A_instrument_systematics"] = A

    # ---------------------------------------------------------------- B: model (surrogate) error
    rng = np.random.default_rng(42)
    wl = np.linspace(250, 850, 49)
    Lc = np.linalg.cholesky(C)
    Fi = np.linalg.inv(Jf.T @ Ci @ Jf)
    Kmat = Fi @ Jf.T @ Ci
    Bres = {}
    for ell in (0.0, 25.0, 50.0, 100.0):
        if ell == 0:
            Lg = np.eye(49)
        else:
            K = np.exp(-0.5 * (wl[:, None] - wl[None, :]) ** 2 / ell ** 2) + 1e-9 * np.eye(49)
            Lg = np.linalg.cholesky(K)
        nd = 2000
        xi = rng.standard_normal((nd, 5, 49))
        dM = np.einsum("ij,ncj->nci", Lg, xi)
        dM /= np.sqrt((dM ** 2).mean(axis=2, keepdims=True))          # unit RMS per channel
        dM = dM * 0.4 * sig[None]                                     # RMS = 0.4 x per-point noise
        dMf = dM.reshape(nd, -1)
        b = dMf @ Kmat.T                                              # (nd, P)
        r = dMf - b @ Jf.T
        rw = np.linalg.solve(Lc, r.T).T
        dchi = (rw ** 2).sum(1) / (Jf.shape[0] - Jf.shape[1])
        Bres[f"ell_{int(ell)}nm"] = dict(
            per_param={n: dict(rms_bias_nm=float(np.sqrt((b[:, ix[n]] ** 2).mean())),
                               rms_bias_over_sigma=float(np.sqrt((b[:, ix[n]] ** 2).mean()) / sd0[ix[n]]),
                               p95_abs_bias_over_sigma=float(np.percentile(np.abs(b[:, ix[n]]) / sd0[ix[n]], 95)))
                       for n in KEY},
            added_chi2_red_median=float(np.median(dchi)))
    # worst case: dM aligned with the most damaging direction for each parameter, same whitened norm
    # (||L^-1 dM|| = ||0.4|| * sqrt(N) in noise units)
    Jw = np.linalg.solve(Lc, Jf)
    Fi_w = np.linalg.inv(Jw.T @ Jw)
    worst = {}
    Nn = Jf.shape[0]
    for n in KEY:
        k = ix[n]
        row = Fi_w[k] @ Jw.T                      # bias_k = row . (L^-1 dM)
        worst[n] = dict(worst_bias_over_sigma=float(0.4 * np.sqrt(Nn) * np.linalg.norm(row) / sd0[k]))
    Bres["worst_case_aligned"] = worst
    out["B_model_error_dM_0p4sigma"] = Bres

    # ---------------------------------------------------------------- C: range aliasing (classic 9)
    free9 = [ix[n] for n in ("t_hm", "t_pad", "hm_dcd", "cd_top", "swa", "d_si", "h_fin", "w_aa", "aa_tap")]
    J9 = Jf[:, free9]
    Ci9 = Ci
    K9 = np.linalg.inv(J9.T @ Ci9 @ J9) @ J9.T @ Ci9
    _, _, sd9, _ = M.crb(J9, C)
    dof = Jf.shape[0] - 9
    thr = CHI2.ppf(0.99, dof) / dof
    Cres = {"chi2_red_gate_99pct": thr}
    for ex in ("bow", "rnd", "dcd_sti", "bow_pos"):
        s1 = Jf[:, ix[ex]]                          # per unit (nm or frac) of the excluded param
        r1 = s1 - J9 @ (K9 @ s1)
        w_tot = float(np.linalg.solve(Lc, s1) @ np.linalg.solve(Lc, s1))
        w_res = float(np.linalg.solve(Lc, r1) @ np.linalg.solve(Lc, r1))
        # chi2_red(delta) = 1 + delta^2 w_res / dof  -> delta at gate
        delta_gate = float(np.sqrt((thr - 1) * dof / w_res))
        b1 = K9 @ s1
        Cres[ex] = dict(absorbed_fraction=1 - w_res / w_tot,
                        delta_at_gate=delta_gate,
                        generator_range=float(d["range"][ix[ex]]),
                        silent_bias_at_gate_nm={n: float(b1[free9.index(ix[n])] * delta_gate)
                                                for n in ("h_fin", "d_si", "w_aa", "cd_top", "t_hm")},
                        silent_bias_over_crb3={n: float(b1[free9.index(ix[n])] * delta_gate / (3 * sd9[free9.index(ix[n])]))
                                               for n in ("h_fin", "d_si", "w_aa", "cd_top", "t_hm")})
    out["C_range_aliasing_classic9"] = Cres

    # ---------------------------------------------------------------- D: lambda >= 320 nm only
    keep = np.tile(wl >= 320, 5)
    Ck = C[np.ix_(keep, keep)]
    _, _, sdk, _ = M.crb(Jf[keep], Ck)
    out["D_band_ge_320nm"] = {n: dict(crb3_full=3 * sd0[ix[n]], crb3_ge320=3 * sdk[ix[n]],
                                      ratio=sdk[ix[n]] / sd0[ix[n]]) for n in names}

    # ---------------------------------------------------------------- E: prior dominance on our J
    i_t, i_n = ix["d_si"], ix["rnd"]
    E = dict(pair="d_si (D_act analogue) vs rnd (corner rounding, nuisance)",
             data_only=dict(corr=corr0[i_t, i_n], sd_d_si=sd0[i_t], sd_rnd=sd0[i_n]))
    rows = []
    F0 = Jf.T @ Ci @ Jf
    for s_p in (10.0, 1.0, 0.346, 0.2, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01):
        P = np.zeros(len(names))
        P[i_n] = 1.0 / s_p ** 2
        Fp = F0 + np.diag(P)
        cv = np.linalg.inv(Fp)
        sd = np.sqrt(np.diag(cv))
        # share of the d_si posterior precision that comes from the prior: 1 - sd_post^2 / sd_data^2 is the
        # variance reduction bought by the prior (0 = all data)
        prior_share = 1.0 - sd[i_t] ** 2 / sd0[i_t] ** 2
        # MAP bias from a prior-mean error of +1 sigma_prior on rnd: (Fp^-1 P) dmu
        dmu = np.zeros(len(names))
        dmu[i_n] = s_p
        bias = cv @ (P * dmu)
        rows.append(dict(prior_sd_rnd=s_p, prior_over_data_sd=s_p / sd0[i_n], corr=cv[i_t, i_n] / (sd[i_t] * sd[i_n]),
                         crb3_d_si=3 * sd[i_t], variance_reduction_from_prior_d_si=prior_share,
                         map_bias_d_si_per_1sigma_prior_error=bias[i_t],
                         map_bias_d_si_per_0p1nm_prior_error=bias[i_t] * 0.1 / s_p,
                         map_bias_over_reported_sd=bias[i_t] / sd[i_t]))
    E["scan"] = rows
    out["E_prior_dominance_dsi_rnd"] = E
    M.dump(OUT, out)
    # short console summary
    print("CRB verify:", np.allclose(3 * sd0, d["crb_ref"], rtol=2e-3))
    for n in KEY:
        print(n, "A-mid ratio random/floated", round(A["mid"]["per_param"][n]["ratio_random"], 2),
              round(A["mid"]["per_param"][n]["ratio_floated"], 2), "bias/sigma",
              {k: round(v, 2) for k, v in A["mid"]["per_param"][n]["bias_unmodelled_over_sigma"].items()})
    print("A peak S/N", A["mid"]["peak_signal_over_noise"], "added chi2", A["mid"]["added_chi2_red_after_fit"])
    for k, v in Bres.items():
        print("B", k, {n: (round(x.get("rms_bias_over_sigma", x.get("worst_bias_over_sigma")), 2)) for n, x in v.get("per_param", v).items()},
              v.get("added_chi2_red_median"))
    for k, v in Cres.items():
        print("C", k, v)
    print("D", {n: round(v["ratio"], 2) for n, v in out["D_band_ge_320nm"].items()})
    for r in rows:
        print("E", {k: round(v, 3) for k, v in r.items()})


if __name__ == "__main__":
    main()
