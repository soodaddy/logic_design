"""MET calc 2 - is |r(H_fin, W_Si)| 0.94 -> 0.58 'measurement information' or 'prior'?

Linear-Gaussian 2-parameter model (theta = [W_Si, H_fin]).  Posterior precision = F (data) + P (prior, diagonal).
1. Inverse problem: take the dossier's own posterior numbers (Track A 1a: 3sigma W_Si 0.24, H_fin 0.44-0.46,
   |r| 0.58) and assume the single-step data-only correlation is 0.94.  For a diagonal prior the off-diagonal of
   the posterior precision equals that of F, so the precision split data/prior is fixed by the two correlations.
   We solve for the data-only 3sigma and the prior 3sigma that the claim implies, for three prior allocations
   (equal share on both, prior on H_fin only, prior on W_Si only).
2. Forward scan: data-only 3sigma (from 1) fixed, prior width scanned -> |r|, 3sigma, MAP bias per 1 nm
   prior-mean error (the FF / Sigma_eta mean is wrong by 1 nm, e.g. DBO TDO).
3. Same algebra for the 'with SXR' 0.52.
Run: .venv/bin/python co-verify/calc/metrology_prior_toy.py   (< 1 s)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402

import metrology_common as M  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "metrology_prior_toy_out.json")


def post_from(F, P):
    C = np.linalg.inv(F + np.diag(P))
    sd = np.sqrt(np.diag(C))
    return C, sd, C[0, 1] / (sd[0] * sd[1])


def implied(s3_post, r_post, r_data, alloc):
    """Given posterior 3sigma (2,), posterior corr, data-only corr -> data-only 3sigma and prior 3sigma.
    alloc: (a_W, a_H) prior share of the posterior-precision diagonal; one of them may be fixed to 0,
    the other is solved so that the data-only correlation equals r_data."""
    s = np.asarray(s3_post) / 3.0
    C = np.array([[s[0] ** 2, r_post * s[0] * s[1]], [r_post * s[0] * s[1], s[1] ** 2]])
    Q = np.linalg.inv(C)                         # posterior precision
    q12 = Q[0, 1]
    # data precision F: F12 = q12, F_ii = (1 - a_i) Q_ii, need F12^2 / (F11 F22) = r_data^2
    # normalised precision off-diagonal of Q is -r_post; (1-aW)(1-aH) = r_post^2 / r_data^2
    prod = r_post ** 2 / r_data ** 2
    if alloc == "equal":
        aW = aH = 1 - np.sqrt(prod)
    elif alloc == "H_only":
        aW = 0.0
        aH = 1 - prod
    elif alloc == "W_only":
        aH = 0.0
        aW = 1 - prod
    F = np.array([[(1 - aW) * Q[0, 0], q12], [q12, (1 - aH) * Q[1, 1]]])
    Cd = np.linalg.inv(F)
    sd_d = np.sqrt(np.diag(Cd))
    prior_sd = np.array([1 / np.sqrt(aW * Q[0, 0]) if aW > 0 else np.inf,
                         1 / np.sqrt(aH * Q[1, 1]) if aH > 0 else np.inf])
    P = np.array([aW * Q[0, 0], aH * Q[1, 1]])
    # MAP bias from a +1 nm prior-mean error on each parameter: (F+P)^-1 P dmu
    bias_W_err = C @ (P * np.array([1.0, 0.0]))
    bias_H_err = C @ (P * np.array([0.0, 1.0]))
    return dict(alloc=alloc, prior_share_of_precision=dict(W_Si=aW, H_fin=aH),
                data_only_3sigma=dict(W_Si=3 * sd_d[0], H_fin=3 * sd_d[1]),
                data_only_corr=float(Cd[0, 1] / (sd_d[0] * sd_d[1])),
                posterior_3sigma=dict(W_Si=3 * s[0], H_fin=3 * s[1]),
                prior_3sigma=dict(W_Si=3 * prior_sd[0], H_fin=3 * prior_sd[1]),
                optimism_factor_3sigma=dict(W_Si=sd_d[0] / s[0], H_fin=sd_d[1] / s[1]),
                map_bias_per_1nm_prior_error_on_W=dict(W_Si=bias_W_err[0], H_fin=bias_W_err[1]),
                map_bias_per_1nm_prior_error_on_H=dict(W_Si=bias_H_err[0], H_fin=bias_H_err[1]))


def main():
    out = {}
    specs = {"1a": (0.30, 0.60), "1b": (0.20, 0.45), "1c": (0.15, 0.35)}
    out["claim_trackA_1a"] = [implied((0.24, 0.46), 0.61, 0.94, a) for a in ("equal", "H_only", "W_only")]
    out["claim_demo_1a_r058"] = [implied((0.24, 0.44), 0.58, 0.94, a) for a in ("equal", "H_only", "W_only")]
    out["claim_trackB_1c_r052"] = [implied((0.12, 0.26), 0.52, 0.94, a) for a in ("equal", "H_only", "W_only")]
    out["specs_3sigma"] = specs

    # forward scan: data-only from the 'equal' solution of the demo
    base = out["claim_demo_1a_r058"][0]
    sdW, sdH = base["data_only_3sigma"]["W_Si"] / 3, base["data_only_3sigma"]["H_fin"] / 3
    r = 0.94
    Cd = np.array([[sdW ** 2, r * sdW * sdH], [r * sdW * sdH, sdH ** 2]])
    F = np.linalg.inv(Cd)
    scan = []
    for k in (100, 10, 5, 3, 2, 1.5, 1.0, 0.75, 0.5, 0.3):     # prior sd = k x data-only marginal sd (both params)
        P = np.array([1 / (k * sdW) ** 2, 1 / (k * sdH) ** 2])
        C, sd, rr = post_from(F, P)
        bW = C @ (P * np.array([1.0, 0.0]))
        bH = C @ (P * np.array([0.0, 1.0]))
        scan.append(dict(prior_sd_over_data_sd=k, prior_3sigma_W=3 * k * sdW, prior_3sigma_H=3 * k * sdH,
                         corr=rr, post_3sigma_W=3 * sd[0], post_3sigma_H=3 * sd[1],
                         map_bias_W_per_1nm_W_prior_error=bW[0], map_bias_H_per_1nm_W_prior_error=bW[1],
                         map_bias_W_per_1nm_H_prior_error=bH[0], map_bias_H_per_1nm_H_prior_error=bH[1]))
    out["forward_scan_demo_data_only"] = dict(data_only_3sigma=dict(W_Si=3 * sdW, H_fin=3 * sdH), r_data=r, rows=scan)

    # prior on H_fin built from FF (D_sti - D_act style) with DBO TDO sigma 1.5 nm, HV-SEM 0.8 nm (dossier values)
    ff = []
    for sig_ff in (0.8, 1.5, 2.5):
        P = np.array([0.0, 1 / sig_ff ** 2])
        C, sd, rr = post_from(F, P)
        ff.append(dict(ff_sigma_on_H=sig_ff, corr=rr, post_3sigma_W=3 * sd[0], post_3sigma_H=3 * sd[1]))
    out["realistic_FF_prior_on_H_only"] = ff
    M.dump(OUT, out)
    for k in ("claim_trackA_1a", "claim_demo_1a_r058", "claim_trackB_1c_r052"):
        for row in out[k]:
            print(k, row["alloc"], {kk: {a: round(b, 3) for a, b in v.items()} if isinstance(v, dict) else v for kk, v in row.items() if kk != "alloc"})
    for row in scan:
        print({k: round(v, 3) for k, v in row.items()})
    print(ff)


if __name__ == "__main__":
    main()
