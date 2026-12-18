"""z_res = 2-4 PCA modes from >=20 STEM cells: small-sample stability  (co-verify, ML)

Model (nm; engineering estimates, see findings/ml.json):
  contour r(s) of a saddle-fin cross-section sampled at D = 120 points (1 nm along the boundary).
  x = mu + sum_k a_k u_k      systematic residual shape modes (what z_res should capture), std SIG
      + LER_cell              cell-local stochastic roughness (sigma 0.5 nm, Gaussian corr. length 8 nm)
      + e_meas                STEM contour-extraction noise (white, sigma 0.3 nm)

Scenarios
  S1  noise only (no LER), 20 cells from 20 different sites           -> pure small-sample PCA effect
  S2  noise + LER, 20 sites                                           -> realistic contamination
  S3  noise + LER, 20 cells from ONE site (systematic a_k identical) -> PCA sees only LER + noise
  S4  S2 but each contour first projected on a 12-term smooth basis (D_eff = 12)  -> cheap fix

Metrics (1000 Monte-Carlo repetitions): per-mode angle |<v_k, u_k>| (deg), max principal angle of the
top-2 / top-4 subspaces, sample eigenvalue / true mode variance SIG_k^2, captured systematic variance
tr(P_hat S_sys)/tr(S_sys).  Analytic reference (spiked covariance, white noise sigma^2, gamma = D/(n-1)):
BBP threshold  lambda_k > sigma^2 sqrt(gamma);  cos^2 = (1 - gamma/l^2)/(1 + gamma/l), l = lambda_k/sigma^2.

Run: .venv/bin/python co-verify/calc/ml_pca20.py      (~20 s)
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_pca20.out.json")
rng = np.random.default_rng(20261219)
D = 120
s = np.arange(D, dtype=float)
SIG = np.array([1.0, 0.6, 0.35, 0.2])
K = SIG.size
LER_SIG, LER_XI, NOISE_SIG = 0.5, 8.0, 0.3

# smooth orthonormal true modes (low-order cosines, mixed)
Bm = np.stack([np.cos(np.pi * (k + 1) * s / D) + 0.3 * np.sin(np.pi * (k + 0.5) * s / D) for k in range(K)], 1)
U, _ = np.linalg.qr(Bm)
Cler = LER_SIG ** 2 * np.exp(-0.5 * (s[:, None] - s[None, :]) ** 2 / LER_XI ** 2)
Lc = np.linalg.cholesky(Cler + 1e-9 * np.eye(D))
# 12-term smooth basis (cosines up to order 11) for the S4 fix; contains the true modes up to their sin parts
Bs, _ = np.linalg.qr(np.stack([np.cos(np.pi * j * s / D) for j in range(12)] +
                              [np.sin(np.pi * (k + 0.5) * s / D) for k in range(K)], 1))


def draw(n, ler=True, one_site=False):
    a = rng.standard_normal((1 if one_site else n, K)) * SIG
    if one_site:
        a = np.repeat(a, n, 0)
    x = a @ U.T + NOISE_SIG * rng.standard_normal((n, D))
    if ler:
        x += rng.standard_normal((n, D)) @ Lc.T
    return x


def principal_max(V, W):
    sv = np.linalg.svd(W.T @ V, compute_uv=False)
    return float(np.degrees(np.arccos(np.clip(sv.min(), -1, 1))))


def run(n, reps=1000, ler=True, one_site=False, smooth=False):
    S_sys = U @ np.diag(SIG ** 2) @ U.T
    ang, sub2, sub4, eig, cap = [], [], [], [], []
    for _ in range(reps):
        X = draw(n, ler, one_site)
        if smooth:
            X = (X @ Bs) @ Bs.T
        Xc = X - X.mean(0)
        _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
        V = Vt[:K].T
        lam = sv[:K] ** 2 / (n - 1)
        ang.append([np.degrees(np.arccos(min(1.0, abs(V[:, k] @ U[:, k])))) for k in range(K)])
        sub2.append(principal_max(V[:, :2], U[:, :2]))
        sub4.append(principal_max(V, U))
        eig.append(lam / SIG ** 2)
        cap.append(np.trace(V @ V.T @ S_sys) / np.trace(S_sys))
    q = lambda a, p: np.round(np.quantile(np.asarray(a), p, axis=0), 3).tolist()
    return {"mode_angle_deg_median": q(ang, 0.5), "mode_angle_deg_p90": q(ang, 0.9),
            "top2_subspace_max_angle_deg_median": q(sub2, 0.5), "top4_subspace_max_angle_deg_median": q(sub4, 0.5),
            "eig_over_true_var_median": q(eig, 0.5), "captured_systematic_var_median": q(cap, 0.5),
            "captured_systematic_var_p10": q(cap, 0.1)}


def bbp(n, sigma2, d):
    g = d / (n - 1)
    out = []
    for lam in SIG ** 2:
        l = lam / sigma2
        c2 = (1 - g / l ** 2) / (1 + g / l) if l > np.sqrt(g) else 0.0
        out.append(round(float(np.degrees(np.arccos(np.sqrt(max(c2, 0.0))))), 1))
    return {"gamma": round(g, 2), "threshold_var_nm2": round(float(sigma2 * np.sqrt(g)), 3),
            "threshold_std_nm": round(float(np.sqrt(sigma2 * np.sqrt(g))), 3), "asymptotic_mode_angle_deg": out}


res = {"model": {"D": D, "mode_std_nm": SIG.tolist(), "LER_sigma_nm": LER_SIG, "LER_corr_nm": LER_XI,
                 "stem_noise_sigma_nm": NOISE_SIG,
                 "LER_lowfreq_mode_var_nm2": round(float(np.linalg.eigvalsh(Cler)[-1]), 3)},
       "analytic_BBP_noise_only": {f"n{n}": bbp(n, NOISE_SIG ** 2, D) for n in (20, 50, 200)},
       "analytic_BBP_noise_only_Deff12": {f"n{n}": bbp(n, NOISE_SIG ** 2, 12) for n in (20, 50)}}
for name, kw in [("S1_noise_only", dict(ler=False)), ("S2_noise_LER", dict()),
                 ("S3_one_site", dict(one_site=True)), ("S4_smooth_basis_D12", dict(smooth=True)),
                 ("S4b_smooth_noLER", dict(smooth=True, ler=False))]:
    for n in (20, 50, 200):
        if name == "S3_one_site" and n != 20:
            continue
        key = f"{name}_n{n}"
        res[key] = run(n, reps=1000 if n < 200 else 300, **kw)
        print(key, res[key])

F = 14.0
cell_nm2 = 6 * F ** 2
n_spot = np.pi * (30e3 / 2) ** 2 / cell_nm2
res["spot_average"] = {"cell_area_nm2": cell_nm2, "spot_diam_um": 30.0, "cells_in_spot": float(f"{n_spot:.3g}"),
                       "LER_sigma_after_spot_average_nm": float(f"{LER_SIG / np.sqrt(n_spot):.2g}")}
# lamella projection: a wall inclined by theta to the beam-normal plane smears laterally by t*tan(theta)
res["lamella_projection_smear_nm"] = {f"t{t}nm": {"theta26.6": round(t * np.tan(np.arctan(0.5)), 2),
                                                 "theta63.4": round(t * np.tan(np.arctan(2.0)), 2)}
                                      for t in (10, 15, 20, 30)}
print(res["lamella_projection_smear_nm"])
print(res["analytic_BBP_noise_only"], res["analytic_BBP_noise_only_Deff12"], res["spot_average"], res["model"])
with open(OUT, "w") as f:
    json.dump(res, f, indent=1)
