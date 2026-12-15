import os, sys, json
sys.path.insert(0, "/private/tmp/claude-501/s/475670487275/scratchpad")
from gm4_impact import *  # noqa
d = np.load("/private/tmp/claude-501/s/475670487275/scratchpad/gm4_stage2.npz", allow_pickle=True)
P, J = d["P"], d["J"]; A = P[0]
S0 = d["S_None"][0]
C = spectra.noise_cov(S0); L = np.linalg.cholesky(C)
Jw = np.linalg.solve(L, J.reshape(-1, J.shape[-1]))
MJ = GR.metric_jacobian(A, source="voxel")
names, Gm = MJ["names"], MJ["G"]
lim = G.CONTROL_LIMITS
out = {}
for k in ("loglin", "logquad", "pav"):
    dS = d[f"S_{k}"][0] - S0
    r = np.linalg.solve(L, dS.ravel())
    for setname, idx in (("15free", list(range(15))), ("classic", list(G.CLASSIC_FREE))):
        Ji = Jw[:, idx]
        F = Ji.T @ Ji
        Finv = np.linalg.pinv(F, rcond=1e-12)
        dp = np.zeros(15); dp[idx] = Finv @ (Ji.T @ r)
        dm = Gm @ dp
        cov_p = np.zeros((15, 15)); cov_p[np.ix_(idx, idx)] = Finv
        sm = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Gm, cov_p, Gm), 0))
        rel = {n: (float(dm[i]), float(dm[i] / lim[n]), float(abs(dm[i]) / sm[i]) if sm[i] > 0 else None)
               for i, n in enumerate(names) if n in lim and np.isfinite(dm[i])}
        worst_lim = max(rel.items(), key=lambda kv: abs(kv[1][1]))
        key = {n: rel[n] for n in G.KEY_METRICS if n in rel}
        out[(k, setname)] = dict(dp=dict(zip(G.PARAM_NAMES, np.round(dp, 4).tolist())),
                                 worst_bias_over_limit=(worst_lim[0], worst_lim[1]),
                                 max_key_bias_over_limit=max((abs(v[1]), n) for n, v in key.items()),
                                 max_bias_over_crb=max((v[2] or 0, n) for n, v in rel.items()),
                                 sqrt_chi2=float(np.sqrt(r @ r)), key=key)
        print(k, setname, "sqrt(chi2)=%.3f" % np.sqrt(r @ r))
        print("  dp:", {n: v for n, v in out[(k, setname)]["dp"].items() if abs(v) > 1e-3})
        print("  worst |bias|/L0:", worst_lim[0], np.round(worst_lim[1], 4), " key max:", out[(k, setname)]["max_key_bias_over_limit"])
        print("  max |bias|/CRB sigma:", out[(k, setname)]["max_bias_over_crb"])
        print("  key:", {n: (round(v[0], 4), round(v[1], 4)) for n, v in key.items()})
