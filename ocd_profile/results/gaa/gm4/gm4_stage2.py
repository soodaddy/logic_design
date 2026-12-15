import os, sys, time, json
sys.path.insert(0, "/private/tmp/claude-501/s/475670487275/scratchpad")
from gm4_impact import *   # noqa  (sets single-thread env)

if __name__ == "__main__":
    KINDS = (None, "loglin", "logquad", "pav")
    lo, hi = np.asarray(G.PARAM_LO, float), np.asarray(G.PARAM_HI, float)
    nom = np.asarray(G.NOMINAL, float)
    A = nom.copy(); A[14] = 10.0                       # NOMINAL with max residual SiGe
    B = A.copy(); B[1] = hi[1]                         # + thickest gap
    rng = np.random.default_rng(7)
    R = G.sample_params(rng, 40); R = R[R[:, 14] > 0][:4]
    P = np.vstack([A, B, R])
    feas = [bool(GR.feasible(p)) for p in P]
    gv = gs.gaa_voxel()
    vol = [float(gv.voxelize(p)[..., J_SIGE].mean()) for p in P]
    print("feasible", feas, "SiGe vol", np.round(vol, 5), "res_w", np.round(P[:, 14], 2))
    from multiprocessing import get_context
    t0 = time.time()
    with get_context("spawn").Pool(2) as pool:
        res = pool.map(task, [(p, KINDS) for p in P], chunksize=1)
        print("spectra", time.time() - t0)
        # Jacobian (all 15 params) at A for linear bias estimate
        t0 = time.time()
        J = GR.jacobian(A, harmonics=(3, 2), pool=pool)
        print("jacobian", time.time() - t0)
    rows = []
    for i, r in enumerate(res):
        S0 = r[None]; sig = spectra.noise_sigma(S0)
        L = np.linalg.cholesky(spectra.noise_cov(S0))
        for k in KINDS[1:]:
            d = r[k] - S0; z = np.abs(d) / sig
            ij = np.unravel_index(z.argmax(), z.shape)
            rows.append(dict(i=i, res_w=float(P[i, 14]), vol=vol[i], kind=k, max_sigma=float(z.max()),
                             med_sigma=float(np.median(z)), med_sigma_600=float(np.median(z[:, WL >= 600])),
                             chi2_full=float(np.sum(np.linalg.solve(L, d.ravel()) ** 2)),
                             argmax=[spectra.CHANNELS[ij[0]], float(WL[ij[1]])]))
            print(rows[-1])
    np.savez("/private/tmp/claude-501/s/475670487275/scratchpad/gm4_stage2.npz", P=P, J=J,
             **{f"S_{k}": np.array([r[k] for r in res]) for k in KINDS})
    json.dump(dict(rows=rows, vol=vol, feas=feas), open("/private/tmp/claude-501/s/475670487275/scratchpad/gm4_stage2.json", "w"), indent=1)
