"""GM4 impact study (scratch; materials.py untouched).
Monotone-corrected SiGe(Ge30) k in the red/NIR sub-gap tail, spectra through the DB path
(voxelize -> optical_layers -> RCWA (3,2) symmetry, same eps tables except the SiGe column),
differences in noise-sigma units, and linear (GLS) parameter/metric bias at NOMINAL."""
import os, sys, time, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, "/Users/soodaddy/claude-lesson/ocd_profile")
import numpy as np
from ocdvox import materials as M, gaa_geometry as G, gaa_spectra as gs, rcwa, spectra, gaa_recipe as GR

WL = np.asarray(gs.WAVELENGTHS, np.float64)
HC = M.HC_EV_NM
J_SIGE = list(G.MATERIALS).index("SiGe")

# ------------------------------------------------------------------ corrected k variants
LAM_FIT = (600.0, 870.0)          # fit window (model range ends at 870 nm)
LAM_BLEND = (600.0, 640.0)        # cosine blend original -> corrected


def _k_dense():
    lam = np.linspace(LAM_FIT[0], LAM_FIT[1], 2701)
    return lam, M.nk("SiGe", lam).imag


def k_variant(lam_nm, kind):
    lam_nm = np.asarray(lam_nm, np.float64)
    k0 = M.nk("SiGe", lam_nm).imag
    ld, kd = _k_dense()
    Ed = HC / ld
    if kind in ("loglin", "logquad"):
        c = np.polyfit(Ed, np.log(kd), 1 if kind == "loglin" else 2)
        kc = np.exp(np.polyval(c, HC / lam_nm))
    elif kind == "pav":                               # isotonic (non-increasing in lambda) LSQ fit
        y = kd.copy(); w = np.ones_like(y); blocks = [[y[0], 1.0, 1]]
        for yi in y[1:]:
            blocks.append([yi, 1.0, 1])
            while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:   # violation: k must decrease
                a, b = blocks[-2], blocks[-1]
                blocks[-2] = [(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]]
                blocks.pop()
        yf = np.concatenate([[b[0]] * b[2] for b in blocks])
        kc = np.interp(lam_nm, ld, yf)
    else:
        raise ValueError(kind)
    t = np.clip((lam_nm - LAM_BLEND[0]) / (LAM_BLEND[1] - LAM_BLEND[0]), 0, 1)
    wgt = 0.5 - 0.5 * np.cos(np.pi * t)
    return np.where(lam_nm < LAM_BLEND[0], k0, (1 - wgt) * k0 + wgt * kc)


def eps_tables(kind):
    e = M.eps_table(WL, names=G.MATERIALS).copy()
    if kind is not None:
        N = M.nk("SiGe", WL)
        e[:, J_SIGE] = (N.real + 1j * k_variant(WL, kind)) ** 2       # n kept (KK change of n ~ 1e-3, see note)
    return e, np.ones(WL.size, np.complex128), M.eps("Si", WL)


def spectrum(p, tabs):
    gv = gs.gaa_voxel()
    fl, th = gv.optical_layers(gv.voxelize(np.asarray(p, np.float64)))
    em, es, eb = tabs
    J = rcwa.reflect_zero_order_multi(WL, np.asarray(fl, np.float64), np.asarray(th, np.float64), em, es, eb,
                                      G.PX, G.PY, angles=gs.ANGLES, harmonics=(3, 2),
                                      factorization=gs.FACTORIZATION, symmetry=True)
    return spectra.jones_to_channels(J[0], J[1])


def task(args):
    p, kinds = args
    out = {k: spectrum(p, eps_tables(k)) for k in kinds}
    return out


if __name__ == "__main__":
    KINDS = (None, "loglin", "logquad", "pav")
    # --- k diagnostics
    lam = np.linspace(500, 870, 3701)
    diag = {}
    for k in KINDS:
        kk = M.nk("SiGe", lam).imag if k is None else k_variant(lam, k)
        diag[str(k)] = dict(n_rises=int((np.diff(kk) > 1e-12).sum()),
                            max_bump=float((kk - np.minimum.accumulate(kk)).max()),
                            max_dk_vs_orig=float(np.abs(kk - M.nk("SiGe", lam).imag).max()),
                            k633=float(np.interp(633, lam, kk)), k800=float(np.interp(800, lam, kk)))
    print(json.dumps(diag, indent=1))
    # self-check: original tables reproduce gs path
    S_chk = spectrum(G.NOMINAL, eps_tables(None)); S_ref = gs.simulate_params(G.NOMINAL)
    print("path check max|dS| vs gs.simulate_params:", np.abs(S_chk - S_ref).max())

    rng = np.random.default_rng(2024)
    P = np.vstack([np.asarray(G.NOMINAL, np.float64)[None], G.sample_params(rng, 5)])
    from multiprocessing import get_context
    t0 = time.time()
    with get_context("spawn").Pool(2) as pool:
        res = pool.map(task, [(p, KINDS) for p in P], chunksize=1)
    print("spectra time", time.time() - t0)
    rows = []
    for i, r in enumerate(res):
        S0 = r[None]; sig = spectra.noise_sigma(S0); C = spectra.noise_cov(S0)
        L = np.linalg.cholesky(C)
        for k in KINDS[1:]:
            d = r[k] - S0
            z = np.abs(d) / sig
            wsel = WL >= 600
            chi2 = float(np.sum(np.linalg.solve(L, d.ravel()) ** 2))
            rows.append(dict(i=i, kind=k, max_sigma=float(z.max()), med_sigma=float(np.median(z)),
                             med_sigma_600=float(np.median(z[:, wsel])), chi2_full=chi2,
                             argmax=(spectra.CHANNELS[int(np.unravel_index(z.argmax(), z.shape)[0])],
                                     float(WL[np.unravel_index(z.argmax(), z.shape)[1]]))))
            print(rows[-1])
    np.savez("/private/tmp/claude-501/s/475670487275/scratchpad/gm4_spectra.npz", P=P,
             **{f"S_{k}": np.array([r[k] for r in res]) for k in KINDS})
    json.dump(dict(diag=diag, rows=rows), open("/private/tmp/claude-501/s/475670487275/scratchpad/gm4_rows.json", "w"),
              indent=1)
