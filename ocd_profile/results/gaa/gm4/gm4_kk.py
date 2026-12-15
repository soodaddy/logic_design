import sys, json
sys.path.insert(0, "/private/tmp/claude-501/s/475670487275/scratchpad")
import gm4_impact as GI
from gm4_impact import *  # noqa

def dn_kk(lam_nm, kind):
    """KK-consistent n change for the k change (principal value, dense E grid, dk = 0 outside 600-870 nm)."""
    Ep = np.linspace(HC / 870.0, HC / 600.0, 20001); dE = Ep[1] - Ep[0]
    dk = k_variant(HC / Ep, kind) - M.nk("SiGe", HC / Ep).imag
    E = HC / np.asarray(lam_nm, float)
    out = np.empty_like(E)
    for i, e in enumerate(E):
        den = Ep ** 2 - e ** 2
        m = np.abs(Ep - e) > 1.5 * dE
        out[i] = 2 / np.pi * np.sum(Ep[m] * dk[m] / den[m]) * dE
    return out

def eps_tables_kk(kind):
    e = M.eps_table(WL, names=G.MATERIALS).copy()
    N = M.nk("SiGe", WL)
    e[:, J_SIGE] = (N.real + dn_kk(WL, kind) + 1j * k_variant(WL, kind)) ** 2
    return e, np.ones(WL.size, np.complex128), M.eps("Si", WL)

def task_kk(p):
    return spectrum(p, eps_tables_kk("logquad"))

if __name__ == "__main__":
    lam = np.linspace(500, 850, 71)
    print("max |dn_KK| logquad:", np.abs(dn_kk(lam, "logquad")).max(), " loglin:", np.abs(dn_kk(lam, "loglin")).max())
    d = np.load("/private/tmp/claude-501/s/475670487275/scratchpad/gm4_stage2.npz")
    P = d["P"]
    from multiprocessing import get_context
    with get_context("spawn").Pool(2) as pool:
        S = pool.map(task_kk, list(P), chunksize=1)
    for i, s in enumerate(S):
        S0 = d["S_None"][i]; z = np.abs(s - S0) / spectra.noise_sigma(S0)
        L = np.linalg.cholesky(spectra.noise_cov(S0)); r = np.linalg.solve(L, (s - S0).ravel())
        ij = np.unravel_index(z.argmax(), z.shape)
        print(i, "max %.3f sigma  chi2 %.4f" % (z.max(), r @ r), spectra.CHANNELS[ij[0]], WL[ij[1]])
    np.save("/private/tmp/claude-501/s/475670487275/scratchpad/gm4_kk_S.npy", np.array(S))
