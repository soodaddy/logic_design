"""Self-verification of ocdvox/materials.py, tmm.py, rcwa.py (SPEC section 3).

Run from the project root:   .venv/bin/python scripts/check_optics.py [--quick] [--json out.json]

Checks
  0. material constants at reference wavelengths
  1. uniform stack: RCWA (analytic fast path AND the patterned/series engine) vs TMM, complex r_s, r_p
  2. lossless crossed grating: sum(R_orders + T_orders) = 1 (several orders propagating)
  3. independent eigen-decomposition RCWA (Rumpf S-matrix, star products) vs ocdvox.rcwa
  4. symmetry: circular hole -> Rxx = Ryy at normal incidence; mirror plane -> r_sp = r_ps = 0
  5. bare Si Psi/Delta at 65 deg, 633 nm vs closed-form Fresnel
  6. lateral-shift invariance of the zero order
  7. harmonics convergence table (1,1)..(5,5) for the demo contact-hole structure
  8. timing of the demo structure (W=49, theta=0 and 65 deg), single thread
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ocdvox import materials as M  # noqa: E402
from ocdvox import rcwa, tmm  # noqa: E402

try:
    from ocdvox import voxel as V  # noqa: E402
except Exception:  # pragma: no cover - voxel module written in parallel
    V = None

FAILS: list[str] = []
OUT: dict = {}
WL49 = np.linspace(250, 850, 49)
PX = PY = 120.0


def check(cond, msg):
    print(("  [ok]   " if cond else "  [FAIL] ") + msg)
    if not cond:
        FAILS.append(msg)


# ----------------------------------------------------------------------------- structures
def disc_fraction(n, period, cx, cy, rx, ry, ss=8):
    """Anti-aliased area fraction (n, n) of an ellipse inside each pixel (ss x ss supersampling)."""
    g = (np.arange(n * ss) + 0.5) * period / (n * ss)
    X, Y = np.meshgrid(g, g, indexing="xy")
    inside = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1.0
    return inside.reshape(n, ss, n, ss).mean(axis=(1, 3))


def hole_stack(n=32, d_mask=60.0, d_ox=50.0, d_rec=40.0, ell=1.0, cx=None, cy=None,
               t_mask=30.0, t_ox=100.0, t_rec=5.0, nz_ox=4):
    """Own test structure: Si3N4 mask (1 layer) / SiO2 (nz_ox tapered layers) / Si recess.
    Materials (air, Si, SiO2, Si3N4). Returns frac (L, n, n, 4), thickness (L,)."""
    cx = PX / 2 if cx is None else cx
    cy = PY / 2 if cy is None else cy
    layers, th = [], []

    def lay(mat, D, t):
        f = np.zeros((n, n, 4))
        h = disc_fraction(n, PX, cx, cy, D / 2, ell * D / 2)
        f[..., 0] = h
        f[..., mat] = 1 - h
        layers.append(f)
        th.append(t)

    lay(3, d_mask, t_mask)
    for j in range(nz_ox):
        lay(2, d_ox * (1 - 0.3 * (j + 0.5) / nz_ox), t_ox / nz_ox)
    lay(1, d_ox * 0.7, t_rec)
    return np.array(layers), np.array(th)


def demo_frac(seed=1, ell=None, symmetric=False):
    if V is None:
        f, t = hole_stack(ell=1.0 if ell is None else ell)
        return f, t
    p = V.sample_params(np.random.default_rng(seed))
    if symmetric:
        p = 0.5 * (V.PARAM_LO + V.PARAM_HI)
    if ell is not None:
        p[12] = ell
    return V.voxelize(p), V.DZ


# ----------------------------------------------------------------------------- reference RCWA
def _sqrt_branch(z):
    q = np.sqrt(z + 0j)
    flip = (q.imag < 0) | ((q.imag == 0) & (q.real < 0))
    return np.where(flip, -q, q)


def ref_rcwa_eig(wl, frac, thick, eps_mat, eps_sup, eps_sub, px, py, theta, phi, harmonics,
                 factorization="laurent"):
    """Independent textbook implementation: eigen-decomposition per layer, Rumpf symmetric
    S-matrices with the superstrate (air) as gap medium, Redheffer star products.
    Shares only the Jones (tangential -> s/p) projection and the convolution matrices."""
    prob = rcwa._Problem(wl, frac, thick, eps_mat, eps_sup, eps_sub, px, py, harmonics,
                         uniform_fast_path=False, factorization=factorization)
    Wn, N = wl.size, prob.N
    kx, ky = prob._k(theta, phi)
    I = np.eye(N)
    I2 = np.eye(2 * N)

    def homog(eps):
        e = eps[:, None]
        kz = _sqrt_branch(e - kx ** 2 - ky ** 2)
        Q = np.zeros((Wn, 2 * N, 2 * N), complex)
        Q[:, :N, :N] = np.einsum("wn,nm->wnm", -kx * ky, I)
        Q[:, :N, N:] = np.einsum("wn,nm->wnm", kx ** 2 - e, I)
        Q[:, N:, :N] = np.einsum("wn,nm->wnm", e - ky ** 2, I)
        Q[:, N:, N:] = np.einsum("wn,nm->wnm", kx * ky, I)
        lam = np.concatenate([kz, kz], axis=1)
        return Q / lam[:, None, :]          # V = Q kz^-1 (W = I)

    V0 = homog(prob.eps_sup)                 # gap = superstrate
    V0i = np.linalg.inv(V0)

    def star(A, B):
        A11, A12, A21, A22 = A
        B11, B12, B21, B22 = B
        D = A12 @ np.linalg.inv(I2 - B11 @ A22)
        F = B21 @ np.linalg.inv(I2 - A22 @ B11)
        return (A11 + D @ B11 @ A21, D @ B12, F @ A21, B22 + F @ A22 @ B12)

    S = (np.zeros((Wn, 2 * N, 2 * N), complex), np.broadcast_to(I2, (Wn, 2 * N, 2 * N)),
         np.broadcast_to(I2, (Wn, 2 * N, 2 * N)), np.zeros((Wn, 2 * N, 2 * N), complex))
    k0 = 2 * np.pi / wl
    for lay in prob.layers:
        E = prob.E[:, lay["idx"]]
        Ei = prob.Ei[:, lay["idx"]]
        Kx = np.einsum("wn,nm->wnm", kx, I)
        Ky = np.einsum("wn,nm->wnm", ky, I)
        P = np.block([[Kx @ Ei @ Ky, I - Kx @ Ei @ Kx], [Ky @ Ei @ Ky - I, -Ky @ Ei @ Kx]])
        if prob.Et is None:
            Exx = Eyy = E
            Exy = np.zeros_like(E)
        else:
            Exx, Exy, Eyy = (e[:, lay["idx"]] for e in prob.Et)
        Q = np.block([[-Kx @ Ky - Exy, Kx @ Kx - Eyy], [Exx - Ky @ Ky, Ky @ Kx + Exy]])
        lam2, Wm = np.linalg.eig(P @ Q)
        lam = _sqrt_branch(lam2)
        Vm = Q @ Wm / lam[:, None, :]
        Wi = np.linalg.inv(Wm)
        Vi = np.linalg.inv(Vm)
        A = Wi + Vi @ V0
        B = Wi - Vi @ V0
        X = np.exp(1j * lam * k0[:, None] * lay["d"])
        Xm = lambda Mx: X[:, :, None] * Mx  # noqa: E731
        Ai = np.linalg.inv(A)
        Dd = A - Xm(B @ Ai @ Xm(B))
        Ddi = np.linalg.inv(Dd)
        S11 = Ddi @ (Xm(B @ Ai @ Xm(A)) - B)
        S12 = Ddi @ Xm(A - B @ Ai @ B)
        S = star(S, (S11, S12, S12, S11))
    # transmission side (substrate)
    Vt = homog(prob.eps_sub)
    A = I2 + V0i @ Vt
    B = I2 - V0i @ Vt
    Ai = np.linalg.inv(A)
    St = (B @ Ai, 0.5 * (A - B @ Ai @ B), 2 * Ai, -Ai @ B)
    S = star(S, St)
    n0 = prob.n0
    Rt0 = S[0][:, [n0, N + n0]][:, :, [n0, N + n0]]
    J = rcwa._tangential_to_jones(Rt0, theta, phi)
    if prob.d_top_dropped:
        kz00 = np.sqrt(prob.eps_sup.real) * np.cos(np.deg2rad(theta))
        J = J * np.exp(2j * k0 * kz00 * prob.d_top_dropped)[:, None, None]
    return J


# ----------------------------------------------------------------------------- helpers
def channels(J0, J65):
    """SPEC section 4 channels from Jones matrices: Rxx_0, Ryy_0, N, C, S."""
    N, C, S = tmm.ncs(J65[:, 0, 0], J65[:, 1, 1])
    return np.stack([np.abs(J0[:, 1, 1]) ** 2, np.abs(J0[:, 0, 0]) ** 2, N, C, S])


CH_NAMES = ("Rxx_0", "Ryy_0", "N_65", "C_65", "S_65")


# ----------------------------------------------------------------------------- checks
def check_materials():
    print("\n[0] material constants")
    rows = {}
    for wl in (250, 290, 370, 633, 850):
        n_si = M.nk("Si", wl)[0]
        rows[wl] = dict(Si=(n_si.real, n_si.imag), SiO2=M.nk("SiO2", wl)[0].real,
                        Si3N4=M.nk("Si3N4", wl)[0].real)
        print(f"  {wl:4d} nm  Si n={n_si.real:.3f} k={n_si.imag:.4f}   SiO2 n={rows[wl]['SiO2']:.4f}"
              f"   Si3N4 n={rows[wl]['Si3N4']:.4f}")
    n633 = M.nk("Si", 633)[0]
    check(abs(n633.real - 3.88) < 0.02 and 0.012 < n633.imag < 0.022, "Si 633 nm n~3.88, k~0.016-0.019")
    check(M.nk("Si", 290)[0].imag > 5.0, "Si E2 region (290 nm) k > 5")
    check(M.nk("Si", 370)[0].real > 6.5, "Si E1 region (370 nm) n > 6.5")
    check(abs(M.nk("SiO2", 633)[0].real - 1.4570) < 2e-4, "SiO2 633 nm n = 1.457 (Malitson)")
    check(abs(M.nk("Si3N4", 633)[0].real - 2.02) < 0.03, "Si3N4 633 nm n ~ 2.02 (Philipp)")
    wlf = np.linspace(240, 860, 621)
    e = M.eps_table(wlf)
    check(np.all(np.isfinite(e)) and np.all(e.imag >= -1e-15), "eps finite and Im(eps) >= 0 on 240-860 nm")
    OUT["materials"] = {str(k): v for k, v in rows.items()}


def check_uniform():
    print("\n[1] uniform stack: RCWA vs TMM (complex r_s, r_p)")
    wl = WL49
    et = M.eps_table(wl)
    comp = [0, 3, 2, 1, 2]
    d = [20.0, 25.0, 100.0, 7.0, 3.0]
    frac = np.zeros((len(comp), 32, 32, 4))
    for l, c in enumerate(comp):
        frac[l, :, :, c] = 1
    nl = np.sqrt(et[:, comp])
    res = {}
    for th, ph in ((0, 0), (65, 0), (65, 30)):
        rs, rp = tmm.tmm_r(wl, nl, d, 1.0, np.sqrt(et[:, 1]), th)
        for fast in (True, False):
            J = rcwa.reflect_zero_order(wl, frac, d, et, 1.0, et[:, 1], PX, PY, th, ph, (2, 2),
                                        uniform_fast_path=fast)
            err = max(np.abs(J[:, 0, 0] - rs).max(), np.abs(J[:, 1, 1] - rp).max())
            xp = max(np.abs(J[:, 0, 1]).max(), np.abs(J[:, 1, 0]).max())
            key = f"theta={th},phi={ph},{'analytic' if fast else 'series-engine'}"
            res[key] = dict(max_err=float(err), max_cross=float(xp))
            check(err < 1e-10 and xp < 1e-12, f"{key}: max|dr|={err:.2e}, max|cross|={xp:.1e}")
    rs, rp = tmm.tmm_r(wl, nl[:, :0], [], 1.0, np.sqrt(et[:, 1]), 0)
    check(np.allclose(rp, -rs), "TMM normal incidence r_p = -r_s")
    OUT["uniform_vs_tmm"] = res


def check_energy(quick):
    print("\n[2] energy conservation, lossless crossed grating (Px=400, Py=300 nm)")
    wl = np.array([350.0, 455.0, 550.0, 633.0, 800.0])
    W = wl.size
    eps_mat = np.tile(np.array([1.0, 2.25, 4.0 + 0j]), (W, 1))    # air, glass, TiO2-like
    n = 40
    f1 = np.zeros((n, n, 3))
    h = disc_fraction(n, 400.0, 170, 140, 90, 60)                 # off-centre ellipse
    f1[..., 0] = h
    f1[..., 2] = 1 - h
    f2 = np.zeros((n, n, 3))
    yy, xx = np.meshgrid((np.arange(n) + .5) / n, (np.arange(n) + .5) / n, indexing="ij")
    bar = ((xx > 0.1) & (xx < 0.45)) | ((yy > 0.6) & (yy < 0.8) & (xx > 0.3))
    f2[..., 1] = bar
    f2[..., 0] = ~bar
    frac = np.stack([f1, f2])
    th_ = np.array([120.0, 80.0])
    worst = 0.0
    res = []
    for fz, harm in [(f, h) for f in ("laurent", "nv") for h in (((3, 3),) if quick else ((3, 3), (5, 5)))]:
        for th, ph in ((0, 0), (30, 20), (65, 0)):
            for pol in ("s", "p"):
                o = rcwa.reflect_orders(wl, frac, th_, eps_mat, 1.0, 2.25, 400.0, 300.0, th, ph,
                                        harm, pol=pol, factorization=fz)
                tot = o["R"] + o["T"]
                nprop = int(((o["R_orders"] > 1e-12) | (o["T_orders"] > 1e-12)).sum(1).max())
                worst = max(worst, np.abs(tot - 1).max())
                res.append(dict(factorization=fz, harm=harm, theta=th, phi=ph, pol=pol,
                                max_dev=float(np.abs(tot - 1).max()), R=o["R"].tolist(),
                                T=o["T"].tolist()))
                print(f"    {fz:7s} harm={harm} th={th:2d} ph={ph:2d} {pol}: R={np.round(o['R'], 4)}"
                      f" T={np.round(o['T'], 4)} |R+T-1|max={np.abs(tot - 1).max():.1e}"
                      f" (orders carrying power <= {nprop})")
    check(worst < 1e-9, f"lossless: max |sum R + sum T - 1| = {worst:.2e}")
    # zero order consistency: |r_pp|^2 from Jones == R_orders(0,0) for p-incidence
    J = rcwa.reflect_zero_order(wl, frac, th_, eps_mat, 1.0, 2.25, 400.0, 300.0, 30, 20, (3, 3))
    o = rcwa.reflect_orders(wl, frac, th_, eps_mat, 1.0, 2.25, 400.0, 300.0, 30, 20, (3, 3), pol="p")
    k0i = np.flatnonzero((o["orders"][:, 0] == 0) & (o["orders"][:, 1] == 0))[0]
    d0 = np.abs(o["R_orders"][:, k0i] - (np.abs(J[:, 1, 1]) ** 2 + np.abs(J[:, 0, 1]) ** 2)).max()
    # exactly at a Rayleigh anomaly (lambda = n_sub * Py = 450 nm, order (0,+-1) grazing)
    wra = np.array([449.999, 450.0, 450.001])
    ora = [rcwa.reflect_orders(wra, frac, th_, eps_mat[:3], 1.0, 2.25, 400.0, 300.0, 0, 0, (3, 3),
                               pol=pp) for pp in ("s", "p")]
    dra = max(np.abs(o_["R"] + o_["T"] - 1).max() for o_ in ora)
    jra = np.abs(np.diff([o_["R"] for o_ in ora], axis=1)).max()
    check(dra < 1e-6, f"exact Rayleigh anomaly (450 nm): finite, |R+T-1| = {dra:.1e}, "
                      f"R jump over +-1 pm = {jra:.1e}")
    OUT["rayleigh_anomaly"] = dict(dev=float(dra), jump=float(jra))
    check(d0 < 1e-12, f"zero-order efficiency = |r_pp|^2+|r_sp|^2 (diff {d0:.1e})")
    # absorbing substrate (Si): R + T <= 1, and uniform stack T vs TMM
    et = M.eps_table(wl)
    fr = np.zeros((2, 8, 8, 4))
    fr[0, ..., 2] = 1
    fr[1, ..., 3] = 1
    o = rcwa.reflect_orders(wl, fr, [80.0, 30.0], et, 1.0, et[:, 1], 120, 120, 65, 0, (1, 1), pol="p")
    rt = tmm.tmm_RT(wl, np.sqrt(et[:, [2, 3]]), [80.0, 30.0], 1.0, np.sqrt(et[:, 1]), 65)
    dT = max(np.abs(o["T"] - rt["Tp"]).max(), np.abs(o["R"] - rt["Rp"]).max())
    check(dT < 1e-10, f"uniform film on Si, p 65 deg: RCWA (R,T) vs TMM (Rp,Tp) diff {dT:.1e}")
    OUT["energy"] = dict(max_dev=float(worst), cases=res)


def check_vs_eig(quick):
    print("\n[3] independent eigen-RCWA (Rumpf S-matrix) vs ocdvox.rcwa")
    wl = np.linspace(250, 850, 7 if quick else 13)
    et = M.eps_table(wl)
    res = {}
    cases = [("own hole stack (merged 30 nm mask, 25 nm oxide slices)", hole_stack(ell=1.1, cx=55, cy=63))]
    if V is not None:
        f, t = demo_frac(seed=3)
        cases.append(("voxel demo structure (seed 3)", (f, t)))
    for name, (frac, th_) in cases:
        for fz in ("laurent", "nv"):
            for harm in ((2, 2),) if quick else ((2, 2), (3, 3)):
                for th, ph in ((0, 0), (65, 0), (65, 37)):
                    Jr = ref_rcwa_eig(wl, frac, th_, et, 1.0, et[:, 1], PX, PY, th, ph, harm, fz)
                    J = rcwa.reflect_zero_order(wl, frac, th_, et, 1.0, et[:, 1], PX, PY, th, ph, harm,
                                                factorization=fz)
                    err = np.abs(J - Jr).max()
                    res[f"{name} {fz} {harm} th={th} ph={ph}"] = float(err)
                    check(err < 1e-9, f"{name}, {fz}, harm={harm}, th={th}, ph={ph}: max|dJ|={err:.2e}")
    OUT["vs_eig"] = res


def check_symmetry():
    print("\n[4] symmetry")
    wl = WL49
    et = M.eps_table(wl)
    res = {}
    cases = [("own circular hole stack", hole_stack(ell=1.0))]
    if V is not None:
        cases.append(("voxel demo, ell=1 (mid params)", demo_frac(symmetric=True, ell=1.0)))
    for label, (frac, th_) in cases:
        for fz in ("laurent", "nv"):
            lab = f"{label} [{fz}]"
            J0, J65, J45 = (rcwa.reflect_zero_order(wl, frac, th_, et, 1.0, et[:, 1], PX, PY, t, f,
                                                    factorization=fz)
                            for t, f in ((0, 0), (65, 0), (65, 45)))
            dxy = np.abs(np.abs(J0[:, 1, 1]) ** 2 - np.abs(J0[:, 0, 0]) ** 2).max()
            x0 = np.abs(J0[:, [0, 1], [1, 0]]).max()
            x65 = np.abs(J65[:, [0, 1], [1, 0]]).max()
            x45 = np.abs(J45[:, [0, 1], [1, 0]]).max()
            dphase = np.abs(J0[:, 1, 1] + J0[:, 0, 0]).max()
            res[lab] = dict(Rxx_minus_Ryy=float(dxy), cross0=float(x0), cross65=float(x65),
                            cross65_phi45=float(x45), rpp_plus_rss=float(dphase))
            check(dxy < 1e-12, f"{lab}: normal incidence |Rxx-Ryy| = {dxy:.1e}")
            check(dphase < 1e-12, f"{lab}: normal incidence r_pp = -r_ss (|sum| {dphase:.1e})")
            check(max(x0, x65, x45) < 1e-12,
                  f"{lab}: cross-pol |r_sp|,|r_ps| max = {x0:.1e} (0), {x65:.1e} (65/0), {x45:.1e} (65/45)")
    # elliptical hole: cross-pol still 0 at phi=0 (mirror plane), nonzero at phi=30
    frac, th_ = hole_stack(ell=1.12)
    J = rcwa.reflect_zero_order(wl, frac, th_, et, 1.0, et[:, 1], PX, PY, 65, 30)
    J0 = rcwa.reflect_zero_order(wl, frac, th_, et, 1.0, et[:, 1], PX, PY, 65, 0)
    xn = np.abs(J[:, 0, 1]).max()
    check(np.abs(J0[:, [0, 1], [1, 0]]).max() < 1e-12 and xn > 1e-5,
          f"ellipse ell=1.12: cross-pol 0 at phi=0, |r_sp| up to {xn:.2e} at phi=30 (expected nonzero)")
    # reciprocity-type identity for the zero order: r_sp(phi) = -r_ps(phi)?  (not enforced, report)
    res["ellipse_phi30_max_rsp"] = float(xn)
    OUT["symmetry"] = res


def check_bare_si():
    print("\n[5] bare Si, 65 deg, 633 nm")
    wl = np.array([633.0])
    et = M.eps_table(wl)
    N = M.nk("Si", wl)[0]
    th = np.deg2rad(65)
    ci = np.cos(th)
    ct = np.sqrt(1 - (np.sin(th) / N) ** 2)
    rs = (ci - N * ct) / (ci + N * ct)
    rp = (N * ci - ct) / (N * ci + ct)
    psi, dlt = tmm.psi_delta(rs, rp)
    fr = np.zeros((1, 8, 8, 4))
    fr[0, ..., 0] = 1                                # one air layer (dropped) on Si
    J = rcwa.reflect_zero_order(wl, fr, 10.0, et, 1.0, et[:, 1], PX, PY, 65, 0)
    psi_r, dlt_r = tmm.psi_delta(J[0, 0, 0], J[0, 1, 1])
    rs_t, rp_t = tmm.tmm_r(wl, np.zeros((1, 0)), [], 1.0, N, 65)
    brew = np.rad2deg(np.arctan(N.real))
    print(f"  N_Si = {N:.4f}; closed form Psi={psi:.4f} Delta={dlt:.4f}; RCWA Psi={psi_r:.4f}"
          f" Delta={dlt_r:.4f}; Brewster ~{brew:.1f} deg")
    check(abs(psi - psi_r) < 1e-10 and abs(dlt - dlt_r) < 1e-9 and abs(rs_t[0] - rs) < 1e-14,
          "RCWA / TMM / closed-form Fresnel identical")
    # exp(-i w t), N = n + ik: an absorbing substrate below Brewster gives Delta slightly ABOVE
    # 180 deg (Nebraska/Azzam exp(+i w t) convention: 360 - Delta = 179.6 deg, i.e. S flips sign)
    check(180 < dlt < 182 and 10 < psi < 25,
          f"Delta = {dlt:.3f} deg ~ 180 (below Brewster); exp(+iwt) convention value {360 - dlt:.3f} deg")
    # phase reference: dropped 10 nm air layer must give exp(2 i k0 cos(th) d) relative to bare
    Jb = rcwa.reflect_zero_order(wl, fr[:0], np.zeros(0), et, 1.0, et[:, 1], PX, PY, 65, 0)
    ph = J[0, 0, 0] / Jb[0, 0, 0]
    exp_ph = np.exp(2j * 2 * np.pi / 633 * np.cos(th) * 10.0)
    check(abs(ph - exp_ph) < 1e-12, "phase referenced to the top of frac_layers[0] (dropped air layer)")
    N_, C_, S_ = tmm.ncs(rs, rp)
    OUT["bare_si_65_633"] = dict(N_Si=[float(N.real), float(N.imag)], psi=float(psi), delta=float(dlt),
                                 N=float(N_), C=float(C_), S=float(S_), brewster=float(brew))


def check_shift():
    print("\n[6] lateral shift invariance")
    wl = np.linspace(250, 850, 13)
    et = M.eps_table(wl)
    frac, th_ = hole_stack(ell=1.1)
    J = rcwa.reflect_zero_order_multi(wl, frac, th_, et, 1.0, et[:, 1], PX, PY)
    Js = rcwa.reflect_zero_order_multi(wl, np.roll(frac, (7, -11), axis=(1, 2)), th_, et, 1.0,
                                       et[:, 1], PX, PY)
    d1 = np.abs(J - Js).max()
    # sub-voxel shift of the analytic shape (re-rasterised): only rasterisation differences remain
    frac2, _ = hole_stack(ell=1.1, cx=PX / 2 + 1.3, cy=PY / 2 - 0.7)
    J2 = rcwa.reflect_zero_order_multi(wl, frac2, th_, et, 1.0, et[:, 1], PX, PY)
    d2 = np.abs(np.abs(J) ** 2 - np.abs(J2) ** 2).max()
    check(d1 < 1e-12, f"integer-voxel roll (7,-11): max|dJ| = {d1:.1e}")
    print(f"  sub-voxel shift (1.3, -0.7) nm re-rasterised: max|dR| = {d2:.1e} (rasterisation only)")
    OUT["shift"] = dict(roll=float(d1), subvoxel_dR=float(d2))


def check_convergence(quick):
    print("\n[7] harmonics convergence (demo structure, ell=1.06), both factorisations")
    wl = WL49
    et = M.eps_table(wl)
    frac, th_ = demo_frac(seed=1, ell=1.06)
    harms = [(1, 1), (2, 2), (3, 3)] + ([] if quick else [(4, 4), (5, 5)])
    spec, tt = {}, {}
    for fz in ("laurent", "nv"):
        for h in harms:
            t0 = time.perf_counter()
            J0, J65 = rcwa.reflect_zero_order_multi(wl, frac, th_, et, 1.0, et[:, 1], PX, PY,
                                                    harmonics=h, factorization=fz)
            tt[fz, h] = time.perf_counter() - t0
            spec[fz, h] = channels(J0, J65)
    ref_key = ("nv", harms[-1])
    ref = spec[ref_key]
    pick = [0, 4, 8, 12, 24, 32, 48]  # 250, 300, 350, 400, 550, 650, 850 nm
    print(f"  max|channel - {ref_key}| over all 49 wavelengths (in brackets: over lambda >= 400 nm)")
    table = []
    for fz in ("laurent", "nv"):
        for h in harms:
            dev = np.abs(spec[fz, h] - ref)
            dmax, dvis = dev.max(axis=1), dev[:, 12:].max(axis=1)
            print(f"  {fz:7s} {str(h):7s} t={tt[fz, h]:6.2f}s  "
                  + " ".join(f"{CH_NAMES[c]}={dmax[c]:.1e}({dvis[c]:.0e})" for c in range(5)))
            table.append(dict(factorization=fz, harm=h, time_s=tt[fz, h], max_dev=dmax.tolist(),
                              max_dev_ge400=dvis.tolist(),
                              values={CH_NAMES[c]: spec[fz, h][c, pick].tolist() for c in range(5)}))
    print("  values at " + ", ".join(f"{wl[i]:.0f}" for i in pick) + " nm:")
    for fz in ("laurent", "nv"):
        for h in harms:
            print(f"   {fz:7s} {str(h):7s} Rxx " + " ".join(f"{spec[fz, h][0, i]:.4f}" for i in pick)
                  + " | N " + " ".join(f"{spec[fz, h][2, i]:+.4f}" for i in pick))
    for fz in ("laurent", "nv"):
        own = np.abs(spec[fz, (2, 2)] - spec[fz, harms[-1]])
        print(f"  {fz} (2,2) vs own {harms[-1]}: "
              + " ".join(f"{CH_NAMES[c]}={own[c].max():.1e}(rms {np.sqrt((own[c] ** 2).mean()):.0e})"
                         for c in range(5)))
    OUT["convergence"] = dict(wavelengths=wl[pick].tolist(), reference=str(ref_key), table=table)


def check_timing():
    print("\n[8] timing: demo structure, W=49, theta=0 & 65 deg, single thread")
    print(f"  (system load average: {os.getloadavg()[0]:.1f} - other processes inflate timings)")
    wl = WL49
    et = M.eps_table(wl)
    res = {}
    for fz, h, ns in (("laurent", (2, 2), 6), ("nv", (2, 2), 6), ("laurent", (3, 3), 2)):
        rng = np.random.default_rng(7)
        ts, nl = [], []
        for s in range(ns):
            if V is not None:
                frac, th_ = V.voxelize(V.sample_params(rng)), V.DZ
            else:
                frac, th_ = hole_stack()
            t0 = time.perf_counter()
            prob = rcwa._Problem(wl, frac, th_, et, 1.0, et[:, 1], PX, PY, h, factorization=fz)
            [prob.jones(t, 0) for t in (0, 65)]
            ts.append(time.perf_counter() - t0)
            nl.append(len(prob.layers))
        ts = ts[1:] if len(ts) > 2 else ts                        # drop warm-up
        res[f"{fz} {h}"] = dict(mean_s=float(np.mean(ts)), min_s=float(np.min(ts)),
                                max_s=float(np.max(ts)), layers=nl)
        print(f"  {fz:7s} harmonics {h}: mean {np.mean(ts):.3f} s, min {np.min(ts):.3f} s, "
              f"max {np.max(ts):.3f} s per sample (2 incidences; layers after merge/drop: {nl})")
    check(res["laurent (2, 2)"]["min_s"] < 1.5 and res["nv (2, 2)"]["min_s"] < 1.5,
          "(2,2) time per sample < 1.5 s (both factorisations; min over samples)")
    OUT["timing"] = res


def check_continuity(quick):
    """SPEC v1.3 F1: spectra must be smooth in the continuous geometry parameters (NV field
    without branches).  Both layerings: raw 5 nm voxel slices and voxel.optical_layers."""
    print("\n[9] continuity in geometry parameters (F1): per-slice and optical_layers layering")
    if V is None:
        print("  voxel module missing - skipped")
        return
    from ocdvox import spectra  # noqa: E402  (read-only use)
    sig_fn = spectra.noise_sigma
    p_al = np.array([25.0, 100.0, 5.0, 62.0, 0.75, 6.0, 0.35, 0.20, 0.5, -0.3, 0.2, 1.0, 1.08])
    p0 = np.array([22.3, 103.7, 3.1, 58.0, 0.7, 5.0, 0.4, 0.2, 0.8, -0.5, 0.3, 2.0, 1.04])
    steps = {1: 0.25, 3: 0.25, 12: 0.002}           # = recipe.DEFAULT_STEPS for t_ox, cd_top, ell
    layerings = {"slices": lambda f: (f, V.DZ)}
    if hasattr(V, "optical_layers"):
        layerings["optical_layers"] = lambda f: V.optical_layers(f)

    def sim(p, wl, fz, lay):
        fr, th = layerings[lay](V.voxelize(np.asarray(p, float)).astype(float))
        et = M.eps_table(wl)
        J = rcwa.reflect_zero_order_multi(wl, fr, th, et, 1.0, et[:, 1], PX, PY, factorization=fz)
        return channels(J[0], J[1])

    res = {}
    for lay in layerings:
        for fz in ("laurent", "nv"):
            wl = np.array([450.0, 600.0])
            out = []
            for x in 62.0 + 0.02 * np.arange(11):
                p = p_al.copy()
                p[3] = x
                out.append(sim(p, wl, fz, lay))
            d1 = np.abs(np.diff(np.array(out), axis=0))
            med = np.median(d1, axis=0)
            ok = med > 1e-6
            ratio = float((d1.max(0)[ok] / med[ok]).max())
            wl6 = np.linspace(300, 800, 6)
            sig = sig_fn(sim(p0, wl6, fz, lay))
            fd = {}
            for j, h0 in steps.items():
                Js = []
                for h in (h0, h0 / 2, h0 / 4):
                    a_, b_ = p0.copy(), p0.copy()
                    a_[j] += h
                    b_[j] -= h
                    Js.append((sim(a_, wl6, fz, lay) - sim(b_, wl6, fz, lay)) / (2 * h) / sig)
                n0 = np.linalg.norm(Js[0])
                fd[V.PARAM_NAMES[j]] = (float(np.linalg.norm(Js[0] - Js[1]) / n0 * 100),
                                        float(np.linalg.norm(Js[1] - Js[2]) / n0 * 100))
            res[f"{lay} {fz}"] = dict(jump_ratio=ratio, fd_pct=fd)
            print(f"  {lay:14s} {fz:7s} max/median 1st diff (cd_top 0.02 nm) = {ratio:.2f};  "
                  "FD |J(h)-J(h/2)|, |J(h/2)-J(h/4)| [%]: "
                  + ", ".join(f"{k} {v[0]:.3f}/{v[1]:.3f}" for k, v in fd.items()))
            check(ratio < 1.5, f"{lay} {fz}: smooth under 0.02 nm cd_top steps (ratio {ratio:.2f} < 1.5)")
            # a jump does not shrink with h; O(h^2) truncation shrinks ~4x per halving
            smooth = all(v[0] < 0.5 or v[1] < 0.35 * v[0] for v in fd.values())
            check(smooth, f"{lay} {fz}: FD Jacobian converges as O(h^2) (<0.5 % or 4x shrink per halving)")
    # grid independence of NV for the same staircase (32 vs 64 sampling)
    f = V.voxelize(p0).astype(float)
    f2 = np.repeat(np.repeat(f, 2, axis=1), 2, axis=2)
    wl3 = np.array([300.0, 450.0, 700.0])
    et = M.eps_table(wl3)
    d = {fz: float(np.abs(rcwa.reflect_zero_order(wl3, f, V.DZ, et, 1.0, et[:, 1], PX, PY, 65, 0,
                                                  factorization=fz)
                          - rcwa.reflect_zero_order(wl3, f2, V.DZ, et, 1.0, et[:, 1], PX, PY, 65, 0,
                                                    factorization=fz)).max()) for fz in ("laurent", "nv")}
    check(d["nv"] < 1e-10, f"same staircase on 32x32 vs 64x64 grid: max|dJ| NV {d['nv']:.1e}, "
                           f"Laurent {d['laurent']:.1e}")
    res["grid32_64"] = d
    OUT["continuity"] = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    check_materials()
    check_uniform()
    check_energy(a.quick)
    check_vs_eig(a.quick)
    check_symmetry()
    check_bare_si()
    check_shift()
    check_timing()
    check_continuity(a.quick)
    check_convergence(a.quick)
    print(f"\n{len(FAILS)} failure(s); total {time.perf_counter() - t0:.1f} s")
    for f in FAILS:
        print("  FAIL:", f)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(OUT, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
