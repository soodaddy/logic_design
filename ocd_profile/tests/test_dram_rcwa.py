"""DRAM round 0 - independent check of the RCWA setting used for the DRAM DB (SPEC D3):
factorization="nv2", harmonics (2, 2), symmetry=True  (ocd-physics-verifier).

Run from the project root (single process; BLAS threads forced to 1):
    .venv/bin/python -m pytest tests/test_dram_rcwa.py -q -rfEw -s          # light (~2-4 min under DB load)
    DRAM_VERIFY_FULL=1 .venv/bin/python -m pytest tests/test_dram_rcwa.py -q -s   # 49 wavelengths for D4 (slow)

Independent references built here (not from ocdvox.rcwa):
  * own planar 1D lamellar RCWA with Li's rules (TM: [[1/eps]]^-1 for Ex, [[eps]]^-1 for Ez; TE: Laurent),
    exact analytic rectangle Fourier coefficients, eigenmode impedance recursion (`_li_1d`), first validated
    against the Fresnel/TMM stack (ocdvox.tmm, verified in contact-hole round 1);
  * energy conservation from reflect_orders (flux), mirror symmetry / lateral-shift invariance of the zero order;
  * FD Jacobian h vs h/2 and 0.02 nm sweeps on the production path dram_spectra.simulate_params.
Heavy one-off numbers (NOMINAL convergence (2,2)..(5,5), sensitivity cos vs (5,5)) are in
reports/verification_dram_round0.md (script reproduced there); they are not re-run here.
Each check prints "[R0x] key=value" lines (use -s) that are quoted in the report.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import warnings

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ocdvox import dram_geometry as D  # noqa: E402
from ocdvox import dram_spectra as DS  # noqa: E402
from ocdvox import dram_voxel as DV  # noqa: E402
from ocdvox import materials as Mt  # noqa: E402
from ocdvox import rcwa, spectra, tmm  # noqa: E402

FULL = os.environ.get("DRAM_VERIFY_FULL", "0") == "1"
rcwa_mark = pytest.mark.rcwa
WL7 = np.array([250.0, 320.0, 400.0, 500.0, 633.0, 750.0, 850.0])
WL5 = np.array([260.0, 370.0, 480.0, 640.0, 820.0])
NV2 = dict(factorization="nv2")


class VerifierWarning(UserWarning):
    """WARN-level finding (test passes, listed in the summary)."""


def warn(msg):
    warnings.warn(msg, VerifierWarning, stacklevel=2)


def say(cid, **kv):
    print(f"[{cid}] " + " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in kv.items()))


def _eps4(wl):
    return np.stack([np.ones(wl.size, np.complex128)] + [Mt.eps(n, wl) for n in ("Si", "SiO2", "Si3N4")], 1)


@pytest.fixture(scope="module")
def NOM():
    """Optical layers of the DRAM NOMINAL generator voxels (production path)."""
    fl, th = DV.optical_layers(DV.voxelize(D.NOMINAL.astype(np.float64)))
    return np.asarray(fl, np.float64), np.asarray(th, np.float64)


# ============================================================================== independent 1D Li RCWA
def _branch(g2):
    g = np.sqrt(np.asarray(g2, np.complex128))
    flip = (g.imag < 0) | ((g.imag == 0) & (g.real < 0))
    return np.where(flip, -g, g)


def _rect_coeffs(segs, P, M, inverse=False):
    """Exact c_m (m = -2M..2M) of a piecewise-constant profile, segs = [((x0, x1), eps), ...]."""
    m = np.arange(-2 * M, 2 * M + 1)
    a = 2 * np.pi * m / P
    c = np.zeros(m.size, np.complex128)
    for (x0, x1), v in segs:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (np.exp(-1j * a * x1) - np.exp(-1j * a * x0)) / (-1j * a * P)
        t[m == 0] = (x1 - x0) / P
        c += (1.0 / v if inverse else v) * t
    n = np.arange(-M, M + 1)
    return c[(n[:, None] - n[None, :]) + 2 * M]


def _li_1d(wl, layers, eps_sup, eps_sub, P, theta, M, pol):
    """Planar (phi = 0) lamellar RCWA with Li's factorisation.  layers top->bottom [(d, segs)], segs per
    wavelength scalar eps.  Unknowns u (H_y for 'p', E_y for 's') and v (E_x for 'p', -H_x for 's'):
    du/dz = i A v, dv/dz = i B u, depth z, normalised k0.  'p': A = [[1/eps]]^-1 (Li inverse rule),
    B = I - Kx [[eps]]^-1 Kx;  's': A = I, B = [[eps]] - Kx^2.  Returns the zero-order u reflection =
    Fujiwara r_p ('p') / r_s ('s')."""
    n = np.arange(-M, M + 1)
    k0 = 2 * np.pi / wl
    kx = np.sqrt(eps_sup).real * np.sin(np.deg2rad(theta)) + n * wl / P
    Kx, I = np.diag(kx), np.eye(n.size)

    def hom_z(e):
        g = _branch(e - kx ** 2)
        return np.diag(g / e) if pol == "p" else np.diag(g + 0j)

    Z = hom_z(eps_sub)
    for d, segs in reversed(layers):
        E, Ei = _rect_coeffs(segs, P, M), _rect_coeffs(segs, P, M, inverse=True)
        if pol == "p":
            A, B = np.linalg.inv(Ei), I - Kx @ np.linalg.inv(E) @ Kx
        else:
            A, B = I, E - Kx @ Kx
        g2, Wm = np.linalg.eig(A @ B)
        g = _branch(g2)
        V = np.linalg.solve(A, Wm) * g[None, :]
        X = np.diag(np.exp(1j * g * k0 * d))
        XRX = X @ np.linalg.solve(V + Z @ Wm, V - Z @ Wm) @ X
        Z = V @ (I - XRX) @ np.linalg.inv(Wm @ (I + XRX))
    Zs = hom_z(eps_sup + 0j)
    inc = np.zeros(n.size, np.complex128)
    inc[M] = 1
    return np.linalg.solve(Zs + Z, (Zs - Z) @ inc)[M]


# 1D lamellar test grating (P 40 nm, nx 32, voxel-aligned 20 nm opening centred): Si3N4 HM 30 / SiO2 pad 5 /
# deep air trench in Si 150 nm on Si (the "a_1d" type case where the old NV sampling fails).
P1, NX1 = 40.0, 32
X0, X1 = 10.0, 30.0
D1 = np.array([30.0, 5.0, 150.0])


def _lamellar_frac():
    i = np.arange(NX1)
    ins = (i >= 8) & (i < 24)
    out = []
    for m_out in (3, 2, 1):
        f = np.zeros((1, NX1, 4))
        f[0, ins, 0] = 1
        f[0, ~ins, m_out] = 1
        out.append(f)
    return np.stack(out)                                        # (3, 1, 32, 4)


def _li_jones(wl, M):
    e = _eps4(wl)
    J = np.zeros((2, wl.size, 2, 2), np.complex128)
    for a, th in enumerate((0.0, 65.0)):
        for i, w in enumerate(wl):
            lay = [(d, [((0, X0), e[i, m]), ((X0, X1), 1.0 + 0j), ((X1, P1), e[i, m])]) for d, m in zip(D1, (3, 2, 1))]
            J[a, i, 1, 1] = _li_1d(w, lay, 1.0, e[i, 1], P1, th, M, "p")
            J[a, i, 0, 0] = _li_1d(w, lay, 1.0, e[i, 1], P1, th, M, "s")
    return J


def _code_jones(wl, M, fz):
    e = _eps4(wl)
    return np.stack([rcwa.reflect_zero_order(wl, _lamellar_frac(), D1, e, 1.0, e[:, 1], P1, P1, th, 0.0,
                                             harmonics=(M, 0), factorization=fz) for th in (0.0, 65.0)])


def _sig_dev(Ja, Jb):
    Sa, Sb = spectra.jones_to_channels(Ja[0], Ja[1]), spectra.jones_to_channels(Jb[0], Jb[1])
    return float(np.abs((Sa - Sb) / spectra.noise_sigma(Sb)).max())


# ============================================================================== R0-1  uniform = TMM, energy
@rcwa_mark
def test_R0_1a_nv2_uniform_stack_equals_tmm():
    """Uniform stack forced through the patterned engine (uniform_fast_path=False) with nv2: complex r_s, r_p
    at 0 and 65 deg equal the Fresnel/TMM reference."""
    e = _eps4(WL7)
    comp = [3, 2, 1, 2]                                         # Si3N4 25 / SiO2 4 / Si 30 / SiO2 60 on Si
    d = np.array([25.0, 4.0, 30.0, 60.0])
    fl = np.zeros((4, 8, 8, 4))
    for l, m in enumerate(comp):
        fl[l, :, :, m] = 1
    worst = 0.0
    for th in (0.0, 65.0):
        J = rcwa.reflect_zero_order(WL7, fl, d, e, 1.0, e[:, 1], 40.0, 32.0, th, 0.0, harmonics=(1, 1),
                                    uniform_fast_path=False, **NV2)
        rs, rp = tmm.tmm_r(WL7, np.sqrt(e[:, comp]), d, 1.0, np.sqrt(e[:, 1]), th)
        worst = max(worst, np.abs(J[:, 0, 0] - rs).max(), np.abs(J[:, 1, 1] - rp).max(),
                    np.abs(J[:, 0, 1]).max(), np.abs(J[:, 1, 0]).max())
    say("R0-1a", max_abs_dr=worst)
    assert worst < 1e-10


@rcwa_mark
def test_R0_1b_nv2_energy_conservation_lossless(NOM):
    """Lossless version of the real DRAM NOMINAL layers (eps -> real constants, lossless substrate),
    nv2 (2,2): sum of reflected + transmitted efficiencies = 1 for s and p at 3 incidences (incl. conical)."""
    fl, th = NOM
    wl = np.array([300.0, 550.0, 800.0])
    e = np.tile(np.array([1.0, 14.0, 2.13, 4.1], np.complex128), (wl.size, 1))
    worst = 0.0
    for inc in ((0.0, 0.0), (65.0, 0.0), (40.0, 30.0)):
        for pol in ("s", "p"):
            r = rcwa.reflect_orders(wl, fl, th, e, 1.0, 14.0, D.PX, D.PY, *inc, harmonics=(2, 2), pol=pol, **NV2)
            worst = max(worst, float(np.abs(r["R"] + r["T"] - 1).max()))
    say("R0-1b", max_abs_RplusT_minus1=worst, n_layers=len(th))
    assert worst < 1e-9


# ============================================================================== R0-2  nv2 = Li (lamellar)
def test_R0_2a_own_li_code_equals_tmm_on_uniform_stack():
    """Validation of the independent reference: own Li code without grating == TMM."""
    e = _eps4(WL7)
    worst = 0.0
    for th in (0.0, 65.0):
        rs, rp = tmm.tmm_r(WL7, np.sqrt(e[:, [3, 2]]), [20.0, 7.0], 1.0, np.sqrt(e[:, 1]), th)
        for pol, ref in (("s", rs), ("p", rp)):
            r = np.array([_li_1d(w, [(20.0, [((0, 40.0), e[i, 3])]), (7.0, [((0, 40.0), e[i, 2])])],
                                 1.0, e[i, 1], 40.0, th, 3, pol) for i, w in enumerate(WL7)])
            worst = max(worst, float(np.abs(r - ref).max()))
    say("R0-2a", own_li_vs_tmm=worst)
    assert worst < 1e-12


@rcwa_mark
@pytest.mark.parametrize("M", [2, 4])
def test_R0_2b_nv2_equals_li_inverse_rule_lamellar(M):
    """Deep 1D air trench in Si (lamellar layers): nv2 vs own exact Li rule at the same truncation.
    TE must agree to round-off (both Laurent); TM to the soft-normalisation floor NV2_ETA (O(eta) term).
    The O(eta) term is checked separately (R0-2c).  Also prints the default nv and laurent distance."""
    Jli = _li_jones(WL7, M)
    out = {}
    for fz in ("nv2", "nv", "laurent"):
        J = _code_jones(WL7, M, fz)
        out[fz] = dict(te=float(np.abs(J[..., 0, 0] - Jli[..., 0, 0]).max()),
                       tm=float(np.abs(J[..., 1, 1] - Jli[..., 1, 1]).max()),
                       cross=float(max(np.abs(J[..., 0, 1]).max(), np.abs(J[..., 1, 0]).max())),
                       sig=_sig_dev(J, Jli))
    say(f"R0-2b M={M}", **{f"{k}_{q}": v for k, d in out.items() for q, v in d.items()})
    assert out["nv2"]["te"] < 1e-11 and out["nv2"]["cross"] < 1e-12
    assert out["nv2"]["tm"] < 2e-3 and out["nv2"]["sig"] < 1.5
    assert out["nv2"]["sig"] < 0.05 * out["nv"]["sig"]           # nv2 removes the mirror-line defect


@rcwa_mark
def test_R0_2c_nv2_tends_to_li_as_eta_to_zero(monkeypatch):
    """nv2 - Li (TM) must scale linearly with NV2_ETA (=> exactly Li's rule in the eta -> 0 limit)."""
    M = 2
    wl = WL7[[0, 3, 6]]
    Jli = _li_jones(wl, M)
    d = {}
    for eta in (1e-6, 1e-10):
        monkeypatch.setattr(rcwa, "NV2_ETA", eta)
        J = _code_jones(wl, M, "nv2")
        d[eta] = float(np.abs(J[..., 1, 1] - Jli[..., 1, 1]).max())
    say("R0-2c", d_eta1e6=d[1e-6], d_eta1e10=d[1e-10], ratio=d[1e-6] / d[1e-10])
    assert d[1e-10] < 1e-6 and 1e3 < d[1e-6] / d[1e-10] < 1e5


# ============================================================================== R0-3  symmetry, mirror, shift
@rcwa_mark
def test_R0_3a_symmetry_reduction_equals_full(NOM):
    fl, th = NOM
    e = _eps4(WL5)
    worst = 0.0
    for inc in ((0.0, 0.0), (65.0, 0.0), (65.0, 90.0)):
        Js = rcwa.reflect_zero_order(WL5, fl, th, e, 1.0, e[:, 1], D.PX, D.PY, *inc, harmonics=(2, 2), symmetry=True, **NV2)
        Jf = rcwa.reflect_zero_order(WL5, fl, th, e, 1.0, e[:, 1], D.PX, D.PY, *inc, harmonics=(2, 2), symmetry=False, **NV2)
        worst = max(worst, float(np.abs(Js - Jf).max()))
    say("R0-3a", max_abs_dJ_sym_vs_full=worst)
    assert worst < 1e-12


@rcwa_mark
def test_R0_3b_crosspol_zero_and_lateral_shift_invariance(NOM):
    """Full solve (symmetry=False): x/y mirror-symmetric cell -> r_sp = r_ps = 0 at (0,0), (65,0), (65,90).
    Rolling the voxel map laterally (3 voxels in x, 5 in y; breaks the centring) leaves the zero-order J
    unchanged at (0,0), (65,0) and conical (45,30)."""
    fl, th = NOM
    assert np.array_equal(fl, fl[:, :, ::-1]) or np.allclose(fl, fl[:, :, ::-1], atol=1e-12)
    assert np.allclose(fl, fl[:, ::-1, :], atol=1e-12)
    e = _eps4(WL5)
    kw = dict(harmonics=(2, 2), symmetry=False, **NV2)
    cross, shift = 0.0, 0.0
    fls = np.roll(np.roll(fl, 3, axis=2), 5, axis=1)
    for inc in ((0.0, 0.0), (65.0, 0.0), (65.0, 90.0), (45.0, 30.0)):
        J = rcwa.reflect_zero_order(WL5, fl, th, e, 1.0, e[:, 1], D.PX, D.PY, *inc, **kw)
        if inc[1] in (0.0, 90.0):
            cross = max(cross, float(np.abs(J[:, 0, 1]).max()), float(np.abs(J[:, 1, 0]).max()))
        if inc != (65.0, 90.0):
            Jsh = rcwa.reflect_zero_order(WL5, fls, th, e, 1.0, e[:, 1], D.PX, D.PY, *inc, **kw)
            shift = max(shift, float(np.abs(Jsh - J).max()))
    say("R0-3b", max_crosspol=cross, max_abs_dJ_shift=shift)
    assert cross < 1e-12 and shift < 1e-11


# ============================================================================== R0-4  continuity, FD Jacobian
WL_C = DS.WAVELENGTHS if FULL else DS.WAVELENGTHS[::4]


@rcwa_mark
@pytest.mark.parametrize("name", ["cd_top", "d_si", "h_fin"])
def test_R0_4a_continuity_002nm_sweep(name):
    """Production path (dram_spectra.simulate_params = voxelize -> optical_layers -> nv2 (2,2) sym):
    21 points, 0.02 nm steps from NOMINAL; ||dS/sigma|| per step max/median <= 1.5 (no jumps)."""
    j = D.PARAM_NAMES.index(name)
    S = []
    for k in range(21):
        p = D.NOMINAL.astype(np.float64).copy()
        p[j] += 0.02 * k
        S.append(DS.simulate_params(p, wl=WL_C))
    S = np.array(S)
    sig = spectra.noise_sigma(S[10])
    nrm = np.linalg.norm(np.diff(S, axis=0) / sig, axis=(1, 2))
    d2 = np.abs(np.diff(S, 2, axis=0) / sig).max()
    r = float(nrm.max() / np.median(nrm))
    say(f"R0-4a {name}", n_wl=WL_C.size, max_over_median=r, median_step_sigma=float(np.median(nrm)), max_2nd_diff_sigma=float(d2))
    assert r <= 1.5


@rcwa_mark
@pytest.mark.parametrize("name", ["cd_top", "d_si", "h_fin"])
def test_R0_4b_fd_jacobian_h_vs_half_h(name):
    """Central differences with dram_recipe.DEFAULT_STEPS and half of it agree to <= 0.5 % (noise-normalised);
    0.5-1 % = WARN, > 1 % = FAIL."""
    from ocdvox import dram_recipe
    j = D.PARAM_NAMES.index(name)
    p0 = D.NOMINAL.astype(np.float64)
    sig = spectra.noise_sigma(DS.simulate_params(p0, wl=WL_C))
    Js = []
    for h in (dram_recipe.DEFAULT_STEPS[j], dram_recipe.DEFAULT_STEPS[j] / 2):
        a, b = p0.copy(), p0.copy()
        a[j] += h
        b[j] -= h
        Js.append((DS.simulate_params(a, wl=WL_C) - DS.simulate_params(b, wl=WL_C)) / (2 * h) / sig)
    rel = float(np.linalg.norm(Js[0] - Js[1]) / np.linalg.norm(Js[0]))
    say(f"R0-4b {name}", h=float(dram_recipe.DEFAULT_STEPS[j]), rel_pct=100 * rel, J_norm_sigma_per_nm=float(np.linalg.norm(Js[0])))
    # Round 0 finding (WARN, not nv2): d_si 0.62 % at NOMINAL on the voxel path, identical with nv (0.64 %), not
    # O(h^2) (0.42 / 0.62 / 0.42 % for h 0.6/0.3/0.15); the exact_layers path gives 0.007 % -> optical_layers
    # partial-slice kinks (owner dram_voxel).  Hard limit 1 %, WARN above the SPEC 0.5 %.
    assert rel <= 0.01
    if rel > 0.005:
        warn(f"FD Jacobian {name}: h vs h/2 {100 * rel:.2f} % > 0.5 % (voxel-path kink, also with nv)")


# ============================================================================== R0-6  default nv untouched
@rcwa_mark
def test_R0_6_default_factorization_is_nv_and_independent_of_nv2_constants(NOM, monkeypatch):
    for f in (rcwa.reflect_zero_order, rcwa.reflect_zero_order_multi, rcwa.reflect_orders):
        assert inspect.signature(f).parameters["factorization"].default == "nv"
    fl, th = NOM
    e = _eps4(WL5[:2])
    a = rcwa.reflect_zero_order(WL5[:2], fl, th, e, 1.0, e[:, 1], D.PX, D.PY, 65.0, 0.0, harmonics=(2, 2))
    monkeypatch.setattr(rcwa, "NV2_ETA", 0.3)
    b = rcwa.reflect_zero_order(WL5[:2], fl, th, e, 1.0, e[:, 1], D.PX, D.PY, 65.0, 0.0, harmonics=(2, 2))
    c = rcwa.reflect_zero_order(WL5[:2], fl, th, e, 1.0, e[:, 1], D.PX, D.PY, 65.0, 0.0, harmonics=(2, 2), **NV2)
    monkeypatch.setattr(rcwa, "NV2_ETA", 1e-6)
    d = rcwa.reflect_zero_order(WL5[:2], fl, th, e, 1.0, e[:, 1], D.PX, D.PY, 65.0, 0.0, harmonics=(2, 2), **NV2)
    say("R0-6", nv_change_with_NV2_ETA=float(np.abs(a - b).max()), nv2_vs_nv=float(np.abs(d - a).max()),
        nv2_eta_sensitivity=float(np.abs(c - d).max()))
    assert np.array_equal(a, b)                                 # nv path never reads NV2_ETA
    assert np.abs(d - a).max() > 1e-4                           # nv2 is actually a different factorisation


# ============================================================================== R0-7  dram_spectra / DB path
def test_R0_7a_dram_spectra_constants_and_call_path(monkeypatch):
    assert DS.FACTORIZATION == "nv2" and tuple(DS.HARMONICS) == (2, 2) and DS.SYMMETRY is True
    seen = {}
    real = rcwa.reflect_zero_order_multi

    def spy(*a, **kw):
        seen.update(kw)
        return real(*a, **kw)

    monkeypatch.setattr(rcwa, "reflect_zero_order_multi", spy)
    S = DS.simulate_params(D.NOMINAL, wl=WL5[:1])
    say("R0-7a", factorization=seen.get("factorization"), harmonics=seen.get("harmonics"),
        symmetry=seen.get("symmetry"), angles=seen.get("angles"))
    assert seen["factorization"] == "nv2" and tuple(seen["harmonics"]) == (2, 2) and seen["symmetry"] is True
    assert tuple(map(tuple, seen["angles"])) == ((0.0, 0.0), (65.0, 0.0)) and np.isfinite(S).all()


def test_R0_7b_db_rows_regenerated_with_nv2():
    """Rows of the running / finished DRAM DB are reproduced by nv2 (2,2) sym and NOT by nv (2,2)."""
    from ocdvox import dram_database
    full = os.path.join(ROOT, "data", "dram", "db.npz")
    part = full + ".partial.npz"
    src = full if os.path.exists(full) else part
    if not os.path.exists(src):
        pytest.skip("no DRAM DB yet")
    z = np.load(src)
    done = np.ones(len(z["spectra"]), bool) if src == full else z["done"]
    if src == full:
        assert str(z["factorization"]) == "nv2" and tuple(z["harmonics"]) == (2, 2) and bool(z["symmetry"])
        P = z["params"].astype(np.float64)
    else:
        assert tuple(z["harmonics"]) == (2, 2)
        P = dram_database.sample_db_params(int(z["n"]), int(z["seed"]))
    idx = np.flatnonzero(done)[:2]
    if idx.size == 0:
        pytest.skip("no finished rows yet")
    dev_nv2, dev_nv = [], []
    for i in idx:
        s2 = DS.simulate_params(P[i]).astype(np.float32)
        s1 = DS.simulate_params(P[i], factorization="nv").astype(np.float32)
        sig = spectra.noise_sigma(s2.astype(np.float64))
        dev_nv2.append(float(np.abs((z["spectra"][i] - s2) / sig).max()))
        dev_nv.append(float(np.abs((z["spectra"][i] - s1) / sig).max()))
    log = os.path.join(ROOT, "data", "dram", "db.npz.log.json")
    logd = json.load(open(log)) if os.path.exists(log) else {}
    say("R0-7b", source=os.path.basename(src), rows=list(map(int, idx)), max_dev_nv2_sigma=max(dev_nv2),
        min_dev_nv_sigma=min(dev_nv), log_factorization=logd.get("factorization"), log_harmonics=logd.get("harmonics"))
    assert max(dev_nv2) < 1e-3 and min(dev_nv) > 1.0
    if logd:
        assert logd["factorization"] == "nv2" and logd["harmonics"] == [2, 2] and logd["symmetry"] is True
    if src == part and "factorization" not in z.files:
        warn("partial checkpoint has no 'factorization' key: resume would accept rows of another factorisation "
             "with the same harmonics/layering (gaa_database.generate resume check)")


# ============================================================================== R0-5  convergence (heavy, opt-in)
@rcwa_mark
@pytest.mark.skipif(os.environ.get("DRAM_VERIFY_HEAVY", "0") != "1", reason="heavy: DRAM_VERIFY_HEAVY=1 (~40 min x 2 cores)")
def test_R0_5_convergence_and_sensitivity_direction_heavy():
    """NOMINAL, 49 wl: nv2 / nv at (2,2)..(5,5) (wavelength chunks of 7 for >= (4,4) to bound memory), successive
    and cross-factorisation max |dS/sigma|, and cos of noise-normalised central-difference vectors (cd_top 0.5,
    d_si 1, h_fin 1, w_aa 0.5 nm) of nv2 (2,2), nv (2,2), nv (3,2) vs nv2 (5,5).  Round-0 values: report table.
    Informational (WARN thresholds): nv2 (2,2) cos >= 0.9 for all four parameters."""
    wl = DS.WAVELENGTHS

    def sim(p, h, fz):
        ch = 49 if max(h) <= 3 else 7
        return np.concatenate([DS.simulate_params(p, harmonics=h, wl=wl[i:i + ch], factorization=fz)
                               for i in range(0, wl.size, ch)], axis=1)

    p0 = D.NOMINAL.astype(np.float64)
    B = {(fz, h): sim(p0, h, fz) for fz in ("nv2", "nv") for h in ((2, 2), (3, 3), (4, 4), (5, 5))}
    dev = lambda a, b: float(np.abs((a - b) / spectra.noise_sigma(b)).max())
    for fz in ("nv2", "nv"):
        say(f"R0-5 {fz} successive", **{f"{a[0]}{a[1]}_{b[0]}{b[1]}": dev(B[(fz, a)], B[(fz, b)])
                                        for a, b in (((2, 2), (3, 3)), ((3, 3), (4, 4)), ((4, 4), (5, 5)))})
    say("R0-5 nv_vs_nv2", **{f"{h[0]}{h[1]}": dev(B[("nv", h)], B[("nv2", h)]) for h in ((2, 2), (3, 3), (4, 4), (5, 5))})
    steps = {"cd_top": 0.5, "d_si": 1.0, "h_fin": 1.0, "w_aa": 0.5}

    def fd(n, h, fz):
        j = D.PARAM_NAMES.index(n)
        a, b = p0.copy(), p0.copy()
        a[j] += steps[n]
        b[j] -= steps[n]
        base = B.get((fz, h)) if (fz, h) in B else sim(p0, h, fz)
        return ((sim(a, h, fz) - sim(b, h, fz)) / (2 * steps[n]) / spectra.noise_sigma(base)).ravel()

    cosv = lambda u, v: float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
    worst = 1.0
    for n in steps:
        ref = fd(n, (5, 5), "nv2")
        c = {f"{fz}{h[0]}{h[1]}": cosv(fd(n, h, fz), ref) for fz, h in (("nv2", (2, 2)), ("nv", (2, 2)), ("nv", (3, 2)))}
        say(f"R0-5 cos {n}", **c)
        worst = min(worst, c["nv222"])
    if worst < 0.96:
        warn(f"nv2 (2,2) sensitivity cos vs nv2 (5,5) min {worst:.3f} < 0.96 (expert claim 0.96-0.99 vs own (6,6))")
    assert worst >= 0.9
