"""DRAM BCAT word-line optics feasibility (SPEC v3.0 D1-D2, owner: optics expert).

Run from the project root (single-thread BLAS is forced at import; keep <= 2 concurrent runs):
    .venv/bin/python scripts/check_dram_optics.py --sections self,layers,time,conv,sens,laurent,oned
                    [--stages a,bW,bTiN] [--ref 7,7] [--harms "2,2;3,2;..."] [--json path]

Prototype structures (optics expert's own scratch geometry, NOT ocdvox/dram_geometry.py; to be
switched to dram_geometry / dram_voxel once they exist).  2D rectangular cell, cell-centred,
x and y mirror symmetric (SPEC D1):
    x = WL pitch direction (WL trench runs along y), PX = 40 nm
    y = along the WL (AA / STI alternate), PY = 64 nm, AA (Si) width W_AA = 24 nm centred, STI SiO2 elsewhere
    32 x 32 lateral grid (1.25 x 2.0 nm), exact rectangle coverage (partial voxels at edges)
    z = 0 is the Si (AA) top surface; the stack is cut on a DZ = 4 nm grid (NZ ~ 64 voxel-like slicing)
    plus every material interface (exact sub-layers, mid-height evaluation of the tapered CD).

  stage (a)  WL trench etch done, no metal:
      Si3N4 hard mask [0, T_HM] with the trench opening CD_TOP (vertical)
      trench |x| < CD(z)/2 (air), CD tapers linearly CD_TOP -> CD_BOT over the Si depth D_TR
      saddle: in STI (|y| > W_AA/2) the trench goes D_SAD deeper (Si fin exposed in AA)
      below: AA/STI y-grating (uniform in x) down to the STI bottom D_STI, Si substrate below
  stage (b)  WL metal fill + recess (before cap):
      gate oxide T_GOX (SiO2) on the trench walls (all y; SiO2 in STI is indistinguishable), on the fin
      top and fin sides in the saddle; TiN liner T_TIN on all faces of the open trench, W core
      ("bW") or TiN-only fill ("bTiN"); metal top at z = -REC (air recess above, through the hard mask)

Real SPEC-D structure (stage (a), ocdvox.dram_geometry + dram_voxel, DB path voxelize -> optical_layers):
    stage names d:nom (NOMINAL), d:r0, d:r1 (sample_params, seed REAL_SEED); sensitivity parameters are
    dram_geometry PARAM_NAMES (--sens-params cd_top,d_si,h_fin,w_aa).  --fz nv2 selects the opt-in
    factorization "nv2" (offset-grid normal field) for conv / sens / time.
  e.g.  --sections layers,time --stages d:nom,d:r0,d:r1 --time-harms "2,1;2,2;3,1;3,2;4,1;4,2;3,3"
        --sections conv --stages d:nom --harms "2,2;3,2;4,2;3,3;4,3;6,6"            (reference --ref 7,7)
        --sections sens --stages d:nom --sens-params cd_top,d_si,h_fin,w_aa --sens-harms "2,2;3,2" [--fz nv2]
  references / FD reference vectors are cached in the --json output and reused with --ref-from a.json,b.json

Sections
    nv2     factorization "nv2": energy conservation, symmetry reduction, parameter continuity (nv vs nv2)
    self    RCWA = TMM for a uniform TiN/W/SiO2/SiN stack (0/65 deg, analytic and series engines);
            energy conservation of a lossless variant of (b) (incl. Re eps < 0 metal); cross-pol at
            phi = 0 (symmetry off) ~ 0; symmetry=True vs full solve
    layers  number of sub-layers before / after merging, patterned vs uniform, thick merged layers
    time    1 sample (theta 0 + 65 deg, W = 49) single-thread CPU time per harmonics, symmetry on
    conv    harmonics convergence in noise-sigma units (spectra.noise_sigma) vs a high-order reference,
            lambda >= 400 nm and all lambda, per channel
    sens    FD sensitivity vectors (trench CD; stage b also the metal-top height) low vs high order:
            |dS/dp| relative error and cosine similarity (noise-whitened)
    laurent Laurent vs NV for the metal stage, TE (Ryy, E || lines) / TM (Rxx, E across lines)
    oned    1D metal line (W, TiN) grating vs exact Li inverse rule at high order (NV / Laurent on the 32 grid)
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
from ocdvox import rcwa, spectra, tmm  # noqa: E402

WL = spectra.WAVELENGTHS
ANG = ((0.0, 0.0), (spectra.ANGLE_SE, 0.0))
NAMES = ("air", "Si", "SiO2", "Si3N4", "TiN", "W")
IDX = {n: i for i, n in enumerate(NAMES)}
FAILS: list[str] = []
OUT: dict = {}

# nominal prototype dimensions [nm]
BASE = dict(PX=40.0, PY=64.0, NX=32, NY=32, DZ=4.0,
            T_HM=30.0, CD_TOP=20.0, CD_BOT=17.0, D_TR=150.0, D_SAD=25.0, W_AA=24.0, D_STI=250.0,
            T_GOX=4.5, T_TIN=2.5, REC=50.0, FILL="W")
STAGES = {
    "a": dict(stage="a"),
    "bW": dict(stage="b", FILL="W", T_HM=25.0),
    "bTiN": dict(stage="b", FILL="TiN", T_HM=25.0),
    # ablations (which zone limits the convergence of stage a)
    "a_nosad": dict(stage="a", D_SAD=0.0),          # no saddle (trench equally deep in AA and STI)
    "a_1d": dict(stage="a", D_SAD=0.0, W_AA=64.0),  # no STI at all: pure x-grating (deep air trench in Si)
}


def check(cond, msg):
    print(("  [ok]   " if cond else "  [FAIL] ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


# ----------------------------------------------------------------------------- prototype geometry
def cov1d(lo, hi, n, period):
    """Exact coverage fraction of [lo, hi] in each of n cells of [0, period]."""
    e = np.arange(n + 1) * period / n
    return np.clip(np.minimum(e[1:], hi) - np.maximum(e[:-1], lo), 0, None) / (period / n)


class Painter:
    """Exact rectangle coverage painter (painter's order), rectangles centred in the cell."""

    def __init__(self, g):
        self.g = g

    def fill(self, mat):
        f = np.zeros((self.g["NY"], self.g["NX"], len(NAMES)))
        f[..., IDX[mat]] = 1.0
        return f

    def box(self, f, mat, xhw=None, yhw=None, outside_y=False):
        g = self.g
        if (xhw is not None and xhw <= 0) or (yhw is not None and yhw <= 0):
            return f
        cx = np.ones(g["NX"]) if xhw is None else cov1d(g["PX"] / 2 - xhw, g["PX"] / 2 + xhw, g["NX"], g["PX"])
        cy = np.ones(g["NY"]) if yhw is None else cov1d(g["PY"] / 2 - yhw, g["PY"] / 2 + yhw, g["NY"], g["PY"])
        if outside_y:
            cy = 1.0 - cy
        c = cy[:, None] * cx[None, :]
        one = np.zeros(len(NAMES))
        one[IDX[mat]] = 1.0
        return f * (1 - c[..., None]) + c[..., None] * one


def geom(stage="a", **over):
    g = dict(BASE)
    g.update(STAGES.get(stage, dict(stage=stage)))
    g.update(over)
    return g


def cd_at(g, z):
    """Trench CD at height z (linear taper over the Si depth, CD_BOT in the saddle zone)."""
    if z >= 0:
        return g["CD_TOP"]
    u = min(-z / g["D_TR"], 1.0)
    return g["CD_TOP"] + (g["CD_BOT"] - g["CD_TOP"]) * u


def slice_map(g, z):
    """(NY, NX, n_mat) material fractions at height z (exact rectangle coverage)."""
    P = Painter(g)
    b_stage = g["stage"] == "b"
    tg = g["T_GOX"] if b_stage else 0.0
    tt = g["T_TIN"]
    z_fin = -g["D_TR"]
    z_sti_tr = -g["D_TR"] - g["D_SAD"]
    if z > 0:                                        # hard mask with the (vertical) trench opening
        f = P.fill("Si3N4")
        return P.box(f, "air", xhw=g["CD_TOP"] / 2)
    f = P.fill("SiO2")                               # AA / STI background
    f = P.box(f, "Si", yhw=g["W_AA"] / 2)
    if z < z_sti_tr:
        return f
    cd = cd_at(g, z)
    a = cd / 2 - tg                                  # open half width (inside the gate oxide)
    bfin = g["W_AA"] / 2 + tg                        # fin + side oxide half width
    metal = b_stage and z < -g["REC"]
    if b_stage:
        f = P.box(f, "SiO2", xhw=cd / 2)
    f = P.box(f, "TiN" if metal else "air", xhw=a)
    if metal and g["FILL"] == "W" and z > z_sti_tr + tt:
        f = P.box(f, "W", xhw=a - tt)
    if z < z_fin + tg + (tt if metal else 0.0):      # obstacles: fin (+ oxide, + TiN shell)
        if metal:
            f = P.box(f, "TiN", xhw=a, yhw=bfin + tt)
        if z < z_fin + tg and b_stage:
            f = P.box(f, "SiO2", xhw=cd / 2, yhw=bfin)
        if z < z_fin:
            f = P.box(f, "Si", xhw=cd / 2, yhw=g["W_AA"] / 2)
    return f


def breakpoints(g):
    """Descending z boundaries: DZ grid (from the hard-mask top) + all material interfaces."""
    top = g["T_HM"]
    zs = set(np.round(np.arange(top, -g["D_STI"] - 1e-9, -g["DZ"]), 9).tolist())
    zs |= {top, 0.0, -g["D_STI"], -g["D_TR"], -g["D_TR"] - g["D_SAD"]}
    if g["stage"] == "b":
        zs |= {-g["REC"], -g["D_TR"] + g["T_GOX"], -g["D_TR"] + g["T_GOX"] + g["T_TIN"],
               -g["D_TR"] - g["D_SAD"] + g["T_TIN"]}
    zs = np.array(sorted(zs, reverse=True))
    zs = zs[(zs <= top + 1e-9) & (zs >= -g["D_STI"] - 1e-9)]
    keep = np.concatenate([[True], np.diff(zs) < -1e-6])
    return zs[keep]


# ---- real SPEC-D structure (ocdvox.dram_geometry, stage (a) "wl_trench_etch") through the DB path
#      dram_voxel.voxelize -> dram_voxel.optical_layers (stage names "d:<id>", ids in real_params)
REAL_SEED = 11


def real_params(sid):
    from ocdvox import dram_geometry as D
    if sid == "nom":
        return D.NOMINAL.copy()
    rng = np.random.default_rng(REAL_SEED)
    P = D.sample_params(rng, 3)
    return P[int(sid[1:])].copy()          # "r0", "r1", "r2"


def build_real(sid, dparam=None, path="voxel"):
    from ocdvox import dram_geometry as D
    from ocdvox import dram_voxel as V
    p = real_params(sid)
    if dparam:
        for k, v in dparam.items():
            p[D.P_IDX[k]] += v
    if path == "voxel":
        fl, th = V.optical_layers(V.voxelize(p))
    else:
        fl, th = V.exact_layers(p)
    g = dict(PX=D.PX, PY=D.PY, names=tuple(D.MATERIALS), stage="real", params=p)
    return np.asarray(fl, np.float64), np.asarray(th, np.float64), g


def build(stage="a", **over):
    """-> frac_layers (L, NY, NX, 6) top -> bottom, thick (L,), geometry dict."""
    if stage.startswith("d:"):
        return build_real(stage[2:], over or None)
    g = geom(stage, **over)
    zb = breakpoints(g)
    fl = np.array([slice_map(g, 0.5 * (z0 + z1)) for z0, z1 in zip(zb[:-1], zb[1:])])
    th = zb[:-1] - zb[1:]
    assert np.allclose(fl.sum(-1), 1.0)
    assert np.allclose(fl, fl[:, :, ::-1]) and np.allclose(fl, fl[:, ::-1, :])
    return fl, th, g


# ----------------------------------------------------------------------------- RCWA wrappers
_EPS = {}


def eps_ctx(wl=WL, names=NAMES):
    key = (names, wl.size, float(wl[0]), float(wl[-1]))
    if key not in _EPS:
        _EPS[key] = (M.eps_table(wl, names), np.ones(wl.size, np.complex128), M.eps("Si", wl))
    return _EPS[key]


MEM_PEAK = 6e8   # bytes: RCWA preprocessing keeps ~12 (W, L_pattern, N, N) complex arrays alive at its peak


def wl_chunk(N, n_pat, W=WL.size):
    """Wavelengths per call so that ~12 * w * n_pat * N^2 * 16 B <= MEM_PEAK (16 GB box, others running)."""
    return int(min(W, max(1, MEM_PEAK // (12 * n_pat * N * N * 16))))


FZ = {"main": "nv"}   # factorization for conv / sens / time (--fz nv | nv2)


def jones(fl, th, g, harmonics, fz=None, sym=True, wl=WL, chunk=None):
    """(J0, J65).  High orders are solved in wavelength chunks (memory).  Per-wavelength results are identical
    up to the batch-max sub-step / series-length choice in rcwa (~1e-15, irrelevant for references)."""
    em, es, eb = eps_ctx(wl, g.get("names", NAMES))
    fz = FZ["main"] if fz is None else fz
    N = (2 * harmonics[0] + 1) * (2 * harmonics[1] + 1)
    c = wl_chunk(N, max(45, len(th)), wl.size) if chunk is None else chunk
    chunks = np.array_split(np.arange(wl.size), int(np.ceil(wl.size / c)))
    out = []
    for c in chunks:
        out.append(rcwa.reflect_zero_order_multi(wl[c], fl, th, em[c], es[c], eb[c], g["PX"], g["PY"], angles=ANG,
                                                 harmonics=tuple(harmonics), factorization=fz, symmetry=sym))
    J = np.concatenate(out, axis=1)
    return J[0], J[1]


def spectrum(fl, th, g, harmonics, fz=None, sym=True, timed=False, chunk=None):
    t0 = time.process_time()
    J0, J65 = jones(fl, th, g, harmonics, fz, sym, chunk=chunk)
    dt = time.process_time() - t0
    S = spectra.jones_to_channels(J0, J65)
    return (S, dt) if timed else S


def sig_err(S, Sref, lam_min=400.0):
    z = np.abs(S - Sref) / spectra.noise_sigma(Sref)
    m = WL >= lam_min
    return float(z[:, m].max()), float(z.max()), z[:, m].max(axis=1), z.max(axis=1)


def hstr(h):
    return f"({h[0]},{h[1]})"


# ----------------------------------------------------------------------------- self checks
def check_self():
    print("\n[self] RCWA = TMM, energy, cross-pol, symmetry reduction")
    res = {}
    # (1) uniform stack
    stack = [("Si3N4", 25.0), ("W", 12.0), ("TiN", 3.0), ("SiO2", 4.5), ("Si", 20.0), ("SiO2", 60.0)]
    frac = np.zeros((len(stack), 8, 8, len(NAMES)))
    for l, (m, _) in enumerate(stack):
        frac[l, ..., IDX[m]] = 1.0
    thk = np.array([t for _, t in stack])
    nl = np.stack([M.nk(m, WL) for m, _ in stack], axis=1)
    em, es, eb = eps_ctx()
    worst = 0.0
    for theta in (0.0, 65.0):
        rs, rp = tmm.tmm_r(WL, nl, thk, np.ones(WL.size), np.sqrt(eb), theta)
        for fast in (True, False):
            J = rcwa.reflect_zero_order(WL, frac, thk, em, es, eb, 40.0, 64.0, theta, 0.0, harmonics=(1, 1),
                                        uniform_fast_path=fast)
            worst = max(worst, float(max(np.abs(J[:, 0, 0] - rs).max(), np.abs(J[:, 1, 1] - rp).max())))
    res["tmm_max_dr"] = worst
    check(worst < 1e-10, f"uniform SiN/W/TiN/SiO2/Si/SiO2 stack, 0/65 deg, fast+series: max|r_RCWA - r_TMM| = {worst:.1e}")
    # (2) energy conservation, lossless variant of stage bW (W -> Re eps < 0 lossless metal)
    wl = np.linspace(250, 850, 7)
    fl, th, g = build("bW")
    for lab, e_w in (("W->eps=-10", -10.0), ("W->eps=+6", 6.0)):
        e = np.array([1.0, 12.5, 2.13, 4.0, -4.0, e_w], complex)    # TiN -> -4 (lossless Drude-like)
        emm = np.broadcast_to(e, (wl.size, len(NAMES))).copy()
        w_ = 0.0
        for theta, phi in ((0.0, 0.0), (65.0, 0.0), (40.0, 30.0)):
            for pol in ("s", "p"):
                r = rcwa.reflect_orders(wl, fl, th, emm, np.ones(wl.size), np.full(wl.size, 2.25 + 0j),
                                        g["PX"], g["PY"], theta, phi, harmonics=(2, 3), pol=pol)
                w_ = max(w_, float(np.abs(r["R"] + r["T"] - 1).max()))
        res["energy_" + lab] = w_
        check(w_ < 1e-8, f"lossless bW ({lab}, TiN->-4): max|R+T-1| = {w_:.1e} (3 incidences x s/p, (2,3))")
    # (3) cross-pol at phi = 0 with the full solve, (4) symmetry reduction vs full
    for st in ("a", "bW"):
        fl, th, g = build(st)
        J0f, J65f = jones(fl, th, g, (2, 3), sym=False)
        J0s, J65s = jones(fl, th, g, (2, 3), sym=True)
        x = float(max(np.abs(J0f[:, 0, 1]).max(), np.abs(J0f[:, 1, 0]).max(),
                      np.abs(J65f[:, 0, 1]).max(), np.abs(J65f[:, 1, 0]).max()))
        d = float(max(np.abs(J0f - J0s).max(), np.abs(J65f - J65s).max()))
        Sf = spectra.jones_to_channels(J0f, J65f)
        Ss = spectra.jones_to_channels(J0s, J65s)
        ds = sig_err(Ss, Sf)[1]
        res[f"crosspol_{st}"], res[f"sym_vs_full_J_{st}"], res[f"sym_vs_full_sigma_{st}"] = x, d, ds
        check(x < 1e-10, f"{st}: full solve, phi = 0: max|r_sp|,|r_ps| = {x:.1e}")
        check(d < 1e-12, f"{st}: symmetry=True vs full (2,3): max|dJ| = {d:.1e}, spectrum {ds:.1e} sigma")
    # (5) uniform-layer paths in a deep stack: padding air on top / Si below is dropped (identical spectrum),
    #     a blanket SiO2 cap (uniform layer) via the analytic fast path == forced series engine
    fl, th, g = build("bW")
    pad_air = np.zeros((3,) + fl.shape[1:])
    pad_air[..., IDX["air"]] = 1.0
    pad_si = np.zeros((2,) + fl.shape[1:])
    pad_si[..., IDX["Si"]] = 1.0
    S0 = spectrum(fl, th, g, (2, 3))
    S1 = spectrum(np.concatenate([pad_air, fl, pad_si]), np.concatenate([[4.0] * 3, th, [4.0] * 2]), g, (2, 3))
    d = sig_err(S1, S0)[1]
    res["pad_dropped_sigma"] = d
    check(d < 1e-8, f"bW + 12 nm air on top + 8 nm Si below (dropped as super/substrate): |dS| = {d:.1e} sigma")
    cap = np.zeros((1,) + fl.shape[1:])
    cap[..., IDX["SiO2"]] = 1.0
    flc, thc = np.concatenate([cap, fl]), np.concatenate([[10.0], th])
    em, es, eb = eps_ctx()
    Jf = rcwa.reflect_zero_order_multi(WL, flc, thc, em, es, eb, g["PX"], g["PY"], angles=ANG, harmonics=(2, 3),
                                       symmetry=True)
    Js = rcwa.reflect_zero_order_multi(WL, flc, thc, em, es, eb, g["PX"], g["PY"], angles=ANG, harmonics=(2, 3),
                                       symmetry=True, uniform_fast_path=False)
    d = float(np.abs(Jf - Js).max())
    res["uniform_cap_fast_vs_series_J"] = d
    check(d < 1e-11, f"bW + 10 nm SiO2 blanket cap: analytic uniform path vs series engine max|dJ| = {d:.1e}")
    OUT["self"] = res


# ----------------------------------------------------------------------------- nv2 checks + continuity
def check_nv2(harmonics=(3, 2), n=21, step=0.02):
    """factorization="nv2": energy conservation (lossless), symmetry reduction exact, and parameter
    continuity (SPEC v1.3 F1: 1st-difference max/median <= 1.5) for nv and nv2."""
    print(f"\n[nv2] opt-in factorization 'nv2' checks; continuity {harmonics}, {n} steps of {step} nm")
    res = OUT.setdefault("nv2", {})
    wl = np.linspace(250, 850, 7)
    fl, th, g = build("bW")
    e = np.array([1.0, 12.5, 2.13, 4.0, -4.0, -10.0], complex)
    emm = np.broadcast_to(e, (wl.size, len(NAMES))).copy()
    w_ = 0.0
    for theta, phi in ((0.0, 0.0), (65.0, 0.0), (40.0, 30.0)):
        for pol in ("s", "p"):
            r = rcwa.reflect_orders(wl, fl, th, emm, np.ones(wl.size), np.full(wl.size, 2.25 + 0j),
                                    g["PX"], g["PY"], theta, phi, harmonics=(2, 3), pol=pol, factorization="nv2")
            w_ = max(w_, float(np.abs(r["R"] + r["T"] - 1).max()))
    res["energy_lossless_bW"] = w_
    check(w_ < 1e-8, f"nv2 lossless bW (W->-10, TiN->-4): max|R+T-1| = {w_:.1e}")
    for st in ("a", "bW"):
        fl, th, g = build(st)
        Jf = np.array(jones(fl, th, g, (3, 2), fz="nv2", sym=False))
        Js = np.array(jones(fl, th, g, (3, 2), fz="nv2", sym=True))
        x = float(max(np.abs(Jf[:, :, 0, 1]).max(), np.abs(Jf[:, :, 1, 0]).max()))
        d = float(np.abs(Jf - Js).max())
        res[f"sym_vs_full_{st}"], res[f"crosspol_{st}"] = d, x
        check(d < 1e-12 and x < 1e-10, f"nv2 {st}: symmetry=True vs full max|dJ| = {d:.1e}, cross-pol {x:.1e}")
    wl4 = np.array([300.0, 450.0, 633.0, 800.0])
    for st, par in (("a", "CD"), ("bW", "CD"), ("bW", "REC")):
        for fz in ("nv", "nv2"):
            specs = []
            for i in range(n):
                d = i * step
                if par == "CD":
                    g0 = geom(st)
                    fl, th, g = build(st, CD_TOP=g0["CD_TOP"] + d, CD_BOT=g0["CD_BOT"] + d)
                else:
                    fl, th, g = build(st, **{par: geom(st)[par] + d})
                J0, J65 = jones(fl, th, g, harmonics, fz=fz, wl=wl4)
                specs.append(spectra.jones_to_channels(J0, J65))
            specs = np.array(specs)
            sd = np.diff(specs, axis=0) / spectra.noise_sigma(specs[0])          # signed 1st differences
            dif = np.abs(sd)
            # F1 ratio only where dS/dp keeps its sign over the sweep (a derivative passing through zero
            # makes max/median meaningless); jumps also show up directly in the 2nd difference
            mono = [(c, w) for c in range(5) for w in range(wl4.size)
                    if np.median(dif[:, c, w]) > 1e-3 and (np.all(sd[:, c, w] > 0) or np.all(sd[:, c, w] < 0))]
            worst = max(float(dif[:, c, w].max() / np.median(dif[:, c, w])) for c, w in mono)
            d2 = float(np.abs(np.diff(sd, axis=0)).max())
            # smoothness: residual of a cubic fit S(p) over the 0.4 nm sweep (a jump of J sigma leaves ~J/2)
            x = np.arange(n) * step
            Y = (specs / spectra.noise_sigma(specs[0])).reshape(n, -1)
            fit = np.polynomial.polynomial.polyfit(x, Y, 3)
            resid = float(np.abs(Y - np.polynomial.polynomial.polyval(x, fit).T).max())
            res[f"cont_{st}_{par}_{fz}"] = dict(max_over_median=worst, n_monotone=len(mono), max_d2_sigma=d2,
                                                cubic_resid_sigma=resid, dS_per_nm_sigma=float(dif.max() / step))
            check(resid < 0.05,
                  f"{fz:4s} {st}:{par} cubic-fit residual {resid:.4f} sigma (< 0.05); 1st-diff max/median = {worst:.2f} "
                  f"(F1 <= 1.5 on {len(mono)}/20 monotone channel-wl), max |2nd diff| {d2:.4f} sigma, "
                  f"max |dS/dp| {dif.max() / step:.1f} sigma/nm")


# ----------------------------------------------------------------------------- layer bookkeeping
def check_layers(stages):
    print("\n[layers] sub-layers -> merged -> patterned / uniform (rcwa._prepare)")
    res = {}
    for st in stages:
        fl, th, g = build(st)
        e2 = eps_ctx(WL, g.get("names", NAMES))
        prob = rcwa._Problem(WL[:2], fl, th, e2[0][:2], 1.0, e2[2][:2], g["PX"], g["PY"], (1, 1))
        kinds = [lay["kind"] for lay in prob.layers]
        dmax = max(lay["d"] for lay in prob.layers)
        sep_1d = sum(1 for f in fl if np.allclose(f, f[:1, :, :]) or np.allclose(f, f[:, :1, :]))
        res[st] = dict(sublayers=int(len(th)), merged=len(prob.layers), patterned=kinds.count("p"),
                       uniform=kinds.count("u"), thickest_nm=float(dmax), one_d_sublayers=int(sep_1d),
                       depth_nm=float(th.sum()))
        print(f"  {st:5s}: {len(th)} sub-layers ({sep_1d} 1D) over {th.sum():.0f} nm -> {len(prob.layers)} after merge "
              f"({kinds.count('p')} patterned, {kinds.count('u')} uniform), thickest {dmax:.1f} nm")
    OUT["layers"] = res


# ----------------------------------------------------------------------------- timing
def check_time(stages, harms, reps=3):
    print("\n[time] 1 sample (theta 0 + 65 deg, W = 49), single-thread CPU (process_time), NV + symmetry; min of reps")
    res = OUT.setdefault("time", {})
    print(f"  load average: {os.getloadavg()}")
    # calibration: contact-hole nominal sample, NV (2,2) (idle reference 0.59-0.62 s, reports/gaa_optics_expert.md)
    from ocdvox import recipe, voxel
    fr = voxel.voxelize(np.asarray(recipe.NOMINAL, np.float64))
    tc = []
    for _ in range(reps):
        t0 = time.process_time()
        spectra.simulate_spectrum(fr)
        tc.append(time.process_time() - t0)
    res["calib_contact_hole_22"] = min(tc)
    print(f"  calibration: contact hole NV (2,2) {min(tc):.2f} s (idle reference ~0.6 s)")
    for st in stages:
        fl, th, g = build(st)
        row = {}
        for h in harms:
            ts = [spectrum(fl, th, g, h, timed=True, chunk=WL.size)[1] for _ in range(reps)]
            row[hstr(h)] = min(ts)
        res[st] = row
        print(f"  {st:5s}: " + "  ".join(f"{k} {v:.2f}" for k, v in row.items()), flush=True)


# ----------------------------------------------------------------------------- convergence
SENS_OVERRIDE: list = []   # --sens-params
SENS_CACHE: dict = {}  # "stage|param|ref" -> reference FD sensitivity vector (5W,)
REF_CACHE: dict = {}   # (stage, ref, fz) -> reference spectrum, filled from --ref-from json files


def ref_spectrum(st, ref, fz=None):
    fz = FZ["main"] if fz is None else fz
    key = (st, hstr(ref), fz)
    if key not in REF_CACHE:
        fl, th, g = build(st)
        REF_CACHE[key] = spectrum(fl, th, g, ref, fz=fz, timed=True)
    return REF_CACHE[key]


def load_refs(paths):
    for p in paths:
        with open(p) as fh:
            d = json.load(fh)
        for st, v in d.get("conv", {}).items():
            REF_CACHE[(st, v["ref"], v.get("fz", "nv"))] = (np.array(v["spec_ref"]), v["ref_time_s"])
        for key, v in d.get("sensref", {}).items():
            SENS_CACHE[key] = np.array(v)
        for key, v in d.get("refs", {}).items():
            st, r, fz = key.split("|")
            REF_CACHE[(st, r, fz)] = (np.array(v["spec"]), v["time_s"])


def check_conv(stages, harms, ref):
    print(f"\n[conv] NV + symmetry, reference {hstr(ref)}; max |dS| / noise_sigma over 5 channels "
          "(lambda >= 400 / all); per channel lambda >= 400 [Rxx, Ryy, N, C, S]")
    res = OUT.setdefault("conv", {})
    for st in stages:
        fl, th, g = build(st)
        Sref, tref = ref_spectrum(st, ref)
        rows = {}
        print(f"  {st}: reference {hstr(ref)} {tref:.0f} s CPU", flush=True)
        if FZ["main"] != "nv" and (st, hstr(ref), "nv") in REF_CACHE:
            e = sig_err(REF_CACHE[(st, hstr(ref), "nv")][0], Sref)
            rows["nv_ref_vs_this_ref"] = dict(err400=e[0], err_all=e[1], ch400=[round(float(v), 2) for v in e[2]])
            print(f"    NV {hstr(ref)} vs {FZ['main']} {hstr(ref)}: {e[0]:.2f} / {e[1]:.2f} "
                  f"[{', '.join(f'{v:.2f}' for v in e[2])}]", flush=True)
        for h in harms:
            if tuple(h) == tuple(ref):
                continue
            S, dt = spectrum(fl, th, g, h, timed=True)
            e4, ea, c4, ca = sig_err(S, Sref)
            rows[hstr(h)] = dict(err400=e4, err_all=ea, ch400=[round(float(v), 2) for v in c4],
                                 ch_all=[round(float(v), 2) for v in ca], time_s=dt)
            print(f"    {hstr(h):7s} N={(2*h[0]+1)*(2*h[1]+1):3d} {e4:8.2f} {ea:8.2f}  "
                  f"[{', '.join(f'{v:.2f}' for v in c4)}]  all [{', '.join(f'{v:.1f}' for v in ca)}]  {dt:6.2f} s",
                  flush=True)
        res[st] = dict(ref=hstr(ref), ref_time_s=tref, rows=rows, spec_ref=Sref.tolist(), fz=FZ["main"])


# ----------------------------------------------------------------------------- sensitivities
SENS_PARAMS = {"a": (("CD", 0.5),), "bW": (("CD", 0.5), ("REC", 1.0)), "bTiN": (("CD", 0.5), ("REC", 1.0))}
REAL_STEPS = {"cd_top": 0.5, "d_si": 1.0, "h_fin": 1.0, "w_aa": 0.5, "swa": 0.2, "t_hm": 0.5, "rnd": 0.05}
SENS_STEPS = {"CD": 0.5, "REC": 1.0, "D_SAD": 1.0, "D_TR": 1.0, "T_GOX": 0.25}


def fd_vec(st, par, step, h):
    """Noise-whitened central-difference sensitivity dS/dp / sigma (flattened 5W)."""
    def S(dp):
        if st.startswith("d:"):
            fl, th, g = build(st, **{par: dp})
            return spectrum(fl, th, g, h)
        if par == "CD":
            g0 = geom(st)
            fl, th, g = build(st, CD_TOP=g0["CD_TOP"] + dp, CD_BOT=g0["CD_BOT"] + dp)
        else:
            fl, th, g = build(st, **{par: geom(st)[par] + dp})
        return spectrum(fl, th, g, h)
    Sp, Sm = S(+step), S(-step)
    sig = spectra.noise_sigma(0.5 * (Sp + Sm))
    return ((Sp - Sm) / (2 * step) / sig)


def check_sens(stages, harms, ref):
    print(f"\n[sens] FD sensitivity (sigma per nm, noise-whitened), low order vs {hstr(ref)}: "
          "|J| rel. error, cos(angle) all lambda / lambda >= 400")
    res = OUT.setdefault("sens", {})
    m = np.tile(WL >= 400, 5)
    for st in stages:
        plist = (SENS_PARAMS[st] if not SENS_OVERRIDE else
                 tuple((p_, SENS_STEPS.get(p_, REAL_STEPS.get(p_))) for p_ in SENS_OVERRIDE))
        for par, step in plist:
            key = f"{st}|{par}|{hstr(ref)}" + ("" if FZ["main"] == "nv" else "|" + FZ["main"])
            if key not in SENS_CACHE:
                SENS_CACHE[key] = fd_vec(st, par, step, ref).ravel()
            Jr = SENS_CACHE[key]
            OUT.setdefault("sensref", {})[key] = Jr.tolist()
            rows = {}
            for h in harms:
                if tuple(h) == tuple(ref):
                    continue
                Jh = fd_vec(st, par, step, h).ravel()
                OUT.setdefault("sensvec", {})[key + "@" + hstr(h)] = Jh.tolist()
                cos = float(Jh @ Jr / np.linalg.norm(Jh) / np.linalg.norm(Jr))
                cos4 = float(Jh[m] @ Jr[m] / np.linalg.norm(Jh[m]) / np.linalg.norm(Jr[m]))
                rel = float(np.linalg.norm(Jh) / np.linalg.norm(Jr) - 1)
                rows[hstr(h)] = dict(cos=cos, cos400=cos4, rel_norm=rel)
            res[f"{st}:{par}"] = dict(ref=hstr(ref), norm_ref=float(np.linalg.norm(Jr)),
                                      maxabs_ref=float(np.abs(Jr).max()), rows=rows)
            print(f"  {st}:{par} (|J_ref| = {np.linalg.norm(Jr):.0f}, max {np.abs(Jr).max():.0f} sigma/nm)  "
                  + "  ".join(f"{k} {v['rel_norm']:+.3f} cos {v['cos']:.4f}/{v['cos400']:.4f}" for k, v in rows.items()),
                  flush=True)


# ----------------------------------------------------------------------------- Laurent vs NV
def check_laurent(stages, harms, ref):
    print(f"\n[laurent] Laurent vs NV (symmetry on), errors in sigma vs the NV {hstr(ref)} reference "
          "and vs Laurent at the same high order; per channel lambda >= 400 [Rxx(TM), Ryy(TE), N, C, S]")
    res = OUT.setdefault("laurent", {})
    for st in stages:
        fl, th, g = build(st)
        Sref = ref_spectrum(st, ref)[0]
        SrefL = ref_spectrum(st, ref, "laurent")[0]
        e = sig_err(SrefL, Sref)
        rows = {"L_ref_vs_NV_ref": dict(err400=e[0], err_all=e[1], ch400=[round(float(v), 2) for v in e[2]])}
        print(f"  {st}: Laurent {hstr(ref)} vs NV {hstr(ref)}: {e[0]:.2f} / {e[1]:.2f} [{', '.join(f'{v:.2f}' for v in e[2])}]")
        for h in harms:
            S = spectrum(fl, th, g, h, fz="laurent")
            eN = sig_err(S, Sref)
            eL = sig_err(S, SrefL)
            rows[hstr(h)] = dict(err400_vsNV=eN[0], err_all_vsNV=eN[1], ch400_vsNV=[round(float(v), 2) for v in eN[2]],
                                 err400_vsL=eL[0], err_all_vsL=eL[1], ch400_vsL=[round(float(v), 2) for v in eL[2]])
            print(f"    L {hstr(h):7s} vs NV-ref {eN[0]:8.2f} {eN[1]:8.2f} [{', '.join(f'{v:.2f}' for v in eN[2])}]   "
                  f"vs L-ref {eL[0]:8.2f} {eL[1]:8.2f} [{', '.join(f'{v:.2f}' for v in eL[2])}]", flush=True)
        res[st] = rows


# ----------------------------------------------------------------------------- 1D metal lines vs exact Li
def _li_normal_field(frac, px, py, dq, dp):
    """Constant normal n = x (Nxx = 1): NV reduces to Li's inverse rule for x-only gratings."""
    out = np.zeros((frac.shape[0], dq.shape[0], dq.shape[0], 3))
    out[:, (dq == 0) & (dp == 0), 0] = 1.0
    return out


def check_oned(metals=("W", "TiN"), cd=11.0, h=40.0, px=40.0, nx_ref=480, m_ref=60):
    """W (or TiN) line of width cd (= trench core) in SiO2 on Si, + 50 nm air above, pitch px."""
    print(f"\n[oned] 1D metal line (CD {cd} nm in SiO2, h {h} nm, 50 nm air above, pitch {px} nm) on Si: "
          f"NV / Laurent on the 32 grid vs exact Li inverse rule (nx = {nx_ref}, Mx = {m_ref})")
    em, es, eb = eps_ctx()
    res = {}
    for metal in metals:
        def lines(nx, m=metal):
            f = np.zeros((2, 1, nx, len(NAMES)))
            f[0, 0, :, IDX["air"]] = 1.0
            c = cov1d(px / 2 - cd / 2, px / 2 + cd / 2, nx, px)
            f[1, 0, :, IDX[m]] = c
            f[1, 0, :, IDX["SiO2"]] = 1 - c
            return f

        def run(nx, Mx, fz):
            J = rcwa.reflect_zero_order_multi(WL, lines(nx), np.array([50.0, h]), em, es, eb, px, 64.0, angles=ANG,
                                              harmonics=(Mx, 0), factorization=fz, symmetry=True)
            return spectra.jones_to_channels(J[0], J[1])
        orig = rcwa._normal_tensor_coeffs
        try:
            rcwa._normal_tensor_coeffs = _li_normal_field
            ref = run(nx_ref, m_ref, "nv")
            S80 = run(nx_ref, m_ref // 2, "nv")
            li32 = run(32, 7, "nv")
        finally:
            rcwa._normal_tensor_coeffs = orig
        r = {"li_half_vs_ref": sig_err(S80, ref)[:2], "li_grid32_M7": sig_err(li32, ref)[:2]}
        for fz in ("nv", "laurent"):
            for Mx in (2, 3, 4, 5, 7):
                e = sig_err(run(32, Mx, fz), ref)
                r[f"{fz}_{Mx}"] = (e[0], e[1], [round(float(v), 2) for v in e[2]])
        res[metal] = r
        print(f"  {metal}: Li M/2 vs M: {r['li_half_vs_ref'][0]:.3f}/{r['li_half_vs_ref'][1]:.3f}; Li on 32-grid M7 "
              f"(rasterisation): {r['li_grid32_M7'][0]:.2f}/{r['li_grid32_M7'][1]:.2f} sigma")
        for fz in ("nv", "laurent"):
            print(f"    {fz:7s} " + "  ".join(f"Mx={Mx}: {r[f'{fz}_{Mx}'][0]:.2f}/{r[f'{fz}_{Mx}'][1]:.2f} "
                                          f"[{', '.join(f'{v:.1f}' for v in r[f'{fz}_{Mx}'][2])}]"
                                          for Mx in (2, 3, 4, 5, 7)))
    OUT["oned"] = res


# ----------------------------------------------------------------------------- main
DEF_HARMS = "2,2;3,2;2,3;3,3;2,4;3,4;4,3;4,4;3,5;4,5;5,4;5,5;6,5;6,6;7,5"


def parse_h(s):
    return [tuple(int(v) for v in t.split(",")) for t in s.split(";") if t.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="self,layers,time")
    ap.add_argument("--stages", default="a,bW,bTiN")
    ap.add_argument("--harms", default=DEF_HARMS)
    ap.add_argument("--time-harms", default="2,2;2,3;3,3;2,4;3,4;4,4;3,5;4,5")
    ap.add_argument("--sens-harms", default="2,3;3,3;2,4;3,4;4,4;3,5")
    ap.add_argument("--laurent-harms", default="2,3;3,4;4,5;5,6")
    ap.add_argument("--ref", default="7,7")
    ap.add_argument("--sens-ref", default="6,6")
    ap.add_argument("--json", default=None)
    ap.add_argument("--fz", default="nv", help="factorization for conv/sens/time: nv (default) | nv2 | laurent")
    ap.add_argument("--sens-params", default="", help="e.g. D_SAD,D_TR (default: CD [+ REC for stage b])")
    ap.add_argument("--ref-from", default="", help="comma-separated json files of earlier runs (reuse references)")
    a = ap.parse_args()
    secs = a.sections.split(",")
    stages = a.stages.split(",")
    ref = parse_h(a.ref)[0]
    t0 = time.time()
    FZ["main"] = a.fz
    print(f"factorization (conv/sens/time): {a.fz}")
    if a.sens_params:
        SENS_OVERRIDE.extend(a.sens_params.split(","))
    if a.ref_from:
        load_refs(a.ref_from.split(","))
    def dump():
        if a.json:
            OUT["refs"] = {"|".join(k): dict(spec=v[0].tolist(), time_s=v[1]) for k, v in REF_CACHE.items()}
            os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
            with open(a.json, "w") as fh:
                json.dump(OUT, fh, indent=1)
    if "self" in secs:
        check_self()
    if "nv2" in secs:
        check_nv2()
        dump()
    if "layers" in secs:
        check_layers(stages)
        dump()
    if "time" in secs:
        check_time(stages, parse_h(a.time_harms))
        dump()
    if "conv" in secs:
        check_conv(stages, parse_h(a.harms), ref)
        dump()
    if "sens" in secs:
        check_sens(stages, parse_h(a.sens_harms), parse_h(a.sens_ref)[0])
        dump()
    if "laurent" in secs:
        check_laurent([s for s in stages if s != "a"] or stages, parse_h(a.laurent_harms), ref)
        dump()
    if "oned" in secs:
        check_oned()
        dump()
    OUT["refs"] = {"|".join(k): dict(spec=v[0].tolist(), time_s=v[1]) for k, v in REF_CACHE.items()}
    OUT["fails"] = FAILS
    OUT["wall_s"] = time.time() - t0
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w") as fh:
            json.dump(OUT, fh, indent=1)
    print(f"\n{len(FAILS)} failure(s); wall {time.time() - t0:.0f} s")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
