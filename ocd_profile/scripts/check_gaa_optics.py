"""GAA gate optics feasibility checks (SPEC v2.0, optics expert).

Run from the project root:
    .venv/bin/python scripts/check_gaa_optics.py [--sections mat,tmm,energy,sym,dbpath,gaa,conv,time,cont,oned] [--sym]
                                                [--quick] [--json results/gaa/optics_check.json]

Proxy structures (NOT the final logic-expert geometry): 2D-periodic GAA gate cell,
x = CPP = 48 nm (gate lines along y), y = sheet pitch 52 nm (px != py on purpose),
32 x 32 voxels (1.5 x 1.625 nm), 5 nm slices, cell-centred, x/y mirror symmetric.

    z (top -> bottom)                       x-structure (gate centred)        y-structure
    gate zone   40 nm (8 slices)            gate CD 22 -> 19 nm (taper),      uniform in y
                                            SiN spacer 5 nm, SiO2 ILD outside
    sheet zone  45 nm = 3 x (gap 10 + sheet 5)
        gap rows   : gate-fill | inner spacer SiN (5 nm) | S/D epi (Si)      in gate: fill everywhere
        sheet rows : gate-fill/Si | Si | Si                                  in gate: Si for |y|<12 nm
    sub-fin     20 nm (4 slices)            uniform in x                      Si fin 24 nm, SiO2 STI
    substrate Si, superstrate air

Cases (gate material):
    A_TiN  - RMG: TiN fills trench, wraps the sheets (gaps + sides)
    A_W    - RMG: W everywhere in the gate
    A_mix  - RMG: W core in the upper trench (CD-6 nm), TiN liner/wrap elsewhere
    B_air  - channel release: empty gate cavity (trench + gaps + sides = air)
    B_poly - dummy gate before poly pull: poly-Si gate, SiGe (Ge 30 %) sacrificial layers in gaps

Checks
    mat    representative n, k of the new materials
    tmm    uniform stacks of the new materials: RCWA (fast path and forced series engine) vs TMM
    energy lossless variants (dielectric and Re eps < 0 "metal"): sum(R + T) = 1
    sym    mirror symmetry: r_sp = r_ps = 0 at phi = 0 (0 and 65 deg)
    conv   harmonics convergence of the 5 channels in noise-sigma units vs a high-order reference
    time   single-thread time of 1 sample (theta = 0 and 65 deg, W = 49)
    cont   NV continuity: gate CD varied in 0.02 nm steps (1st-difference max/median)
    oned   1D metal line grating: NV / Laurent on the 32-grid vs exact Li inverse rule (high order)
  SPEC-G3 structure (gaa_geometry, channel release, no metal):
    dbpath gaa_voxel.voxelize -> optical_layers -> RCWA: layer counts, mirror exactness,
           CPU time per sample (symmetry off / on) and |sym - full| in sigma
    gaa    harmonics convergence (noise sigma, lambda >= 400 / all) vs a high-order reference,
           exact layers from layer_breakpoints + slice_rects (gaa_layers); --sym recommended
The metal-proxy sections (conv, time, cont, oned) were stopped when SPEC G3 removed the metal
(reference only).  Use OMP/VECLIB threads = 1 (set at import) and <= 2 concurrent processes.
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
PX, PY, NXY, DZ = 48.0, 52.0, 32, 5.0
FAILS: list[str] = []
OUT: dict = {}


def check(cond, msg):
    print(("  [ok]   " if cond else "  [FAIL] ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


# ----------------------------------------------------------------------------- proxy structure
def cov1d(lo, hi, n, period):
    """Exact coverage fraction of [lo, hi] in each of n cells of [0, period]."""
    e = np.arange(n + 1) * period / n
    return np.clip(np.minimum(e[1:], hi) - np.maximum(e[:-1], lo), 0, None) / (period / n)


class Painter:
    """Slice-by-slice voxel painter (exact rectangle coverage, painter's order)."""

    def __init__(self, names, nx=NXY, ny=NXY, px=PX, py=PY):
        self.names, self.nx, self.ny, self.px, self.py = tuple(names), nx, ny, px, py
        self.idx = {n: i for i, n in enumerate(self.names)}

    def fill(self, mat):
        f = np.zeros((self.ny, self.nx, len(self.names)))
        f[..., self.idx[mat]] = 1.0
        return f

    def box(self, f, mat, xhw=None, yhw=None):
        """Paint material in |x - px/2| <= xhw and |y - py/2| <= yhw (None = full period)."""
        cx = np.ones(self.nx) if xhw is None else cov1d(self.px / 2 - xhw, self.px / 2 + xhw, self.nx, self.px)
        cy = np.ones(self.ny) if yhw is None else cov1d(self.py / 2 - yhw, self.py / 2 + yhw, self.ny, self.py)
        c = cy[:, None] * cx[None, :]
        one = np.zeros(len(self.names))
        one[self.idx[mat]] = 1.0
        return f * (1 - c[..., None]) + c[..., None] * one


CASES = {
    #          names (material order),                     gate top, gate core, wrap/gap, gap(in-sheet-width)
    "A_TiN": (("air", "Si", "SiO2", "Si3N4", "TiN"), "TiN", None, "TiN", "TiN"),
    "A_W": (("air", "Si", "SiO2", "Si3N4", "W"), "W", None, "W", "W"),
    "A_mix": (("air", "Si", "SiO2", "Si3N4", "TiN", "W"), "TiN", "W", "TiN", "TiN"),
    "B_air": (("air", "Si", "SiO2", "Si3N4"), "air", None, "air", "air"),
    "B_poly": (("air", "Si", "SiO2", "Si3N4", "polySi", "SiGe"), "polySi", None, "polySi", "SiGe"),
}


def build_proxy(case, cd_top=22.0, cd_bot=19.0, cd_sheet=None, nx=NXY, ny=NXY, px=PX, py=PY,
                t_sp=5.0, w_sheet=24.0, w_fin=24.0, n_gate=8, n_sub=4):
    """Returns (frac (L, ny, nx, M), thick (L,), names)."""
    names, g_top, g_core, g_wrap, g_gap = CASES[case]
    P = Painter(names, nx, ny, px, py)
    cd_sheet = cd_bot if cd_sheet is None else cd_sheet
    sl = []
    for j in range(n_gate):                                   # gate zone, tapered CD
        cd = cd_top + (cd_bot - cd_top) * (j + 0.5) / n_gate
        f = P.fill("SiO2")
        f = P.box(f, "Si3N4", xhw=cd / 2 + t_sp)
        f = P.box(f, g_top, xhw=cd / 2)
        if g_core is not None:
            f = P.box(f, g_core, xhw=max(cd / 2 - 3.0, 0.0))
        sl.append(f)
    for rep in range(3):                                      # 3 x (gap 10 nm, sheet 5 nm)
        for kind in ("gap", "gap", "sheet"):
            f = P.fill("Si")                                  # S/D epi outside the gate
            if kind == "gap":
                f = P.box(f, "Si3N4", xhw=cd_sheet / 2 + t_sp)  # inner spacer
                f = P.box(f, g_wrap, xhw=cd_sheet / 2)
                f = P.box(f, g_gap, xhw=cd_sheet / 2, yhw=w_sheet / 2)
            else:
                f = P.box(f, g_wrap, xhw=cd_sheet / 2)
                f = P.box(f, "Si", xhw=cd_sheet / 2, yhw=w_sheet / 2)
            sl.append(f)
    for _ in range(n_sub):                                    # sub-fin + STI
        f = P.fill("SiO2")
        f = P.box(f, "Si", yhw=w_fin / 2)
        sl.append(f)
    frac = np.array(sl)
    assert np.allclose(frac.sum(-1), 1.0)
    return frac, np.full(len(sl), DZ), names


_EPS = {}


def eps_ctx(names, wl=WL):
    key = (tuple(names), wl.size, float(wl[0]), float(wl[-1]))
    if key not in _EPS:
        _EPS[key] = (M.eps_table(wl, names), np.ones(wl.size, np.complex128), M.eps("Si", wl))
    return _EPS[key]


SYM = {"on": False}   # --sym: use rcwa symmetry=True (validated against the full solve, see [symchk])


def jones2(frac, thick, names, harmonics, factorization="nv", wl=WL, px=PX, py=PY, symmetry=None):
    em, es, eb = eps_ctx(names, wl)
    sym = SYM["on"] if symmetry is None else symmetry
    J = rcwa.reflect_zero_order_multi(wl, frac, thick, em, es, eb, px, py, angles=ANG,
                                      harmonics=harmonics, factorization=factorization, symmetry=sym)
    return J[0], J[1]


def spectrum(frac, thick, names, harmonics, factorization="nv", **kw):
    J0, J65 = jones2(frac, thick, names, harmonics, factorization, **kw)
    return spectra.jones_to_channels(J0, J65), (J0, J65)


# ----------------------------------------------------------------------------- checks
def check_materials():
    print("\n[mat] representative n + ik (eps)")
    wl = np.array([250.0, 300.0, 370.0, 400.0, 500.0, 633.0, 850.0])
    tab = {}
    for nm in ("Si",) + M.EXTRA_MATERIALS:
        N = M.nk(nm, wl)
        tab[nm] = {f"{w:.0f}": [round(float(z.real), 4), round(float(z.imag), 4)] for w, z in zip(wl, N)}
        print(f"  {nm:7s} " + "  ".join(f"{w:.0f}:{z.real:5.2f}+{z.imag:5.3f}i" for w, z in zip(wl, N)))
        check(np.all(N.imag >= 0), f"{nm}: k >= 0")
    OUT["materials"] = tab
    # literature spot checks (tolerances = spread between published data sets)
    spot = [("W", 633, 3.62, 2.91, 0.1), ("SiGe", 633, 4.10, 0.04, 0.06), ("HfO2", 633, 2.09, 0.0, 0.02),
            ("TiN", 633, 1.61, 1.28, 0.03)]
    for nm, w, n0, k0, tol in spot:
        z = M.nk(nm, [w])[0]
        check(abs(z.real - n0) < tol and abs(z.imag - k0) < tol,
              f"{nm} {w} nm: n={z.real:.3f} k={z.imag:.3f} (ref {n0}, {k0})")
    e_tin = M.eps("TiN", WL)
    zc = WL[np.argmax(e_tin.real < 0)]
    print(f"  TiN eps1 < 0 above ~{zc:.0f} nm; W Re eps {M.eps('W', WL).real.min():.1f}..{M.eps('W', WL).real.max():.1f}")


def check_tmm():
    print("\n[tmm] uniform stacks of new materials: RCWA vs TMM (complex r_s, r_p)")
    names = ("air", "Si", "SiO2", "HfO2", "TiN", "W", "polySi", "SiGe")
    stack = [("W", 12.0), ("TiN", 6.0), ("HfO2", 2.0), ("SiGe", 10.0), ("polySi", 15.0), ("SiO2", 5.0), ("Si", 5.0)]
    em, es, eb = eps_ctx(names)
    idx = {n: i for i, n in enumerate(names)}
    frac = np.zeros((len(stack), 8, 8, len(names)))
    for l, (m, _) in enumerate(stack):
        frac[l, ..., idx[m]] = 1.0
    th = np.array([t for _, t in stack])
    nl = np.stack([M.nk(m, WL) for m, _ in stack], axis=1)
    res = {}
    for theta in (0.0, 65.0):
        rs, rp = tmm.tmm_r(WL, nl, th, np.ones(WL.size), np.sqrt(eb), theta)
        for fast in (True, False):
            J = rcwa.reflect_zero_order(WL, frac, th, em, es, eb, 48.0, 52.0, theta, 0.0, harmonics=(1, 1),
                                        uniform_fast_path=fast)
            err = max(np.abs(J[:, 0, 0] - rs).max(), np.abs(J[:, 1, 1] - rp).max())
            res[f"{theta:.0f}_{'fast' if fast else 'series'}"] = float(err)
            check(err < 1e-10, f"theta={theta:.0f} {'fast path' if fast else 'series engine'}: max|dr| = {err:.1e}")
    OUT["tmm"] = res


def check_energy():
    print("\n[energy] lossless variants: sum(R_orders + T_orders) = 1")
    res = {}
    wl = np.linspace(250, 850, 13)
    for label, e_gate in (("dielectric eps=12", 12.0), ("metal eps=-10", -10.0), ("metal eps=-40", -40.0)):
        frac, th, names = build_proxy("A_TiN")
        # lossless replacements: air 1, Si -> 12.5, SiO2 2.13, SiN 4.0, gate -> e_gate; substrate 2.25
        e = np.array([1.0, 12.5, 2.13, 4.0, e_gate], complex)
        em = np.broadcast_to(e, (wl.size, 5)).copy()
        worst = 0.0
        for theta, phi in ((0.0, 0.0), (65.0, 0.0), (40.0, 30.0)):
            for pol in ("s", "p"):
                r = rcwa.reflect_orders(wl, frac, th, em, np.ones(wl.size), np.full(wl.size, 2.25 + 0j),
                                        PX, PY, theta, phi, harmonics=(3, 2), pol=pol)
                worst = max(worst, float(np.abs(r["R"] + r["T"] - 1).max()))
        res[label] = worst
        check(worst < 1e-9, f"{label}: max|R+T-1| = {worst:.1e} (3 incidences x s/p, (3,2))")
    OUT["energy"] = res


def check_symmetry():
    print("\n[sym] mirror symmetry: cross-polarisation at phi = 0")
    res = {}
    for case in ("A_TiN", "B_poly"):
        frac, th, names = build_proxy(case)
        J0, J65 = jones2(frac, th, names, (3, 2))
        x = float(max(np.abs(J0[:, 0, 1]).max(), np.abs(J0[:, 1, 0]).max(),
                      np.abs(J65[:, 0, 1]).max(), np.abs(J65[:, 1, 0]).max()))
        res[case] = x
        check(x < 1e-10, f"{case}: max|r_sp|,|r_ps| (0 and 65 deg) = {x:.1e}")
        # mirror x -> -x of the voxel map (exact symmetry of the cell) leaves J unchanged
        J0m, J65m = jones2(frac[:, :, ::-1], th, names, (3, 2))
        d = float(max(np.abs(J0m - J0).max(), np.abs(J65m - J65).max()))
        check(d < 1e-10, f"{case}: x-mirrored voxel map max|dJ| = {d:.1e}")
    OUT["symmetry"] = res


def sig_err(S, Sref, wl=WL, lam_min=400.0):
    """max |S - Sref| / noise_sigma(Sref) over all channels: (lambda >= lam_min, all lambda, per channel)."""
    z = np.abs(S - Sref) / spectra.noise_sigma(Sref)
    m = wl >= lam_min
    return float(z[:, m].max()), float(z.max()), z[:, m].max(axis=1)


HARMS = ((1, 1), (2, 2), (3, 2), (3, 3), (4, 2), (4, 3), (5, 3), (5, 4), (6, 4))
REF = (7, 5)


def check_convergence(cases, harms=HARMS, ref=REF):
    print(f"\n[conv] harmonics convergence, NV, reference {ref}; errors in noise sigma "
          f"(max over 5 channels; lambda >= 400 nm / all)")
    res = OUT.setdefault("convergence", {})
    for case in cases:
        frac, th, names = build_proxy(case)
        t0 = time.perf_counter()
        Sref, _ = spectrum(frac, th, names, ref)
        tref = time.perf_counter() - t0
        rows = {}
        print(f"  {case}: {len(th)} slices; reference {ref} took {tref:.0f} s")
        for h in harms:
            t0 = time.perf_counter()
            S, _ = spectrum(frac, th, names, h)
            dt = time.perf_counter() - t0
            e400, eall, ech = sig_err(S, Sref)
            rows[str(h)] = dict(err400=e400, err_all=eall, per_channel400=[round(float(v), 3) for v in ech],
                                time_s=dt)
            print(f"    {str(h):7s} N={(2*h[0]+1)*(2*h[1]+1):3d}  {e400:8.2f}  {eall:8.2f}   "
                  f"[{', '.join(f'{v:.2f}' for v in ech)}]  {dt:6.2f} s", flush=True)
        # Laurent for comparison at two orders
        for h in ((3, 2), (5, 3)):
            S, _ = spectrum(frac, th, names, h, factorization="laurent")
            e400, eall, ech = sig_err(S, Sref)
            rows["laurent " + str(h)] = dict(err400=e400, err_all=eall,
                                             per_channel400=[round(float(v), 3) for v in ech])
            print(f"    laurent {str(h):7s}     {e400:8.2f}  {eall:8.2f}   [{', '.join(f'{v:.2f}' for v in ech)}]")
        res[case] = dict(ref=str(ref), ref_time_s=tref, rows=rows, n_slices=int(len(th)))


def check_timing(cases, harms=((2, 2), (3, 2), (3, 3), (4, 2), (4, 3), (5, 3)), reps=3):
    print("\n[time] 1 sample (theta 0 + 65 deg, W = 49), single thread; min / median of "
          f"{reps} runs  (load avg {os.getloadavg()[0]:.1f})")
    res = OUT.setdefault("timing", {})
    for case in cases:
        frac, th, names = build_proxy(case)
        prob = rcwa._Problem(WL, frac, th, *eps_ctx(names), PX, PY, (2, 2))
        n_eff = len(prob.layers)
        row = {}
        for h in harms:
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                jones2(frac, th, names, h)
                ts.append(time.perf_counter() - t0)
            row[str(h)] = dict(min_s=min(ts), median_s=float(np.median(ts)))
        res[case] = dict(layers_after_merge=n_eff, **row)
        print(f"  {case:7s} ({n_eff} layers) " + "  ".join(f"{k}: {v['min_s']:.2f}/{v['median_s']:.2f}"
                                                       for k, v in row.items()), flush=True)


def check_continuity(harmonics=(4, 3), n=21, step=0.02):
    print(f"\n[cont] NV continuity, gate CD (all slices) + k*{step} nm, {harmonics}")
    res = OUT.setdefault("continuity", {})
    wl = np.array([300.0, 450.0, 633.0, 800.0])
    for case in ("A_TiN", "A_W", "B_air"):
        specs = []
        for i in range(n):
            d = i * step
            frac, th, names = build_proxy(case, cd_top=22.0 + d, cd_bot=19.0 + d)
            S, _ = spectrum(frac, th, names, harmonics, wl=wl)
            specs.append(S)
        specs = np.array(specs)                            # (n, 5, 4)
        sig = spectra.noise_sigma(specs[0])
        dif = np.abs(np.diff(specs, axis=0)) / sig        # (n-1, 5, 4)
        worst = 0.0
        for c in range(5):
            for w in range(wl.size):
                v = dif[:, c, w]
                if np.median(v) > 1e-6:
                    worst = max(worst, float(v.max() / np.median(v)))
        # second difference relative to first (smoothness)
        res[case] = dict(max_over_median=worst, dS_per_nm_sigma=float(dif.max() / step))
        check(worst <= 1.5, f"{case}: 1st-difference max/median = {worst:.3f} (<= 1.5), "
                            f"max |dS/dCD| = {dif.max() / step:.1f} sigma/nm")


# ----------------------------------------------------------------------------- 1D exact reference
def _li_normal_field(frac, px, py, dq, dp):
    """Constant normal n = x (Nxx = 1): NV reduces to Li's inverse rule for x-only gratings."""
    Lp = frac.shape[0]
    N = dq.shape[0]
    out = np.zeros((Lp, N, N, 3))
    out[:, (dq == 0) & (dp == 0), 0] = 1.0
    return out


def check_oned(gate="TiN", cd=20.0, h=40.0):
    print(f"\n[oned] 1D {gate} line grating (CD {cd} nm, h {h} nm, pitch {PX} nm) on Si: "
          "convergence vs exact Li inverse rule")
    names = ("air", "Si", gate)
    em, es, eb = eps_ctx(names)

    def lines(nx):
        f = np.zeros((1, 1, nx, 3))
        c = cov1d(PX / 2 - cd / 2, PX / 2 + cd / 2, nx, PX)
        f[0, 0, :, 2] = c
        f[0, 0, :, 0] = 1 - c
        return f

    def run(nx, Mx, fz):
        J = rcwa.reflect_zero_order_multi(WL, lines(nx), np.array([h]), em, es, eb, PX, PY, angles=ANG,
                                          harmonics=(Mx, 0), factorization=fz)
        return spectra.jones_to_channels(J[0], J[1])

    orig = rcwa._normal_tensor_coeffs
    try:
        rcwa._normal_tensor_coeffs = _li_normal_field
        S_li = {Mx: run(480, Mx, "nv") for Mx in (5, 10, 20, 40, 80)}
    finally:
        rcwa._normal_tensor_coeffs = orig
    ref = S_li[80]
    res = {"li": {str(k): sig_err(v, ref)[0] for k, v in S_li.items() if k != 80},
           "li_40_vs_80_all": sig_err(S_li[40], ref)[1]}
    for fz in ("nv", "laurent"):
        res[fz] = {str(Mx): sig_err(run(32, Mx, fz), ref)[0] for Mx in (1, 2, 3, 4, 5, 7)}
    # 32-grid staircase vs exact geometry (Li on the 32 grid, same CD rasterised with partial voxels)
    rcwa._normal_tensor_coeffs = _li_normal_field
    try:
        res["li_grid32_M7"] = sig_err(run(32, 7, "nv"), ref)[0]
    finally:
        rcwa._normal_tensor_coeffs = orig
    print("  Li (nx=480): " + ", ".join(f"M={k}: {v:.2f}" for k, v in res["li"].items())
          + f"  (40 vs 80, all lambda: {res['li_40_vs_80_all']:.3f}) sigma")
    for fz in ("nv", "laurent"):
        print(f"  {fz:7s} 32-grid: " + ", ".join(f"Mx={k}: {v:.2f}" for k, v in res[fz].items()) + " sigma")
    print(f"  Li on 32-grid Mx=7: {res['li_grid32_M7']:.2f} sigma (rasterisation of the CD into partial voxels)")
    OUT.setdefault("oned", {})[gate] = res


# ----------------------------------------------------------------------------- real GAA structure (SPEC G3)
def _gg():
    from ocdvox import gaa_geometry as G
    return G


def gaa_layers(params, nx=None, ny=None, dz=None):
    """Exact optical layers of the SPEC-G3 structure from gaa_geometry: z boundaries = union of the
    voxel slice grid (DZ) and layer_breakpoints; each sub-layer rasterised from slice_rects at its
    mid-height with exact rectangle/voxel overlap areas (quadrant rectangles mirrored to the cell).
    Returns frac (L, ny, nx, 5), thick (L,), names."""
    G = _gg()
    nx = G.NX if nx is None else nx
    ny = G.NY if ny is None else ny
    dz = G.DZ if dz is None else dz
    n_grid = int(round((G.Z_TOP - G.Z_BOT) / dz))
    zg = G.Z_TOP - dz * np.arange(n_grid + 1)
    bp = G.layer_breakpoints(params)
    zb = np.unique(np.concatenate([zg, bp[(bp < G.Z_TOP) & (bp > G.Z_BOT)]]))[::-1]
    zb = zb[np.concatenate([[True], np.abs(np.diff(zb)) > 1e-9])]
    hx, hy = G.PX / 2, G.PY / 2
    layers, th = [], []
    for z0, z1 in zip(zb[:-1], zb[1:]):
        f = np.zeros((ny, nx, G.N_MAT))
        for X0, X1, Y0, Y1, m in G.slice_rects(params, 0.5 * (z0 + z1)):
            cx = cov1d(hx + X0, hx + X1, nx, G.PX) + cov1d(hx - X1, hx - X0, nx, G.PX)
            cy = cov1d(hy + Y0, hy + Y1, ny, G.PY) + cov1d(hy - Y1, hy - Y0, ny, G.PY)
            f[..., m] += cy[:, None] * cx[None, :]
        layers.append(f)
        th.append(z0 - z1)
    frac = np.array(layers)
    assert np.allclose(frac.sum(-1), 1.0, atol=1e-12)
    return frac, np.array(th), G.MATERIALS


def gaa_structures():
    """NOMINAL + corner cases (all satisfy gaa_geometry.constraint_ok)."""
    G = _gg()
    nom = G.NOMINAL.copy()
    #                  t_sh t_gap w_sh w_tap h_tr cd_bot swa  foot foot_h t_spc off tilt crv h_sf res_w
    big = np.array([7.0, 11.0, 36.0, 6.0, 36.0, 19.0, 90.5, 2.5, 5.0, 7.5, -2.0, 1.0, 1.0, 10.0, 10.0])
    small = np.array([5.0, 8.0, 16.0, 0.0, 24.0, 13.0, 86.0, -1.5, 2.0, 4.5, 2.0, -1.0, -1.0, 2.0, 0.0])
    out = {"nominal": nom, "big": big, "small": small}
    rnd = G.sample_params(np.random.default_rng(7), 2)
    out["rand7a"], out["rand7b"] = rnd[0], rnd[1]
    for k, v in out.items():
        if not G.constraint_ok(v[None])[0]:
            # pull towards nominal until valid
            for a in np.linspace(0.05, 1, 20):
                w = (1 - a) * v + a * nom
                if G.constraint_ok(w[None])[0]:
                    out[k] = w
                    break
    return out


GAA_HARMS = ((1, 1), (2, 1), (1, 2), (2, 2), (3, 2), (2, 3), (3, 3), (4, 3), (3, 4), (4, 4), (5, 4), (4, 5), (5, 5))


def check_gaa_conv(names_sel=None, harms=GAA_HARMS, ref=(7, 7), fz_extra=True):
    G = _gg()
    structs = gaa_structures()
    if names_sel:
        structs = {k: v for k, v in structs.items() if k in names_sel}
    print(f"\n[gaa] SPEC-G3 structure, NV, reference {ref}; errors in noise sigma "
          f"(max over 5 channels; lambda >= 400 nm / all)")
    res = OUT.setdefault("gaa_conv", {})
    for key, prm in structs.items():
        frac, th, names = gaa_layers(prm)
        prob = rcwa._Problem(WL, frac, th, *eps_ctx(names), G.PX, G.PY, (1, 1))
        n_pat = sum(l["kind"] == "p" for l in prob.layers)
        t0 = time.perf_counter()
        Sref, _ = spectrum(frac, th, names, ref, px=G.PX, py=G.PY)
        tref = time.perf_counter() - t0
        print(f"  {key}: params {np.round(prm, 2).tolist()}")
        print(f"    {len(th)} sub-layers -> {len(prob.layers)} after merge ({n_pat} patterned); "
              f"reference {ref} {tref:.0f} s", flush=True)
        rows = {}
        for h in harms:
            t0 = time.perf_counter()
            S, _ = spectrum(frac, th, names, h, px=G.PX, py=G.PY)
            dt = time.perf_counter() - t0
            e400, eall, ech = sig_err(S, Sref)
            rows[str(h)] = dict(err400=e400, err_all=eall, per_channel400=[round(float(v), 3) for v in ech],
                                time_s=dt)
            print(f"    {str(h):7s} N={(2*h[0]+1)*(2*h[1]+1):3d}  {e400:8.2f}  {eall:8.2f}   "
                  f"[{', '.join(f'{v:.2f}' for v in ech)}]  {dt:6.2f} s", flush=True)
        if fz_extra:
            for h in ((3, 3), (4, 4)):
                S, _ = spectrum(frac, th, names, h, factorization="laurent", px=G.PX, py=G.PY)
                e400, eall, ech = sig_err(S, Sref)
                rows["laurent " + str(h)] = dict(err400=e400, err_all=eall,
                                                 per_channel400=[round(float(v), 3) for v in ech])
                print(f"    laurent {str(h):7s}  {e400:8.2f}  {eall:8.2f}   [{', '.join(f'{v:.2f}' for v in ech)}]",
                      flush=True)
        res[key] = dict(params=prm.tolist(), ref=str(ref), ref_time_s=tref, n_sublayers=int(len(th)),
                        n_layers_merged=len(prob.layers), n_patterned=int(n_pat), rows=rows)


def check_dbpath(harms=((2, 2), (3, 2), (3, 3), (4, 3), (4, 4)), reps=2):
    """DB path of SPEC G4: gaa_voxel.optical_layers(gaa_voxel.voxelize(p)); timing (wall and process
    CPU time, single thread) with rcwa symmetry off/on, and the sym-vs-full difference."""
    G = _gg()
    from ocdvox import gaa_voxel as GV
    print(f"\n[dbpath] voxelize -> optical_layers -> RCWA (W=49, 0 + 65 deg); load avg {os.getloadavg()[0]:.1f}")
    res = OUT.setdefault("dbpath", {})
    # calibration: contact-hole demo sample, NV (2,2) - 0.62 s/sample on an idle machine (reports/optics_expert.md)
    from ocdvox import voxel as V
    fr = V.voxelize(0.5 * (V.PARAM_LO + V.PARAM_HI))
    ct = []
    for _ in range(3):
        c0 = time.process_time()
        spectra.simulate_spectrum(fr)
        ct.append(time.process_time() - c0)
    res["calib_contact_hole_cpu_s"] = min(ct)
    print(f"  calibration: contact-hole NV (2,2) sample cpu {min(ct):.2f} s (idle-machine reference 0.62 s)")
    structs = gaa_structures()
    for key in ("nominal", "big", "small"):
        frac = GV.voxelize(structs[key])
        fl, th = GV.optical_layers(frac)
        symx = bool(np.array_equal(fl, fl[:, :, ::-1]))
        symy = bool(np.array_equal(fl, fl[:, ::-1, :]))
        prob = rcwa._Problem(WL, fl, th, *eps_ctx(G.MATERIALS), G.PX, G.PY, (1, 1))
        n_pat = sum(l["kind"] == "p" for l in prob.layers)
        row = dict(n_layers=int(len(th)), n_after_merge=len(prob.layers), n_patterned=int(n_pat),
                   mirror_exact=(symx, symy))
        print(f"  {key}: {len(th)} optical layers -> {len(prob.layers)} after merge ({n_pat} patterned); "
              f"voxel map mirror-exact x={symx} y={symy}")
        for h in harms:
            out = {}
            for sym in (False, True):
                if not sym and h[0] * h[1] > 12:
                    continue
                wt, ct = [], []
                for _ in range(reps):
                    t0, c0 = time.perf_counter(), time.process_time()
                    J0, J65 = jones2(fl, th, G.MATERIALS, h, px=G.PX, py=G.PY, symmetry=sym)
                    wt.append(time.perf_counter() - t0)
                    ct.append(time.process_time() - c0)
                out["sym" if sym else "full"] = dict(wall_min=min(wt), cpu_min=min(ct),
                                                     S=spectra.jones_to_channels(J0, J65))
            line = f"    {str(h):7s}"
            for k_ in ("full", "sym"):
                if k_ in out:
                    line += f"  {k_}: wall {out[k_]['wall_min']:6.2f} s cpu {out[k_]['cpu_min']:6.2f} s"
            if "full" in out:
                d = float((np.abs(out["full"]["S"] - out["sym"]["S"]) / spectra.noise_sigma(out["full"]["S"])).max())
                line += f"  |sym-full| = {d:.1e} sigma"
                out["sym_vs_full_sigma"] = d
            print(line, flush=True)
            row[str(h)] = {k_: ({kk: vv for kk, vv in v.items() if kk != "S"} if isinstance(v, dict) else v)
                           for k_, v in out.items()}
        res[key] = row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="mat,tmm,energy,sym,dbpath")  # + gaa (slow), conv/time/cont/oned (metal proxies, reference only)
    ap.add_argument("--cases", default="A_TiN,A_W,A_mix,B_air,B_poly")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--structs", default="")
    ap.add_argument("--ref", default="7,7")
    ap.add_argument("--harms", default="", help="e.g. '1,1;2,2;3,3' (default GAA_HARMS)")
    ap.add_argument("--sym", action="store_true", help="rcwa symmetry=True for conv/gaa runs")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sec = a.sections.split(",")
    SYM["on"] = a.sym
    cases = a.cases.split(",")
    t0 = time.perf_counter()
    if "mat" in sec:
        check_materials()
    if "tmm" in sec:
        check_tmm()
    if "energy" in sec:
        check_energy()
    if "sym" in sec:
        check_symmetry()
    if "oned" in sec:
        for g in ("TiN", "W"):
            check_oned(g)
    if "cont" in sec:
        check_continuity()
    if "time" in sec:
        check_timing(cases)
    if "dbpath" in sec:
        check_dbpath()
    if "gaa" in sec:
        hh = tuple(tuple(int(v) for v in t.split(",")) for t in a.harms.split(";")) if a.harms else GAA_HARMS
        check_gaa_conv(a.structs.split(",") if a.structs else None, harms=hh,
                       ref=tuple(int(v) for v in a.ref.split(",")))
    if "conv" in sec:
        if a.quick:
            check_convergence(cases, harms=((1, 1), (2, 2), (3, 2), (3, 3)), ref=(5, 3))
        else:
            check_convergence(cases)
    print(f"\n{len(FAILS)} failures, total {time.perf_counter() - t0:.0f} s")
    for f in FAILS:
        print("  FAIL:", f)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        OUT["fails"] = FAILS
        with open(a.json, "w") as fh:
            json.dump(OUT, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
