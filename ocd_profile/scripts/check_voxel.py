"""Self-verification of ocdvox/voxel.py (SPEC sections 1-2).

Run from the project root:  .venv/bin/python scripts/check_voxel.py [--n 200] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ocdvox import voxel as V  # noqa: E402

CELL = V.PX * V.PY
VOXV = V.DXV * V.DYV * V.DZ
FAILS: list[str] = []


def check(cond, msg):
    print(("  [ok]   " if cond else "  [FAIL] ") + msg)
    if not cond:
        FAILS.append(msg)


# ----------------------------------------------------------------------------- references
def analytic_volumes(p):
    """Material volumes [nm^3] inside z in [Z_BOT, Z_TOP], from the analytic profile only."""
    t_mask, t_ox, d_rec, ell = p[0], p[1], p[2], p[12]
    top = t_ox + t_mask
    u = np.linspace(0.0, 1.0, 20001)
    d = V.oxide_diameter(p, u)
    a_ox = np.trapezoid(np.pi / 4 * ell * d**2, u) * t_ox  # hole volume in oxide
    dm, dr = V.mask_diameter(p), V.recess_diameter(p)
    a_m = np.pi / 4 * ell * dm**2 * t_mask
    a_r = np.pi / 4 * ell * dr**2 * d_rec
    return np.array([
        (V.Z_TOP - top) * CELL + a_ox + a_m + a_r,          # air
        (0.0 - V.Z_BOT) * CELL - a_r,                       # Si
        t_ox * CELL - a_ox,                                 # SiO2
        t_mask * CELL - a_m,                                # Si3N4
    ])


def slice_effective(p, nfine=2000):
    """Per-slice 'ideal' moment diameters from the analytic profile (no voxels):
    Dx_eff = 4 sqrt( int A(z) Dx(z)^2/16 dz / int A(z) dz ) over the hole part of the slice,
    i.e. what a perfect (infinitely fine lateral) moment extraction should return for a
    5 nm slice that may contain several layers. Also returns a flag 'pure' = slice lies
    entirely inside one layer (mask, oxide, or recess)."""
    ze = V.z_edges()
    t_mask, t_ox, d_rec = p[0], p[1], p[2]
    bounds = np.array([t_ox + t_mask, t_ox, 0.0, -d_rec])
    dxe, dye, pure = np.full(V.NZ, np.nan), np.full(V.NZ, np.nan), np.zeros(V.NZ, bool)
    for k in range(V.NZ):
        z = np.linspace(ze[k + 1], ze[k], nfine + 1)
        z = 0.5 * (z[1:] + z[:-1])
        dx, dy = V.diameter_profile(p, z)
        ok = np.isfinite(dx)
        if not ok.any():
            continue
        A = np.pi / 4 * dx[ok] * dy[ok]
        dxe[k] = 4 * np.sqrt(np.sum(A * dx[ok] ** 2 / 16) / A.sum())
        dye[k] = 4 * np.sqrt(np.sum(A * dy[ok] ** 2 / 16) / A.sum())
        inside_any = ~np.any((bounds > ze[k + 1]) & (bounds < ze[k]))
        pure[k] = inside_any and ok.all()
    return dxe, dye, pure


def slice_hole_area(p, nfine=2000):
    """Slice-averaged hole cross-section area [nm^2] from the analytic profile."""
    ze = V.z_edges()
    out = np.zeros(V.NZ)
    for k in range(V.NZ):
        z = np.linspace(ze[k + 1], ze[k], nfine + 1)
        z = 0.5 * (z[1:] + z[:-1])
        dx, dy = V.diameter_profile(p, z)
        out[k] = np.nansum(np.pi / 4 * dx * dy) / nfine
    return out


# ----------------------------------------------------------------------------- main checks
def basic_checks(f, tag=""):
    s = f.sum(-1)
    ok_sum = np.abs(s - 1).max() < 1e-6
    ok_rng = f.min() >= 0 and f.max() <= 1
    sym = (np.array_equal(f, f[:, ::-1]) and np.array_equal(f, f[:, :, ::-1]))
    return ok_sum, ok_rng, sym, float(np.abs(s - 1).max())


def random_study(n, seed):
    rng = np.random.default_rng(seed)
    P = V.sample_params(rng, n)
    check(P.shape == (n, V.N_PARAMS) and np.all(P >= V.PARAM_LO) and np.all(P <= V.PARAM_HI),
          f"sample_params shape {P.shape} and within bounds")
    err_c = {"Dx": [], "Dy": []}      # vs analytic at slice centre, pure slices
    err_e = {"Dx": [], "Dy": []}      # vs slice-effective, all valid slices
    err_e_mixed = {"Dx": [], "Dy": []}
    err_uni = []                      # plain uniform-voxel estimator vs centre truth, pure slices
    per_k = [[] for _ in range(V.NZ)]
    deq_err = []
    film = {"t_mask": [], "t_ox": [], "d_rec": [], "top_z": []}
    vol_rel = []
    validity_mismatch = 0
    n_border_nan = 0
    sums, syms, rngs = [], [], []
    for p in P:
        f = V.voxelize(p)
        ok_sum, ok_rng, sym, ds = basic_checks(f)
        sums.append(ds); syms.append(sym); rngs.append(ok_rng)
        vn = f.astype(np.float64).sum(axis=(0, 1, 2)) * VOXV
        va = analytic_volumes(p)
        vol_rel.append(np.abs(vn - va) / (V.NZ * V.NX * V.NY * VOXV))
        pr = V.extract_profile(f)
        pu = V.extract_profile(f, edge_model="uniform")
        dxc, dyc = V.diameter_profile(p, pr["z"])
        dxe, dye, pure = slice_effective(p)
        # expected validity: hole present, slice < 50 % above the stack top, hole volume/DZ > min_area
        ze = V.z_edges()
        above = np.clip(ze[:-1] - np.maximum(ze[1:], p[0] + p[1]), 0, V.DZ) / V.DZ
        exp_valid = np.isfinite(dxe) & (above < 0.5) & (slice_hole_area(p) > 2.0)
        validity_mismatch += int(np.sum(np.isfinite(pr["Dx"]) != exp_valid))
        n_border_nan += int(np.sum(np.isfinite(dxe) & ~exp_valid))
        m = pure & np.isfinite(pr["Dx"])
        err_c["Dx"] += list(pr["Dx"][m] - dxc[m]); err_c["Dy"] += list(pr["Dy"][m] - dyc[m])
        err_uni += list(pu["Dx"][m] - dxc[m])
        deq_err += list(pr["D_eq"][m] - np.sqrt(dxc[m] * dyc[m]))
        v = np.isfinite(pr["Dx"]) & np.isfinite(dxe)
        err_e["Dx"] += list(pr["Dx"][v] - dxe[v]); err_e["Dy"] += list(pr["Dy"][v] - dye[v])
        mm = v & ~pure
        err_e_mixed["Dx"] += list(pr["Dx"][mm] - dxe[mm]); err_e_mixed["Dy"] += list(pr["Dy"][mm] - dye[mm])
        for k in np.where(v)[0]:
            per_k[k].append(pr["Dx"][k] - (dxc[k] if pure[k] else dxe[k]))
        film["t_mask"].append(pr["t_mask"] - p[0]); film["t_ox"].append(pr["t_ox"] - p[1])
        film["d_rec"].append(pr["d_rec"] - p[2]); film["top_z"].append(pr["top_z"] - p[0] - p[1])

    out = {}
    print(f"\n== random study: n={n}, seed={seed}")
    check(max(sums) < 1e-6, f"sum-to-1: max |sum-1| = {max(sums):.2e}")
    check(all(rngs), "all fractions within [0, 1]")
    check(all(syms), "exact x- and y-mirror symmetry (all samples)")
    vr = np.array(vol_rel)
    check(vr.max() < 1e-5, "volume conservation vs analytic (rel. to grid volume): "
          f"max per material = {', '.join(f'{nm} {x:.1e}' for nm, x in zip(V.MATERIALS, vr.max(0)))}")
    out["volume_rel_err_max"] = vr.max(0).tolist()
    check(validity_mismatch == 0, f"valid-slice set equals expected set (mismatches={validity_mismatch}); "
          f"{n_border_nan} analytic hole slices NaN by design (>=50% above top, or hole volume/DZ <= 2 nm^2)")

    def st(a):
        a = np.asarray(a)
        return dict(n=int(a.size), mean=float(a.mean()), mean_abs=float(np.abs(a).mean()),
                    rms=float(np.sqrt((a**2).mean())), max_abs=float(np.abs(a).max()))

    for key, d in (("pure slices vs analytic D(z_c)", err_c), ("all valid slices vs slice-effective", err_e),
                   ("interface (mixed) slices vs slice-effective", err_e_mixed)):
        print(f"  {key}:")
        for c in ("Dx", "Dy"):
            s = st(d[c]); out[f"{key}|{c}"] = s
            print(f"    {c}: n={s['n']:5d} mean={s['mean']:+.4f} mean|e|={s['mean_abs']:.4f} "
                  f"rms={s['rms']:.4f} max|e|={s['max_abs']:.4f} nm")
    s = st(err_uni); out["uniform_estimator_pure|Dx"] = s
    print(f"  (reference) plain uniform-voxel moment estimator, pure slices Dx: mean={s['mean']:+.3f} "
          f"max|e|={s['max_abs']:.3f} nm")
    s = st(deq_err); out["D_eq_pure"] = s
    print(f"  D_eq vs sqrt(Dx*Dy) pure slices: mean={s['mean']:+.2e} max|e|={s['max_abs']:.2e} nm")
    check(out["pure slices vs analytic D(z_c)|Dx"]["max_abs"] < 0.5, "pure-slice Dx max error < 0.5 nm")
    check(out["pure slices vs analytic D(z_c)|Dy"]["max_abs"] < 0.5, "pure-slice Dy max error < 0.5 nm")
    print("  films (extracted - true):")
    for k, a in film.items():
        s = st(a); out[f"film|{k}"] = s
        print(f"    {k:7s}: mean={s['mean']:+.2e} max|e|={s['max_abs']:.2e} nm")
        check(s["max_abs"] < 1e-3, f"{k} recovered to < 1e-3 nm")
    print("  per-slice Dx error (pure: vs D(z_c); mixed: vs slice-effective):")
    print("     k   z_c    n   mean|e|   max|e|")
    rows = []
    for k in range(V.NZ):
        if per_k[k]:
            a = np.abs(per_k[k])
            rows.append([k, float(V.z_centers()[k]), len(a), float(a.mean()), float(a.max())])
            print(f"    {k:2d} {V.z_centers()[k]:6.1f} {len(a):4d}  {a.mean():.4f}  {a.max():.4f}")
    out["per_k"] = rows
    return out


def edge_cases():
    print("\n== edge cases")
    base = 0.5 * (V.PARAM_LO + V.PARAM_HI)
    base[[5, 8, 9, 10]] = 0.0
    cases = {}
    p = base.copy(); p[2] = 0.0; cases["d_rec=0"] = p
    p = base.copy(); p[2] = 8.0; cases["d_rec=8"] = p
    p = base.copy(); p[2] = 0.03; cases["d_rec=0.03 (sub-voxel)"] = p
    p = base.copy(); p[[5, 6, 7]] = [12.0, 0.15, 0.12]; p[3] = 80; cases["bow max, sharp, near top, cd_top=80"] = p
    p = base.copy(); p[[5, 6, 7]] = [12.0, 0.6, 0.30]; cases["bow max, wide, deep"] = p
    p = base.copy(); p[12] = 0.88; cases["ell=0.88"] = p
    p = base.copy(); p[12] = 1.12; p[3] = 80; p[5] = 12; p[8:11] = 2.5; cases["ell=1.12 + max diameter"] = p
    p = base.copy(); p[3] = 45; p[4] = 0.45; p[8:11] = [2.5, 2.5, -2.5]; cases["min diameter (taper 0.45)"] = p
    p = base.copy(); p[3] = 130.0; cases["cd clip high (cd_top=130, out of range)"] = p
    p = base.copy(); p[3] = 10.0; p[4] = 0.3; p[11] = -8; cases["cd clip low (cd_top=10, taper .3)"] = p
    p = base.copy(); p[0], p[1] = 35.0, 140.0; cases["thickest stack (top=175)"] = p
    p = base.copy(); p[0], p[1] = 15.0, 80.0; cases["thinnest stack (top=95)"] = p
    p = V.PARAM_LO.copy(); cases["all PARAM_LO"] = p
    p = V.PARAM_HI.copy(); cases["all PARAM_HI"] = p
    res = {}
    for name, p in cases.items():
        f = V.voxelize(p)
        ok_sum, ok_rng, sym, ds = basic_checks(f)
        pr = V.extract_profile(f)
        dxc, dyc = V.diameter_profile(p, pr["z"])
        dxe, dye, pure = slice_effective(p)
        m = pure & np.isfinite(pr["Dx"])
        e = np.abs(pr["Dx"][m] - dxc[m]).max() if m.any() else np.nan
        ey = np.abs(pr["Dy"][m] - dyc[m]).max() if m.any() else np.nan
        va = analytic_volumes(p)
        vn = f.astype(np.float64).sum(axis=(0, 1, 2)) * VOXV
        vre = float((np.abs(vn - va) / (V.NZ * V.NX * V.NY * VOXV)).max())
        dmin, dmax = np.nanmin(dxc), np.nanmax(np.r_[dxc, dyc])
        line = (f"  {name:42s} sum={ok_sum} sym={sym} vol={vre:.0e} "
                f"pure max|eDx|={e:.3f} |eDy|={ey:.3f}  d_rec {pr['d_rec']:.3f}/{p[2]:.3f} "
                f"t_ox {pr['t_ox']:.3f}/{p[1]:.3f}  D-range [{dmin:.1f},{dmax:.1f}]")
        print(line)
        res[name] = dict(max_err_Dx=float(e), max_err_Dy=float(ey), vol_rel=vre, d_rec=pr["d_rec"],
                         nan_slices=int(np.sum(~np.isfinite(pr["Dx"]))))
        good = ok_sum and ok_rng and sym and vre < 1e-5 and abs(pr["d_rec"] - p[2]) < 1e-3
        if name.startswith("cd clip high"):
            good &= np.isclose(np.nanmax(dxc), V.D_MAX)
        if name.startswith("cd clip low"):
            good &= np.isclose(np.nanmin(dxc), V.D_MIN)
        if name == "d_rec=0":
            good &= bool(np.all(~np.isfinite(pr["Dx"][-2:])))
        check(good, f"edge case '{name}'")
    return res


def smoothness():
    """frac must be a continuous function of the parameters (no sub-sampling staircase)."""
    print("\n== smoothness (finite differences of frac)")
    rng = np.random.default_rng(7)
    p0 = V.sample_params(rng)
    out = {}
    for j, name in enumerate(V.PARAM_NAMES):
        hs = [1e-1, 1e-2, 1e-3]
        dif = []
        for h in hs:
            p1 = p0.copy(); p1[j] += h * (V.PARAM_HI[j] - V.PARAM_LO[j]) / 10
            dif.append(np.abs(V.voxelize(p1).astype(np.float64) - V.voxelize(p0)).sum())
        ratio = dif[1] / dif[0] if dif[0] > 0 else np.nan, dif[2] / dif[1] if dif[1] > 0 else np.nan
        out[name] = [float(x) for x in dif]
        print(f"  {name:8s} L1|dfrac| for steps 1e-1,1e-2,1e-3 (x range/10): "
              f"{dif[0]:.3e} {dif[1]:.3e} {dif[2]:.3e}  ratios {ratio[0]:.3f} {ratio[1]:.3f}")
    # ratio ~0.1 => linear (smooth) response; staircase would give 0 or 1
    bad = [n for n, d in out.items() if d[0] > 0 and not (0.03 < d[1] / d[0] < 0.3 and 0.03 < d[2] / max(d[1], 1e-30) < 0.3)]
    check(not bad, f"frac changes linearly with every parameter step (non-linear: {bad})")
    return out


def misc_api():
    print("\n== misc API")
    rng = np.random.default_rng(3)
    pa, pb = V.sample_params(rng, 2)
    fa, fb = V.voxelize(pa), V.voxelize(pb)
    ia = V.iou(fa, fa)
    check(all(abs(v - 1) < 1e-12 for v in ia.values()), f"iou(a,a)=1: {ia}")
    ib = V.iou(fa, fb)
    print(f"  iou(a,b) = {{{', '.join(f'{k}: {v:.3f}' for k, v in ib.items())}}}")
    check(all(0 <= v <= 1 for v in ib.values()) and set(ib) == set(V.MATERIALS) | {"mean"}, "iou keys / range")
    ze, zc = V.z_edges(), V.z_centers()
    check(ze.shape == (V.NZ + 1,) and ze[0] == 190 and ze[-1] == -10 and np.all(np.diff(ze) < 0), "z_edges")
    check(zc.shape == (V.NZ,) and zc[0] == 187.5 and zc[-1] == -7.5, "z_centers")
    for ax in ("x", "y"):
        cs = V.cross_section(fa, ax)
        check(cs["labels"].shape == (V.NZ, 32) and cs["labels"].dtype == np.int8 and cs["frac"].shape == (V.NZ, 32, 4),
              f"cross_section axis={ax} shapes")
        check(np.array_equal(cs["labels"], cs["labels"][:, ::-1]), f"cross_section axis={ax} symmetric")
    cs1 = V.cross_section(fa, "x", 3)
    check(cs1["frac"].shape == (V.NZ, 32, 4), "cross_section with explicit index")
    pr_b = V.extract_profile(np.stack([fa, fb]))
    pr_a = V.extract_profile(fa)
    check(np.allclose(pr_b["Dx"][0], pr_a["Dx"], equal_nan=True) and np.isclose(pr_b["t_ox"][0], pr_a["t_ox"]),
          "extract_profile batch == single")
    # uint8 storage round trip (database stores frac*255)
    q = np.round(fa * 255).astype(np.uint8).astype(np.float32) / 255
    pq = V.extract_profile(q)
    dxc, _ = V.diameter_profile(pa, pq["z"])
    _, _, pure = slice_effective(pa)
    m = pure & np.isfinite(pq["Dx"])
    e = float(np.abs(pq["Dx"][m] - dxc[m]).max())
    print(f"  uint8-quantized frac: pure-slice max|eDx| = {e:.3f} nm, t_ox err {pq['t_ox'] - pa[1]:+.3f}, "
          f"d_rec err {pq['d_rec'] - pa[2]:+.3f}")
    return dict(uint8_max_err_Dx=e)


def timing():
    print("\n== timing")
    rng = np.random.default_rng(11)
    P = V.sample_params(rng, 100)
    V.voxelize(P[0])
    t = time.perf_counter()
    for p in P:
        V.voxelize(p)
    tv = (time.perf_counter() - t) / len(P)
    fs = [V.voxelize(p) for p in P[:50]]
    t = time.perf_counter()
    for f in fs:
        V.extract_profile(f)
    te = (time.perf_counter() - t) / len(fs)
    check(tv <= 0.2, f"voxelize {tv * 1e3:.2f} ms / structure (limit 200 ms)")
    print(f"  extract_profile {te * 1e3:.2f} ms / structure")
    return dict(voxelize_ms=tv * 1e3, extract_ms=te * 1e3)



# ============================================================================ optical layers (F2)
def _optics_ctx(wl):
    from ocdvox import materials
    em = materials.eps_table(wl, V.MATERIALS)
    return em, np.ones(len(wl), np.complex128), materials.eps("Si", wl)


def exact_layered(p, step=0.5):
    """Reference stack of the analytic structure WITHOUT vertical material mixing.

    Breakpoints = the 5 nm slice edges + the true interfaces (stack top, t_ox, z=0, -d_rec).
    Each segment has a single host material; its hole fraction is the exact elliptical area per
    voxel (same lateral model as voxelize), averaged over <= `step` nm sub-steps inside oxide
    segments (taper/bow). Returns frac_layers (L, NY, NX, 4), thick (L,)."""
    t_mask, t_ox, d_rec, ell = p[0], p[1], p[2], p[12]
    top = t_ox + t_mask
    bps = np.unique(np.r_[V.z_edges(), [top, t_ox, 0.0, -d_rec]])
    bps = bps[(bps >= V.Z_BOT) & (bps <= V.Z_TOP)][::-1]
    lays, th = [], []
    for zt, zb in zip(bps[:-1], bps[1:]):
        if zt - zb < 1e-12:
            continue
        zm = 0.5 * (zt + zb)
        if zm > top:
            host, dx = V.AIR, None
        elif zm > t_ox:
            host, dx = V.SIN, np.array([V.mask_diameter(p)])
        elif zm > 0:
            host = V.SIO2
            n = max(1, int(np.ceil((zt - zb) / step - 1e-9)))
            zs = zb + (np.arange(n) + 0.5) * (zt - zb) / n
            dx = V.oxide_diameter(p, (t_ox - zs) / t_ox)
        elif zm > -d_rec:
            host, dx = V.SI, np.array([V.recess_diameter(p)])
        else:
            host, dx = V.SI, None
        fr = np.zeros((V.NY, V.NX, 4))
        if dx is None:
            fr[..., host] = 1.0
        else:
            hq = V._hole_fraction_quadrant(dx / 2, ell * dx / 2).mean(0)
            hf = V._mirror_quadrant(hq[..., None])[..., 0]
            fr[..., V.AIR] = hf
            fr[..., host] += 1.0 - hf
        lays.append(fr); th.append(zt - zb)
    return np.array(lays), np.array(th)


def film_only(frac):
    """Unpatterned version of a voxel structure: every column = the corner column."""
    cf = frac[:, V._CORNERS[0], V._CORNERS[1], :].mean(1)
    return np.broadcast_to(cf[:, None, None, :], frac.shape).astype(np.float64)


def spectrum(fl, th, wl, ctx, fac="nv", harmonics=(2, 2)):
    from ocdvox import rcwa, spectra
    J = rcwa.reflect_zero_order_multi(wl, fl, th, *ctx, V.PX, V.PY, angles=((0.0, 0.0), (65.0, 0.0)),
                                      harmonics=harmonics, factorization=fac)
    return spectra.jones_to_channels(J[0], J[1])


def sigma_of(spec):
    try:
        from ocdvox.spectra import noise_sigma
        return noise_sigma(spec)
    except Exception:  # pragma: no cover - fallback per task spec
        s = np.empty_like(spec)
        s[:2] = 2e-3 * np.abs(spec[:2]) + 5e-4
        s[2:] = 2e-3
        return s


def _models(p_or_frac, wl, ctx, fac="nv"):
    """Spectra of: voxel slices (linear mixing, old), optical_layers spec / material modes."""
    f = V.voxelize(p_or_frac).astype(np.float64) if np.ndim(p_or_frac) == 1 else p_or_frac
    out = {"linear": spectrum(f, np.full(V.NZ, V.DZ), wl, ctx, fac)}
    for mode in ("spec", "material"):
        L, t = V.optical_layers(f, mode=mode)
        out["ol_" + mode] = spectrum(L, t, wl, ctx, fac)
    return out


def optics_checks(n_random=8, seed=99, fac="nv"):
    from ocdvox import materials, tmm
    print(f"\n== optical_layers (F2): factorization={fac}, harmonics (2,2)")
    wl = np.linspace(250.0, 850.0, 49)
    ctx = _optics_ctx(wl)
    res = {}

    # ---- (0) API: shape, total thickness, continuity of thickness, timing, volume residual
    rng = np.random.default_rng(seed)
    P = V.sample_params(rng, 50)
    tt, resid_s, resid_m, maxv_s, maxv_m = [], [], [], [], []
    for p in P:
        f = V.voxelize(p)
        t0 = time.perf_counter()
        L, th, inf = V.optical_layers(f, return_info=True)
        tt.append(time.perf_counter() - t0)
        _, _, infm = V.optical_layers(f, mode="material", return_info=True)
        resid_s.append(np.abs(inf["vol_residual"]).max()); maxv_s.append(inf["vol_residual_voxel_max"].max())
        resid_m.append(np.abs(infm["vol_residual"]).max()); maxv_m.append(infm["vol_residual_voxel_max"].max())
        check(abs(th.sum() - V.NZ * V.DZ) < 1e-9 and L.shape[1:] == (V.NY, V.NX, 4) and np.all(th > 0)
              and np.abs(L.sum(-1) - 1).max() < 1e-9, "optical_layers shapes / total thickness / sum=1") \
            if p is P[0] else None
    check(np.median(tt) < 5e-3, f"optical_layers time median {np.median(tt)*1e3:.2f} ms (max {max(tt)*1e3:.2f})")
    print(f"  volume residual (layers - voxels), |mean over cell|/(NZ*DZ): spec max {max(resid_s):.2e}, "
          f"material max {max(resid_m):.2e}")
    print(f"  worst single voxel column residual (in voxel volumes): spec {max(maxv_s):.3f}, "
          f"material {max(maxv_m):.2e}")
    res["timing_ms"] = float(np.median(tt) * 1e3)
    res["vol_residual"] = dict(spec=float(max(resid_s)), material=float(max(resid_m)),
                               spec_voxel_max=float(max(maxv_s)), material_voxel_max=float(max(maxv_m)))
    # thickness continuity across a slice boundary (t_ox 99.99 -> 100.01)
    p = P_ALIGNED.copy(); ths = []
    for x in np.linspace(99.9, 100.1, 21):
        p[1] = x
        L, th = V.optical_layers(V.voxelize(p))
        zb = V.Z_TOP - np.cumsum(th)
        ths.append(zb)
    j = [np.min(np.abs(z - x)) for z, x in zip(ths, np.linspace(99.9, 100.1, 21))]
    check(max(j) < 1e-5, f"t_ox interface reproduced exactly while crossing a slice edge (max dev {max(j):.1e} nm)")

    # ---- (a) unpatterned films: optical_layers -> exact TMM stack
    print("  (a) unpatterned films vs TMM")
    nk = materials.nk_table(wl, V.MATERIALS) if hasattr(materials, "nk_table") else np.sqrt(ctx[0])
    film_cases = {"R11: SiN 22.5 / SiO2 100": np.r_[22.5, 100.0, P_ALIGNED[2:]]}
    for i, p in enumerate(V.sample_params(np.random.default_rng(seed + 1), 3)):
        film_cases[f"random film {i}"] = p
    res["films"] = {}
    for name, p in film_cases.items():
        f = film_only(V.voxelize(p))
        L, th = V.optical_layers(f)
        n_exact = np.stack([nk[:, V.SIN], nk[:, V.SIO2]], 1)
        d_exact = np.array([p[0], p[1]])
        n_sub = nk[:, V.SI]
        # recess has no effect on a film-only stack (corner column is Si below 0)
        ref = {}
        for th_deg in (0.0, 65.0):
            ref[th_deg] = tmm.tmm_r(wl, n_exact, d_exact, np.ones(len(wl)), n_sub, th_deg)
        S_ref = np.stack([np.abs(ref[0.0][1]) ** 2, np.abs(ref[0.0][0]) ** 2,
                          *_ncs(ref[65.0][0], ref[65.0][1])])
        sig = sigma_of(S_ref)
        out = {}
        for lab, (LL, tt_) in {"linear": (f, np.full(V.NZ, V.DZ)), "optical_layers": (L, th)}.items():
            neps = np.sqrt(np.einsum("lm,wm->wl", LL[:, 0, 0, :], ctx[0]))
            r = {a: tmm.tmm_r(wl, neps, tt_, np.ones(len(wl)), n_sub, a) for a in (0.0, 65.0)}
            S = np.stack([np.abs(r[0.0][1]) ** 2, np.abs(r[0.0][0]) ** 2, *_ncs(r[65.0][0], r[65.0][1])])
            out[lab] = (np.abs(S - S_ref) / sig).max(1)
        Sr = spectrum(L, th, wl, ctx, fac)
        out["rcwa(optical_layers)"] = (np.abs(Sr - S_ref) / sig).max(1)
        res["films"][name] = {k: v.tolist() for k, v in out.items()}
        print(f"    {name:26s} max|dS|/sigma per channel  linear {np.round(out['linear'], 2)}  "
              f"optical_layers(TMM) {np.array2string(out['optical_layers'], precision=1, floatmode='maxprec')}  "
              f"RCWA {np.array2string(out['rcwa(optical_layers)'], precision=1)}")
        check(out["optical_layers"].max() < 1e-3 and out["rcwa(optical_layers)"].max() < 1e-3,
              f"film '{name}': optical_layers exact vs TMM (< 1e-3 sigma; residual = float32 frac round-off)")

    # ---- (b,c) patterned: linear / optical_layers(spec) / optical_layers(material) vs exact layered
    print("  (b,c) patterned structures vs exact-layered reference (max|dS|/sigma over W, per channel)")
    cases = {"P_ALIGNED (interfaces on slice edges)": P_ALIGNED.copy()}
    p = P_ALIGNED.copy(); p[1] = 97.5; cases["R10: P_ALIGNED, t_ox=97.5"] = p
    p = P_ALIGNED.copy(); p[0], p[1] = 22.5, 100.0; cases["R11-like: t_mask 22.5, t_ox 100 (patterned)"] = p
    p = P_ALIGNED.copy(); p[0], p[1], p[2] = 22.5, 97.5, 2.5; cases["all interfaces mid-slice"] = p
    for i, p in enumerate(V.sample_params(np.random.default_rng(seed + 2), n_random)):
        cases[f"random {i}"] = p
    rows = {}
    for name, p in cases.items():
        fl, th = exact_layered(p)
        S_ref = spectrum(fl, th, wl, ctx, fac)
        sig = sigma_of(S_ref)
        ms = _models(p, wl, ctx, fac)
        e = {k: (np.abs(v - S_ref) / sig).max(1) for k, v in ms.items()}
        rows[name] = {k: v.tolist() for k, v in e.items()}
        print(f"    {name:44s} linear {e['linear'].max():7.2f}  spec {e['ol_spec'].max():6.2f}  "
              f"material {e['ol_material'].max():6.2f}   | per ch spec {np.round(e['ol_spec'], 2)}")
    res["patterned"] = rows
    agg = {k: np.array([max(v[k]) for v in rows.values()]) for k in ("linear", "ol_spec", "ol_material")}
    for k, a in agg.items():
        print(f"    {k:12s}: worst-channel max over W, median over cases {np.median(a):.2f} sigma, max {a.max():.2f} sigma")
    res["patterned_summary"] = {k: dict(median=float(np.median(a)), max=float(a.max())) for k, a in agg.items()}
    check(np.median(agg["ol_spec"]) < np.median(agg["linear"]) / 10,
          "optical_layers(spec) reduces the median error >= 10x")
    check(agg["ol_material"].max() < 0.05, "optical_layers(material) matches the exact-layered stack (< 0.05 sigma)")
    if agg["ol_spec"].max() > 2.0:
        print(f"  [note] spec mode worst case {agg['ol_spec'].max():.1f} sigma: mask/oxide diameter step inside a "
              "slice (single air-based h mixes SiN and SiO2 sub-layers) - see report")

    # ---- (d) smoothness vs t_ox across slice boundaries
    print("  (d) t_ox sweep 95..105 nm (0.25 nm), wl 450/600 nm: noise-normalised |dS/dt_ox| max/min")
    wl2 = np.array([450.0, 600.0]); ctx2 = _optics_ctx(wl2)
    xs = np.arange(95.0, 105.0 + 1e-9, 0.25)
    Ss = {"linear": [], "ol_spec": [], "ol_material": [], "exact": []}
    for x in xs:
        p = P_ALIGNED.copy(); p[1] = x
        ms = _models(p, wl2, ctx2, fac)
        for k in ms:
            Ss[k].append(ms[k])
        fl, th = exact_layered(p)
        Ss["exact"].append(spectrum(fl, th, wl2, ctx2, fac))
    res["sweep"] = {}
    sig = sigma_of(np.array(Ss["exact"][len(xs) // 2]))
    for k, v in Ss.items():
        v = np.array(v)  # (n, 5, 2)
        g = np.linalg.norm((np.diff(v, axis=0) / 0.25 / sig).reshape(len(xs) - 1, -1), axis=1)
        d2 = np.abs(np.diff(v, 2, axis=0) / sig).max()
        res["sweep"][k] = dict(ratio=float(g.max() / g.min()), max_second_diff_sigma=float(d2))
        print(f"    {k:12s} |dS/dt| max/min = {g.max() / g.min():6.2f}   max |2nd diff| = {d2:.3f} sigma")
    check(res["sweep"]["ol_spec"]["ratio"] < 1.5 * res["sweep"]["exact"]["ratio"],
          "optical_layers t_ox sensitivity smooth (ratio close to exact)")
    return res


def _ncs(rs, rp):
    rho = rp / rs
    a = np.abs(rho) ** 2
    return (1 - a) / (1 + a), 2 * rho.real / (1 + a), 2 * rho.imag / (1 + a)


P_ALIGNED = np.array([25.0, 100.0, 5.0, 62.0, 0.75, 6.0, 0.35, 0.20, 0.5, -0.3, 0.2, 1.0, 1.08])


def validation_checks():
    print("\n== input validation (F3)")
    base = P_ALIGNED.copy()
    bad = {"d_rec=-2": (2, -2.0), "t_mask=-3": (0, -3.0), "t_mask=0": (0, 0.0), "t_ox=0": (1, 0.0),
           "t_ox=180 (top>190)": (1, 180.0), "d_rec=12 (below grid)": (2, 12.0), "ell=0": (12, 0.0),
           "nan": (3, np.nan)}
    ok = True
    for name, (i, v) in bad.items():
        p = base.copy(); p[i] = v
        try:
            V.voxelize(p)
            ok = False
            print(f"  [FAIL] {name} accepted")
        except ValueError as e:
            print(f"    {name:24s} -> ValueError: {str(e)[:70]}")
    p = base.copy(); p[0], p[1] = 50.0, 140.0  # top = 190 exactly is allowed
    try:
        V.voxelize(p)
    except ValueError:
        ok = False
    check(ok, "voxelize rejects impossible parameters, accepts top == Z_TOP")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-optics", action="store_true", help="skip the RCWA-based optical_layers checks")
    ap.add_argument("--only-optics", action="store_true")
    a = ap.parse_args()
    res = {}
    if not a.only_optics:
        res.update(random=random_study(a.n, a.seed), edge=edge_cases(), smooth=smoothness(), misc=misc_api(),
                   timing=timing())
    validation_checks()
    if not a.no_optics:
        res["optics"] = optics_checks()
    print(f"\n== {len(FAILS)} failure(s)" + (": " + "; ".join(FAILS) if FAILS else ""))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1, default=float)
    sys.exit(1 if FAILS else 0)
