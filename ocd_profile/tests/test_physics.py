"""Independent physics verification of the Voxel-OCD modules (ocd-physics-verifier, rounds 1-2).

Run from the project root:
    .venv/bin/python -m pytest tests/test_physics.py -q            # all (~1-3 min, single thread)
    .venv/bin/python -m pytest tests/test_physics.py -q -m "not rcwa"   # no RCWA calls (seconds)

Principles
  * reference values are computed here with independent formulas (own Fresnel / Abeles
    characteristic matrix / own analytic hole profile / literature tables), never with the
    authors' helper functions;
  * RCWA runs are small (few wavelengths, harmonics (2,2) unless stated), single process;
  * a failing test = a defect listed in reports/verification_round{1,2}.md;
  * round 2 (SPEC v1.3/v1.4): R9-R12, D1-D3 test the PRODUCTION path spectra.simulate_spectrum
    (= voxel.optical_layers + rcwa); the old per-slice path is kept only as an informational WARN
    (test_R10L_legacy_per_slice_info); section 8 re-checks the ML / OCD results in results/*.json.
    `warnings.warn(VerifierWarning)` = WARN item (test passes, shown in the pytest summary).
"""
from __future__ import annotations

import os
import sys
import warnings

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ocdvox import materials as M  # noqa: E402
from ocdvox import rcwa, recipe, spectra, tmm  # noqa: E402
from ocdvox import voxel as V  # noqa: E402


class VerifierWarning(UserWarning):
    """WARN-level finding (not a hard failure)."""


def warn(msg):
    warnings.warn(msg, VerifierWarning, stacklevel=2)


rcwa_mark = pytest.mark.rcwa

# a representative in-range structure with non-zero free-form terms and ellipticity; its film
# interfaces (top 128.0, t_ox 103.7, -d_rec -3.1) are deliberately NOT on the 5 nm slice grid
P_REF = np.array([24.3, 103.7, 3.1, 58.0, 0.70, 5.0, 0.40, 0.20, 0.8, -0.5, 0.3, 2.0, 1.06])
# same but with every film interface on a slice edge (t_ox 100, top 125, d_rec 5)
P_ALIGNED = np.array([25.0, 100.0, 5.0, 62.0, 0.75, 6.0, 0.35, 0.20, 0.5, -0.3, 0.2, 1.0, 1.08])


# =============================================================================================
# independent reference implementations
# =============================================================================================
def ref_diameter(p, z):
    """SPEC section 1 profile, written independently of voxel.py. Returns (Dx, Dy), NaN outside."""
    t_mask, t_ox, d_rec, cd, tr, ba, bp, bw, a2, a3, a4, mdcd, ell = p
    z = np.asarray(z, float)

    def dox(u):
        x = 2 * u - 1
        leg = a2 * (3 * x ** 2 - 1) / 2 + a3 * (5 * x ** 3 - 3 * x) / 2 + a4 * (35 * x ** 4 - 30 * x ** 2 + 3) / 8
        return np.clip(cd + (cd * tr - cd) * u + ba * np.exp(-0.5 * ((u - bp) / bw) ** 2) + leg, 8, 108)

    u = np.clip((t_ox - z) / t_ox, 0, 1)
    out = np.full(z.shape, np.nan)
    out = np.where((z >= 0) & (z <= t_ox), dox(u), out)
    out = np.where((z > t_ox) & (z <= t_ox + t_mask), np.clip(cd + mdcd, 8, 108), out)
    out = np.where((z < 0) & (z >= -d_rec), dox(np.ones_like(z)), out)
    return out, ell * out


def ref_volumes(p, n=100001):
    """Analytic material volumes [nm^3] inside the voxel box z in [-10, 190]."""
    t_mask, t_ox, d_rec = p[0], p[1], p[2]
    A = V.PX * V.PY

    def hole(z0, z1):
        if z1 <= z0:
            return 0.0
        e = np.linspace(z0, z1, n)
        zm = 0.5 * (e[1:] + e[:-1])
        dx, dy = ref_diameter(p, zm)
        return float(np.nansum(np.pi / 4 * dx * dy) * (z1 - z0) / (n - 1))

    h_ox, h_m, h_r = hole(0, t_ox), hole(t_ox, t_ox + t_mask), hole(-d_rec, 0)
    top = t_ox + t_mask
    return np.array([(V.Z_TOP - top) * A + h_ox + h_m + h_r,   # air
                     (0 - V.Z_BOT) * A - h_r,                   # Si
                     t_ox * A - h_ox,                           # SiO2
                     t_mask * A - h_m])                         # Si3N4


def fresnel(n1, n2, th_deg):
    """Own single-interface Fresnel coefficients (Fujiwara convention, exp(-iwt), Im(n cos)>=0)."""
    s = n1 * np.sin(np.deg2rad(th_deg))
    q1 = n1 * np.cos(np.deg2rad(th_deg))
    q2 = np.sqrt(n2 ** 2 - s ** 2 + 0j)
    q2 = np.where(q2.imag < 0, -q2, q2)
    c1, c2 = q1 / n1, q2 / n2
    rs = (q1 - q2) / (q1 + q2)
    rp = (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2)
    return rs, rp


def abeles(wl, n_layers, d, n0, nsub, th_deg):
    """Own characteristic-matrix (Abeles) reflection; returns Fujiwara (r_s, r_p)."""
    wl = np.atleast_1d(np.asarray(wl, float))
    s0 = n0 * np.sin(np.deg2rad(th_deg))

    def cos_(n):
        q = np.sqrt(n ** 2 - s0 ** 2 + 0j)
        q = np.where(q.imag < 0, -q, q)
        return q / n

    out = {}
    for pol in "sp":
        r = []
        for iw, w in enumerate(wl):
            Mt = np.eye(2, dtype=complex)
            for n, dd in zip(n_layers[iw], d):
                c = cos_(n)
                eta = n * c if pol == "s" else n / c
                dl = 2 * np.pi / w * n * c * dd
                Mt = Mt @ np.array([[np.cos(dl), -1j * np.sin(dl) / eta], [-1j * eta * np.sin(dl), np.cos(dl)]])
            c0, cs = cos_(n0), cos_(nsub[iw])
            e0 = n0 * c0 if pol == "s" else n0 / c0
            es = nsub[iw] * cs if pol == "s" else nsub[iw] / cs
            B, C = Mt @ np.array([1, es])
            rr = (e0 * B - C) / (e0 * B + C)
            r.append(rr if pol == "s" else -rr)   # admittance r_p -> Fujiwara E-field r_p
        out[pol] = np.array(r)
    return out["s"], out["p"]


def exact_interface_layers(p, nsub=10):
    """RCWA layer stack of the SAME structure without vertical material mixing: breakpoints are the
    5 nm slice edges plus the true film interfaces; every sub-layer has one host material and the
    exact-area elliptical hole (averaged over 0.5 nm steps in the oxide)."""
    p = np.asarray(p, float)
    t_mask, t_ox, d_rec, ell = p[0], p[1], p[2], p[12]
    top = t_ox + t_mask
    br = set(V.z_edges().tolist()) | {top, t_ox, 0.0} | ({-d_rec} if d_rec > 0 else set())
    br = np.array(sorted(b for b in br if V.Z_BOT <= b <= V.Z_TOP))[::-1]
    fr, th = [], []
    for zt, zb in zip(br[:-1], br[1:]):
        d = zt - zb
        if d < 1e-9:
            continue
        zm = 0.5 * (zt + zb)
        q = np.zeros((V.NY // 2, V.NX // 2, 4))
        if zm > top:
            q[..., 0] = 1
        elif zm < -d_rec or (d_rec <= 0 and zm < 0):
            q[..., 1] = 1
        else:
            if zm > t_ox:
                host, D = 3, np.full(nsub, V.mask_diameter(p))
            elif zm > 0:
                zz = zb + (np.arange(nsub) + 0.5) * d / nsub
                host, D = 2, V.oxide_diameter(p, np.clip((t_ox - zz) / t_ox, 0, 1))
            else:
                host, D = 1, np.full(nsub, V.recess_diameter(p))
            H = V._hole_fraction_quadrant(0.5 * D, 0.5 * ell * D).mean(0)
            q[..., 0], q[..., host] = H, 1 - H
        fr.append(V._mirror_quadrant(q))
        th.append(d)
    return np.array(fr), np.array(th)


def eps_tab(wl):
    return M.eps_table(np.asarray(wl, float))


def sim_frac(frac, wl, fac="nv", harmonics=(2, 2), thick=None):
    """(5, W) channels of an arbitrary layer stack (default: voxel slices of DZ)."""
    wl = np.asarray(wl, float)
    E = eps_tab(wl)
    th = np.full(frac.shape[0], V.DZ) if thick is None else thick
    J = rcwa.reflect_zero_order_multi(wl, frac, th, E, 1.0, E[:, 1], V.PX, V.PY,
                                      angles=((0.0, 0.0), (65.0, 0.0)), harmonics=harmonics, factorization=fac)
    return spectra.jones_to_channels(J[0], J[1])


def sim_p(p, wl, fac="nv", harmonics=(2, 2)):
    """LEGACY per-slice path (one linearly eps-mixed 5 nm layer per slice) - round 1 only."""
    return sim_frac(V.voxelize(np.asarray(p, float)).astype(float), wl, fac, harmonics)


def sim_prod(frac, wl, fac="nv", harmonics=(2, 2)):
    """PRODUCTION path (SPEC v1.3/v1.4): spectra.simulate_jones -> voxel.optical_layers -> rcwa."""
    J0, J65 = spectra.simulate_jones(frac, harmonics=harmonics, wl=np.asarray(wl, float), factorization=fac)
    return spectra.jones_to_channels(J0, J65)


def sim_pp(p, wl, fac="nv", harmonics=(2, 2)):
    return sim_prod(V.voxelize(np.asarray(p, float)), wl, fac, harmonics)


def film_frac(layers):
    """Unpatterned voxel grid for a film stack [(material, thickness), ...] on Si (z=0 at the Si top),
    exact slice-overlap fractions in float64 (no lateral pattern)."""
    ze = V.z_edges()
    f = np.zeros((V.NZ, V.NY, V.NX, 4))
    lo_hi, z = [], sum(t for _, t in layers)
    top = z
    for m, t in layers:
        lo_hi.append((m, z - t, z))
        z -= t
    lo_hi.append((1, -1e9, 0.0))
    for k in range(V.NZ):
        hi, lo = ze[k], ze[k + 1]
        for m, a, b in lo_hi:
            f[k, :, :, m] += max(0.0, min(hi, b) - max(lo, a)) / V.DZ
        f[k, :, :, 0] += max(0.0, hi - max(lo, top)) / V.DZ
    return f


# =============================================================================================
# 1. voxel
# =============================================================================================
@pytest.fixture(scope="module")
def rand_params():
    P = V.sample_params(np.random.default_rng(20261211), 24)
    edge = np.array([V.PARAM_LO, V.PARAM_HI, P_REF, P_ALIGNED])
    return np.concatenate([P, edge])


def test_V1_fraction_sum_and_range(rand_params):
    for p in rand_params:
        f = V.voxelize(p)
        assert f.shape == (V.NZ, V.NY, V.NX, 4) and f.dtype == np.float32
        assert np.abs(f.sum(-1) - 1).max() < 1e-6
        assert f.min() >= 0 and f.max() <= 1


def test_V2_volume_conservation(rand_params):
    dv = V.DXV * V.DYV * V.DZ
    box = V.PX * V.PY * (V.Z_TOP - V.Z_BOT)
    worst = 0.0
    for p in rand_params[:12]:
        vol = V.voxelize(p).astype(float).sum(axis=(0, 1, 2)) * dv
        worst = max(worst, np.abs(vol - ref_volumes(p)).max() / box)
    assert worst < 2e-6, worst


def test_V3_mirror_symmetry(rand_params):
    for p in rand_params:
        f = V.voxelize(p)
        assert np.array_equal(f, f[:, :, ::-1]) and np.array_equal(f, f[:, ::-1])


def test_V4_extracted_profile_vs_analytic(rand_params):
    """Pure slices (fully inside one film): extract_profile(voxelize(p)) vs own analytic D(z_c)."""
    ze, zc = V.z_edges(), V.z_centers()
    worst = 0.0
    for p in rand_params:
        pr = V.extract_profile(V.voxelize(p))
        dx, dy = ref_diameter(p, zc)
        top, t_ox, d_rec = p[0] + p[1], p[1], p[2]
        for k in range(V.NZ):
            hi, lo = ze[k], ze[k + 1]
            if any(lo < b < hi for b in (top, t_ox, 0.0, -d_rec)) or np.isnan(dx[k]) or hi > top:
                continue
            if lo < (-d_rec if d_rec > 0 else 0.0):
                continue
            worst = max(worst, abs(pr["Dx"][k] - dx[k]), abs(pr["Dy"][k] - dy[k]))
        for key, ref in (("t_mask", p[0]), ("t_ox", p[1]), ("top_z", top)):
            assert abs(pr[key] - ref) < 1e-4, (key, pr[key], ref)
        assert abs(pr["d_rec"] - d_rec) < 0.02
    assert worst < 0.2, worst   # boundary cases (D ~ 4 voxels) reach ~0.16 nm


def test_V5_slice_order_and_z(rand_params):
    ze = V.z_edges()
    assert ze[0] == 190 and ze[-1] == -10 and np.all(np.diff(ze) == -5)
    assert np.allclose(V.z_centers(), 0.5 * (ze[1:] + ze[:-1]))
    for p in rand_params[:10]:
        f = V.voxelize(p).astype(float)
        corner = f[:, 0, 0, :]
        # film fraction of each slice in the (hole-free) corner column = exact overlap / DZ
        def overlap(a, b):
            return np.clip(np.minimum(ze[:-1], b) - np.maximum(ze[1:], a), 0, None) / V.DZ
        assert np.allclose(corner[:, 3], overlap(p[1], p[0] + p[1]), atol=1e-6)
        assert np.allclose(corner[:, 2], overlap(0, p[1]), atol=1e-6)
        assert np.allclose(corner[:, 1], overlap(-1e9, 0), atol=1e-6)
        assert np.all(f[0, ..., 0] == 1) and np.all(f[-1, 0, 0, 1] == 1)   # air on top, Si at bottom


def test_V6_transpose_equals_ell_swap():
    """Rotating the structure by 90 deg (x<->y) equals regenerating it with Dx' = ell*Dx, ell' = 1/ell
    (all diameters are linear in cd_top, bow_amp, a_j, mask_dcd)."""
    p = P_REF.copy()
    q = p.copy()
    for j in (3, 5, 8, 9, 10, 11):
        q[j] = p[j] * p[12]
    q[12] = 1 / p[12]
    assert np.abs(V.voxelize(p).transpose(0, 2, 1, 3) - V.voxelize(q)).max() < 1e-6


def test_V7_continuity_across_slice_edge():
    """frac is continuous (piecewise linear) when an interface crosses a slice edge (t_ox -> 100)."""
    p = P_ALIGNED.copy()
    fs = []
    for x in (99.98, 99.99, 100.0, 100.01, 100.02):
        p[1] = x
        fs.append(V.voxelize(p).astype(float))
    d = [np.abs(fs[i + 1] - fs[i]).sum() for i in range(4)]
    assert max(d) < 2.5 * min(d) and max(d) < 50   # no jump (L1 change per 0.01 nm step)


def test_V8_physically_impossible_inputs_rejected():
    """DEFECT CHECK: out-of-range parameters must not silently produce impossible structures
    (d_rec < 0 -> Si inside the oxide; t_mask < 0 -> air inside the oxide; stack above Z_TOP)."""
    zc = V.z_centers()
    bad = []
    for j, val in ((2, -2.0), (0, -3.0), (1, 180.0)):
        p = P_REF.copy()
        p[j] = val
        try:
            f = V.voxelize(p)
        except (ValueError, AssertionError):
            continue
        if j == 2 and f[zc > 0, :, :, 1].max() > 0:
            bad.append(f"d_rec=-2: Si fraction {f[zc > 0, :, :, 1].max():.3f} above z=0 (inside SiO2)")
        if j == 0 and f[(zc > 0) & (zc < p[1]), 0, 0, 0].max() > 0:
            bad.append(f"t_mask=-3: air fraction {f[(zc > 0) & (zc < p[1]), 0, 0, 0].max():.3f} in the oxide corner")
        if j == 1 and V.extract_profile(f)["t_mask"] < p[0] - 1:
            bad.append(f"t_ox=180 (top 204 > Z_TOP): silently truncated, extracted t_mask "
                       f"{V.extract_profile(f)['t_mask']:.1f} vs {p[0]}")
    assert not bad, "; ".join(bad)


# =============================================================================================
# 2. materials
# =============================================================================================
# Green 2008 table rows (refractiveindex.info, main/Si/nk/Green-2008.yml) - transcription check
GREEN = {300: (4.976, 4.234), 400: (5.613, 0.296), 500: (4.294, 0.044165), 800: (3.675, 0.0054113)}
# Aspnes & Studna 1983 (independent measurement): n, k at 632.8 nm and table points
ASPNES = {632.8: (3.882, 0.019), 399.9: (5.570, 0.387), 495.9: (4.320, 0.073), 302.4: (5.020, 3.979),
          826.6: (3.673, 0.005)}


def test_M1_si_literature():
    for wl, (n, k) in GREEN.items():
        N = M.nk("Si", [wl])[0]
        assert abs(N.real - n) < 1e-6 and abs(N.imag - k) < 1e-7, (wl, N)
    for wl, (n, k) in ASPNES.items():
        N = M.nk("Si", [wl])[0]
        assert abs(N.real / n - 1) < 0.015, (wl, N, n)          # n within 1.5 % of Aspnes
        assert 0.5 < N.imag / k < 1.2, (wl, N, k)                # Green k is lower (no surface layer)
    N633 = M.nk("Si", [633.0])[0]
    assert 3.86 < N633.real < 3.89 and 0.015 < N633.imag < 0.02


def test_M2_dielectrics_literature():
    # Malitson fused silica reference indices (JOSA 55, 1205): 404.7, 546.1, 589.3, 632.8 nm
    for wl, n in ((404.7, 1.4696), (546.1, 1.4601), (589.3, 1.4585), (632.8, 1.4570)):
        assert abs(M.nk("SiO2", [wl])[0].real - n) < 3e-4, wl
    # stoichiometric LPCVD Si3N4: n(633) ~ 2.00-2.03, n(400) ~ 2.05-2.10
    assert 1.99 < M.nk("Si3N4", [633.0])[0].real < 2.03
    assert 2.05 < M.nk("Si3N4", [400.0])[0].real < 2.10


def test_M3_absorption_sign_and_lossless():
    wl = np.linspace(250, 850, 601)
    for m in M.MATERIALS:
        N, e = M.nk(m, wl), M.eps(m, wl)
        assert np.all(N.imag >= 0) and np.all(e.imag >= -1e-15)
        assert np.allclose(e, N ** 2)
    for m in ("air", "SiO2", "Si3N4"):
        assert np.all(M.nk(m, wl).imag == 0)
    assert M.nk("Si", [850.0])[0].imag < 0.005   # Si nearly transparent in the NIR
    warn("Si3N4 k=0 down to 250 nm (documented simplification; real nitride absorbs weakly near 250 nm)")


def test_M4_dispersion_shape():
    from scipy.signal import argrelmax
    wl = np.linspace(250, 850, 601)
    for m in ("SiO2", "Si3N4"):
        assert np.all(np.diff(M.nk(m, wl).real) < 0)            # normal dispersion
    e2 = M.eps("Si", wl).imag
    peaks = wl[argrelmax(e2)[0]]
    E = 1239.84 / peaks
    assert any(abs(E - 4.25) < 0.1) and any(abs(E - 3.42) < 0.1), peaks   # E2 and E1 critical points
    nsi = M.nk("Si", wl).real
    assert 360 < wl[np.argmax(nsi)] < 380                         # n maximum just below E1
    assert np.all(np.diff(nsi[wl > 420]) < 0) and np.all(np.diff(M.nk("Si", wl).imag[wl > 400]) < 0)
    with pytest.raises(ValueError):
        M.nk("Si", [150.0])


# =============================================================================================
# 3. TMM
# =============================================================================================
WL25 = np.linspace(250, 850, 25)


def test_T1_single_interface_fresnel():
    nsi = M.nk("Si", WL25)
    for th in (0, 30, 65, 80):
        rs, rp = tmm.tmm_r(WL25, np.zeros((WL25.size, 0)), [], 1.0, nsi, th)
        fs, fp = fresnel(1.0, nsi, th)
        assert np.abs(rs - fs).max() < 1e-12 and np.abs(rp - fp).max() < 1e-12
    rs, rp = tmm.tmm_r(WL25, np.zeros((WL25.size, 0)), [], 1.0, nsi, 0)
    assert np.allclose(rp, -rs, atol=1e-14)                       # Fujiwara: r_p = -r_s at normal incidence


def test_T2_brewster():
    for m in ("SiO2", "Si3N4"):
        n = M.nk(m, [633.0])
        thb = np.rad2deg(np.arctan(n.real[0]))
        rs, rp = tmm.tmm_r([633.0], np.zeros((1, 0)), [], 1.0, n, thb)
        assert abs(rp[0]) < 1e-12 and abs(rs[0]) > 0.3


def test_T3_lossless_energy():
    nsub = np.full(WL25.size, 1.52 + 0j)
    nl = np.stack([M.nk("Si3N4", WL25), M.nk("SiO2", WL25)], 1)
    for th in (0, 40, 70):
        d = tmm.tmm_RT(WL25, nl, [60, 130], 1.0, nsub, th)
        assert np.abs(d["Rs"] + d["Ts"] - 1).max() < 1e-12
        assert np.abs(d["Rp"] + d["Tp"] - 1).max() < 1e-12


def test_T4_zero_thickness_and_absentee_layer():
    nsi = M.nk("Si", WL25)
    ns = np.stack([M.nk("Si3N4", WL25), M.nk("SiO2", WL25)], 1)
    a = tmm.tmm_r(WL25, ns[:, 1:], [100], 1.0, nsi, 65)
    b = tmm.tmm_r(WL25, ns, [0, 100], 1.0, nsi, 65)
    assert np.abs(a[0] - b[0]).max() < 1e-14 and np.abs(a[1] - b[1]).max() < 1e-14
    for th in (0, 50):                                            # half-wave layer is absentee
        w = np.array([600.0])
        n = M.nk("Si3N4", w)
        cth = np.sqrt(1 - (np.sin(np.deg2rad(th)) / n.real) ** 2)
        d = 600 / (2 * n.real[0] * cth[0])
        rs, rp = tmm.tmm_r(w, n[:, None], [d], 1.0, M.nk("Si", w), th)
        fs, fp = fresnel(1.0, M.nk("Si", w), th)
        assert abs(rs - fs)[0] < 1e-12 and abs(rp - fp)[0] < 1e-12


def test_T5_multilayer_vs_abeles():
    nsi = M.nk("Si", WL25)
    ns = np.stack([M.nk("Si3N4", WL25), M.nk("SiO2", WL25), nsi, M.nk("SiO2", WL25)], 1)
    for th in (0, 65):
        rs, rp = tmm.tmm_r(WL25, ns, [25, 100, 7, 3], 1.0, nsi, th)
        a, b = abeles(WL25, ns, [25, 100, 7, 3], 1.0, nsi, th)
        assert np.abs(rs - a).max() < 1e-12 and np.abs(rp - b).max() < 1e-12


def test_T6_bare_si_psi_delta():
    rs, rp = tmm.tmm_r([633.0], np.zeros((1, 0)), [], 1.0, M.nk("Si", [633.0]), 65)
    psi, delta = tmm.psi_delta(rs, rp)
    # closed form with Aspnes N=3.882+0.019i gives Psi=17.70, Delta=180.4 (exp(-iwt): Delta > 180)
    fs, fp = fresnel(1.0, np.array([3.882 + 0.019j]), 65)
    psi_a, delta_a = tmm.psi_delta(fs, fp)
    assert abs(psi[0] - psi_a[0]) < 0.1 and 180.0 < delta[0] < 181.0 and 180.0 < delta_a[0] < 181.0
    N, C, S = tmm.ncs(rs, rp)
    assert abs(N[0] ** 2 + C[0] ** 2 + S[0] ** 2 - 1) < 1e-12


# =============================================================================================
# 4. RCWA (small runs)
# =============================================================================================
WL5 = np.array([260.0, 350.0, 450.0, 633.0, 820.0])
WL3 = np.array([300.0, 450.0, 700.0])


@rcwa_mark
def test_R1_uniform_stack_equals_tmm():
    E = eps_tab(WL5)
    mats, ds = [3, 2, 1, 2], [25, 100, 7, 3]
    fr = np.zeros((4, 8, 8, 4))
    for i, m in enumerate(mats):
        fr[i, ..., m] = 1
    nl = np.stack([np.sqrt(E[:, m]) for m in mats], 1)
    for th, ph in ((0, 0), (65, 0), (65, 30)):
        rs, rp = tmm.tmm_r(WL5, nl, ds, 1.0, np.sqrt(E[:, 1]), th)
        for fast in (True, False):
            J = rcwa.reflect_zero_order(WL5, fr, ds, E, 1.0, E[:, 1], 120, 120, th, ph, harmonics=(1, 1),
                                        uniform_fast_path=fast)
            assert np.abs(J[:, 0, 0] - rs).max() < 1e-12 and np.abs(J[:, 1, 1] - rp).max() < 1e-12
            assert np.abs(J[:, 0, 1]).max() < 1e-12 and np.abs(J[:, 1, 0]).max() < 1e-12


@rcwa_mark
def test_R2_patterned_engine_on_optically_uniform_layer():
    """Elliptic, off-centre 'hole' filled with a clone of SiO2 (5th material, same eps): the patterned
    engine (FFT, NV normals, series) must reproduce the film result exactly."""
    E = eps_tab(WL5)
    E5 = np.concatenate([E, E[:, 2:3]], 1)
    X, Y = np.meshgrid(np.arange(32), np.arange(32))
    hole = ((X - 12.3) ** 2 / 60 + (Y - 17) ** 2 / 30) < 1
    f = np.zeros((2, 32, 32, 5))
    f[0, ..., 2], f[0, ..., 4] = ~hole, hole
    f[1, ..., 3] = 1
    nl = np.stack([np.sqrt(E[:, 2]), np.sqrt(E[:, 3])], 1)
    for fac in ("nv", "laurent"):
        for th, ph in ((0, 0), (65, 0), (65, 30)):
            J = rcwa.reflect_zero_order(WL5, f, [80, 20], E5, 1.0, E[:, 1], 120, 120, th, ph, harmonics=(2, 2),
                                        factorization=fac)
            rs, rp = tmm.tmm_r(WL5, nl, [80, 20], 1.0, np.sqrt(E[:, 1]), th)
            assert np.abs(J[:, 0, 0] - rs).max() < 1e-12 and np.abs(J[:, 1, 1] - rp).max() < 1e-12


@rcwa_mark
def test_R3_lamellar_emt_identifies_p_as_x():
    """Lines invariant along y (period 120 nm, lambda 820 nm): E_y is TE (arithmetic EMT), E_x is TM.
    SPEC: Rxx = |r_pp|^2, p == x.  Ryy must match 2nd-order TE EMT; Rxx must be TM-like."""
    wl = np.array([820.0])
    e1, e2, es, f1, d = 2.1, 1.0, 2.25, 0.5, 100.0
    E = np.array([[e2, e1]], complex)
    fr = np.zeros((1, 32, 32, 2))
    fr[0, :, :16, 1], fr[0, :, 16:, 0] = 1, 1
    L = 120 / 820
    eTE = f1 * e1 + (1 - f1) * e2 + np.pi ** 2 / 3 * L ** 2 * f1 ** 2 * (1 - f1) ** 2 * (e1 - e2) ** 2
    eTM = 1 / (f1 / e1 + (1 - f1) / e2)

    def Rfilm(e):
        rs, _ = tmm.tmm_r(wl, np.full((1, 1), np.sqrt(e) + 0j), [d], 1.0, np.sqrt(es) + 0j, 0)
        return abs(rs[0]) ** 2

    J = rcwa.reflect_zero_order(wl, fr, d, E, 1.0, es, 120, 120, 0, 0, harmonics=(7, 0))
    Rxx, Ryy = abs(J[0, 1, 1]) ** 2, abs(J[0, 0, 0]) ** 2
    assert abs(Ryy - Rfilm(eTE)) / Rfilm(eTE) < 2e-3
    assert abs(Rxx - Rfilm(eTM)) < 0.25 * abs(Rxx - Rfilm(eTE))


@rcwa_mark
@pytest.mark.parametrize("fac", ["nv", "laurent"])
def test_R4_energy_conservation_lossless(fac):
    """Lossless voxel demo structure (Si -> eps 12) incl. a 400 nm period with many propagating orders."""
    f = V.voxelize(P_REF)
    E = np.tile(np.array([1.0, 12.0, 2.13, 4.0])[None], (WL3.size, 1)).astype(complex)
    for px in (120.0, 400.0):
        for th, ph, pol in ((0, 0, "s"), (0, 0, "p"), (30, 20, "s"), (65, 37, (0.6, 0.8j))):
            r = rcwa.reflect_orders(WL3, f, V.DZ, E, 1.0, 12.0, px, px, th, ph, harmonics=(2, 2), pol=pol,
                                    factorization=fac)
            assert np.abs(r["R"] + r["T"] - 1).max() < 1e-10, (px, th, ph, pol)
    nprop = (r["R_orders"] > 1e-12).sum(1)
    assert nprop.max() > 3                       # really diffracting at 400 nm period


@rcwa_mark
def test_R5_passivity_absorbing_and_zero_order_consistency():
    f = V.voxelize(P_REF)
    E = eps_tab(WL3)
    r = rcwa.reflect_orders(WL3, f, V.DZ, E, 1.0, E[:, 1], 400, 400, 30, 20, harmonics=(2, 2), pol="p")
    assert np.all(r["R"] + r["T"] <= 1 + 1e-12) and np.all(r["R_orders"] >= -1e-14)
    J = rcwa.reflect_zero_order(WL3, f, V.DZ, E, 1.0, E[:, 1], 400, 400, 30, 20, harmonics=(2, 2))
    i0 = np.flatnonzero((r["orders"][:, 0] == 0) & (r["orders"][:, 1] == 0))[0]
    assert np.abs(r["R_orders"][:, i0] - (abs(J[:, 1, 1]) ** 2 + abs(J[:, 0, 1]) ** 2)).max() < 1e-12


@rcwa_mark
@pytest.mark.parametrize("fac", ["nv", "laurent"])
def test_R6_rotation_phi90_ell_swap(fac):
    """Structure rotated by 90 deg (transpose x<->y == ell -> 1/ell) probed at phi=90 equals the
    original at phi=0; at theta=0 Rxx and Ryy swap."""
    f = V.voxelize(P_REF).astype(float)
    fT = f.transpose(0, 2, 1, 3)
    E = eps_tab(WL3)

    def J(fr, th, ph):
        return rcwa.reflect_zero_order(WL3, fr, V.DZ, E, 1.0, E[:, 1], 120, 120, th, ph, harmonics=(2, 2),
                                       factorization=fac)

    assert np.abs(J(f, 65, 0) - J(fT, 65, 90)).max() < 1e-12
    a, b = J(f, 0, 0), J(fT, 0, 0)
    assert np.abs(abs(a[:, 1, 1]) ** 2 - abs(b[:, 0, 0]) ** 2).max() < 1e-12
    assert np.abs(abs(a[:, 1, 1]) ** 2 - abs(a[:, 0, 0]) ** 2).max() > 1e-3     # ell=1.06 is anisotropic
    # mirror y -> -y: phi -> -phi keeps diagonal, flips cross terms; reciprocity |r_sp| = |r_ps|
    a, b = J(f, 65, 30), J(f, 65, -30)
    assert np.abs(a[:, 0, 0] - b[:, 0, 0]).max() < 1e-12 and np.abs(a[:, 1, 1] - b[:, 1, 1]).max() < 1e-12
    assert np.abs(a[:, 0, 1] + b[:, 0, 1]).max() < 1e-12
    assert np.abs(abs(a[:, 0, 1]) - abs(a[:, 1, 0])).max() < 1e-12 and np.abs(a[:, 0, 1]).max() > 1e-3
    # plane of incidence = mirror plane: no cross-polarisation
    assert np.abs(J(f, 65, 0)[:, 0, 1]).max() < 1e-12


@rcwa_mark
def test_R7_circular_hole_isotropy():
    p = P_REF.copy()
    p[12] = 1.0
    E = eps_tab(WL3)
    J = rcwa.reflect_zero_order(WL3, V.voxelize(p), V.DZ, E, 1.0, E[:, 1], 120, 120, 0, 0, harmonics=(2, 2))
    assert np.abs(abs(J[:, 1, 1]) ** 2 - abs(J[:, 0, 0]) ** 2).max() < 1e-12
    assert np.abs(J[:, 1, 1] + J[:, 0, 0]).max() < 1e-12


@rcwa_mark
def test_R8_lateral_shift_invariance_noninteger():
    """Same staircase on a 2x finer grid, shifted by half a coarse voxel (and by (13,-7) fine voxels):
    the 0th-order Jones matrix must not change.  Round 2 (W1 re-check after F1): NV must now also be
    independent of the grid sampling of the SAME staircase (exact staircase Fourier coefficients)."""
    f = V.voxelize(P_REF).astype(float)
    f2 = np.repeat(np.repeat(f, 2, axis=1), 2, axis=2)
    E = eps_tab(WL3)

    def J(fr, fac):
        return rcwa.reflect_zero_order(WL3, fr, V.DZ, E, 1.0, E[:, 1], 120, 120, 65, 0, harmonics=(2, 2),
                                       factorization=fac)

    for fac in ("laurent", "nv"):
        b = J(f2, fac)
        for sh in ((1, 3), (13, -7)):
            assert np.abs(J(np.roll(f2, sh, axis=(1, 2)), fac) - b).max() < 1e-12, (fac, sh)
    # identical staircase on 32 vs 64 grid -> identical result (round 1: NV 7.7e-4 - 1.2e-3 = W1)
    assert np.abs(J(f, "laurent") - J(f2, "laurent")).max() < 1e-12
    d_nv = np.abs(J(f, "nv") - J(f2, "nv")).max()
    assert d_nv < 1e-10, f"NV 32 vs 64 grid of the same staircase: max|dJ| = {d_nv:.1e}"


@rcwa_mark
def test_R9_smooth_vs_continuous_parameter_production():
    """F1 re-check on the PRODUCTION path (optical_layers + rcwa): cd_top 62.00..62.20 in 0.02 nm steps;
    a smooth function has first differences of near-constant size.  Ratio of the largest step to the
    median step per channel (channels with a resolvable change).  SPEC v1.3 acceptance: <= 1.5."""
    wl = np.array([450.0, 600.0])
    p = P_ALIGNED.copy()
    res = {}
    for fac in ("laurent", "nv"):
        out = []
        for x in 62.0 + 0.02 * np.arange(11):
            p[3] = x
            out.append(sim_pp(p, wl, fac))
        d1 = np.abs(np.diff(np.array(out), axis=0))          # (10, 5, W)
        med = np.median(d1, axis=0)
        ok = med > 1e-6
        res[fac] = float((d1.max(0)[ok] / med[ok]).max())
    assert res["laurent"] < 1.5, res
    assert res["nv"] < 1.5, f"NV jump ratio {res['nv']:.2f} (Laurent {res['laurent']:.2f})"


R10_CASES = {
    "aligned (P_ALIGNED)": P_ALIGNED,
    "t_ox=97.5 (interfaces mid-slice)": np.r_[P_ALIGNED[:1], 97.5, P_ALIGNED[2:]],
    "P_REF (all interfaces off-grid)": P_REF,
    # large mask/oxide diameter step (D_mask 82 vs D_ox 74) with the SiN/SiO2 interface inside a slice:
    # the case where the rejected "spec" mode reached ~24 sigma
    "mask step 8 nm, t_ox=103.2": np.array([21.4, 103.2, 3.6, 74.0, 0.8, 4.0, 0.4, 0.2, 0.5, -0.4, 0.2, 8.0, 1.05]),
}


@rcwa_mark
def test_R10_production_vs_exact_interfaces():
    """F2 re-check: production spectra (voxelize -> optical_layers -> NV RCWA) vs the independent
    exact-interface reference stack (slice edges + true film interfaces, one host material per layer,
    exact-area hole).  Must agree far below the noise (round 1, legacy per-slice: NV 42 sigma)."""
    wl = np.array([300.0, 450.0, 633.0])
    dev = {}
    for name, p in R10_CASES.items():
        fr, th = exact_interface_layers(p)
        ref = sim_frac(fr, wl, "nv", thick=th)
        dev[name] = float((np.abs(sim_pp(p, wl) - ref) / spectra.noise_sigma(ref)).max())
    assert max(dev.values()) < 0.05, {k: f"{v:.2e} sigma" for k, v in dev.items()}


@rcwa_mark
def test_R10L_legacy_per_slice_info():
    """INFORMATIONAL (WARN, never FAIL): size of the error the OLD per-slice path (one linearly
    eps-mixed 5 nm layer per slice, used up to SPEC v1.2) made.  Documents why F2 was needed."""
    wl = spectra.WAVELENGTHS
    n = lambda m: M.nk(m, wl)  # noqa: E731

    def ch(nl, d):
        rs0, rp0 = tmm.tmm_r(wl, nl, d, 1.0, n("Si"), 0)
        rs, rp = tmm.tmm_r(wl, nl, d, 1.0, n("Si"), 65)
        N, C, S = tmm.ncs(rs, rp)
        return np.stack([abs(rp0) ** 2, abs(rs0) ** 2, N, C, S])

    ex = ch(np.stack([n("Si3N4"), n("SiO2")], 1), [22.5, 100])
    mix = np.sqrt(0.5 * n("Si3N4") ** 2 + 0.5)
    vx = ch(np.stack([mix, n("Si3N4"), n("SiO2")], 1), [5, 20, 100])
    z_tmm = (np.abs(vx - ex) / spectra.noise_sigma(ex)).max(1)
    wl2 = np.array([450.0, 600.0])
    pm = R10_CASES["t_ox=97.5 (interfaces mid-slice)"]
    fr, th = exact_interface_layers(pm)
    ref = sim_frac(fr, wl2, "nv", thick=th)
    z_rcwa = float((np.abs(sim_p(pm, wl2, "nv") - ref) / spectra.noise_sigma(ref)).max())
    warn(f"legacy per-slice linear eps mixing (no longer used): film TMM per channel {np.round(z_tmm, 1)} sigma; "
         f"NV RCWA t_ox=97.5 {z_rcwa:.0f} sigma vs exact interfaces")
    assert z_tmm.max() > 3 and z_rcwa > 3     # the documented legacy error is reproduced


@rcwa_mark
def test_R11_unpatterned_film_production_vs_abeles():
    """F2 re-check (no lateral pattern): unpatterned voxel grids with film interfaces inside slices
    through the PRODUCTION path (optical_layers + rcwa uniform layers) vs own Abeles matrix, all 49 wl.
    Round 1 (legacy linear mixing): up to 51.7 sigma."""
    wl = spectra.WAVELENGTHS
    n = lambda m: M.nk(m, wl)  # noqa: E731

    def ref(layers):
        nl = np.stack([n(V.MATERIALS[m]) for m, _ in layers], 1)
        d = [t for _, t in layers]
        rs0, rp0 = abeles(wl, nl, d, 1.0, n("Si"), 0)
        rs, rp = abeles(wl, nl, d, 1.0, n("Si"), 65)
        a = np.abs(rp / rs) ** 2
        return np.stack([abs(rp0) ** 2, abs(rs0) ** 2, (1 - a) / (1 + a), 2 * (rp / rs).real / (1 + a),
                         2 * (rp / rs).imag / (1 + a)])

    worst = {}
    for layers in ([(3, 22.5), (2, 100.0)], [(3, 23.7), (2, 97.3)], [(3, 31.15), (2, 131.42)]):
        r = ref(layers)
        s = spectra.simulate_spectrum(film_frac(layers))
        worst[str(layers)] = float((np.abs(s - r) / spectra.noise_sigma(r)).max())
    assert max(worst.values()) < 1e-6, worst


@rcwa_mark
def test_R12_sensitivity_independent_of_interface_position_production():
    """F2 re-check: |dS/dt_ox| (noise-normalised, central diff 0.25 nm) at three interface positions
    inside a slice, PRODUCTION path vs exact-interface reference: must agree position by position
    (round 1 legacy NV max/min 5.1, saw-tooth)."""
    wl = np.array([450.0, 600.0])
    prod, ref = [], []
    for c in (97.5, 99.5, 100.5):
        a_, b_ = P_ALIGNED.copy(), P_ALIGNED.copy()
        a_[1], b_[1] = c + 0.25, c - 0.25
        sa, sb = sim_pp(a_, wl), sim_pp(b_, wl)
        prod.append(np.linalg.norm((sa - sb) / 0.5 / spectra.noise_sigma(sa)))
        fa, ta = exact_interface_layers(a_)
        fb, tb = exact_interface_layers(b_)
        ra, rb = sim_frac(fa, wl, thick=ta), sim_frac(fb, wl, thick=tb)
        ref.append(np.linalg.norm((ra - rb) / 0.5 / spectra.noise_sigma(ra)))
    prod, ref = np.array(prod), np.array(ref)
    assert np.abs(prod / ref - 1).max() < 0.02, (prod, ref)
    assert prod.max() / prod.min() < 1.5, prod


def test_W4_nominal_off_slice_grid():
    """W4 re-check: recipe.NOMINAL film interfaces (top, t_ox, z=0 recess bottom) are not on 5 nm slice edges."""
    p = recipe.NOMINAL
    for z in (p[0] + p[1], p[1], -p[2]):
        r = (z - V.Z_BOT) % V.DZ
        assert 0.5 <= r <= V.DZ - 0.5, (z, r)


# =============================================================================================
# 5. spectra / ellipsometry
# =============================================================================================
@rcwa_mark
def test_S1_ncs_identity_and_bare_si():
    s = sim_pp(P_REF, WL3)
    assert np.abs(s[2] ** 2 + s[3] ** 2 + s[4] ** 2 - 1).max() < 1e-12
    assert np.all((s[:2] > 0) & (s[:2] < 1))
    f = np.zeros((V.NZ, V.NY, V.NX, 4))
    f[..., 1] = 1                                               # all-Si voxel grid == bare Si
    sb = sim_prod(f, np.array([633.0]))                         # production path (optical_layers)
    rs, rp = fresnel(1.0, M.nk("Si", [633.0]), 65)
    rs0, rp0 = fresnel(1.0, M.nk("Si", [633.0]), 0)
    N, C, S = tmm.ncs(rs, rp)
    ref = np.array([abs(rp0[0]) ** 2, abs(rs0[0]) ** 2, N[0], C[0], S[0]])
    assert np.abs(sb[:, 0] - ref).max() < 1e-12
    psi = 0.5 * np.degrees(np.arccos(sb[2, 0]))
    delta = np.degrees(np.arctan2(sb[4, 0], sb[3, 0])) % 360
    assert abs(psi - 17.70) < 0.02 and 180.0 < delta < 181.0


@rcwa_mark
def test_S2_circular_hole_rxx_equals_ryy():
    p = P_REF.copy()
    p[12] = 1.0
    s = sim_pp(p, WL3)
    assert np.abs(s[0] - s[1]).max() < 1e-12


DB_FULL = os.path.join(ROOT, "data/db.npz")
VOX_FULL = os.path.join(ROOT, "data/voxels.npy")


def _need_full_db():
    if not os.path.exists(DB_FULL) or os.path.exists(DB_FULL + ".partial.npz"):
        pytest.skip("data/db.npz not complete")


def test_S3_db_ncs_identity():
    """N^2 + C^2 + S^2 = 1 for every row of the full DB (float32 storage)."""
    _need_full_db()
    d = np.load(DB_FULL)
    S = d["spectra"].astype(float)
    assert np.abs(S[:, 2] ** 2 + S[:, 3] ** 2 + S[:, 4] ** 2 - 1).max() < 1e-6
    assert np.all((S[:, :2] >= 0) & (S[:, :2] <= 1)) and np.all(np.abs(S[:, 2:]) <= 1 + 1e-6)


def test_S4_noise_model_statistics():
    _need_full_db()
    s0 = np.load(DB_FULL)["spectra"][3].astype(float)
    n = 20000
    X = (spectra.add_noise(np.broadcast_to(s0, (n,) + s0.shape), np.random.default_rng(1), 1.0) - s0).reshape(n, -1)
    C = spectra.noise_cov(s0)
    sd = np.sqrt(np.diag(C))
    assert np.abs(X.mean(0) / sd).max() < 0.05                                   # unbiased
    Ce = np.cov(X.T)
    assert np.abs(Ce - C).max() / sd.max() ** 2 < 0.05
    assert np.abs(np.diag(Ce) / np.diag(C) - 1).max() < 0.06
    assert np.allclose(spectra.noise_sigma(s0).ravel(), sd)
    Wn = np.linalg.solve(np.linalg.cholesky(C), X.T)
    assert abs((Wn ** 2).mean() - 1) < 0.01
    # SPEC section 4 nominal: R 0.2 % + 5e-4, NCS 0.002
    sig = spectra.noise_sigma(s0)
    r = sig[:2] / (0.002 * s0[:2] + 5e-4)
    assert 0.8 < r.min() and r.max() < 1.1 and 0.0015 < sig[2:].min() and sig[2:].max() < 0.0021
    X2 = spectra.add_noise(np.broadcast_to(s0, (4000,) + s0.shape), np.random.default_rng(2), 2.0) - s0
    assert abs((X2.reshape(4000, -1).std(0) / X[:4000].std(0)).mean() - 2) < 0.05


def test_S5_truth_chi2_is_one():
    _need_full_db()
    S = np.load(DB_FULL)["spectra"][:64].astype(float)
    ch = [recipe.gof(spectra.add_noise(S[i], np.random.default_rng(100 * i + r), 1.0), S[i])["chi2"]
          for i in range(0, S.shape[0], 4) for r in range(16)]
    assert abs(np.mean(ch) - 1) < 0.03, np.mean(ch)


# =============================================================================================
# 6. DB / recipe
# =============================================================================================
def _check_db(path, vox_path, n_expect=None, n_vox_check=4, recompute_rows=(), full_vox_scan=False):
    """Consistency of a generated DB.  Returns (npz, info dict).
    recompute_rows: rows whose spectra are re-simulated (production path, all 49 wl) from the STORED
    float32 params; since the stored spectra are float32, the reproduction criterion is
    'float32(recomputed) == stored' to <= 1 ulp (W5 fix: generate() simulates the float32-rounded params)."""
    from ocdvox import database
    d = np.load(path)
    S, P, sp = d["spectra"], d["params"].astype(float), d["split"]
    n = len(P)
    info = {}
    if n_expect:
        assert n == n_expect
    assert S.shape == (n, 5, spectra.WAVELENGTHS.size) and S.dtype == np.float32 and d["params"].dtype == np.float32
    assert np.isfinite(S).all() and np.isfinite(P).all()
    assert np.allclose(d["wavelengths"], spectra.WAVELENGTHS)
    assert tuple(str(c) for c in d["channels"]) == spectra.CHANNELS
    assert tuple(str(c) for c in d["param_names"]) == tuple(V.PARAM_NAMES)
    assert np.all((S[:, :2] >= 0) & (S[:, :2] <= 1)) and np.all(np.abs(S[:, 2:]) <= 1 + 1e-6)
    info["ncs_identity"] = float(np.abs(S[:, 2].astype(float) ** 2 + S[:, 3].astype(float) ** 2
                                        + S[:, 4].astype(float) ** 2 - 1).max())
    assert info["ncs_identity"] < 1e-6
    assert np.all(P >= V.PARAM_LO - 1e-4) and np.all(P <= V.PARAM_HI + 1e-4)
    for p in P[:: max(1, n // 50)]:
        V.validate_params(p)                                         # F3: every stored structure is valid
    seed = int(d["seed"])
    assert np.abs(P - V.sample_params(np.random.default_rng(seed), n).astype(np.float32)).max() == 0
    assert np.array_equal(sp, database.make_split(n, seed))
    # no leakage: disjoint index sets, no duplicated structures across splits
    keys = [tuple(np.round(r, 3)) for r in P]
    by = {k: set() for k in keys}
    for k, s_ in zip(keys, sp):
        by[k].add(int(s_))
    assert all(len(v) == 1 for v in by.values())
    info["n_duplicate_structures"] = n - len(by)
    # metadata of the optical model (SPEC v1.2 NV (2,2); v1.3/v1.4 optical_layers/material)
    assert str(d["factorization"]) == spectra.FACTORIZATION == "nv" and tuple(d["harmonics"]) == (2, 2)
    assert "layering" in d.files, "DB has no 'layering' metadata (generated before SPEC v1.3 F2 fix)"
    assert str(d["layering"]) == spectra.LAYERING == "optical_layers/material", str(d["layering"])
    Vx = np.load(vox_path, mmap_mode="r")
    assert Vx.shape == (n, V.NZ, V.NY, V.NX, 4) and Vx.dtype == np.uint8
    for i in np.linspace(0, n - 1, n_vox_check).astype(int):
        assert np.abs(Vx[i].astype(int) - np.rint(V.voxelize(P[i]) * 255).astype(int)).max() <= 1
        assert np.array_equal(Vx[i], Vx[i][:, ::-1]) and np.array_equal(Vx[i], Vx[i][:, :, ::-1])
    if full_vox_scan:                                                 # uint8 rounding of 4 fractions: |sum-255| <= 2
        worst = 0
        for s0 in range(0, n, 250):
            ssum = np.asarray(Vx[s0:s0 + 250]).sum(-1, dtype=np.int32)
            worst = max(worst, int(np.abs(ssum - 255).max()))
        info["vox_sum_dev_max"] = worst
        assert worst <= 2, worst
    dmax = 0.0
    for i in recompute_rows:
        s = spectra.simulate_spectrum(V.voxelize(P[i]))
        ulp = np.spacing(np.abs(S[i]).astype(np.float32)).astype(float)
        assert np.all(np.abs(s.astype(np.float32).astype(float) - S[i]) <= ulp), i
        dmax = max(dmax, float(np.abs(s - S[i]).max()))
    info["recompute_max_abs_diff_f64"] = dmax
    return d, info


@rcwa_mark
def test_D1_smoke_db(tmp_path):
    """data/db_smoke.npz is used only if it was generated with the current optical model (layering
    metadata); otherwise a fresh 6-row smoke DB is generated here (single process) and checked."""
    from ocdvox import database
    path, vp = os.path.join(ROOT, "data/db_smoke.npz"), os.path.join(ROOT, "data/voxels_smoke.npy")
    d = np.load(path) if os.path.exists(path) else None
    if d is None or "layering" not in d.files or str(d["layering"]) != spectra.LAYERING:
        path, vp = str(tmp_path / "db_smoke.npz"), str(tmp_path / "voxels_smoke.npy")
        database.generate(6, seed=7, workers=1, out=path, vox_out=vp, verbose=False)
        _check_db(path, vp, 6, n_vox_check=6, recompute_rows=(0, 5))
    else:
        _check_db(path, vp, None, n_vox_check=4, recompute_rows=(1,))


@rcwa_mark
def test_D2_full_db():
    """Full DB (N=4000): shapes, dtypes, NaN, ranges, seed/split reproducibility, 80/10/10, no leakage,
    layering/factorization metadata, uint8 voxels (8 rows exact, all rows sum), and 5 random rows
    re-simulated from the stored float32 params (production path) must reproduce the stored spectra."""
    _need_full_db()
    rows = np.random.default_rng(20261212).choice(4000, 5, replace=False)
    d, info = _check_db(DB_FULL, VOX_FULL, n_expect=4000, n_vox_check=8, recompute_rows=rows, full_vox_scan=True)
    frac = np.bincount(d["split"], minlength=3) / len(d["split"])
    assert np.allclose(frac, [0.8, 0.1, 0.1], atol=0.01)
    assert info["recompute_max_abs_diff_f64"] < 1e-7, info


def _sim_reduced(wl):
    def f(p, harmonics=(2, 2)):
        J0, J65 = spectra.simulate_jones(V.voxelize(np.asarray(p, float)), harmonics=harmonics, wl=wl)
        return spectra.jones_to_channels(J0, J65)
    return f


@rcwa_mark
def test_D3_jacobian_fd_stability():
    """F1/F2 re-check on the PRODUCTION path: central differences with DEFAULT_STEPS and half of it must
    agree to <= 0.5 % (SPEC v1.3 acceptance; smooth model -> O(h^2)) for t_ox, cd_top, ell at an
    off-grid point.  Round 1 (legacy NV): cd_top 3.0 %, ell 4.1 %."""
    wl = np.linspace(300, 800, 6)
    p0 = np.array([22.3, 103.7, 3.1, 58.0, 0.7, 5.0, 0.4, 0.2, 0.8, -0.5, 0.3, 2.0, 1.04])
    sig = spectra.noise_sigma(sim_pp(p0, wl))
    rel = {}
    for j in (1, 3, 12):
        Js = []
        for h in (recipe.DEFAULT_STEPS[j], recipe.DEFAULT_STEPS[j] / 2):
            a, b = p0.copy(), p0.copy()
            a[j] += h
            b[j] -= h
            Js.append((sim_pp(a, wl) - sim_pp(b, wl)) / (2 * h) / sig)
        rel[V.PARAM_NAMES[j]] = float(np.linalg.norm(Js[0] - Js[1]) / np.linalg.norm(Js[0]))
    assert max(rel.values()) < 0.005, {k: f"{100 * v:.3f} %" for k, v in rel.items()}


@rcwa_mark
def test_D4_lm_recovers_truth_noise_free(monkeypatch):
    wl = np.linspace(300, 800, 6)
    monkeypatch.setattr(recipe, "_sim", _sim_reduced(wl))
    meas = recipe._sim(P_REF)
    init = P_REF.copy()
    init[1] += 1.5
    init[3] -= 2.0
    init[12] += 0.01
    r = recipe.refine(meas, init, [1, 3, 12], max_nfev=10, ftol=1e-12, xtol=1e-12)
    err = np.abs(r["params"] - P_REF)[[1, 3, 12]]
    assert err[0] < 0.01 and err[1] < 0.02 and err[2] < 1e-4, err
    assert r["chi2"] < 1e-6


# =============================================================================================
# 7. ML module helpers (code-level; results are round 2)
# =============================================================================================
def test_ML1_symmetry_helpers_and_profile_floor():
    ml = pytest.importorskip("ocdvox.ml")
    P = V.sample_params(np.random.default_rng(3), 40)
    F = V.voxelize_batch(P)
    assert np.abs(ml.quadrant_to_full(ml.full_to_quadrant(F)) - F).max() == 0
    assert np.abs(ml.clean_for_profile(F).sum(-1) - 1).max() < 1e-6
    m = ml.profile_metrics(F, F)   # perfect prediction -> metric floor of the evaluation pipeline
    assert m["cd_rmse_D_eq_zpos"] < 0.05 and m["cd_rmse_Dx"] < 0.15 and m["rmse_t_ox"] < 0.01
    assert m["valid_mismatch"] < 0.005


# =============================================================================================
# 8. ML / OCD results (round 2): independent recomputation of results/*.json
# =============================================================================================
RES = os.path.join(ROOT, "results")
FILMS = ("t_mask", "t_ox", "d_rec", "top_z")


def _jload(name):
    import json
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        pytest.skip(f"results/{name} missing")
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def evalset():
    """Test split, the 'measured' spectra exactly as scripts/03_evaluate.py drew them (seed from
    summary.json), the trained model and its predictions (direct + refined) on all test rows."""
    _need_full_db()
    if not os.path.exists(os.path.join(ROOT, "models", "voxel_ocd.pt")):
        pytest.skip("models/ missing")
    torch = pytest.importorskip("torch")
    from ocdvox import ml
    torch.set_num_threads(2)
    summ = _jload("summary.json")
    d = np.load(DB_FULL)
    idx = np.flatnonzero(d["split"] == {"test": 2, "val": 1}[summ["split"]])
    S_true = d["spectra"].astype(np.float64)[idx]
    P = d["params"].astype(np.float64)[idx]
    S_meas = spectra.add_noise(S_true, np.random.default_rng(int(summ["seed"])), 1.0)
    model = ml.VoxelOCDModel.load(os.path.join(ROOT, "models"), device="cpu")
    pred = {}
    for mode, refine in (("ml_direct", False), ("ml_refined", True)):
        fr, c2 = [], []
        for s0 in range(0, len(idx), 64):                      # same batching as 03_evaluate.run_ml
            r = model.predict(S_meas[s0:s0 + 64], refine=refine)
            fr.append(r["frac"])
            c2.append(r["chi2_after"])
        pred[mode] = dict(frac=np.concatenate(fr), chi2_after=np.concatenate(c2))
    return dict(idx=idx, S_true=S_true, S_meas=S_meas, P=P, model=model, pred=pred, ml=ml, summ=summ)


def _closure_order(n_test):
    """Row order in which 03_evaluate.py iterated the closure set (cases first, then a seeded permutation)."""
    clo, ex, summ = _jload("closure.json"), _jload("examples.json"), _jload("summary.json")
    cases = [c["row"] for c in ex["cases"]]
    rest = [int(i) for i in np.random.default_rng(int(summ["seed"]) + 7).permutation(n_test) if int(i) not in cases]
    classic_rows = (cases + rest)[:len(clo["methods"]["classic"]["rows"])]
    assert classic_rows == clo["methods"]["classic"]["rows"]
    rows = (classic_rows + [i for i in rest if i not in classic_rows])[:max(clo["n"], len(cases))]
    rows = list(dict.fromkeys(rows + cases))
    assert sorted(rows) == sorted(clo["rows"])  # manager: rows now stored in iteration order (F4 fix)
    return rows


def test_ML2_test_metrics_recomputed(evalset):
    """Recompute IoU, D_eq RMSE (z>0), bias and film RMSE on ALL test rows from the saved model and
    compare with results/metrics_test.json (4 significant digits).  Truth profile from voxelize(params)
    and, independently, from the stored uint8 voxels."""
    E, ml = evalset, evalset["ml"]
    mt = _jload("metrics_test.json")
    ZC = V.z_centers()
    ft = V.voxelize_batch(E["P"])
    pt = V.extract_profile(ft)
    Vx = np.load(VOX_FULL, mmap_mode="r")
    fu = np.asarray(Vx[E["idx"]]).astype(np.float32) / 255
    fu /= fu.sum(-1, keepdims=True)
    pu = V.extract_profile(fu)
    for mode in ("ml_direct", "ml_refined"):
        fp = E["pred"][mode]["frac"]
        pp = ml.extract_profile_pred(fp)
        e = (pp["D_eq"] - pt["D_eq"])[:, ZC > 0]
        ok = np.isfinite(e)
        eu = (pp["D_eq"] - pu["D_eq"])[:, ZC > 0]
        mine = dict(iou=np.mean([V.iou(a, b)["mean"] for a, b in zip(fp, ft)]),
                    rmse=np.sqrt(np.mean(e[ok] ** 2)), bias=np.mean(e[ok]),
                    rmse_u8=np.sqrt(np.nanmean(eu ** 2)),
                    **{f: np.sqrt(np.mean((pp[f] - pt[f]) ** 2)) for f in FILMS})
        ref = mt["methods"][mode]
        theirs = dict(iou=ref["iou"]["mean"], rmse=ref["D_eq"]["rmse_zpos"], bias=ref["D_eq"]["bias_zpos"],
                      **{f: ref["films"][f]["rmse"] for f in FILMS})
        for k, v in theirs.items():
            assert abs(mine[k] - v) <= 6e-4 * abs(v) + 1e-6, (mode, k, mine[k], v)
        assert abs(mine["rmse_u8"] - mine["rmse"]) < 1e-3, (mine["rmse_u8"], mine["rmse"])
        assert ref["n"] == len(E["idx"])


def test_ML3_predictions_physically_possible(evalset):
    """Predicted fractions (refined, all test rows): sum = 1, no negative values, exact x/y mirror
    symmetry, no floating solid (solid > 0.5 voxels not connected to the substrate), no air in film
    columns far from the hole (> 7.5 nm outside the largest true hole radius) below the stack top,
    no air below z = 0 there, ghost solid above the stack < 2 %, and material order air->SiN->SiO2->Si
    within every column (soft violations reported)."""
    from scipy import ndimage
    E = evalset
    fp = E["pred"]["ml_refined"]["frac"].astype(np.float64)
    ZC = V.z_centers()
    xc = V.x_centers() - 0.5 * V.PX
    X, Y = np.meshgrid(xc, xc)
    assert np.abs(fp.sum(-1) - 1).max() < 1e-5 and fp.min() >= 0
    assert np.array_equal(fp, fp[:, :, ::-1]) and np.array_equal(fp, fp[:, :, :, ::-1])
    n_float, air_far, air_far_si, ghost, order = 0, 0.0, 0.0, 0.0, 0.0
    for f, p in zip(fp, E["P"]):
        m = (1 - f[..., 0]) > 0.5
        t = np.tile(m, (1, 2, 2))                                   # periodic connectivity
        lab, _ = ndimage.label(t)
        sub = np.isin(lab, list(set(np.unique(lab[-1])) - {0}))
        n_float += int((t & ~sub)[:, :V.NY, :V.NX].sum())
        dx, dy = V.diameter_profile(p, ZC)
        far = (X / (np.nanmax(dx) / 2 + 7.5)) ** 2 + (Y / (np.nanmax(dy) / 2 + 7.5)) ** 2 > 1
        top = p[0] + p[1]
        air_far = max(air_far, float(f[ZC < top - 5][:, far, 0].max()))
        air_far_si = max(air_far_si, float(f[ZC < 0][:, far, 0].max()))
        above = f[:, 0, 0, 0] > 0.99
        ghost = max(ghost, float((1 - f[above, ..., 0]).max()) if above.any() else 0.0)
        for lo, hi in ((1, 2), (1, 3), (2, 3)):                    # lower material above a higher one
            cm = np.maximum.accumulate(f[..., lo], axis=0)
            order = max(order, float(np.minimum(cm[:-1], f[1:, ..., hi]).max()))
    assert n_float == 0
    assert air_far < 0.02 and air_far_si < 0.01, (air_far, air_far_si)
    assert ghost < 0.02, ghost
    assert order < 0.1, order
    if order > 0.02:
        warn(f"ML frac: soft material-order violation up to {order:.3f} (e.g. SiO2 traces above SiN in the "
             f"same column; interface smearing by the decoder, not a gross impossibility)")


@rcwa_mark
def test_ML4_closure_chi2_reproduced(evalset):
    """Re-simulate predicted structures with the production RCWA path and reproduce closure.json chi2
    (rows in 03's iteration order); truth chi2 (DB spectrum vs measured) must be ~1 on all closure rows."""
    E = evalset
    clo = _jload("closure.json")
    order = _closure_order(len(E["idx"]))
    tc = [recipe.gof(E["S_meas"][i], E["S_true"][i])["chi2"] for i in order]
    assert abs(np.median(tc) - clo["truth_reference"]["chi2_median"]) < 2e-3
    assert 0.8 < np.median(tc) < 1.2
    # predictions on the sorted closure rows in one batch, as in 03_evaluate
    srt = np.array(sorted(order))
    fr = E["model"].predict(E["S_meas"][srt], refine=True)["frac"]
    pos = {int(r): j for j, r in enumerate(srt)}
    chi_json = dict(zip(order, clo["methods"]["ml_refined"]["chi2"]))
    for i in (15, 396):
        c = recipe.gof(E["S_meas"][i], spectra.simulate_spectrum(fr[pos[i]]))["chi2"]
        assert abs(c / chi_json[i] - 1) < 2e-3, (i, c, chi_json[i])
    tv = recipe.gof(E["S_meas"][15], spectra.simulate_params(E["P"][15]))["chi2"]
    assert abs(tv - recipe.gof(E["S_meas"][15], E["S_true"][15])["chi2"]) < 1e-4 and 0.5 < tv < 1.5


def test_ML4b_closure_json_row_alignment():
    """DEFECT CHECK: closure.json methods.ml_*.chi2 must be paired with the row ids it belongs to.
    The file stores 'rows' SORTED while the ml_* chi2 lists follow 03's iteration order; the dashboard
    (build_datasets.ds_closure) pairs chi2[k] with rows[k]."""
    clo = _jload("closure.json")
    summ = _jload("summary.json")
    d = np.load(DB_FULL) if os.path.exists(DB_FULL) else None
    if d is None:
        pytest.skip("db missing")
    order = _closure_order(int(np.sum(d["split"] == 2)))
    bad = []
    for m in ("ml_refined", "ml_direct", "ml_params"):
        rows = clo["methods"][m].get("rows", clo["rows"])
        if list(rows) != order:
            k = next(j for j, (a, b) in enumerate(zip(rows, order)) if a != b)
            bad.append(f"{m}: chi2[{k}] belongs to row {order[k]} but is labelled row {rows[k]}")
    del summ
    assert not bad, "; ".join(bad)


@rcwa_mark
def test_ML5_classic_fit_chi2_reproduced(evalset):
    """Classic OCD: (a) chi2 of the stored fitted spectra (examples.json, all classic cases) vs the
    regenerated measured spectra reproduces closure/classic_vs_ml chi2; (b) RCWA re-simulation of one
    fitted parameter set (as stored, 4 significant digits) gives a chi2 consistent with the fit."""
    E = evalset
    clo, ex, cv = _jload("closure.json"), _jload("examples.json"), _jload("classic_vs_ml.json")
    cchi = dict(zip(clo["methods"]["classic"]["rows"], clo["methods"]["classic"]["chi2"]))
    ps = {r["row"]: r["chi2"] for r in cv["classic_fit"]["per_sample"]}
    n = 0
    for c in ex["cases"]:
        if "params_classic" not in c:
            continue
        i = c["row"]
        assert np.abs(np.array(c["spectra"]["measured"]) - E["S_meas"][i]).max() < 2e-4
        a = recipe.gof(E["S_meas"][i], np.array(c["spectra"]["classic_rcwa"]))["chi2"]
        assert abs(a / cchi[i] - 1) < 0.01 and cchi[i] == ps[i], (i, a, cchi[i], ps[i])
        assert all(c["params_classic"][k] == 0 for k in ("bow_amp", "a2", "a3", "a4"))
        n += 1
    assert n >= 3
    c = next(c for c in ex["cases"] if c["row"] == 344)
    p = np.array([c["params_classic"][k] for k in V.PARAM_NAMES])
    chi = recipe.gof(E["S_meas"][344], spectra.simulate_params(p))["chi2"]
    assert cchi[344] - 0.05 < chi < cchi[344] + 0.5, (chi, cchi[344])
    if chi > 1.05 * cchi[344]:
        warn(f"classic row 344: re-simulating params_classic as stored (4 sig. digits) gives chi2 {chi:.3f} vs "
             f"fit {cchi[344]:.3f} - JSON rounding of the fitted parameters (e.g. t_ox to 0.1 nm) is not "
             "sufficient to reproduce the fit exactly")


@rcwa_mark
def test_ML6_closure_chi2_is_model_limitation(evalset):
    """Is the ML closure chi2 (~33) a model limitation or an evaluation artefact?  For a closure row:
    (a) the layering of the predicted frac conserves material volume (optical_layers residual small);
    (b) the alternative 'spec' layering gives the same order of chi2;
    (c) perturbing the TRUE structure by only the ML's own film-thickness errors already gives
        chi2 >> 1, i.e. errors of the ML's size are spectrally significant at this noise level;
    (d) the ML's surrogate chi2 after latent refinement is ~1 while the RCWA chi2 is >> 1 (WARN)."""
    E, ml = evalset, evalset["ml"]
    i = 15
    clo = _jload("closure.json")
    order = _closure_order(len(E["idx"]))
    srt = np.array(sorted(order))
    r = E["model"].predict(E["S_meas"][srt], refine=True)
    j = int(np.flatnonzero(srt == i)[0])
    f = r["frac"][j].astype(np.float64)
    L, th, info = V.optical_layers(f, return_info=True)
    assert np.abs(info["vol_residual"]).max() < 1e-3, info["vol_residual"]
    chi_mat = dict(zip(order, clo["methods"]["ml_refined"]["chi2"]))[i]
    L2, th2 = V.optical_layers(f, mode="spec")
    e, es, eb = spectra._eps_tables(spectra.WAVELENGTHS)
    J = rcwa.reflect_zero_order_multi(spectra.WAVELENGTHS, L2, th2, e, es, eb, V.PX, V.PY,
                                      angles=((0.0, 0.0), (65.0, 0.0)), harmonics=(2, 2), factorization="nv")
    chi_spec = recipe.gof(E["S_meas"][i], spectra.jones_to_channels(J[0], J[1]))["chi2"]
    assert 0.5 < chi_spec / chi_mat < 2, (chi_spec, chi_mat)
    pp = ml.extract_profile_pred(f[None])
    pt = V.extract_profile(V.voxelize(E["P"][i]))
    q = E["P"][i].copy()
    q[0] += pp["t_mask"][0] - pt["t_mask"]
    q[1] += pp["t_ox"][0] - pt["t_ox"]
    q[2] = max(0.0, q[2] + pp["d_rec"][0] - pt["d_rec"])
    chi_film = recipe.gof(E["S_meas"][i], spectra.simulate_params(q))["chi2"]
    assert chi_film > 3, chi_film
    s_after = float(r["chi2_after"][j])
    warn(f"ML closure row {i}: RCWA chi2 {chi_mat:.1f} (spec layering {chi_spec:.1f}); truth + only the ML film "
         f"errors -> chi2 {chi_film:.1f}; ML surrogate chi2 after latent refinement {s_after:.2f} -> the surrogate "
         f"F, not the evaluation, limits closure; refinement fits F, not RCWA")


def test_ML7_noise_robustness_monotonic():
    """noise_robustness.json: errors must not decrease (and IoU not increase) with the noise level; the
    level-1 entry must agree with metrics_test.json up to the independent noise draw."""
    nr, mt = _jload("noise_robustness.json"), _jload("metrics_test.json")
    lv = nr["levels"]
    assert lv == sorted(lv)
    for m, rows in nr["methods"].items():
        d = [r["D_eq_rmse_zpos"] for r in rows]
        io = [r["iou_mean"] for r in rows]
        assert all(b >= a - 0.01 for a, b in zip(d, d[1:])), (m, d)
        assert all(b <= a + 1e-3 for a, b in zip(io, io[1:])), (m, io)
        assert d[-1] > d[0], (m, d)
        r1 = rows[lv.index(1.0)]["D_eq_rmse_zpos"]
        assert abs(r1 - mt["methods"][m]["D_eq"]["rmse_zpos"]) < 0.05, (m, r1)


def test_ML8_sensitivity_crb_plausible():
    """sensitivity.json: CRB ordering (single-parameter <= marginal; prior <= no prior <= ...),
    classic-7 CRB << range, and the unobservable 13-parameter directions are physically sensible:
    no film-thickness/ellipticity content, no mask-diameter change, and an oxide hole-area change whose
    zeroth and first axial moments (hole volume, centroid) vanish relative to a cd_top change."""
    s = _jload("sensitivity.json")
    f13, c7 = s["full13"], s["classic7"]
    crb, crbp, crbs = (np.array(f13[k]) for k in ("crb_3sigma", "crb_3sigma_prior", "crb_3sigma_single"))
    assert np.all(crbs <= crb * (1 + 1e-6)) and np.all(crbp <= crb * (1 + 1e-6))
    assert np.all(crbp <= 3 * recipe.RANGE / np.sqrt(12) * (1 + 1e-6))
    assert np.all(np.array(c7["crb_rel_range"]) < 0.1), c7["crb_rel_range"]
    ev = np.sqrt(np.clip(f13["fisher_eig"], 0, None))
    assert f13["n_unobservable_dirs"] == int(np.sum(ev < 1)) == len(s["eig_vec_weakest3"])
    p0 = np.array([s["nominal"][k] for k in V.PARAM_NAMES])
    assert np.allclose(p0, recipe.NOMINAL)
    u = np.linspace(0, 1, 2001)
    x = 2 * u - 1
    D0 = V.oxide_diameter(p0, u)

    def moments(dp):
        dD = (V.oxide_diameter(p0 + 1e-3 * dp, u) - D0) / 1e-3
        dD /= np.abs(dD).max()
        dA = D0 * dD
        return np.array([np.trapezoid(dA * np.polynomial.legendre.Legendre.basis(j)(x), u)
                         for j in range(2)]) / np.trapezoid(np.abs(dA), u), dD

    ref, _ = moments(np.eye(13)[3])                    # pure cd_top: moment 0 = 1
    for v in s["eig_vec_weakest3"][:2]:
        dp = np.array(v) * recipe.RANGE
        assert np.abs(np.array(v)[[0, 1, 2, 12]]).max() < 1e-2, v
        m, dD = moments(dp)
        assert abs(dp[3] + dp[11]) / np.abs(dp).max() < 0.05        # mask diameter unchanged
        assert np.abs(m).max() < 0.05 * abs(ref[0]), (m, ref)


def test_ML9_summary_matches_detail_files():
    """Headline numbers in summary.json == the detailed result files."""
    sm = _jload("summary.json")
    mt, cv, clo, nr, se = (_jload(n) for n in ("metrics_test.json", "classic_vs_ml.json", "closure.json",
                                               "noise_robustness.json", "sensitivity.json"))
    bad = []

    def eq(a, b, tag):
        if not (a == b or (a is not None and b is not None and abs(a - b) <= 1e-9 + 5e-4 * abs(b))):
            bad.append(f"{tag}: summary {a} vs detail {b}")

    for src, part in ((mt, "test_set"), (cv, "classic_subset")):
        for m, h in sm[part].items():
            v = src["methods"][m]
            eq(h["n"], v["n"], f"{part}.{m}.n")
            eq(h["iou_mean"], v["iou"]["mean"], f"{part}.{m}.iou")
            eq(h["D_eq_rmse_zpos"], v["D_eq"]["rmse_zpos"], f"{part}.{m}.D_eq")
            eq(h["D_eq_bias_zpos"], v["D_eq"]["bias_zpos"], f"{part}.{m}.bias")
            for f in ("t_mask", "t_ox", "d_rec"):
                eq(h[f + "_rmse"], v["films"][f]["rmse"], f"{part}.{m}.{f}")
    for m, v in sm["closure_chi2_median"].items():
        eq(v, clo["methods"][m]["chi2_median"], f"closure.{m}")
        if "chi2" in clo["methods"][m]:                       # list entries are rounded to 4 digits
            med = float(np.median(clo["methods"][m]["chi2"]))
            if abs(v - med) > 2e-3 * abs(med):
                bad.append(f"closure.{m}: summary median {v} vs median of the per-row list {med}")
    eq(sm["closure_truth_chi2_median"], clo["truth_reference"]["chi2_median"], "closure.truth")
    for m, rows in nr["methods"].items():
        for r in rows:
            eq(sm["noise_D_eq_rmse_zpos"][m][str(r["level"])], r["D_eq_rmse_zpos"], f"noise.{m}.{r['level']}")
    for k, v in sm["classic_subset_by_bow"].items():
        for m, x in v.items():
            eq(x, cv["stratified"][k][m]["D_eq_rmse_zpos"], f"strata.{k}.{m}")
    ss = sm["sensitivity"]
    eq(ss["n_unobservable_dirs13"], se["full13"]["n_unobservable_dirs"], "sens.n_unobs")
    for k, v in ss["crb3_prior13"].items():
        eq(v, se["full13"]["crb_3sigma_prior"][V.PARAM_NAMES.index(k)], f"sens.crb3_prior.{k}")
    for k, v in ss["crb3_classic7"].items():
        eq(v, se["classic7"]["crb_3sigma"][se["classic7"]["param_names"].index(k)], f"sens.crb3_classic7.{k}")
    assert [w["name"] for w in se["full13"]["weak"]] == ss["weak13"]
    assert sm["layering"] == spectra.LAYERING and sm["factorization"] == spectra.FACTORIZATION
    assert not bad, bad


# =============================================================================================
# 9. Hybrid recipe (round 2b): scripts/04_hybrid.py -> results/hybrid.json
# =============================================================================================
def test_H1_hybrid_no_leakage_static():
    """Leakage checks that need no RCWA: prior calibrated on the VALIDATION split only (disjoint from
    test), the measured spectra are 03's seed-0 noisy spectra (match examples.json), the evaluated rows
    are the classic subset, and the fit task payload carries no truth (source inspection)."""
    _need_full_db()
    h, summ, cv, ex = (_jload(n) for n in ("hybrid.json", "summary.json", "classic_vs_ml.json", "examples.json"))
    cal = h["recipe"]["calibration"]
    assert cal["split"] == "val" and cal["n"] == 96, cal
    assert h["seed"] == summ["seed"] and h["rows"] == cv["rows"] and h["full_subset"]
    d = np.load(DB_FULL)
    test_idx, val_idx = np.flatnonzero(d["split"] == 2), np.flatnonzero(d["split"] == 1)[:cal["n"]]
    assert not set(test_idx) & set(val_idx)
    S_meas = spectra.add_noise(d["spectra"].astype(float)[test_idx], np.random.default_rng(int(h["seed"])), 1.0)
    for c in ex["cases"]:
        assert np.abs(np.array(c["spectra"]["measured"]) - S_meas[c["row"]]).max() < 2e-4
    code = open(os.path.join(ROOT, "scripts", "04_hybrid.py")).read()
    # the hybrid / projection tasks are built only from S_meas, ML outputs and sigma (no P / S_true)
    line = next(ln for ln in code.splitlines() if 'tasks.append(("hybrid"' in ln)
    assert "S_meas[i]" in line and "P[" not in line and "S_true" not in line, line
    assert "P_all[iv]" in code and "split == 1" in code          # calibration uses val truth only


@rcwa_mark
def test_H2_hybrid_fit_reproduced_truth_free(evalset):
    """Reproduce the hybrid fit of row 15 WITHOUT any access to the truth (ML predict on the same
    24-row batch -> projection -> RCWA LM with the stored val-calibrated prior sigma), then
    (a) chi2 and prior chi2 equal hybrid.json, (b) independent RCWA re-simulation of the fitted params
    gives the same chi2, (c) D_eq RMSE (z>0) vs extract_profile(voxelize(true)) equals hybrid.json,
    (d) fitted params inside the fit bounds and accepted by voxel.validate_params,
    (e) the error is not below the Bayesian CRB (data + ML prior) by more than chance allows."""
    E, ml = evalset, evalset["ml"]
    h = _jload("hybrid.json")
    rows = [int(r) for r in h["rows"]]
    i = 15
    sd = np.array([h["recipe"]["prior_sigma"][k] for k in V.PARAM_NAMES])
    r = E["model"].predict(E["S_meas"][np.array(rows)], refine=True)
    j = rows.index(i)
    starts = [recipe.init_from_profile(ml.extract_profile_pred(r["frac"][j])), np.clip(r["params_hat"][j], recipe.LO, recipe.HI)]
    p0 = recipe.project_to_params(r["frac"][j], starts=starts)["params"]
    fit = recipe.refine(E["S_meas"][i], p0, list(range(13)), level=1.0, max_nfev=h["recipe"]["max_nfev"],
                        harmonics=(2, 2), prior_mu=p0, prior_sigma=sd)
    ps = {q["row"]: q for q in h["hybrid_fit"]["per_sample"]}[i]
    p = fit["params"]
    assert abs(fit["chi2"] / ps["chi2"] - 1) < 2e-3 and abs(fit["chi2_init"] / ps["chi2_init"] - 1) < 2e-3
    assert abs(fit["prior_chi2"] - ps["prior_chi2"]) < 1e-2 * max(1, ps["prior_chi2"])
    chi = recipe.gof(E["S_meas"][i], spectra.simulate_params(p))["chi2"]
    assert abs(chi - fit["chi2"]) < 1e-6 and 0.5 < chi < 2
    ZC = V.z_centers()
    e = (V.extract_profile(V.voxelize(p))["D_eq"] - V.extract_profile(V.voxelize(E["P"][i]))["D_eq"])[ZC > 0]
    rm = float(np.sqrt(np.nanmean(e ** 2)))
    assert abs(rm - ps["D_eq_rmse_zpos"]) < 1e-3, (rm, ps["D_eq_rmse_zpos"])
    assert np.all(p >= recipe.FIT_LO) and np.all(p <= recipe.FIT_HI)
    V.validate_params(p)
    Jw = recipe.Whitener(recipe._sim(p))(recipe.jacobian(p))
    C = np.linalg.inv(Jw.T @ Jw + np.diag(1 / sd ** 2))
    G = np.nan_to_num(recipe.profile_jacobian(p)["D_eq"][ZC > 0])
    crb = float(np.sqrt(np.mean(np.einsum("zi,ij,zj->z", G, C, G))))
    assert rm > 0.25 * crb, (rm, crb)          # far below the CRB would hint at truth leakage


def test_H3_hybrid_json_consistent():
    """hybrid.json internal consistency and summary.json 'hybrid' block; chi2 near the noise floor."""
    h, sm = _jload("hybrid.json"), _jload("summary.json")
    m = h["methods"]["hybrid"]
    ch = np.array([q["chi2"] for q in h["hybrid_fit"]["per_sample"]])
    assert m["n"] == len(ch) == 24
    assert abs(np.median(ch) - h["hybrid_fit"]["chi2"]["median"]) < 2e-3 * h["hybrid_fit"]["chi2"]["median"]
    assert ch.max() < 2 and 0.8 < np.median(ch) < 1.2
    hb = sm["hybrid"]["classic_subset"]
    for k, v in (("iou_mean", m["iou"]["mean"]), ("D_eq_rmse_zpos", m["D_eq"]["rmse_zpos"]),
                 ("t_ox_rmse", m["films"]["t_ox"]["rmse"])):
        assert abs(hb[k] - v) <= 5e-4 * abs(v), (k, hb[k], v)
    assert abs(sm["hybrid"]["closure_chi2_median"] - h["hybrid_fit"]["chi2"]["median"]) < 1e-3
    ps = np.array([q["D_eq_rmse_zpos"] for q in h["hybrid_fit"]["per_sample"]])
    assert np.all(ps < m["per_sample_D_eq_zpos_rmse"]["max"] + 1e-3)


def test_H5_hybrid_fairness_caveat_stated():
    """The hybrid's 13-parameter generator is the SAME model family as the truth (no model error by
    construction), classic is a trapezoid.  The caveat must be stated where the 0.83 nm headline is
    reported (metrology report AND the machine-readable outputs that feed the dashboard)."""
    rep = open(os.path.join(ROOT, "reports", "metrology_expert.md"), encoding="utf-8").read()
    assert "공정성" in rep and "같은 모형 족" in rep
    h, sm = _jload("hybrid.json"), _jload("summary.json")
    blob = (str(h.get("recipe")) + str(sm.get("hybrid"))).lower()
    if not any(w in blob for w in ("same model family", "same generator", "caveat", "모형 족", "공정")):
        warn("fairness caveat (hybrid generator == truth family, classic = trapezoid) is only in "
             "reports/metrology_expert.md section 10; hybrid.json / summary.json['hybrid'] (dashboard inputs) "
             "carry no caveat field")
