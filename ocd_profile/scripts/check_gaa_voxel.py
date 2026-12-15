#!/usr/bin/env python
"""GAA voxel 자가 검증 (담당: ocd-voxel-expert). 프로젝트 루트에서:

  .venv/bin/python scripts/check_gaa_voxel.py                      # basic + profile (빠름)
  .venv/bin/python scripts/check_gaa_voxel.py --sections optical --n 30 --harm 3,2 --workers 2
  .venv/bin/python scripts/check_gaa_voxel.py --sections smooth,noise --harm 1,1
(스레드 1개로 고정: OMP/OPENBLAS/VECLIB/MKL_NUM_THREADS=1 을 스크립트가 기본 설정, 동시 프로세스 <= 2)

basic   : 분율 합·범위, x·y 대칭(비트), _rects == gaa_geometry.slice_rects, 물질별 부피 보존
          (slice_rects 면적의 Gauss-Legendre z 적분 vs voxel 합), 속도, 입력 검증, 극단 구조
profile : extract_profile(voxelize(p)) vs reference_profile(p) (nsub 200 / 20000),
          logic_metrics(추출) vs true_metrics(p) 지표별 최대 오차, 노이즈 voxel 안정성
optical : exact_layers 기준 대비 optical_layers / isotropic_layers RCWA 스펙트럼 차이 (노이즈 σ 단위),
          층 수, 부피 보존
smooth  : t_sh·t_gap·cd_bot·isp_off 를 NOMINAL ±0.1 nm 0.01 nm 간격 스윕 -> 0.02 nm 1차차분 max/median
          (<= 1.5), FD Jacobian h=0.02 vs 0.01 상대차 (<= 0.5 %), voxel 경로 vs exact 경로
noise   : 노이즈 섞인 voxel 에서 optical_layers 부피 보존·층 수·대칭·CPU 시간
"""
from __future__ import annotations

import argparse
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from ocdvox import gaa_geometry as G  # noqa: E402
from ocdvox import gaa_voxel as V  # noqa: E402

PROF_KEYS = ("a_u", "lg_c", "isp_c", "w_c", "res_c", "lt_e", "sp_e", "si_c")


# --------------------------------------------------------------------------- structures
def extreme_structs() -> dict:
    """경계 케이스 (모두 validate_params 통과)."""
    N = G.NOMINAL.copy()
    cases = {}

    def mk(name, **kv):
        p = N.copy()
        for k, v in kv.items():
            p[G.PARAM_NAMES.index(k)] = v
        G.validate_params(p)
        cases[name] = p

    mk("thin_sheet_gap", t_sh=5.0, t_gap=8.0)
    mk("thick_sheet_gap", t_sh=7.0, t_gap=11.0, h_tr=34.0)
    mk("hsf_min", h_sf=2.0)                       # z=0 과 z_sti 가 같은/이웃 슬라이스
    mk("hsf_2.3", h_sf=2.3)
    mk("hsf_max", h_sf=10.0)
    mk("swa_86", swa=86.0, cd_bot=17.0)           # 강한 테이퍼
    mk("swa_90.5", swa=90.5, cd_bot=13.0)
    mk("foot_max", foot=2.5, foot_h=2.0)
    mk("notch", foot=-1.5, foot_h=5.0)
    mk("wtap_max_wide", w_sh=36.0, w_tap=6.0)
    mk("narrow", w_sh=16.0, w_tap=0.0)
    mk("res_max", w_sh=30.0, res_w=10.0)
    mk("isp_skew", isp_off=1.0, isp_tilt=1.0, isp_crv=1.0, t_spc=7.5, cd_bot=17.0)
    mk("on_grid", t_sh=5.0, t_gap=10.0, h_tr=25.0, h_sf=5.0)  # 계면이 슬라이스 경계 위
    return cases


def struct_set(n: int, seed: int = 11) -> dict:
    rng = np.random.default_rng(seed)
    out = {"NOMINAL": G.NOMINAL.copy()}
    for i, p in enumerate(G.sample_params(rng, n)):
        out[f"rand{i:02d}"] = p
    out.update(extreme_structs())
    return out


# --------------------------------------------------------------------------- basic
def analytic_volumes(p, ngl: int = 24) -> np.ndarray:
    """slice_rects 의 물질별 사분면 면적을 수평 계면 사이 조각마다 Gauss-Legendre 로 z 적분 -> 셀 부피 (5,)."""
    bps = G.layer_breakpoints(p)
    cuts = np.unique(np.concatenate([[G.Z_TOP, G.Z_BOT], bps[(bps < G.Z_TOP) & (bps > G.Z_BOT)]]))[::-1]
    x, w = np.polynomial.legendre.leggauss(ngl)
    vol = np.zeros(G.N_MAT)
    for a, b in zip(cuts[:-1], cuts[1:]):
        for xi, wi in zip(x, w):
            z = 0.5 * (a + b) + 0.5 * (a - b) * xi
            for X0, X1, Y0, Y1, m in G.slice_rects(p, z):
                vol[m] += 0.5 * (a - b) * wi * (X1 - X0) * (Y1 - Y0) * 4.0
    return vol


def check_basic(structs: dict):
    print("=== [basic] 분율·대칭·직사각형·부피·속도 ===")
    worst = dict(sum=0.0, neg=0.0, over=0.0, symx=0, symy=0, rect=0.0, vol=0.0)
    rng = np.random.default_rng(3)
    for name, p in structs.items():
        f = V.voxelize(p)
        assert f.dtype == np.float32 and f.shape == (G.NZ, G.NY, G.NX, G.N_MAT)
        worst["sum"] = max(worst["sum"], float(np.abs(f.astype(np.float64).sum(-1) - 1).max()))
        worst["neg"] = min(worst["neg"], float(f.min()))
        worst["over"] = max(worst["over"], float(f.max() - 1))
        worst["symx"] += int(np.any(f != f[:, :, ::-1]))
        worst["symy"] += int(np.any(f != f[:, ::-1]))
        # _rects == slice_rects (같은 z 에서 사분면 분율 지도 비교)
        d = G.derived(p)
        for z in rng.uniform(G.Z_BOT, G.Z_TOP, 25):
            q1 = V._quadrant_maps(p, d, np.array([z]), np.array([1.0]), np.array([0]), 1)[0]
            q2 = np.zeros_like(q1)
            for X0, X1, Y0, Y1, m in G.slice_rects(p, z):
                q2[..., m] += np.outer(V._overlap(np.array(Y0), np.array(Y1), V._QYE),
                                       V._overlap(np.array(X0), np.array(X1), V._QXE)) / (G.DXV * G.DYV)
            worst["rect"] = max(worst["rect"], float(np.abs(q1 - q2).max()))
        va = analytic_volumes(p)
        vv = f.astype(np.float64).sum((0, 1, 2)) * G.DXV * G.DYV * G.DZ
        worst["vol"] = max(worst["vol"], float(np.abs(va - vv).max() / (G.PX * G.PY * (G.Z_TOP - G.Z_BOT))))
    n = len(structs)
    print(f"  구조 {n}개 (NOMINAL + 무작위 + 극단 {len(extreme_structs())}개)")
    print(f"  |Σ_m f - 1| max            : {worst['sum']:.2e}")
    print(f"  min f, max f - 1           : {worst['neg']:.2e}, {worst['over']:.2e}")
    print(f"  x / y 거울 대칭 위반 구조 수 : {worst['symx']} / {worst['symy']}  (비트 비교)")
    print(f"  _rects vs slice_rects 분율 max 차 (25 z/구조) : {worst['rect']:.2e}")
    print(f"  물질별 부피 |voxel - 해석| max / 격자 부피 : {worst['vol']:.2e}  (float32 반올림 수준 ~1e-7)")
    # 속도
    P = np.stack(list(structs.values()))
    V.voxelize(P[0])
    t = time.process_time()
    for p in P:
        V.voxelize(p)
    dt = (time.process_time() - t) / len(P)
    t = time.process_time()
    for p in P[:10]:
        V.optical_layers(V.voxelize(p))
    dto = (time.process_time() - t) / 10 - dt
    t = time.process_time()
    for p in P[:10]:
        V.exact_layers(p)
    dte = (time.process_time() - t) / 10
    print(f"  속도(CPU): voxelize {dt * 1e3:.1f} ms/구조, optical_layers {dto * 1e3:.1f} ms, exact_layers {dte * 1e3:.1f} ms")
    # 입력 검증
    bad = G.NOMINAL.copy(); bad[0] = -1.0
    try:
        V.voxelize(bad)
        print("  입력 검증: 실패 (ValueError 없음)")
    except ValueError:
        print("  입력 검증: t_sh<0 -> ValueError OK")
    return worst


# --------------------------------------------------------------------------- profile / metrics
def check_profile(structs: dict):
    print("=== [profile] extract_profile vs reference_profile, 지표 vs true_metrics ===")
    dp200 = {k: 0.0 for k in PROF_KEYS}
    dpfine = {k: 0.0 for k in PROF_KEYS}
    rows = []
    for name, p in structs.items():
        f = V.voxelize(p)
        pr = V.extract_profile(f)
        r200 = G.reference_profile(p)
        rfin = G.reference_profile(p, nsub=20000)
        for k in PROF_KEYS:
            a = np.nan_to_num(pr[k], nan=-99.0)
            dp200[k] = max(dp200[k], float(np.abs(a - np.nan_to_num(r200[k], nan=-99.0)).max()))
            dpfine[k] = max(dpfine[k], float(np.abs(a - np.nan_to_num(rfin[k], nan=-99.0)).max()))
        mv = G.logic_metrics(pr)
        mr = G.logic_metrics(r200)
        mt = G.true_metrics(p)
        rows.append((name, mv, mr, mt))
    print("  profile 키별 max |추출 - reference_profile|  (nsub=200 기본 / nsub=20000)")
    for k in PROF_KEYS:
        print(f"    {k:6s} {dp200[k]:.4f} / {dpfine[k]:.5f}")
    print("    (기준 profile 의 중점 규칙 오차 ~DZ/nsub x 폭; nsub 를 늘리면 voxel 추출값으로 수렴 = voxel 이 정확)")
    ok = np.mean([r[1]["ok"] for r in rows])
    print(f"  logic_metrics ok 비율 (voxel 추출): {ok:.2f}")
    print("  지표          |voxel추출-true| max   rms     |voxel추출-ref200| max   3σ한계   한계대비")
    worst_ratio = 0.0
    for k in G.METRIC_NAMES:
        mv = np.array([r[1][k] for r in rows], float)
        mr = np.array([r[2][k] for r in rows], float)
        mt = np.array([r[3][k] for r in rows], float)
        e = np.abs(mv - mt)
        e2 = np.abs(mv - mr)
        lim = G.CONTROL_LIMITS.get(k, np.nan)
        ratio = np.nanmax(e) / lim if np.isfinite(lim) else np.nan
        if np.isfinite(ratio):
            worst_ratio = max(worst_ratio, ratio)
        print(f"    {k:12s} {np.nanmax(e):10.4f} {np.sqrt(np.nanmean(e ** 2)):8.4f}   {np.nanmax(e2):12.4f}"
              f"        {lim:5.2f}   {ratio:6.1%}")
    print(f"  최대 (오차/3σ한계) = {worst_ratio:.1%}")

    # 노이즈 voxel 안정성
    rng = np.random.default_rng(5)
    f = V.voxelize(G.NOMINAL).astype(np.float64)
    for sig in (0.01, 0.05, 0.1):
        fn = f + sig * rng.standard_normal(f.shape)
        fn[..., 0] += 0.02  # 합 != 1
        pr = V.extract_profile(fn)
        prc = V.extract_profile(V.clean_frac(fn))
        m = G.logic_metrics(prc)
        finite = all(np.all(np.isfinite(pr[k][pr["a_u"] < 0.99])) for k in PROF_KEYS)
        dl = abs(m["Lg_gap2"] - G.true_metrics(G.NOMINAL)["Lg_gap2"]) if m["ok"] else np.nan
        print(f"  노이즈 σ={sig:.2f}: profile 유한={finite}, clean_frac 후 지표 ok={m['ok']}, |ΔLg_gap2|={dl:.3f} nm")
    return rows


# --------------------------------------------------------------------------- optical
_EPS = {}


def _spec(lay, th, harm):
    from ocdvox import materials, rcwa, spectra
    wl = spectra.WAVELENGTHS
    if "e" not in _EPS:
        names = list(G.MATERIALS)
        try:
            e = materials.eps_table(wl, names=names)
        except Exception:  # SiGe 미지원 시 Si 로 대체 (개발용)
            names[G.SIGE] = "Si"
            e = materials.eps_table(wl, names=names)
            print("  [경고] SiGe -> Si 대체")
        _EPS["e"] = (e, np.ones(wl.size, complex), materials.eps("Si", wl))
    e, one, esub = _EPS["e"]
    J = rcwa.reflect_zero_order_multi(wl, lay, th, e, one, esub, G.PX, G.PY, angles=((0.0, 0.0), (65.0, 0.0)),
                                      harmonics=harm, factorization="nv", symmetry=True)
    return spectra.jones_to_channels(J[0], J[1])


def _opt_job(args):
    name, p, meth, harm = args
    t = time.process_time()
    if meth == "exact":
        lay, th = V.exact_layers(p)
    elif meth == "exact_fine":
        lay, th = V.exact_layers(p, dz_max=0.25)
    elif meth == "optical":
        lay, th = V.optical_layers(V.voxelize(p))
    elif meth == "iso":
        lay, th = V.isotropic_layers(V.voxelize(p))
    else:
        raise ValueError(meth)
    S = _spec(lay, th, harm)
    return name, meth, S, len(th), time.process_time() - t


def check_optical(structs: dict, harm, workers: int, methods=("exact", "optical", "iso"), out=None):
    from concurrent.futures import ProcessPoolExecutor
    from ocdvox import spectra
    print(f"=== [optical] RCWA harmonics {harm}, NV, 0°+65°: 기준 exact_layers 대비 |ΔS|/σ ===")
    for name, p in list(structs.items())[:3]:
        lay, th, info = V.optical_layers(V.voxelize(p), return_info=True)
        print(f"  {name}: optical_layers 부피 잔차 {info['vol_residual']:.1e} nm, 층 {info['n_layers']},"
              f" exact {len(V.exact_layers(p)[1])}, iso {len(V.isotropic_layers(V.voxelize(p))[1])}")
    jobs = [(n, p, m, harm) for n, p in structs.items() for m in methods]
    res = {}
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for n, m, S, L, dt in ex.map(_opt_job, jobs):
            res[(n, m)] = (S, L, dt)
    print(f"  RCWA {len(jobs)}회, {time.time() - t0:.0f} s (workers={workers})")
    table = {m: [] for m in methods if m != "exact"}
    print(f"  {'구조':16s} " + " ".join(f"{m + ' max/med σ (L)':>30s}" for m in table))
    for n in structs:
        S0 = res[(n, "exact")][0]
        sig = spectra.noise_sigma(S0)
        cells = []
        for m in table:
            S, L, dt = res[(n, m)]
            e = np.abs(S - S0) / sig
            table[m].append((e.max(), np.median(e), L, e.max(axis=1)))
            cells.append(f"{e.max():8.3f} / {np.median(e):7.4f} ({L:3d})")
        print(f"  {n:16s} " + " ".join(f"{c:>30s}" for c in cells))
    print("  --- 요약 (전체 구조) ---")
    for m, v in table.items():
        mx = np.array([a[0] for a in v]); md = np.array([a[1] for a in v]); L = np.array([a[2] for a in v])
        ch = np.max([a[3] for a in v], axis=0)
        print(f"  {m:10s}: 최악 {mx.max():.3f}σ ({list(structs)[int(mx.argmax())]}), 구조별 최대의 중앙값 {np.median(mx):.3f}σ,"
              f" 점별 중앙값의 중앙값 {np.median(md):.4f}σ, 층 수 {L.min()}–{L.max()} (중앙 {int(np.median(L))});"
              f" 채널별 최악 {dict(zip(spectra.CHANNELS, np.round(ch, 3)))}")
    L0 = np.array([res[(n, 'exact')][1] for n in structs])
    print(f"  exact_layers 층 수 {L0.min()}–{L0.max()}")
    if out:
        np.savez(out, names=np.array(list(structs)), methods=np.array(list(methods)),
                 spectra=np.array([[res[(n, m)][0] for m in methods] for n in structs]),
                 layers=np.array([[res[(n, m)][1] for m in methods] for n in structs]))
    return table


# --------------------------------------------------------------------------- smoothness
def _sweep_job(args):
    p, harm, path = args
    lay, th = V.optical_layers(V.voxelize(p)) if path == "voxel" else V.exact_layers(p)
    return _spec(lay, th, harm), len(th)


# (파라미터, 중심): NOMINAL 은 gap2 상면이 슬라이스 경계 위(최악), cd_bot 16.26 은 광학 전문가 보고 지점
SWEEP_PARAMS = (("t_sh", 6.0), ("t_gap", 9.5), ("cd_bot", 16.26), ("isp_off", 0.0))


def check_layer_smooth():
    """RCWA 없이 층 출력 자체의 연속성: 0.01 nm 격자로 펼친 조성의 단계별 변화량 max/median (15 파라미터)."""
    print("=== [lsmooth] optical_layers 출력 연속성 (0.01 nm z 격자 조성, 0.01 nm 스윕 21점) ===")
    zs = G.Z_TOP - 0.01 * (np.arange(12000) + 0.5)

    def fine(l, t):
        zb = G.Z_TOP - np.cumsum(t)
        return l[np.minimum(np.searchsorted(-zb, -zs), len(t) - 1)]
    worst = 0.0
    for i, name in enumerate(G.PARAM_NAMES):
        c0 = 16.26 if name == "cd_bot" else G.NOMINAL[i]
        if name == "res_w":
            c0 = 4.0
        F = []
        for v in c0 + 0.01 * (np.arange(21) - 10):
            p = G.NOMINAL.copy(); p[i] = v
            if name == "res_w":
                p[2] = 26.0
            l, t = V.optical_layers(V.voxelize(p))
            F.append(fine(l, t))
        D = np.abs(np.diff(np.array(F), axis=0)).sum(-1).mean((2, 3)).sum(1)
        r = D.max() / max(np.median(D), 1e-300) if np.median(D) > 0 else 1.0
        worst = max(worst, r)
        print(f"  {name:8s} @{c0:7.2f}: max/median {r:6.3f}")
    print(f"  최악 {worst:.3f}")


def check_smooth(harm, workers, paths=("voxel", "exact"), npts=21, step=0.01):
    """연속성 (SPEC v1.3 F1 기준 준용): NOMINAL 중심 ±0.1 nm 를 0.01 nm 간격 21점으로 훑는다.
    (a) 0.02 nm 간격 1차차분 |ΔS|/σ (L2) 의 max/median <= 1.5,
    (b) 중심에서 FD Jacobian h=0.02 vs h/2=0.01 상대차 <= 0.5 %."""
    from concurrent.futures import ProcessPoolExecutor
    from ocdvox import spectra
    print(f"=== [smooth] 연속성: 0.02 nm 1차차분 max/median, FD h vs h/2 (harmonics {harm}) ===")
    jobs, meta = [], []
    for pname, c0 in SWEEP_PARAMS:
        i = G.PARAM_NAMES.index(pname)
        vals = c0 + step * (np.arange(npts) - npts // 2)
        for path in paths:
            for v in vals:
                p = G.NOMINAL.copy(); p[i] = v
                jobs.append((p, harm, path))
            meta.append((pname, path, vals))
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_sweep_job, jobs))
    j = 0
    res = {}
    for pname, path, vals in meta:
        Ss = np.array([o[0] for o in out[j:j + len(vals)]]); Ls = [o[1] for o in out[j:j + len(vals)]]; j += len(vals)
        c = len(vals) // 2
        sig = spectra.noise_sigma(Ss[c])
        S2 = Ss[::2]                                         # 0.02 nm 간격
        nrm = np.sqrt(((np.diff(S2, axis=0) / sig) ** 2).sum((1, 2)))
        ratio = nrm.max() / np.median(nrm)
        Jh = (Ss[c + 2] - Ss[c - 2]) / (4 * step) / sig
        Jh2 = (Ss[c + 1] - Ss[c - 1]) / (2 * step) / sig
        fd = np.sqrt(((Jh - Jh2) ** 2).sum()) / np.sqrt((Jh2 ** 2).sum())
        res[(pname, path)] = (ratio, fd)
        print(f"  {pname:8s} {path:6s}: 1차차분 max/median {ratio:6.3f} (단계당 median {np.median(nrm):.3f}σ),"
              f" FD h vs h/2 {fd * 100:6.3f} %, 층 수 {min(Ls)}–{max(Ls)}")
    return res


def check_noise():
    print("=== [noise] 노이즈 voxel 에서 optical_layers ===")
    rng = np.random.default_rng(9)
    f = V.voxelize(G.NOMINAL).astype(np.float64)
    for sig in (0.02, 0.05, 0.1):
        fn = V.clean_frac(f + sig * rng.standard_normal(f.shape))
        t0 = time.process_time()
        lay, th, info = V.optical_layers(fn, return_info=True)
        dt = time.process_time() - t0
        print(f"  σ={sig}: 부피 잔차 {info['vol_residual']:.1e} nm, 층 {info['n_layers']}, min 분율 {lay.min():.1e},"
              f" |합-1| {np.abs(lay.sum(-1) - 1).max():.1e}, 대칭 x/y {np.abs(lay - lay[:, :, ::-1]).max():.1e}/"
              f"{np.abs(lay - lay[:, ::-1]).max():.1e}, CPU {dt:.2f} s")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="basic,profile")
    ap.add_argument("--n", type=int, default=30, help="무작위 구조 수")
    ap.add_argument("--harm", default="3,2")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--methods", default="exact,optical,iso")
    ap.add_argument("--paths", default="voxel,exact", help="smooth 경로")
    ap.add_argument("--no-extreme", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    harm = tuple(int(x) for x in a.harm.split(","))
    structs = struct_set(a.n)
    if a.no_extreme:
        structs = {k: v for k, v in structs.items() if k not in extreme_structs()}
    secs = a.sections.split(",")
    if "basic" in secs:
        check_basic(structs)
    if "profile" in secs:
        check_profile(structs)
    if "optical" in secs:
        check_optical(structs, harm, a.workers, tuple(a.methods.split(",")), a.out)
    if "smooth" in secs:
        check_smooth(harm, a.workers, tuple(a.paths.split(",")))
    if "lsmooth" in secs:
        check_layer_smooth()
    if "noise" in secs:
        check_noise()


if __name__ == "__main__":
    main()
