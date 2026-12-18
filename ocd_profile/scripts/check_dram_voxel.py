#!/usr/bin/env python
"""DRAM BCAT voxel 자가 검증 (담당: ocd-voxel-expert). 프로젝트 루트에서:

  .venv/bin/python scripts/check_dram_voxel.py                       # basic + profile (빠름)
  .venv/bin/python scripts/check_dram_voxel.py --sections optical --n 30 --harm 3,2 --workers 2
  .venv/bin/python scripts/check_dram_voxel.py --sections smooth      # voxel·optical_layers 출력 연속성 (RCWA 없음)
  .venv/bin/python scripts/check_dram_voxel.py --sections ssmooth --harm 3,2   # 스펙트럼 연속성 (선택)
(BLAS 스레드 1개 고정, 동시 프로세스 <= 2)

basic   : 분율 합·범위, x·y 대칭(비트), 물질별 부피 보존 (slice_rects 면적의 조밀한 z 적분 vs voxel 합),
          voxelize 적분 수렴 (기본 vs 조밀), 속도, 입력 검증
profile : extract_profile(voxelize(p)) vs reference_profile(p) (nsub 200 / 4000),
          dram_metrics(추출) vs true_metrics(p) 지표별 최대 오차 (관리 한계 대비 %), NOMINAL·극단·무작위 200
optical : exact_layers 기준 대비 optical_layers / isotropic_layers RCWA 스펙트럼 차이 (노이즈 σ 단위),
          층 수, RCWA CPU 시간, 부피 보존
smooth  : 13 파라미터 각각 0.02 nm (swa 0.01°, bow_pos·rnd 0.0005) 스텝 21점 -> voxel 분율과 optical_layers 출력
          (층 구조의 정확한 ∫Σ|Δc|dz) 1차차분 max/median (<= 1.5)
smooth_edge : 계면이 슬라이스 경계를 지나는 곳·게이트 전이 근처 스윕 (같은 기준)
ssmooth : 선택 파라미터의 스펙트럼 1차차분 max/median, FD h vs h/2 (voxel 경로)
noise   : 노이즈 섞인 voxel 에서 optical_layers 층 수·부피·대칭 (ref_eps 0 / 0.04)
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

from ocdvox import dram_geometry as D  # noqa: E402
from ocdvox import dram_voxel as V  # noqa: E402

PROF_KEYS = ("a_u",) + D.PROFILE_KEYS


# --------------------------------------------------------------------------- structures
def extreme_structs() -> dict:
    """경계 케이스 (모두 validate_params 통과)."""
    N = D.NOMINAL.copy()
    cases = {}

    def mk(name, **kv):
        p = N.copy()
        for k, v in kv.items():
            p[D.PARAM_NAMES.index(k)] = v
        D.validate_params(p)
        cases[name] = p

    mk("rnd0_flat", rnd=0.0)                           # 평평한 바닥 (라운딩 0)
    mk("rnd_max", rnd=1.2)
    mk("pad_thin", t_pad=3.0)                          # 패드 < DZ: SiN/SiO2/Si 3상이 한 슬라이스
    mk("pad_thick", t_pad=8.0, t_hm=32.0)
    mk("bow_max", bow=2.5, bow_pos=0.35)
    mk("neck", bow=-1.0, bow_pos=0.5)
    mk("swa90_flat", swa=90.0, bow=0.0, rnd=0.0)       # 수직 벽 + 평평한 바닥
    mk("swa88_deep", swa=88.0, d_si=135.0, h_fin=45.0, cd_top=23.0)
    mk("hfin_min", h_fin=15.0, rnd=1.2)
    mk("dcd_sti_max", dcd_sti=3.0, hm_dcd=-2.0)
    mk("aa_tap0", aa_tap=0.0, w_aa=12.0)
    mk("aa_wide", w_aa=18.0, aa_tap=4.0)
    mk("on_grid", t_hm=25.0, t_pad=5.0, d_si=120.0, h_fin=30.0)   # 계면이 슬라이스 경계 위
    return cases


def struct_set(n: int, seed: int = 11, extremes: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    out = {"NOMINAL": D.NOMINAL.copy()}
    for i, p in enumerate(D.sample_params(rng, n)):
        out[f"rand{i:03d}"] = p
    if extremes:
        out.update(extreme_structs())
    return out


# --------------------------------------------------------------------------- basic
def analytic_volumes(p, n: int = 400) -> np.ndarray:
    """slice_rects_arrays 의 물질별 사분면 면적을 조각(layer_breakpoints 사이)마다 조밀하게 z 적분 -> 셀 부피 (4,).
    라운딩 구간은 s = v^2 치환 (voxelize 와 독립적인 점 수·경계)."""
    d = D.derived(p)
    bps = D.layer_breakpoints(p)
    cuts = np.unique(np.concatenate([[D.Z_TOP, D.Z_BOT], bps[(bps < D.Z_TOP) & (bps > D.Z_BOT)]]))[::-1]
    top, bot = cuts[:-1], cuts[1:]
    zs, ws, _ = V._piece_samples(p, d, top, bot, n, 4 * n, n)
    X0, X1, Y0, Y1, mat = D.slice_rects_arrays(p, zs)
    area = (X1 - X0) * (Y1 - Y0) * 4.0
    vol = np.zeros(D.N_MAT)
    np.add.at(vol, mat.ravel(), (area * ws[:, None]).ravel())
    return vol


def check_basic(structs: dict):
    print("=== [basic] 분율·대칭·부피·적분 수렴·속도 ===")
    worst = dict(sum=0.0, neg=0.0, over=0.0, symx=0, symy=0, vol=0.0, conv=0.0)
    for name, p in structs.items():
        f = V.voxelize(p)
        assert f.dtype == np.float32 and f.shape == (D.NZ, D.NY, D.NX, D.N_MAT)
        f64 = f.astype(np.float64)
        worst["sum"] = max(worst["sum"], float(np.abs(f64.sum(-1) - 1).max()))
        worst["neg"] = min(worst["neg"], float(f.min()))
        worst["over"] = max(worst["over"], float(f.max() - 1))
        worst["symx"] += int(np.any(f != f[:, :, ::-1]))
        worst["symy"] += int(np.any(f != f[:, ::-1]))
        va = analytic_volumes(p)
        vv = f64.sum((0, 1, 2)) * D.DXV * D.DYV * D.DZ
        worst["vol"] = max(worst["vol"], float(np.abs(va - vv).max() / (D.PX * D.PY * (D.Z_TOP - D.Z_BOT))))
        fr = V.voxelize(p, 256, 1024).astype(np.float64)
        worst["conv"] = max(worst["conv"], float(np.abs(f64 - fr).max()))
    print(f"  구조 {len(structs)}개")
    print(f"  |Σ_m f - 1| max                 : {worst['sum']:.2e}")
    print(f"  min f, max f - 1                : {worst['neg']:.2e}, {worst['over']:.2e}")
    print(f"  x / y 거울 대칭 위반 구조 수      : {worst['symx']} / {worst['symy']}  (비트 비교)")
    print(f"  물질별 부피 |voxel - 해석| / 격자 : {worst['vol']:.2e}")
    print(f"  적분 수렴 |기본(16/64) - 조밀(256/1024)| 분율 max : {worst['conv']:.2e}")
    P = np.stack(list(structs.values()))
    V.voxelize(P[0])
    t = time.process_time()
    for p in P:
        V.voxelize(p)
    dt = (time.process_time() - t) / len(P)
    fs = [V.voxelize(p) for p in P[:10]]
    t = time.process_time()
    for f in fs:
        V.optical_layers(f)
    dto = (time.process_time() - t) / len(fs)
    t = time.process_time()
    for p in P[:10]:
        V.exact_layers(p)
    dte = (time.process_time() - t) / 10
    print(f"  속도(CPU): voxelize {dt * 1e3:.1f} ms/구조, optical_layers {dto * 1e3:.1f} ms, exact_layers {dte * 1e3:.1f} ms")
    bad = D.NOMINAL.copy(); bad[3] = 5.0
    try:
        V.voxelize(bad)
        print("  입력 검증: 실패 (ValueError 없음)")
    except ValueError:
        print("  입력 검증: cd_top=5 (트렌치 CD < 8) -> ValueError OK")
    return worst


# --------------------------------------------------------------------------- profile / metrics
def check_profile(structs: dict, n_rand: int = 200):
    print("=== [profile] extract_profile vs reference_profile, dram_metrics(추출) vs true_metrics ===")
    rng = np.random.default_rng(7)
    groups = {"NOMINAL": {"NOMINAL": D.NOMINAL}, "극단": extreme_structs(),
              f"무작위{n_rand}": {f"r{i}": p for i, p in enumerate(D.sample_params(rng, n_rand))}}
    dp = {k: [0.0, 0.0] for k in PROF_KEYS}
    allrat = {}
    for gname, g in groups.items():
        rows = []
        for name, p in g.items():
            f = V.voxelize(p)
            pr = V.extract_profile(f)
            if gname != f"무작위{n_rand}" or len(rows) < 20:
                r200 = D.reference_profile(p)
                rfin = D.reference_profile(p, nsub=4000)
                for k in PROF_KEYS:
                    dp[k][0] = max(dp[k][0], float(np.abs(pr[k] - r200[k]).max()))
                    dp[k][1] = max(dp[k][1], float(np.abs(pr[k] - rfin[k]).max()))
            rows.append((D.dram_metrics(pr), D.true_metrics(p)))
        ok = np.mean([r[0]["ok"] for r in rows])
        rat = {}
        for k in D.METRIC_NAMES:
            e = np.abs(np.array([r[0][k] for r in rows], float) - np.array([r[1][k] for r in rows], float))
            rat[k] = (np.nanmax(e), np.sqrt(np.nanmean(e ** 2)), np.nanmax(e) / D.CONTROL_LIMITS[k])
        allrat[gname] = rat
        w = max(rat, key=lambda k: rat[k][2])
        print(f"  [{gname}] {len(rows)}개, dram_metrics ok {ok:.2f}, 최대 (오차/3σ한계) {rat[w][2]:.1%} ({w})")
    print("  profile 키별 max |추출 - reference_profile|  (nsub=200 / nsub=4000)")
    print("    " + "  ".join(f"{k} {v[0]:.4f}/{v[1]:.4f}" for k, v in dp.items()))
    print("  지표        " + "  ".join(f"{g:>22s}" for g in allrat) + "   3σ한계")
    print("              " + "  ".join(f"{'max / rms / 한계비':>22s}" for _ in allrat))
    for k in D.METRIC_NAMES:
        cells = [f"{r[k][0]:7.4f}/{r[k][1]:6.4f}/{r[k][2]:5.1%}" for r in allrat.values()]
        print(f"    {k:9s} " + "  ".join(f"{c:>22s}" for c in cells) + f"   {D.CONTROL_LIMITS[k]:4.1f}")
    # 노이즈 voxel 안정성
    f = V.voxelize(D.NOMINAL).astype(np.float64)
    mt = D.true_metrics(D.NOMINAL)
    for sig in (0.01, 0.05):
        fn = f + sig * rng.standard_normal(f.shape)
        fn[..., 0] += 0.02
        m = D.dram_metrics(V.extract_profile(V.clean_frac(fn)))
        print(f"  노이즈 σ={sig:.2f}: clean_frac 후 지표 ok={m['ok']}, |Δd_si|={abs(m['d_si'] - mt['d_si']):.3f},"
              f" |Δcd_m|={abs(m['cd_m'] - mt['cd_m']):.3f} nm")
    return allrat


# --------------------------------------------------------------------------- optical
_EPS = {}


def spectrum(lay, th, harm):
    """5 채널 스펙트럼 (gaa_spectra 와 같은 방식: NV, 0°+65°, symmetry=True, air 위 / Si 기판)."""
    from ocdvox import materials, rcwa, spectra
    wl = spectra.WAVELENGTHS
    if "e" not in _EPS:
        _EPS["e"] = (materials.eps_table(wl, names=list(D.MATERIALS)), np.ones(wl.size, complex),
                     materials.eps("Si", wl))
    e, one, esub = _EPS["e"]
    J = rcwa.reflect_zero_order_multi(wl, np.asarray(lay, np.float64), np.asarray(th, np.float64), e, one, esub,
                                      D.PX, D.PY, angles=((0.0, 0.0), (spectra.ANGLE_SE, 0.0)),
                                      harmonics=tuple(harm), factorization="nv", symmetry=True)
    return spectra.jones_to_channels(J[0], J[1])


def _layers(p, meth):
    if meth == "exact":
        return V.exact_layers(p)
    if meth == "exact_fine":
        return V.exact_layers(p, dz_max=0.5, dx_round=0.125, dz_w=1.25)
    if meth == "iso":
        return V.isotropic_layers(V.voxelize(p))
    if meth.startswith("optical"):
        kw = {}
        if ":" in meth:
            for item in meth.split(":", 1)[1].split(";"):
                k, v = item.split("=")
                kw[k] = eval(v)
        return V.optical_layers(V.voxelize(p), **kw)
    raise ValueError(meth)


def _opt_job(args):
    name, p, meth, harm = args
    lay, th = _layers(p, meth)
    t = time.process_time()
    S = spectrum(lay, th, harm)
    return name, meth, S, len(th), time.process_time() - t


def check_optical(structs: dict, harm, workers: int, methods=("exact", "optical", "iso"), out=None):
    from concurrent.futures import ProcessPoolExecutor
    from ocdvox import spectra
    print(f"=== [optical] RCWA harmonics {harm}, NV, 0°+65°, symmetry: 기준 exact_layers 대비 |ΔS|/σ ===")
    vr, mn = 0.0, 1.0
    for p in list(structs.values())[:10]:
        lay, th, info = V.optical_layers(V.voxelize(p), return_info=True)
        vr = max(vr, info["vol_residual"]); mn = min(mn, info["min_frac"])
    print(f"  optical_layers 부피 잔차 max {vr:.1e} (voxel 부피 단위), 하위층 분율 최소 {mn:.1e} (10 구조)")
    jobs = [(n, p, m, harm) for n, p in structs.items() for m in methods]
    res = {}
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for n, m, S, L, dt in ex.map(_opt_job, jobs):
            res[(n, m)] = (S, L, dt)
    print(f"  RCWA {len(jobs)}회, {time.time() - t0:.0f} s (workers={workers})")
    table = {m: [] for m in methods if m != "exact"}
    print(f"  {'구조':12s} " + " ".join(f"{m[:24] + ' max/med σ (L)':>34s}" for m in table))
    for n in structs:
        S0 = res[(n, "exact")][0]
        sig = spectra.noise_sigma(S0)
        cells = []
        for m in table:
            S, L, dt = res[(n, m)]
            e = np.abs(S - S0) / sig
            table[m].append((e.max(), np.median(e), L, e.max(axis=1), dt))
            cells.append(f"{e.max():8.3f} / {np.median(e):7.4f} ({L:3d})")
        print(f"  {n:12s} " + " ".join(f"{c:>34s}" for c in cells))
    print("  --- 요약 ---")
    for m, v in table.items():
        mx = np.array([a[0] for a in v]); md = np.array([a[1] for a in v]); L = np.array([a[2] for a in v])
        ch = np.max([a[3] for a in v], axis=0); tt = np.array([a[4] for a in v])
        print(f"  {m:10s}: 최악 {mx.max():.3f}σ ({list(structs)[int(mx.argmax())]}), 구조별 최대의 중앙값 {np.median(mx):.3f}σ,"
              f" 점별 중앙값의 중앙값 {np.median(md):.4f}σ, 층 수 {L.min()}–{L.max()} (중앙 {int(np.median(L))}),"
              f" RCWA CPU 중앙 {np.median(tt):.1f} s; 채널별 최악 {dict(zip(spectra.CHANNELS, np.round(ch, 3)))}")
    L0 = np.array([res[(n, 'exact')][1] for n in structs]); T0 = np.array([res[(n, 'exact')][2] for n in structs])
    print(f"  exact_layers 층 수 {L0.min()}–{L0.max()}, RCWA CPU 중앙 {np.median(T0):.1f} s")
    if out:
        np.savez(out, names=np.array(list(structs)), methods=np.array(list(methods)),
                 spectra=np.array([[res[(n, m)][0] for m in methods] for n in structs]),
                 layers=np.array([[res[(n, m)][1] for m in methods] for n in structs]))
    return table


# --------------------------------------------------------------------------- smoothness (no RCWA)
STEPS = {"swa": 0.01, "bow_pos": 0.0005, "rnd": 0.0005}   # 그 밖 0.02 nm


def layer_l1(a, b):
    """두 층 구조 (lay (L, ..., M), thick (L,)) 의 정확한 ∫ Σ|Δc| dz (경계 합집합 위에서, 사분면)."""
    (la, ta), (lb, tb) = a, b
    ea = np.concatenate([[0.0], np.cumsum(ta)]); eb = np.concatenate([[0.0], np.cumsum(tb)])
    e = np.unique(np.concatenate([ea, eb]))
    m = 0.5 * (e[:-1] + e[1:]); w = np.diff(e)
    ia = np.minimum(np.searchsorted(ea[1:], m), len(ta) - 1); ib = np.minimum(np.searchsorted(eb[1:], m), len(tb) - 1)
    q = (slice(None), slice(D.NY // 2, None), slice(D.NX // 2, None))
    return float((np.abs(la[q][ia] - lb[q][ib]).sum(axis=(1, 2, 3)) * w).sum())


# 경계 사례 스윕 (파라미터, 중심값, 다른 파라미터 수정): 계면이 슬라이스 경계를 지나는 곳·게이트 전이 근처
EDGE_SWEEPS = (
    ("d_si", 125.0, {}),                  # AA 바닥이 z=-125 슬라이스 경계를 지남
    ("h_fin", 28.7, {}),                  # STI 바닥 (d_sti = 150) 이 슬라이스 경계를 지남
    ("t_pad", 5.0, {}),                   # 패드 상면이 z=5 경계 (z=0 과 같은 슬라이스 끝)
    ("t_hm", 25.4, {}),                   # 하드마스크 상면 z_top = 30 경계
    ("rnd", 0.005, {}),                   # 평평한 바닥 근처 (라운딩 높이 ~0.04 nm)
    ("cd_top", 20.0, {"swa": 90.0, "bow": 0.0}),   # 수직 벽 (PLR 기울기 0 근처)
    ("aa_tap", 0.01, {}),                 # AA 폭 테이퍼 0 근처
)


def check_smooth_edges(npts: int = 21):
    print("=== [smooth_edge] 경계 사례 연속성 (voxel / optical_layers 출력 1차차분 max/median) ===")
    worst = [0.0, 0.0]
    for name, c, mod in EDGE_SWEEPS:
        p0 = D.NOMINAL.copy()
        for k, v in mod.items():
            p0[D.PARAM_NAMES.index(k)] = v
        i = D.PARAM_NAMES.index(name)
        h = STEPS.get(name, 0.02) if name != "rnd" else 0.0005
        dv, do, prev = [], [], None
        for v in c + h * (np.arange(npts) - npts // 2):
            p = p0.copy(); p[i] = v
            f = V.voxelize(p)
            cur = (f.astype(np.float64), V.optical_layers(f))
            if prev is not None:
                dv.append(np.abs(cur[0] - prev[0]).sum())
                do.append(layer_l1(cur[1], prev[1]))
            prev = cur
        dv, do = np.array(dv), np.array(do)
        rv, ro = dv.max() / np.median(dv), do.max() / np.median(do)
        worst = [max(worst[0], rv), max(worst[1], ro)]
        print(f"  {name:8s} @{c:8.3f} {mod}: voxel {rv:6.3f}   optical_layers {ro:6.3f}")
    print(f"  최악 voxel {worst[0]:.3f}, optical_layers {worst[1]:.3f} (기준 <= 1.5)")
    return worst


def check_smooth(npts: int = 21, center=None):
    """voxel 분율과 optical_layers 출력(층 구조 사이 정확한 L1 거리)의 0.02 nm 스텝 1차차분 max/median."""
    print("=== [smooth] 연속성: 13 파라미터 x 21점, 1차차분 max/median (voxel / optical_layers 출력) ===")
    c0 = D.NOMINAL if center is None else center
    worst = [0.0, 0.0]
    for i, name in enumerate(D.PARAM_NAMES):
        h = STEPS.get(name, 0.02)
        dv, do, prev = [], [], None
        for v in c0[i] + h * (np.arange(npts) - npts // 2):
            p = c0.copy(); p[i] = v
            f = V.voxelize(p)
            l, t = V.optical_layers(f)
            cur = (f.astype(np.float64), (l, t))
            if prev is not None:
                dv.append(np.abs(cur[0] - prev[0]).sum())
                do.append(layer_l1(cur[1], prev[1]))
            prev = cur
        dv, do = np.array(dv), np.array(do)
        rv = dv.max() / max(np.median(dv), 1e-300) if np.median(dv) > 0 else np.nan
        ro = do.max() / max(np.median(do), 1e-300) if np.median(do) > 0 else np.nan
        worst = [np.nanmax([worst[0], rv]), np.nanmax([worst[1], ro])]
        print(f"  {name:8s} @{c0[i]:8.3f} step {h:g}: voxel {rv:6.3f}   optical_layers {ro:6.3f}")
    print(f"  최악 voxel {worst[0]:.3f}, optical_layers {worst[1]:.3f} (기준 <= 1.5)")
    return worst


def _sweep_job(args):
    p, harm, path = args
    lay, th = V.optical_layers(V.voxelize(p)) if path == "voxel" else V.exact_layers(p)
    return spectrum(lay, th, harm), len(th)


def check_ssmooth(harm, workers, params=("t_pad", "d_si", "rnd", "cd_top"), npts=11):
    """스펙트럼 연속성: 0.02 nm(각도 0.01°, rnd 0.0005) 간격 npts 점 -> 1차차분 max/median, FD h vs h/2."""
    from concurrent.futures import ProcessPoolExecutor
    from ocdvox import spectra
    print(f"=== [ssmooth] 스펙트럼 연속성 (harmonics {harm}) ===")
    jobs, meta = [], []
    for pname in params:
        i = D.PARAM_NAMES.index(pname)
        h = STEPS.get(pname, 0.02) / 2
        vals = D.NOMINAL[i] + h * (np.arange(npts) - npts // 2)
        for path in ("voxel",):
            for v in vals:
                p = D.NOMINAL.copy(); p[i] = v
                jobs.append((p, harm, path))
            meta.append((pname, path, vals, h))
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_sweep_job, jobs))
    j = 0
    for pname, path, vals, h in meta:
        Ss = np.array([o[0] for o in out[j:j + len(vals)]]); j += len(vals)
        c = len(vals) // 2
        sig = spectra.noise_sigma(Ss[c])
        S2 = Ss[::2]
        nrm = np.sqrt(((np.diff(S2, axis=0) / sig) ** 2).sum((1, 2)))
        Jh = (Ss[c + 2] - Ss[c - 2]) / (4 * h) / sig
        Jh2 = (Ss[c + 1] - Ss[c - 1]) / (2 * h) / sig
        fd = np.sqrt(((Jh - Jh2) ** 2).sum()) / np.sqrt((Jh2 ** 2).sum())
        print(f"  {pname:8s} {path}: 1차차분 max/median {nrm.max() / np.median(nrm):6.3f} (단계당 median {np.median(nrm):.3f}σ),"
              f" FD h vs h/2 {fd * 100:6.3f} %")


# --------------------------------------------------------------------------- noise
def check_noise():
    print("=== [noise] 노이즈 섞인 voxel (clean_frac) 에서 optical_layers ===")
    rng = np.random.default_rng(9)
    f = V.voxelize(D.NOMINAL).astype(np.float64)
    for sig in (0.0, 0.02, 0.05, 0.1):
        fn = V.clean_frac(f + sig * rng.standard_normal(f.shape))
        cells = []
        for e in (0.0, 0.04):
            t0 = time.process_time()
            lay, th, info = V.optical_layers(fn, ref_eps=e, return_info=True)
            dt = time.process_time() - t0
            cells.append(f"ref_eps={e}: 층 {info['n_layers']:3d}, 부피 잔차 {info['vol_residual']:.0e}, min {lay.min():.0e},"
                         f" 대칭 {max(np.abs(lay - lay[:, :, ::-1]).max(), np.abs(lay - lay[:, ::-1]).max()):.0e}, {dt:.2f} s")
        print(f"  σ={sig:4.2f}  " + " | ".join(cells))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="basic,profile")
    ap.add_argument("--n", type=int, default=30, help="무작위 구조 수 (optical)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--harm", default="3,2")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--methods", default="exact,optical,iso")
    ap.add_argument("--no-extreme", action="store_true")
    ap.add_argument("--only", default=None, help="구조 이름 목록 (쉼표)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    harm = tuple(int(x) for x in a.harm.split(","))
    structs = struct_set(a.n, a.seed, not a.no_extreme)
    if a.only:
        structs = {k: structs[k] for k in a.only.split(",")}
    secs = a.sections.split(",")
    if "basic" in secs:
        check_basic(structs)
    if "profile" in secs:
        check_profile(structs)
    if "optical" in secs:
        check_optical(structs, harm, a.workers, tuple(a.methods.split(",")), a.out)
    if "smooth" in secs:
        check_smooth()
    if "smooth_edge" in secs:
        check_smooth_edges()
    if "ssmooth" in secs:
        check_ssmooth(harm, a.workers)
    if "noise" in secs:
        check_noise()


if __name__ == "__main__":
    main()
