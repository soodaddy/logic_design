"""DRAM BCAT 매립 WL 트렌치 구조의 voxel 표현 (SPEC v3.0 D1-D2, 담당: ocd-voxel-expert).

구조의 유일한 출처는 `ocdvox.dram_geometry` (상수, slice_rects_arrays, layer_breakpoints, reference_profile,
dram_metrics, true_metrics). 이 모듈은 그 정의를 voxel 격자로 옮기고(voxelize), voxel 에서 profile 을
다시 읽고(extract_profile), voxel 에서 RCWA 광학 하위층을 만든다(optical_layers). exact_layers 는
파라미터에서 직접 만든 검증 기준 층 구조다. API 는 gaa_voxel 과 같은 형태.

규약 (SPEC D1)
  * frac[k, iy, ix, m]: 물질 부피분율 float32, 합 = 1, k = 0 최상단 슬라이스 [50, 45] nm.
  * 물질 0 air, 1 Si, 2 SiO2, 3 Si3N4.  PX 40 x PY 32 nm, NX = NY = 32, NZ = 50, DZ = 5 nm, z ∈ [-200, 50].
  * 트렌치 중심 x = PX/2, AA 중심 y = PY/2 는 voxel 경계 위 -> 사분면 [0, PX/2] x [0, PY/2] 만 계산하고
    거울 복사 (x, y 대칭 비트 정확).

안티에일리어싱 (voxelize)
  * 측면: dram_geometry.slice_rects_arrays (사분면 축정렬 직사각형 <= 4개 정확 분할) 를 높이 샘플마다 쓰고,
    직사각형과 voxel 의 겹침 면적(분리형 1D 겹침 길이의 곱)으로 분율을 정확히 계산한다.
  * 수직: 각 슬라이스를 layer_breakpoints (z_top, t_pad, 0, 라운딩 시작/바닥 x 2) 와 AA 폭 W(z)/2 가
    y voxel 경계를 지나는 높이에서 조각으로 나눈다. 조각 안에서
      - z > 0 (하드마스크·패드) 와 STI 트렌치 바닥 아래: 측면 경계가 z 에 상수/선형 -> 중점 1개로 정확.
      - 트렌치 구간 (-d_sti < z <= 0): 보잉 때문에 비선형 -> NSUB_TRENCH 개 중점.
      - 바닥 라운딩 구간 (s = z + D_r ∈ (0, h_r)): 반폭 ∝ sqrt(s(2h - s)) 가 바닥에서 기울기 무한 ->
        변수 치환 s = v^2 (v 균일 중점, 가중 2v dv) 로 특이점을 없앤 NSUB_ROUND 점 적분.

광학층
  * exact_layers(params): 검증 기준. layer_breakpoints 를 정확한 층 경계로, 트렌치 구간 <= 1 nm 계단,
    라운딩 구간 θ 균일 (반폭 변화 <= 0.25 nm), STI 바닥 아래 AA 폭 테이퍼 <= 2.5 nm (~240-260 층).
  * optical_layers(frac): voxel 만으로 정의 (예측 voxel 에도 사용). 물질 순서 기준 컬럼 + 바닥 경사 계면 +
    행 분해 + 슬라이스 안 선형 재구성 (~95-105 층). 자세한 알고리즘은 함수 docstring,
    정확도·층 수·시간은 reports/dram_voxel_expert.md.
  * isotropic_layers(frac): 비교용 (슬라이스 = 한 층 등방 혼합).

API: voxelize, voxelize_batch, extract_profile, extract_metrics, optical_layers, exact_layers, isotropic_layers,
     clean_frac, n_optical_layers, cross_section.
"""
from __future__ import annotations

import numpy as np

from ocdvox import dram_geometry as D

# --------------------------------------------------------------------------- constants (from dram_geometry)
MATERIALS = D.MATERIALS
AIR, SI, SIO2, SIN = D.AIR, D.SI, D.SIO2, D.SIN
N_MAT = D.N_MAT
PX, PY, NX, NY, NZ, DZ = D.PX, D.PY, D.NX, D.NY, D.NZ, D.DZ
Z_TOP, Z_BOT = D.Z_TOP, D.Z_BOT
DXV, DYV = D.DXV, D.DYV
assert NX % 2 == 0 and NY % 2 == 0, "quadrant mirroring needs even NX, NY"
_QX, _QY = NX // 2, NY // 2
_QXE = np.arange(_QX + 1) * DXV     # 사분면 x voxel 경계 (트렌치 중심에서 바깥으로)
_QYE = np.arange(_QY + 1) * DYV     # 사분면 y voxel 경계 (AA 중심에서 바깥으로)

NSUB_TRENCH = 16      # 트렌치 조각당 z 중점 수 (CDs(z) 비선형: 보잉)
NSUB_ROUND = 64       # 라운딩 조각당 v (= sqrt(s)) 중점 수 (16/64 vs 512/1024: 분율 max 차 1e-4)

z_edges = D.z_edges
z_centers = D.z_centers


def x_centers() -> np.ndarray:
    return (np.arange(NX) + 0.5) * DXV


def y_centers() -> np.ndarray:
    return (np.arange(NY) + 0.5) * DYV


# --------------------------------------------------------------------------- lateral quadrature
def _overlap(a, b, edges):
    """[a, b] 와 각 voxel 구간의 겹침 길이. a, b (...,) -> (..., n)."""
    lo, hi = edges[:-1], edges[1:]
    return np.clip(np.minimum(b[..., None], hi) - np.maximum(a[..., None], lo), 0.0, None)


def _quadrant_maps(p, z, w, group, n_groups):
    """높이 샘플 z (S,) 의 정확한 사분면 측면 분율을 가중 w (S,) 로 group (S,) 별 합산.
    -> (n_groups, QY, QX, M) float64.  측면 분할 = dram_geometry.slice_rects_arrays."""
    X0, X1, Y0, Y1, mat = D.slice_rects_arrays(p, z)
    ox = _overlap(X0, X1, _QXE)                     # (S, T, QX)
    oy = _overlap(Y0, Y1, _QYE)                     # (S, T, QY)
    oh = np.zeros(mat.shape + (N_MAT,))
    np.put_along_axis(oh, mat[..., None], 1.0, axis=-1)
    oh *= (w / (DXV * DYV))[:, None, None]
    Q = np.einsum("stm,sti,stj->sijm", oh, oy, ox, optimize=True)   # (S, QY, QX, M)
    order = np.argsort(group, kind="stable")
    g = group[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    out = np.zeros((n_groups, _QY, _QX, N_MAT))
    out[g[starts]] = np.add.reduceat(Q[order], starts, axis=0)
    return out


def _mirror_quadrant(q):
    """(..., QY, QX, M) 사분면 -> (..., NY, NX, M) 전체 셀 (x, y 거울 대칭)."""
    qx = np.concatenate([q[..., :, ::-1, :], q], axis=-2)
    return np.concatenate([qx[..., ::-1, :, :], qx], axis=-3)


def _w_crossings(p, lo, hi):
    """AA 폭 W(z)/2 가 y voxel 경계를 지나는 z (lo < z < hi, z < 0)."""
    if p[12] == 0.0:
        return np.zeros(0)
    # W(z) = w_aa + aa_tap (-z) / 100 = 2 y  ->  z = -100 (2 y - w_aa) / aa_tap
    zc = -D.AA_TAP_REF * (2.0 * _QYE - p[11]) / p[12]
    return zc[(zc > lo) & (zc < hi) & (zc < 0.0)]


def _zones(p, d):
    """라운딩 구간 정보: [(바닥 z = -D_r, 높이 h_r)] (AA, STI)."""
    return ((-d["d_si"], d["h_rnd_si"]), (-d["d_sti"], d["h_rnd_sti"]))


def _piece_samples(p, d, top, bot, n_trench, n_round, n_other=1):
    """조각 [bot, top] 마다 z 샘플과 가중(합 = 조각 두께). 반환 zs, ws, piece index.
    트렌치 조각: 균일 중점 n_trench; 라운딩 조각: s = v^2 치환 중점 n_round (두 영역이 겹치면 두 치환의 평균);
    그 밖(z > 0, z < -d_sti): 중점 n_other."""
    mid = 0.5 * (top + bot)
    L = top - bot
    zl, wl, il = [], [], []
    in_tr = (mid <= 0.0) & (mid > -d["d_sti"])
    rz = [(mid > zb) & (mid < zb + h) & (h > 0.0) for zb, h in _zones(p, d)]
    # 균일 중점 조각 (트렌치 / 그 밖)
    for mask, n in ((in_tr & ~rz[0] & ~rz[1], n_trench), (~in_tr, n_other)):
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            continue
        u = (np.arange(n) + 0.5) / n
        zl.append((top[idx, None] - L[idx, None] * u[None, :]).ravel())
        wl.append(np.repeat(L[idx] / n, n))
        il.append(np.repeat(idx, n))
    # 라운딩 조각: s = v^2 (s = z - zb), v 균일 중점, 가중 ∝ 2 v dv (조각 안에서 합 = L 로 정규화)
    both = rz[0] & rz[1]
    for r, (zb, h) in enumerate(_zones(p, d)):
        idx = np.flatnonzero(rz[r])
        if idx.size == 0:
            continue
        share = np.where(both[idx], 0.5, 1.0)
        v0 = np.sqrt(np.clip(bot[idx] - zb, 0.0, None))
        v1 = np.sqrt(np.clip(top[idx] - zb, 0.0, None))
        u = (np.arange(n_round) + 0.5) / n_round
        v = v0[:, None] + (v1 - v0)[:, None] * u[None, :]
        z = zb + v * v
        w = 2.0 * v
        w = w / w.sum(1, keepdims=True) * (L[idx] * share)[:, None]
        zl.append(z.ravel()); wl.append(w.ravel()); il.append(np.repeat(idx, n_round))
    return np.concatenate(zl), np.concatenate(wl), np.concatenate(il)


def _pieces(p, d, edges_desc):
    """구간 [Z_BOT, Z_TOP] 을 edges_desc + layer_breakpoints + W 교차점으로 나눈 조각 (top, bot)."""
    bps = D.layer_breakpoints(p)
    cuts = np.concatenate([edges_desc, bps[(bps < Z_TOP) & (bps > Z_BOT)], _w_crossings(p, Z_BOT, Z_TOP)])
    cuts = np.unique(cuts)[::-1]
    top, bot = cuts[:-1], cuts[1:]
    keep = top - bot > 1e-12
    return top[keep], bot[keep]


# --------------------------------------------------------------------------- voxelize
def voxelize(params, nsub_trench: int = NSUB_TRENCH, nsub_round: int = NSUB_ROUND) -> np.ndarray:
    """물질 부피분율 (NZ, NY, NX, 4) float32. dram_geometry.validate_params 로 검사 (ValueError)."""
    p = D.validate_params(params)
    d = D.derived(p)
    top, bot = _pieces(p, d, z_edges())
    k = np.minimum((Z_TOP - 0.5 * (top + bot)) // DZ, NZ - 1).astype(np.int64)
    zs, ws, ip = _piece_samples(p, d, top, bot, nsub_trench, nsub_round)
    q = _quadrant_maps(p, zs, ws / DZ, k[ip], NZ)
    q /= q.sum(axis=-1, keepdims=True)
    return _mirror_quadrant(q).astype(np.float32)


def voxelize_batch(P) -> np.ndarray:
    """(n, 13) -> (n, NZ, NY, NX, 4) float32."""
    P = np.atleast_2d(np.asarray(P, dtype=np.float64))
    return np.stack([voxelize(p) for p in P])


# --------------------------------------------------------------------------- exact layers
EXACT_DZ = 1.0        # 트렌치 구간 최대 층 두께 [nm]
EXACT_DX = 0.25       # 라운딩 구간: 층당 반폭 변화 최대 [nm] (θ 균일 분할, s = h (1 - cos θ))
EXACT_DZ_W = 2.5      # AA 폭 테이퍼만 있는 구간 (STI 바닥 아래) 최대 층 두께 [nm]
EXACT_NSUB = 8        # 층당 z 중점 수


def exact_layers(params, dz_max: float = EXACT_DZ, dx_round: float = EXACT_DX, dz_w: float = EXACT_DZ_W,
                 nsub: int = EXACT_NSUB, merge_tol: float = 1e-9):
    """파라미터에서 직접 만든 기준 광학층 (검증 기준). 수평 계면·라운딩 시작/바닥(layer_breakpoints)은 정확한
    층 경계, 측면 경계가 z 에 따라 변하는 구간은 계단: 트렌치 두께 <= dz_max, 라운딩 구간은 θ 균일
    (s = h(1 - cos θ), 반폭 = a sin θ) 로 층당 반폭 변화 <= dx_round, STI 바닥 아래 AA 폭 테이퍼 <= dz_w.
    측면 분율은 voxelize 와 같은 32x32 격자 위의 정확한 겹침 면적 (각 층에서 nsub 중점 평균).
    반환 frac_layers (L, NY, NX, 4) float64, thick_nm (L,) (합 = NZ*DZ, 위 -> 아래), 연속 동일층 병합."""
    p = D.validate_params(params)
    d = D.derived(p)
    bps = D.layer_breakpoints(p)
    cuts = np.unique(np.concatenate([[Z_TOP, Z_BOT], bps[(bps < Z_TOP) & (bps > Z_BOT)]]))[::-1]
    zones = _zones(p, d)
    a_bot = (0.5 * d["cd_bot_si"], 0.5 * d["cd_bot_sti"])
    tops, bots = [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = 0.5 * (a + b)
        zz = None
        for r, (zb, h) in enumerate(zones):
            if h > 0 and zb < mid < zb + h:          # 라운딩: θ 균일
                th0 = np.arccos(np.clip(1.0 - (b - zb) / h, -1.0, 1.0))
                th1 = np.arccos(np.clip(1.0 - (a - zb) / h, -1.0, 1.0))
                n = max(1, int(np.ceil((th1 - th0) * a_bot[r] / dx_round - 1e-9)),
                        int(np.ceil((a - b) / dz_max - 1e-9)))
                th = th1 - (th1 - th0) * np.arange(n + 1) / n
                zz = zb + h * (1.0 - np.cos(th))
                zz[0], zz[-1] = a, b
                break
        if zz is None:
            if mid > 0.0:
                step = np.inf
            elif mid > -d["d_sti"]:
                step = dz_max
            else:
                step = dz_w if p[12] != 0.0 else np.inf
            n = max(1, int(np.ceil((a - b) / step - 1e-9))) if np.isfinite(step) else 1
            zz = a - (a - b) * np.arange(n + 1) / n
        tops.append(zz[:-1]); bots.append(zz[1:])
    top, bot = np.concatenate(tops), np.concatenate(bots)
    u = (np.arange(nsub) + 0.5) / nsub
    zs = (top[:, None] - (top - bot)[:, None] * u[None, :]).ravel()
    grp = np.repeat(np.arange(top.size), nsub)
    q = _quadrant_maps(p, zs, np.full(zs.size, 1.0 / nsub), grp, top.size)
    q /= q.sum(axis=-1, keepdims=True)
    return _merge(_mirror_quadrant(q), top - bot, merge_tol)


def _group_mean(lay, t, new):
    starts = np.flatnonzero(new)
    tm = np.add.reduceat(t, starts)
    lm = np.add.reduceat(lay * t[:, None, None, None], starts, axis=0) / tm[:, None, None, None]
    return lm, tm


def _merge(lay, t, merge_tol=1e-9, t_drop=0.0):
    """(1) 두께 < t_drop 층을 앞 층(맨 앞이면 뒤 층)에 두께가중 병합, (2) 연속 동일층(최대 차 <= merge_tol)
    병합. 물질 부피 보존, 총 두께 = NZ*DZ."""
    t = np.asarray(t, np.float64)
    keep = t > 0.0
    lay, t = lay[keep], t[keep]
    if len(t) == 0:
        raise ValueError("no layers")
    if t_drop > 0 and len(t) > 1:
        thick = t >= t_drop
        if not thick.any():
            thick[np.argmax(t)] = True
        new = thick.copy()
        new[0] = True
        if not thick[0]:
            new[np.argmax(thick)] = False
        lay, t = _group_mean(lay, t, new)
    diff = np.abs(np.diff(lay.reshape(len(t), -1), axis=0)).max(axis=1)
    lm, tm = _group_mean(lay, t, np.concatenate([[True], diff > merge_tol]))
    tm = tm * ((NZ * DZ) / tm.sum())
    return lm, tm


# --------------------------------------------------------------------------- input hygiene
def clean_frac(frac, symmetrize: bool = True) -> np.ndarray:
    """예측 voxel 정리: 음수 0 으로 자르기, (선택) x·y 거울 대칭 평균, 합 = 1 정규화 (합 0 이면 air).
    (..., NZ, NY, NX, 4) -> float64 같은 형상."""
    f = np.clip(np.nan_to_num(np.asarray(frac, dtype=np.float64)), 0.0, None)
    if symmetrize:
        f = 0.5 * (f + f[..., :, ::-1, :])
        f = 0.5 * (f + f[..., ::-1, :, :])
    s = f.sum(-1, keepdims=True)
    air = np.zeros(N_MAT); air[AIR] = 1.0
    return np.where(s > 1e-12, f / np.maximum(s, 1e-12), air)


def _sanitize(frac):
    f = np.asarray(frac)
    if f.shape[-4:] != (NZ, NY, NX, N_MAT):
        raise ValueError(f"frac must be (..., {NZ}, {NY}, {NX}, {N_MAT}), got {f.shape}")
    return clean_frac(f, symmetrize=False)


# --------------------------------------------------------------------------- profile extraction
_ROWS_C = np.array([NY // 2 - 1, NY // 2])     # AA 중심 행 (15, 16)
_ROWS_E = np.array([0, NY - 1])                # STI 중심 행 (셀 y 가장자리)
_COLS_C = np.array([NX // 2 - 1, NX // 2])     # 트렌치 중심 열 (15, 16)
_COLS_E = np.array([0, NX - 1])                # x 가장자리 열 (트렌치 사이)


def extract_profile(frac) -> dict:
    """voxel 만으로 profile 추출 (reports/dram_expert.md 4.1절 표 그대로, 정답 파라미터 미사용).

    frac (..., NZ, NY, NX, 4) (배치 차원 허용). 음수·합≠1 은 잘라내고 정규화한 뒤 계산.
    반환 dict (dram_geometry.reference_profile 과 같은 키; dram_metrics 에 바로 넣을 수 있음):
      z_edges (NZ+1,), z (NZ,), 그리고 (..., NZ) 배열
      a_u   : ix∈{0,31} x iy∈{15,16} f_air 평균
      si_a / ox_a / sn_a : 행 15,16 평균, Σ_x f_m DXV
      ox_s  : 행 0,31 평균, Σ_x f_SiO2 DXV
      si_c  : ix∈{15,16} x iy∈{15,16} f_Si 평균,  ox_c : ix∈{15,16} x iy∈{0,31} f_SiO2 평균
      w_c   : 열 15,16 평균, Σ_y f_Si DYV,          w_e  : 열 0,31 평균, Σ_y f_Si DYV
      sn_e / ox_e / si_e : ix∈{0,31} x iy∈{15,16} f_SiN / f_SiO2 / f_Si 평균
      valid (a_u < 0.5), top_z, cd_a, cd_s (dram_geometry.display_profile)
    """
    f = _sanitize(frac)

    def blk(rows, cols, m):
        return f[..., :, rows[:, None], cols[None, :], m].mean(axis=(-1, -2))

    rc = f[..., :, _ROWS_C, :, :].mean(axis=-3)          # (..., NZ, NX, M)
    re = f[..., :, _ROWS_E, :, :].mean(axis=-3)
    cc = f[..., :, :, _COLS_C, :].mean(axis=-2)          # (..., NZ, NY, M)
    ce = f[..., :, :, _COLS_E, :].mean(axis=-2)
    out = dict(
        a_u=blk(_ROWS_C, _COLS_E, AIR),
        si_a=rc[..., SI].sum(-1) * DXV, ox_a=rc[..., SIO2].sum(-1) * DXV, sn_a=rc[..., SIN].sum(-1) * DXV,
        ox_s=re[..., SIO2].sum(-1) * DXV,
        si_c=blk(_ROWS_C, _COLS_C, SI), ox_c=blk(_ROWS_E, _COLS_C, SIO2),
        w_c=cc[..., SI].sum(-1) * DYV, w_e=ce[..., SI].sum(-1) * DYV,
        sn_e=blk(_ROWS_C, _COLS_E, SIN), ox_e=blk(_ROWS_C, _COLS_E, SIO2), si_e=blk(_ROWS_C, _COLS_E, SI),
    )
    e = z_edges()
    out["z_edges"] = e
    out["z"] = z_centers()
    out["valid"] = out["a_u"] < 0.5
    top_z = e[0] - (out["a_u"] * DZ).sum(-1)
    out["top_z"] = float(top_z) if np.ndim(top_z) == 0 else top_z
    out.update(D.display_profile(out))
    return out


def extract_metrics(frac) -> dict:
    """dram_metrics(extract_profile(frac)) (단일 구조)."""
    return D.dram_metrics(extract_profile(frac))


# --------------------------------------------------------------------------- optical layers
def isotropic_layers(frac):
    """비교 기준: 슬라이스를 그대로 한 층(측면 등방 선형 혼합)으로 쓰는 단순 분할 (연속 동일층 병합)."""
    f = _sanitize(frac)
    return _merge(f, np.full(NZ, DZ))


_ORDER = np.array([AIR, SIN, SIO2, SI])   # 한 컬럼 안의 물리적 위 -> 아래 순서 (air, 하드마스크, 패드/STI, Si)
H_EPS = 1e-4          # h 분모 정칙화
CUT_TOL = 1e-6        # 슬라이스 비율: 이보다 가까운 하위층 경계는 한 경계로 (두께 5e-6 nm 미만 조각 제거)


def _xlayers(Fc, Hc, qr, mF, mH, t, pad=None, h_pad=None):
    """x 방향 2상 모델 (컨택 홀 material 모드): 행의 막 컬럼 Fc, 트렌치 컬럼 Hc (NZ, M), 그 행의 voxel qr
    (NZ, QX, M), 하위층 물질 mF, mH (NZ, NP), 두께 비율 t (NZ, NP) -> 하위층 조성 (NZ, NP, QX, M), h (NZ, QX, M).
    물질 m 별 트렌치 비율 h_m = (Fc_m - f_m) / T_m (T_m = 막이 m, 트렌치가 다른 물질인 두께 비율).
    pad (NZ, NP) bool, h_pad (NZ, QX): 패드 하위층(AA 막 컬럼이 SiO2 인 곳)의 SiO2 트렌치 비율을 h_pad 로 고정하고
    나머지 SiO2 (STI) 하위층의 비율을 SiO2 부피 보존으로 정한다 (패드 개구 ≠ STI 트렌치 CD 계단을 정확히 표현)."""
    open_ = mF != mH
    T = np.zeros((NZ, N_MAT))
    for m in range(N_MAT):
        T[:, m] = (t * ((mF == m) & open_)).sum(1)
    g = T / (T * T + H_EPS ** 2)
    h = np.clip((Fc[:, None, :] - qr) * g[:, None, :], 0.0, 1.0)                 # (NZ, QX, M)
    hj = np.take_along_axis(h[:, None], mF[:, :, None, None], axis=-1)[..., 0]  # (NZ, NP, QX)
    if pad is not None:
        padj = pad & (mF == SIO2) & open_                                        # (NZ, NP)
        stij = ~pad & (mF == SIO2) & open_
        Tp = (t * padj).sum(1)[:, None]
        Ts = (t * stij).sum(1)[:, None]
        hs = np.clip((Fc[:, None, SIO2] - qr[..., SIO2] - h_pad * Tp) * Ts / (Ts * Ts + H_EPS ** 2), 0.0, 1.0)
        hs = np.where(Ts > 0, hs, h[..., SIO2])
        hj = np.where(padj[..., None], h_pad[:, None, :], np.where(stij[..., None], hs[:, None, :], hj))
    eye = np.eye(N_MAT)
    return eye[mF][:, :, None, :] + hj[..., None] * (eye[mH] - eye[mF])[:, :, None, :], h


def _mat_at(bounds, mid):
    """물질 순서 누적 경계 bounds (NZ, 3) 의 컬럼에서 하위층 중점 mid (NZ, NP) 의 물질."""
    return _ORDER[np.minimum((mid[:, :, None] > bounds[:, None, :]).sum(-1), 3)]


def _smooth(x, a, b):
    """C1 smoothstep: x <= a -> 0, x >= b -> 1."""
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


STEP_DD = (0.05, 0.15)    # 바닥 계단 게이트: 위·아래 이웃 대비 |U - L|^2 (순수 물질 쌍 = 2; 바닥 모서리 측벽 voxel ~0.1-0.3 포함)
STEP_ST = (0.05, 0.2)     # 계단성: (|U - U2|^2 + |L - L2|^2) / |U - L|^2 (계단 0, 측벽 선형 이동 0.5)
STEP_LAIR = (0.01, 0.05)  # 바닥 모서리: 아래 이웃 air 분율 (0 = 트렌치 바닥 아래 고체)
STEP_ST2 = (0.25, 0.4)    # 바닥 모서리에서 허용하는 계단성 (테이퍼 측벽이 바닥에서 끝남; 선형 측벽 0.5 는 제외)
STEP_RHO = (1e-3, 1e-2)  # 2상 일관성: |f - L - τ (U - L)|^2 / |U - L|^2
TAU_EDGE = 0.02          # τ 경계 게이트 폭: τ < 0.02 또는 > 0.98 (계면이 슬라이스 경계에서 0.1 nm 이내) 컬럼은 계단 모델 끔
STEP_AIR = (0.5, 0.8)     # 바닥형(위 air, 아래 고체): (U_air - L_air) / sqrt(|U - L|^2 / 2)
TAU_EPS = 1e-4
PLR_EPS = 1e-6            # 기울기 제한자 분모 정칙화
PLR_U = (1e-6, 1e-4)      # 하위층 조성 비균일도(기준 모델이 이미 나눈 voxel) 게이트


def _neighbors(x):
    """컬럼 x (NZ, ..., M) 의 위/아래 이웃 슬라이스 (맨 위 = air, 맨 아래 = Si 기판) 와 그 다음 이웃."""
    sh = (1,) + x.shape[1:]
    air = np.zeros(sh); air[..., AIR] = 1.0
    si = np.zeros(sh); si[..., SI] = 1.0
    U = np.concatenate([air, x[:-1]]); U2 = np.concatenate([air, air, x[:-2]])
    L = np.concatenate([x[1:], si]); L2 = np.concatenate([x[2:], si, si])
    return U, L, U2, L2


def _column_steps(x):
    """컬럼들 x (NZ, n, M) 의 슬라이스별 바닥 계단 계면 모델: τ (위 이웃 비율), 게이트 α, U, L, res."""
    U, L, U2, L2 = _neighbors(x)
    d = U - L
    dd = (d * d).sum(-1)
    tau = np.clip(((x - L) * d).sum(-1) * dd / (dd * dd + TAU_EPS ** 2), 0.0, 1.0)   # 편향 ε²/dd² (게이트 영역 < 1e-7)
    res = x - L - tau[..., None] * d
    rho = (res * res).sum(-1) / (dd + TAU_EPS)
    st = (((U - U2) ** 2).sum(-1) + ((L - L2) ** 2).sum(-1)) / (dd + TAU_EPS)
    ra = d[..., AIR] / np.sqrt(0.5 * dd + TAU_EPS ** 2)
    # 계단성: (a) 위·아래 모두 순수 (U≈U2, L≈L2) 또는 (b) 아래가 air 없는 고체(바닥 모서리)이고 위는 완만한 측벽
    stp = np.maximum(1.0 - _smooth(st, *STEP_ST),
                     (1.0 - _smooth(L[..., AIR], *STEP_LAIR)) * (1.0 - _smooth(st, *STEP_ST2)))
    alpha = _smooth(dd, *STEP_DD) * stp * (1.0 - _smooth(rho, *STEP_RHO)) * _smooth(ra, *STEP_AIR)
    if TAU_EDGE > 0:   # 계면이 슬라이스 경계에 붙은 컬럼 (τ = 0, 1) 은 새 정보가 없다 -> 경사 폭 추정·절단에서 제외
        alpha = alpha * _smooth(tau, 0.0, TAU_EDGE) * _smooth(1.0 - tau, 0.0, TAU_EDGE)
    return tau, alpha, U, L, res


def _plr_slopes(x):
    """슬라이스 안 선형 재구성 기울기 (NZ, ..., M): 위->아래 슬라이스당 조성 변화. van Albada 제한자
    (r = <f-U, L-f>/|L-f|^2, φ = (r²+r)/(r²+1), r<=0 -> 0) + 분율 [0,1] 유지 스케일."""
    U, L, _, _ = _neighbors(x)
    a, b = x - U, L - x
    r = (a * b).sum(-1) / ((b * b).sum(-1) + PLR_EPS ** 2)
    phi = np.where(r > 0, (r * r + r) / (r * r + 1.0), 0.0)
    s = phi[..., None] * b
    hs = 0.5 * np.abs(s)
    with np.errstate(divide="ignore", invalid="ignore"):
        lim = np.where(hs > 0, np.minimum(x, 1.0 - x) / hs, np.inf)
    lam = np.minimum(1.0, lim.min(-1))
    return s * lam[..., None]


def _Q(v, w):
    """∫ o, o(v) = clip(1/2 - v/(2w), 0, 1) (v = ζ - 중심): v<-w -> v + w, |v|<=w -> 이차, v>w -> w."""
    ws = np.maximum(w, 1e-300)
    vc = np.clip(v, -w, w)
    mid = 0.5 * (vc + w) - (vc * vc - w * w) / (4.0 * ws)
    return np.where(v < -w, v + w, np.where(v > w, w, mid))


def _ramp_center(tau, w, iters: int = 60):
    """∫_0^1 clip(1/2 - (ζ - c)/(2w), 0, 1) dζ = τ 를 만족하는 중심 c (이분법, c 에 단조)."""
    lo = -w - 1e-9 + np.zeros_like(tau)
    hi = 1.0 + w + 1e-9 + np.zeros_like(tau)
    for _ in range(iters):
        c = 0.5 * (lo + hi)
        I = _Q(1.0 - c, w) - _Q(-c, w)
        big = I > tau
        hi = np.where(big, c, hi)
        lo = np.where(big, lo, c)
    return 0.5 * (lo + hi)


def _ramp_widths(tau, alpha):
    """기준 행 A, S 컬럼의 바닥 계면 경사 반폭 w (NZ, 2QX) [슬라이스 비율].
    슬라이스 k 주변 (k-1..k+1) 에서 α² 가중한 컬럼 계면 절대 높이 Z_c 를 구하고, 같은 행 이웃 컬럼과의 높이차
    (활성도 가중 평균, c=0 은 거울 이웃) 를 컬럼 폭 안의 계면 상승 W_c 로 본다: w = W_c / (4 DZ) (반폭 = W/2)."""
    zt = (Z_TOP - DZ * np.arange(NZ))[:, None]
    wk = alpha ** 2
    zk = zt - tau * DZ

    def win(a):
        pad = np.zeros((1,) + a.shape[1:])
        return np.concatenate([pad, a[:-1]]) + a + np.concatenate([a[1:], pad])
    S = win(wk)
    Z = win(wk * zk) / np.maximum(S, 1e-300)
    act = np.maximum(np.maximum(np.concatenate([np.zeros((1, tau.shape[1])), alpha[:-1]]), alpha),
                     np.concatenate([alpha[1:], np.zeros((1, tau.shape[1]))]))
    Z, act = Z.reshape(NZ, 2, _QX), act.reshape(NZ, 2, _QX)
    Zl = np.concatenate([Z[..., :1], Z[..., :-1]], -1); al = np.concatenate([act[..., :1], act[..., :-1]], -1)
    Zr = np.concatenate([Z[..., 1:], Z[..., -1:]], -1)
    ar = np.concatenate([act[..., 1:], np.zeros((NZ, 2, 1))], -1)
    W = (al * np.abs(Z - Zl) + ar * np.abs(Zr - Z)) / np.maximum(al + ar, 1e-300)
    return (0.25 * W / DZ).reshape(NZ, -1) * (alpha > 0)


def _transfer_fix(c, tw, f):
    """하위층 조성 c (NZ, NP, ..., M) 의 음수를 0 으로 자른 뒤, 물질 부피 Σ_j tw_j c_j = f 를 정확히 되돌린다
    (gaa_voxel._transfer_fix 와 같은 방식: 과잉 물질은 층마다 기존 양에 비례해 덜고, 부족 물질에 채움).
    층 합 = 1, c >= 0, 입력에 대해 연속."""
    c = np.clip(c, 0.0, None)
    c = c / np.maximum(c.sum(-1, keepdims=True), 1e-300)
    tot = (tw * c).sum(1, keepdims=True)
    r = f[:, None] - tot
    neg = np.minimum(r, 0.0)
    pos = np.maximum(r, 0.0)
    take = np.minimum(c * np.where(tot > 1e-300, -neg / np.maximum(tot, 1e-300), 0.0), c)
    R = take.sum(-1, keepdims=True)
    Dp = pos.sum(-1, keepdims=True)
    c = c - take + R * np.where(Dp > 1e-300, pos / np.maximum(Dp, 1e-300), 0.0)
    return np.clip(c, 0.0, None)


# 기준 컬럼 블록 (사분면 인덱스: 행 r = AA 중심에서 y 방향, 열 c = 트렌치 중심에서 x 방향).
# 제약이 보장하는 영역: AA 행 |Y| < 4 <= W/2, STI 행 |Y| >= 14 >= W/2, 막 열 X >= 15 > 트렌치 반폭 최대 14.
_RA, _RS = np.arange(0, 4), np.arange(14, 16)
_CF, _CH = np.arange(12, 16), np.array([0])
REF_EPS = 0.0         # 기준 컬럼 작은 분율 게이트 (기본 0 = 정답 voxel 에서 정확·매끄러움). 노이즈 섞인 예측 voxel 은
                      # ref_eps=0.04 권장 (분율 < 0.04 = 0.2 nm 조각을 경계로 쓰지 않음: σ=0.05 노이즈 층 수 ~650 -> ~120).
                      # 단 게이트 구간 [ε, 2ε] 에서 경계 이동이 최대 ~2.9 배 빨라져 0.02 nm 연속성 기준(1.5)을 넘는다.


def _ref_column(q, rows, cols, eps=REF_EPS):
    """블록 평균 기준 컬럼 (NZ, M). eps > 0 이면 작은 분율을 C1 게이트로 0 (f <= eps -> 0, >= 2 eps 그대로) 후 정규화."""
    c = q[:, rows][:, :, cols].mean(axis=(1, 2))
    if eps > 0:
        c = c * _smooth(c, eps, 2.0 * eps)
    s = c.sum(-1, keepdims=True)
    return np.where(s > 0, c / np.maximum(s, 1e-300), 0.25)


def optical_layers(frac, merge_tol: float = 1e-9, plr: bool = True, ramp: bool = True, ref_eps: float | None = None,
                   return_info: bool = False):
    """DRAM voxel -> RCWA 광학 하위층 (voxel 만으로 정의, 정답 파라미터 미사용).

    frac (NZ, NY, NX, 4) 단일 구조. 반환 frac_layers (L, NY, NX, 4) float64, thick_nm (L,) (위 -> 아래,
    합 = NZ*DZ, 연속 동일층 병합, 물질 부피 voxel 마다 정확 보존, 분율 >= 0, x·y 대칭).
    사분면(16x16)에서 계산해 거울 복사한다. 슬라이스 k 를 경계 p (슬라이스 비율, 위에서 0 -> 1) 로 하위층으로 나눈다.

    1. 기준 컬럼 4개 (물질 순서 모델, 컨택 홀 v1.4 material 모드의 확장): AA 중심 행 A (iy 16) / STI 중심 행 S
       (iy 31) x 막 열 F (ix 31, 항상 트렌치 밖) / 트렌치 열 H (ix 16). 각 컬럼을 물리 순서 air -> Si3N4 -> SiO2
       -> Si 로 쌓은 누적 경계(<= 3개씩)가 하위층 경계. 행 A, S 의 voxel 은 물질별 트렌치 비율
       h_m = (F_m - f_m) / T_m 로 'h·H + (1-h)·F' (막 물질별로 다른 개구 -> 하드마스크/패드 개구 계단 정확).
       행 S 의 SiO2 는 패드 몫(행 A 의 SiO2 하위층 = 패드)에 행 A 의 h 를 쓰고 나머지(STI)를 부피 보존으로 정함
       (패드 개구 ≠ STI 트렌치 CD 계단). -> 하드마스크 상면, 패드(3-8 nm < DZ)·Si 상면 3상 슬라이스가 정확.
    2. 바닥 계단 보강 (행 A, S 의 각 컬럼): 위·아래 이웃 슬라이스 U, L 로 f = τU + (1-τ)L 분해.
       게이트 α = (대비 |U-L|²) x (계단성: U≈U2, L≈L2 — 측벽 선형 이동과 구별) x (2상 일관성) x (위 air /
       아래 고체 = 바닥형) 의 C1 smoothstep 곱. 라운딩 바닥은 컬럼마다 높이가 달라 한 컬럼 안에서도 기울어지므로
       계면을 경사(ramp, 반폭 w = 이웃 컬럼 계면 높이차 / 4 DZ, 주변 3 슬라이스 α² 가중 절대 높이) 로 두고,
       ∫ = τ 가 되도록 중심을 정해 중심에 경계를 추가, 하위층 평균은 해석 적분. 조성 = (1-α)·[1] + α·[ramp].
    3. 행 분해: 다른 행의 voxel 은 같은 열의 행 A, S voxel 로 β f_A + (1-β) f_S (+ 잔차는 모든 하위층에 균일)
       (AA 폭 W(z) 경계 행). β 는 voxel 별 사영 (연속).
    4. 슬라이스 안 선형 재구성 (PLR, plr=True): 측벽 테이퍼·보잉·AA 폭 테이퍼로 조성이 z 에 선형으로 변하는
       voxel 은 슬라이스 평균 한 층으로 두면 2차 오차가 깊은 트렌치 전체에 쌓인다 (5 nm 층: ~0.4-0.9σ).
       슬라이스를 반으로 나누는 경계(0.5)를 넣고, 기울기 s (van Albada 제한자 + [0,1] 유지 스케일) 로
       위/아래 반에 f ∓ s/4 (부피 보존). 1-2 에서 이미 나뉜 voxel (조성 비균일) 과 계단 voxel 은 끈다 (C1 게이트).
    5. 음수 정리 (_transfer_fix) 후 물질 부피 정확 복원, 두께 <= 5e-6 nm 조각 제거, 연속 동일층 병합.
    모든 단계는 frac 의 연속 함수 (게이트는 C1, 경계는 두께 0 으로 생기고 사라짐). 예외: 5e-6 nm 미만 조각 제거.
    scripts/check_dram_voxel.py: 0.02 nm 스텝 출력 1차차분 max/median <= 1.07 (13 파라미터 + 경계 사례).

    ref_eps: 기준 컬럼 작은 분율 게이트 (기본 REF_EPS = 0). 노이즈 섞인 예측 voxel 에는 0.04 권장 (층 수 억제).
    plr=False / ramp=False 는 비교용 (층 수 ~40 % 감소, 정확도 ~2 배 나쁨: reports/dram_voxel_expert.md).
    return_info=True 면 dict(vol_residual, n_layers, min_frac, alpha, tau) 추가.
    """
    f = _sanitize(frac)
    if f.shape != (NZ, NY, NX, N_MAT):
        raise ValueError(f"frac must be {(NZ, NY, NX, N_MAT)} (no batch dim), got {f.shape}")
    q = f[:, _QY:, _QX:, :]                                   # (NZ, QY, QX, M) 사분면 (중심 -> 바깥)
    re_ = REF_EPS if ref_eps is None else ref_eps
    refs = [_ref_column(q, r, c, re_) for r, c in ((_RA, _CF), (_RA, _CH), (_RS, _CF), (_RS, _CH))]   # F_A, H_A, F_S, H_S
    bnds = [np.clip(np.cumsum(r[..., _ORDER], -1)[..., :3], 0, 1) for r in refs]
    xr = np.concatenate([q[:, 0], q[:, -1]], 1)               # 기준 행 A, S 의 컬럼 (NZ, 2 QX, M)
    tau, alpha, U, L, res_t = _column_steps(xr)
    if ramp:
        w = _ramp_widths(tau, alpha)
        cen = _ramp_center(tau, w)
    else:
        w, cen = np.zeros_like(tau), tau
    tcut = np.where(alpha > 0, np.clip(cen, 0.0, 1.0), 1.0)  # 게이트가 닫힌 컬럼은 경계를 만들지 않음
    extra = [np.full((NZ, 1), 0.5)] if plr else []
    pts = np.sort(np.concatenate([np.zeros((NZ, 1))] + bnds + extra + [tcut, np.ones((NZ, 1))], 1), 1)
    gap = np.diff(pts, axis=1)
    gap = np.where(gap > CUT_TOL, gap, 0.0)
    pts = np.concatenate([np.zeros((NZ, 1)), np.cumsum(gap, 1)], 1)
    pts /= pts[:, -1:]
    t = np.diff(pts, axis=1)                                  # (NZ, NP) 비율
    mid = 0.5 * (pts[:, 1:] + pts[:, :-1])
    # 1. 기준 행 A, S: 물질 순서 2상 모델
    mats = [_mat_at(b, mid) for b in bnds]
    layA, hA = _xlayers(refs[0], refs[1], q[:, 0], mats[0], mats[1], t)
    layS, _ = _xlayers(refs[2], refs[3], q[:, -1], mats[2], mats[3], t, pad=(mats[0] == SIO2), h_pad=hA[..., SIO2])
    # 2. 바닥 계단(경사) 보강: 하위층 j 의 위 이웃(U) 비율 o_j = 하위층 평균 ramp
    tj = np.maximum(t[..., None], 1e-300)
    o = np.where(t[..., None] > 0, (_Q(pts[:, 1:, None] - cen[:, None], w[:, None])
                                    - _Q(pts[:, :-1, None] - cen[:, None], w[:, None])) / tj, 0.0)   # (NZ, NP, 2QX)
    lt = o[..., None] * U[:, None] + (1 - o[..., None]) * L[:, None] + res_t[:, None]
    a = alpha[:, None, :, None]
    layR = (1 - a) * np.concatenate([layA, layS], 2) + a * lt
    layA, layS = layR[:, :, :_QX], layR[:, :, _QX:]
    # 3. 행 분해 (voxel 별 β)
    dA = q[:, 0] - q[:, -1]                                   # (NZ, QX, M)  AA 행 - STI 행 (열별)
    dd = (dA * dA).sum(-1)[:, None]
    beta = np.clip(((q - q[:, -1:]) * dA[:, None]).sum(-1) * dd / (dd * dd + 1e-12), 0.0, 1.0)   # (NZ, QY, QX)
    res = q - beta[..., None] * q[:, :1] - (1 - beta[..., None]) * q[:, -1:]
    b = beta[:, None, :, :, None]
    lay = b * layA[:, :, None] + (1 - b) * layS[:, :, None] + res[:, None]      # (NZ, NP, QY, QX, M)
    # 4. 슬라이스 안 선형 재구성 (반 슬라이스 평균 위치 ∓1/4 -> 하위층 분할과 무관 = 연속)
    if plr:
        s = _plr_slopes(q)                                    # (NZ, QY, QX, M)
        aR = alpha.reshape(NZ, 2, _QX)
        a_all = beta * aR[:, :1] + (1 - beta) * aR[:, 1:]     # (NZ, QY, QX)
        u = (t[:, :, None, None] * ((lay - q[:, None]) ** 2).sum(-1)).sum(1)      # 하위층 조성 비균일도
        lam = (1 - a_all) * (1 - _smooth(u, *PLR_U))
        hpos = np.where(mid < 0.5, -0.25, 0.25)
        lay = lay + hpos[:, :, None, None, None] * (lam[..., None] * s)[:, None]
    # 5. 음수 정리 + 부피 복원, 병합
    lay = _transfer_fix(lay, t[:, :, None, None, None], q)
    kk, jj = np.nonzero(t > 0)
    lay = _mirror_quadrant(lay[kk, jj])
    lm, tm = _merge(lay, t[kk, jj] * DZ, merge_tol)
    if not return_info:
        return lm, tm
    vol_l = (lm * tm[:, None, None, None]).sum(0)
    info = dict(vol_residual=float(np.abs(vol_l - f.sum(0) * DZ).max() / DZ), n_layers=len(tm), min_frac=float(lm.min()),
                alpha=alpha, tau=tau)
    return lm, tm, info


def n_optical_layers(frac) -> int:
    """광학 하위층 수 (RCWA 비용 지표)."""
    return int(len(optical_layers(frac)[1]))


# --------------------------------------------------------------------------- misc
def cross_section(frac, axis: str = "x", index=None) -> np.ndarray:
    """중심 단면 (NZ, N, 4): axis='x' -> AA 중심 행 평균의 x-z 단면, 'y' -> 트렌치 중심 열 평균의 y-z 단면."""
    f = _sanitize(frac)
    if axis == "x":
        rows = _ROWS_C if index is None else np.atleast_1d(index)
        return f[..., :, rows, :, :].mean(axis=-3)
    cols = _COLS_C if index is None else np.atleast_1d(index)
    return f[..., :, :, cols, :].mean(axis=-2)
