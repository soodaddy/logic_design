"""GAA 나노시트 게이트 구조의 voxel 표현 (SPEC v2.0 G3/G4, 담당: ocd-voxel-expert).

구조의 유일한 출처는 `ocdvox.gaa_geometry` (상수, slice_rects, layer_breakpoints, profile, 지표).
이 모듈은 그 정의를 voxel 격자로 옮기고(voxelize), voxel 에서 profile 을 다시 읽고(extract_profile),
voxel 에서 RCWA 용 광학 하위층을 만든다(optical_layers). exact_layers 는 파라미터에서 직접 만든
검증 기준 층 구조다.

규약 (SPEC G1)
  * frac[k, iy, ix, m]: 물질 부피분율 float32, 합 = 1, k = 0 최상단 슬라이스 [100, 97.5] nm.
  * 물질 0 air, 1 Si, 2 SiO2, 3 Si3N4, 4 SiGe.  NX = NY = 32, NZ = 48, DZ = 2.5 nm.
  * voxel 중심 x = (ix + 0.5) DXV, y = (iy + 0.5) DYV; 게이트 중심 x = PX/2, 스택 중심 y = PY/2 는
    voxel 경계 위 -> 사분면 [0, PX/2] x [0, PY/2] 만 계산하고 거울 복사 (x, y 대칭 비트 정확).

안티에일리어싱 (voxelize)
  * 측면: gaa_geometry.slice_rects 와 같은 사분면 축정렬 직사각형 분할을 높이 샘플마다 벡터화해
    만들고(_rects, slice_rects 와 동일함을 scripts/check_gaa_voxel.py 가 확인), 직사각형과 voxel 의
    겹침 면적(분리형 1D 겹침 길이의 곱)으로 분율을 정확히 계산한다.
  * 수직: 각 슬라이스를 layer_breakpoints (수평 계면) 와 스택 폭 W(z)/2 가 y voxel 경계를 지나는
    높이에서 나눈다. 그 조각 안에서 측면 경계는 z 에 선형(스택 폭) -> 중점 1개로 정확.
    트렌치 조각(Lt(z) 테이퍼+푸팅, 비선형)은 NSUB_TRENCH 개 중점으로 적분.
"""
from __future__ import annotations

import numpy as np

from ocdvox import gaa_geometry as G

# --------------------------------------------------------------------------- constants (from gaa_geometry)
MATERIALS = G.MATERIALS
AIR, SI, SIO2, SIN, SIGE = G.AIR, G.SI, G.SIO2, G.SIN, G.SIGE
N_MAT = G.N_MAT
PX, PY, NX, NY, NZ, DZ = G.PX, G.PY, G.NX, G.NY, G.NZ, G.DZ
Z_TOP, Z_BOT = G.Z_TOP, G.Z_BOT
DXV, DYV = G.DXV, G.DYV
assert NX % 2 == 0 and NY % 2 == 0, "quadrant mirroring needs even NX, NY"
_QX, _QY = NX // 2, NY // 2
_QXE = np.arange(_QX + 1) * DXV     # 사분면 x voxel 경계 (게이트 중심에서 바깥으로)
_QYE = np.arange(_QY + 1) * DYV
_HX, _HY = 0.5 * PX, 0.5 * PY

NSUB_TRENCH = 16      # 트렌치 조각당 z 중점 수 (Lt(z) 비선형)
EXACT_DZ = 0.5        # exact_layers: 측면 경계가 z 에 따라 변하는 구간의 최대 층 두께 [nm]
EXACT_DZ_STACK = 1.0  # exact_layers: 스택 폭 테이퍼 구간의 최대 층 두께 [nm] (0.5 대비 <= 0.013σ)
EXACT_NSUB = 8        # exact_layers: 층당 z 중점 수

z_edges = G.z_edges
z_centers = G.z_centers


def x_centers() -> np.ndarray:
    return (np.arange(NX) + 0.5) * DXV


def y_centers() -> np.ndarray:
    return (np.arange(NY) + 0.5) * DYV


# --------------------------------------------------------------------------- lateral geometry
_T = 7  # 단면당 최대 직사각형 수 (gap 층: 스택 옆 3 + 스택 안 4)


def _rects(p: np.ndarray, d: dict, z: np.ndarray):
    """높이 샘플 z (S,) 의 사분면 직사각형 분할 (gaa_geometry.slice_rects 의 벡터화 판).
    반환 X0, X1, Y0, Y1 (S, T) float64, mat (S, T) int. 쓰지 않는 칸은 면적 0."""
    S = z.size
    X0 = np.zeros((S, _T)); X1 = np.zeros((S, _T)); Y0 = np.zeros((S, _T)); Y1 = np.zeros((S, _T))
    mat = np.zeros((S, _T), dtype=np.int64)
    t_spc = p[9]

    def put(mask, slot, x0, x1, y0, y1, m):
        X0[mask, slot] = np.broadcast_to(x0, (S,))[mask]
        X1[mask, slot] = np.broadcast_to(x1, (S,))[mask]
        Y0[mask, slot] = np.broadcast_to(y0, (S,))[mask]
        Y1[mask, slot] = np.broadcast_to(y1, (S,))[mask]
        mat[mask, slot] = m

    above = z > d["z_ild"]
    trench = ~above & (z > d["z_ts"])
    stack = (z <= d["z_ts"]) & (z > d["z_sti"])
    sti = z <= d["z_sti"]
    gi = G._gap_index(d, z)
    gap = stack & (gi >= 0)
    solid = stack & (gi < 0)                      # 시트 / 노출 서브핀
    w2 = np.minimum(0.5 * G.stack_width(p, z), _HY)
    xt = np.where(trench, 0.5 * G.trench_cd(p, z), 0.5 * d["Lb"])
    # 공기 / 트렌치 띠 (트렌치 구간: 모든 Y; 스택 구간: 스택 옆 Y >= w2)
    put(above, 0, 0.0, _HX, 0.0, _HY, AIR)
    ys = np.where(trench, 0.0, w2)
    strip = trench | stack
    put(strip, 0, 0.0, xt, ys, _HY, AIR)
    put(strip, 1, xt, xt + t_spc, ys, _HY, SIN)
    put(strip, 2, xt + t_spc, _HX, ys, _HY, SIO2)
    # STI 구간
    put(sti, 0, 0.0, _HX, w2, _HY, SIO2)
    put(sti | solid, 3, 0.0, _HX, 0.0, w2, SI)
    # gap 층 (스택 안)
    xg = 0.5 * d["Lg_gap"][np.maximum(gi, 0)]
    r2 = np.minimum(0.5 * p[14], w2)
    put(gap, 3, 0.0, xg, 0.0, r2, SIGE)
    put(gap, 4, 0.0, xg, r2, w2, AIR)
    put(gap, 5, xg, d["Xsd"], 0.0, w2, SIN)
    put(gap, 6, d["Xsd"], _HX, 0.0, w2, SI)
    return X0, X1, Y0, Y1, mat


def _overlap(a, b, edges):
    """[a, b] 와 각 voxel 구간의 겹침 길이. a, b (...,) -> (..., n)."""
    lo, hi = edges[:-1], edges[1:]
    return np.clip(np.minimum(b[..., None], hi) - np.maximum(a[..., None], lo), 0.0, None)


def _quadrant_maps(p, d, z, w, group, n_groups):
    """높이 샘플 z (S,) 의 정확한 사분면 측면 분율을 가중 w (S,) 로 group (S,) 별 합산.
    -> (n_groups, QY, QX, M) float64."""
    X0, X1, Y0, Y1, mat = _rects(p, d, z)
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


def _w_crossings(p, d, lo, hi):
    """스택 폭 W(z)/2 가 y voxel 경계를 지나는 z (lo < z < hi, z <= z_ts)."""
    if p[3] == 0.0:
        return np.zeros(0)
    # W(z) = w_sh + w_tap (z_ts - z) / z_ts  ->  z = z_ts - (2 y - w_sh) z_ts / w_tap
    zc = d["z_ts"] - (2.0 * _QYE - p[2]) * d["z_ts"] / p[3]
    return zc[(zc > lo) & (zc < hi) & (zc < d["z_ts"])]


def _pieces(p, d, edges_desc, max_trench=None, max_var=None):
    """구간 [Z_BOT, Z_TOP] 을 슬라이스 경계 edges_desc + 수평 계면 + W 교차점으로 나눈 조각 목록.
    반환 top (n,), bot (n,), zone_var (n,) bool (측면 경계가 z 에 비선형으로 변하는 트렌치 조각)."""
    bps = G.layer_breakpoints(p)
    cuts = np.concatenate([edges_desc, bps[(bps < Z_TOP) & (bps > Z_BOT)], _w_crossings(p, d, Z_BOT, Z_TOP)])
    cuts = np.unique(cuts)[::-1]
    top, bot = cuts[:-1], cuts[1:]
    keep = top - bot > 1e-12
    return top[keep], bot[keep]


def _samples(p, d, top, bot, group, n_trench, n_other):
    """조각마다 중점 샘플 (트렌치 조각 n_trench 개, 나머지 n_other 개). 가중 = 조각 두께 / n."""
    mid = 0.5 * (top + bot)
    is_tr = (mid > d["z_ts"]) & (mid <= d["z_ild"])
    n = np.where(is_tr, n_trench, n_other)
    idx = np.repeat(np.arange(top.size), n)
    j = np.arange(idx.size) - np.repeat(np.cumsum(n) - n, n)
    frac = (j + 0.5) / n[idx]
    zs = top[idx] - (top - bot)[idx] * frac
    ws = ((top - bot) / n)[idx]
    return zs, ws, group[idx]


# --------------------------------------------------------------------------- voxelize
def voxelize(params, nsub_trench: int = NSUB_TRENCH) -> np.ndarray:
    """물질 부피분율 (NZ, NY, NX, 5) float32. gaa_geometry.validate_params 로 검사 (ValueError)."""
    p = G.validate_params(params)
    d = G.derived(p)
    e = z_edges()
    top, bot = _pieces(p, d, e)
    k = np.minimum((Z_TOP - 0.5 * (top + bot)) // DZ, NZ - 1).astype(np.int64)
    zs, ws, gk = _samples(p, d, top, bot, k, nsub_trench, 1)
    q = _quadrant_maps(p, d, zs, ws / DZ, gk, NZ)
    q /= q.sum(axis=-1, keepdims=True)
    return _mirror_quadrant(q).astype(np.float32)


def voxelize_batch(P) -> np.ndarray:
    """(n, 15) -> (n, NZ, NY, NX, 5) float32."""
    P = np.atleast_2d(np.asarray(P, dtype=np.float64))
    return np.stack([voxelize(p) for p in P])


# --------------------------------------------------------------------------- exact layers
def exact_layers(params, dz_max: float = EXACT_DZ, dz_stack: float | None = None, nsub: int = EXACT_NSUB,
                 merge_tol: float = 1e-9):
    """파라미터에서 직접 만든 기준 광학층 (검증 기준). 수평 계면(layer_breakpoints)은 정확한 층 경계,
    측면 경계가 z 에 따라 변하는 구간은 계단: 트렌치(테이퍼·푸팅) 두께 <= dz_max, 스택 폭 테이퍼(z <= z_ts,
    w_tap > 0) 구간 두께 <= dz_stack (기본 EXACT_DZ_STACK).
    측면 분율은 voxelize 와 같은 32x32 격자 위의 정확한 겹침 면적 (각 층에서 nsub 중점 평균).
    반환 frac_layers (L, NY, NX, 5) float64, thick_nm (L,) (합 = NZ*DZ, 위 -> 아래), 연속 동일층 병합."""
    p = G.validate_params(params)
    d = G.derived(p)
    bps = G.layer_breakpoints(p)
    cuts = np.unique(np.concatenate([[Z_TOP, Z_BOT], bps[(bps < Z_TOP) & (bps > Z_BOT)]]))[::-1]
    tops, bots = [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = 0.5 * (a + b)
        if mid > d["z_ild"]:
            step = np.inf
        elif mid > d["z_ts"]:
            step = dz_max
        else:
            step = (EXACT_DZ_STACK if dz_stack is None else dz_stack) if p[3] != 0.0 else np.inf
        n = max(1, int(np.ceil((a - b) / step - 1e-9))) if np.isfinite(step) else 1
        zz = a - (a - b) * np.arange(n + 1) / n
        tops.append(zz[:-1]); bots.append(zz[1:])
    top, bot = np.concatenate(tops), np.concatenate(bots)
    grp = np.arange(top.size)
    zs, ws, g = _samples(p, d, top, bot, grp, nsub, nsub)
    q = _quadrant_maps(p, d, zs, ws / np.repeat(top - bot, nsub), g, top.size)
    q /= q.sum(axis=-1, keepdims=True)
    lay = _mirror_quadrant(q)
    return _merge(lay, top - bot, merge_tol)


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
        if not thick[0]:            # 맨 앞의 얇은 층들은 첫 두꺼운 층과 같은 묶음
            new[np.argmax(thick)] = False
        lay, t = _group_mean(lay, t, new)
    diff = np.abs(np.diff(lay.reshape(len(t), -1), axis=0)).max(axis=1)
    lm, tm = _group_mean(lay, t, np.concatenate([[True], diff > merge_tol]))
    tm = tm * ((NZ * DZ) / tm.sum())
    return lm, tm


# --------------------------------------------------------------------------- input hygiene
def clean_frac(frac, symmetrize: bool = True) -> np.ndarray:
    """예측 voxel 정리: 음수 0 으로 자르기, (선택) x·y 거울 대칭 평균, 합 = 1 정규화 (합 0 이면 air).
    (..., NZ, NY, NX, 5) -> float64 같은 형상."""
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
_ROWS_C = np.array([NY // 2 - 1, NY // 2])     # 스택 중심 y 행 (15, 16)
_COLS_C = np.array([NX // 2 - 1, NX // 2])     # 게이트 중심 x 열 (15, 16)
_ROWS_E = np.array([0, NY - 1])                # 셀 y 가장자리 행 (스택 사이)
_COLS_E = np.array([0, NX - 1])                # 셀 x 가장자리 열 (S/D)


def extract_profile(frac) -> dict:
    """voxel 만으로 profile 추출 (reports/logic_expert.md 4절 레시피 그대로, 정답 파라미터 미사용).

    frac (..., NZ, NY, NX, 5) (배치 차원 허용). 음수·합≠1 은 잘라내고 정규화한 뒤 계산.
    반환 dict: z_edges (NZ+1,), z (NZ,), 그리고 (..., NZ) 배열
      a_u   : S/D 컬럼(iy 15,16 / ix 0,31) air 평균 = ILD 상면 위 비율
      lg_c  : 행 15,16 평균의 게이트 물질 g = air+SiGe, h = clip((g-a_u)/(1-a_u),0,1), Σ_x h DXV
      isp_c : Σ_x f_SiN(행 15,16) DXV / 2 / (1-a_u)
      w_c   : Σ_y f_Si(열 15,16) DYV / (1-a_u)
      res_c : Σ_y f_SiGe(열 15,16) DYV / (1-a_u)
      lt_e  : 행 0,31 의 air 로 lg_c 와 같은 방식,  sp_e : 행 0,31 SiN 으로 isp_c 와 같은 방식
      si_c  : 중앙 2x2 블록 f_Si 평균 (정규화 없음)
      valid : a_u < 0.5,  top_z : Z_TOP - Σ a_u DZ
    1 - a_u < 1e-3 인 슬라이스의 폭 량은 NaN (gaa_geometry.reference_profile 과 같은 규칙).
    """
    f = _sanitize(frac)
    a_u = f[..., :, _ROWS_C[:, None], _COLS_E[None, :], AIR].mean(axis=(-1, -2))       # (..., NZ)
    below = 1.0 - a_u
    ok = below >= 1e-3
    inv = np.where(ok, 1.0 / np.maximum(below, 1e-3), np.nan)
    rc = f[..., :, _ROWS_C, :, :].mean(axis=-3)                                         # (..., NZ, NX, M)
    re = f[..., :, _ROWS_E, :, :].mean(axis=-3)
    cc = f[..., :, :, _COLS_C, :].mean(axis=-2)                                         # (..., NZ, NY, M)

    def gate_width(g):
        h = np.clip((g - a_u[..., None]) * inv[..., None], 0.0, 1.0)
        return np.where(ok, (np.nan_to_num(h)).sum(-1) * DXV, np.nan)

    lg_c = gate_width(rc[..., AIR] + rc[..., SIGE])
    lt_e = gate_width(re[..., AIR])
    isp_c = rc[..., SIN].sum(-1) * DXV * 0.5 * inv
    sp_e = re[..., SIN].sum(-1) * DXV * 0.5 * inv
    w_c = cc[..., SI].sum(-1) * DYV * inv
    res_c = cc[..., SIGE].sum(-1) * DYV * inv
    si_c = f[..., :, _ROWS_C[:, None], _COLS_C[None, :], SI].mean(axis=(-1, -2))
    e = z_edges()
    top_z = e[0] - (a_u * DZ).sum(-1)
    return dict(z_edges=e, z=z_centers(), a_u=a_u, lg_c=lg_c, isp_c=isp_c, w_c=w_c, res_c=res_c,
                lt_e=lt_e, sp_e=sp_e, si_c=si_c, valid=a_u < 0.5,
                top_z=float(top_z) if np.ndim(top_z) == 0 else top_z)


def extract_metrics(frac) -> dict:
    """logic_metrics(extract_profile(frac)) (단일 구조)."""
    return G.logic_metrics(extract_profile(frac))


# --------------------------------------------------------------------------- optical layers (SPEC G4)
_ROWS_STACK = np.arange(NY // 2 - 2, NY // 2 + 2)          # |Y| < 4 nm: 항상 스택 안 (W >= 10)
_ROWS_SIDE = np.array([0, 1, NY - 2, NY - 1])            # |Y| >= 28 nm: 항상 스택 밖 (W <= PY-8)
TAU_EPS = 1e-4        # 컬럼 계면 위치 τ_v 분모 정칙화 (분율² 단위)
GATE_S = (30.0, 150.0)  # 경계 β 게이트: Σ|d|^6 q 가 30 이하면 정확히 0, 150 이상이면 정확히 1 (사이 C1 smoothstep, log 척도)
                      # 정답 voxel 45 구조: 실제 계면 S >= 357, 테이퍼·푸팅뿐인 슬라이스 S <= 21
RHO0 = 0.005          # 일관성 가중 척도 (설명 안 되는 대비 비율 ~7 % 에서 가중 1/2)
MS_BANDS = (0.05, 0.02, 0.01, 0.005, 0.0025)   # 경계 β 의 mean-shift (최빈값) 커널 폭 (담금질)
DEAD = 2e-4          # 경계 데드밴드 (슬라이스 비율)
SNAP_H = 0.05         # voxel 계면 τ_v 를 계면 후보 β 에 붙이는 연성 배정 커널 폭
SNAP_DRIFT = 0.05     # 테이퍼에 의한 이웃-국소 조성 차 척도 (τ 불확도 = SNAP_DRIFT/|d|)
SNAP_HOMOG = -30.0    # '균질(분할 안 함)' 선택지의 logit: 실제 β 가 있으면 τ_v 가 모든 β 에서 ~0.4 이상 떨어질 때만 균질
IPF_ITERS = 100       # 하위층 조성의 반복 비례 맞춤(IPF) 반복 수
IPF_SEED = 1e-4       # IPF 씨앗 (모든 하위층에 f 를 이 비율로 섞어 해 존재 보장)
T_DROP = 1e-7         # 이보다 얇은 하위층 [nm] 은 앞 층에 부피 보존 병합 (광학 영향 ~1e-10, 사실상 연속)


def _air_map():
    a = np.zeros((NY, NX, N_MAT)); a[..., AIR] = 1.0
    return a


def _si_map():
    a = np.zeros((NY, NX, N_MAT)); a[..., SI] = 1.0
    return a


def _gate(S):
    x = np.clip((np.log(np.maximum(S, 1e-300)) - np.log(GATE_S[0])) / np.log(GATE_S[1] / GATE_S[0]), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _mode(w, x, m0):
    """가중 w 인 값 x (NZ, n) 의 최빈값: m0 에서 시작해 커널 폭을 줄여 가며 mean-shift (연속 함수)."""
    m = m0
    for h in MS_BANDS:
        k = w * np.exp(-0.5 * ((x - m[:, None]) / h) ** 2)
        m = ((k * x).sum(1) + 1e-12 * m) / (k.sum(1) + 1e-12)
    return m


def _boundaries(dd, tau, q, rows):
    """행 묶음 rows 의 슬라이스 경계 β 와 계면 신뢰도 g, 각 (NZ,).
    가중 w = |d|^6 q: 물질이 통째로 바뀌고(|d|^2 = 2 -> w = 8) 2성분 분해와 일관된(q ~ 1) voxel 이 지배,
    테이퍼 voxel(|d|^2 ~ 0.01-0.1) 은 무시. β = mode_w(τ) (담금질 mean-shift: 치우친 τ 배제),
    g = C1 게이트(S = Σw; GATE_S). S 는 계면 위치 τ* 와 무관하므로 계면이 슬라이스 끝에 다가가도 g = 1 로
    유지된다 (연속·매끄러움). 계면 없는 슬라이스: g = 0 (테이퍼뿐) 또는 τ 가 0/1 에 몰림(이웃이 혼합) ->
    β = 0/1 (분할 없음)."""
    w = (dd[:, rows, :] ** 3 * q[:, rows, :]).reshape(NZ, -1)
    x = tau[:, rows, :].reshape(NZ, -1)
    S = w.sum(1)
    m = _mode(w, x, (w * x).sum(1) / np.maximum(S, 1e-300))
    g = _gate(S)
    b = _deadband(g * m)
    b = 1.0 - _deadband(1.0 - b)
    return b, g


def _cluster(b, width: float = 1e-3, iters: int = 4):
    """(NZ, 4) 경계 후보 중 서로 ~width 보다 가까운 것들을 같은 값으로 모은다 (연속 mean-shift; 0, 1 끝점은
    고정 끌개). 같은 계면을 두 행 묶음/두 단측 추정이 1e-6 정도 다르게 낸 값 사이에 얇은 조각이 생기는 것을 막는다.
    멀리 떨어진 후보(>> width)는 움직이지 않는다."""
    anchors = np.concatenate([b, np.zeros((b.shape[0], 1)), np.ones((b.shape[0], 1))], 1)
    x = b.copy()
    for _ in range(iters):
        allp = np.concatenate([x, anchors[:, -2:]], 1)
        k = np.exp(-0.5 * ((x[:, :, None] - allp[:, None, :]) / width) ** 2)
        x = (k * allp[:, None, :]).sum(-1) / k.sum(-1)
    return x


def _deadband(x):
    """C1 데드밴드: x <= DEAD 이면 0, x >= 2 DEAD 이면 x, 사이 3차 Hermite. float32 voxel 반올림으로 생기는
    슬라이스 끝 1e-4 nm 급 조각을 없앤다 (실제 계면 위치 오차 <= DEAD*DZ = 0.0005 nm)."""
    u = np.clip((x - DEAD) / DEAD, 0.0, 1.0)
    return np.where(x >= 2 * DEAD, x, DEAD * (2.0 * (3 * u * u - 2 * u ** 3) + (u ** 3 - u * u)))


def optical_layers(frac, merge_tol: float = 1e-9, t_drop: float = T_DROP, return_info: bool = False):
    """GAA voxel -> RCWA 광학 하위층 (SPEC G4). voxel 만으로 정의 (정답 파라미터 미사용).

    모델: '이웃 슬라이스 컬럼 모델'. 수평 계면은 셀 전체에서 같은 z 에 있고 한 컬럼(voxel 열) 안의
    층은 >= 2 DZ (시트 >= 5, gap >= 8 nm) 이므로, 계면을 품은 슬라이스 k 의 voxel v 는
        f_k(v) = τ U_v + (1 - τ) L_v ,  U = f_{k-1} (위 슬라이스; k=0 은 air), L = f_{k+1} (맨 아래는 Si 기판)
    로 분해된다 (τ = 슬라이스 위에서 계면까지 비율, 슬라이스 안 모든 voxel 공통).
      1. voxel 별 τ_v = clip(<f-L, d>/(|d|^2+TAU_EPS), 0, 1), d = U - L, 일관성 q_v (상대 잔차).
      2. 계면 후보 β_A, β_B: 두 행 묶음(스택 행 |Y|<4 nm: 시트/gap·z_ts·z_ild; 스택 옆 행 |Y|>=28 nm:
         z_ild·z_sti) 각각에서 대비·일관성 가중(|d|^6 q) τ 의 최빈값(담금질 mean-shift) + 신뢰도 게이트 g
         (Σ 가중이 실제 계면 >= 357, 테이퍼·푸팅뿐 <= 21 -> GATE_S=(30,150) 사이 C1). 데드밴드(0.0005 nm)·
         근접 후보 묶기(_cluster) 로 float32 반올림 조각 제거. 슬라이스당 하위층 <= 3.
      3. voxel 연성 배정: 후보 b 의 logit = -(τ_v-β_b)^2/2h_v^2 + log g_b (h_v^2 = SNAP_H^2 + SNAP_DRIFT^2/|d|^2),
         '균질(P=f)' logit = SNAP_HOMOG.
         수평 계면은 셀 공통이므로 대비 있는 voxel 은 (테이퍼로 τ_v 가 치우쳐도) 실제 β 에 붙는다.
         하위층 j 가 계면 위일 확률 o_j -> 사전 조성 P_j = a_h f + (1-a_h) L + o_j (U - L).
      4. 반복 비례 맞춤(IPF): P_j 를 물질별로 스케일해 Σ_j t_j c_j = f (물질 부피) 와 Σ_m c_j = 1 을 동시에
         맞춤 (P 에 대한 KL 최소 해). 이웃 슬라이스와 측면 형상이 다른 쪽(트렌치 테이퍼·푸팅)만 고쳐지고
         없는 물질은 생기지 않는다 (예: z_ts 위 트렌치 조각에 Si 가 새지 않음). 마지막에 덧셈 보정으로
         물질 부피를 voxel 마다 정확히(1e-15) 보존.
    모든 단계가 frac 의 연속(대부분 C1) 함수 — 임계 분기 없음 (두께 < T_DROP=1e-7 nm 조각 병합만 예외).
    검증(scripts/check_gaa_voxel.py --sections smooth): 0.02 nm 1차차분 max/median <= 1.005, FD h vs h/2 <= 0.05 %.
    정확: 무패턴 막, 시트/gap, ILD/STI 상면, z_ts (측면 형상이 z 에 불변인 쪽이 있으면). 근사: 계면 없는
    트렌치 슬라이스 안의 테이퍼(슬라이스 평균, exact 대비 영향 ~0.01σ), 스택 폭 테이퍼, 스택 가장자리 voxel.

    frac (NZ, NY, NX, 5) (단일 구조). 반환 frac_layers (L, NY, NX, 5) float64, thick_nm (L,) (위 -> 아래,
    합 = NZ*DZ, 연속 동일층 병합). return_info=True 면 dict(vol_residual, n_layers, tau, beta, ...) 추가.
    """
    f = _sanitize(frac)
    if f.shape != (NZ, NY, NX, N_MAT):
        raise ValueError(f"frac must be {(NZ, NY, NX, N_MAT)} (no batch dim), got {f.shape}")
    U = np.concatenate([_air_map()[None], f[:-1]], axis=0)
    L = np.concatenate([f[1:], _si_map()[None]], axis=0)
    dvec = U - L
    dd = (dvec * dvec).sum(-1)                                    # (NZ, NY, NX)
    tau = np.clip(((f - L) * dvec).sum(-1) / (dd + TAU_EPS), 0.0, 1.0)
    res = f - L - tau[..., None] * dvec
    rho = (res * res).sum(-1) / (dd + TAU_EPS)
    q = 1.0 / (1.0 + (rho / RHO0) ** 2)

    (bA, gA), (bB, gB) = _boundaries(dd, tau, q, _ROWS_STACK), _boundaries(dd, tau, q, _ROWS_SIDE)
    cand = _cluster(np.stack([bA, bB], 1))                        # (NZ, 2) 계면 후보
    gc = np.stack([gA, gB], 1)
    pts = np.sort(np.concatenate([np.zeros((NZ, 1)), cand, np.ones((NZ, 1))], 1), axis=1)   # (NZ, 4)
    t = np.diff(pts, axis=1) * DZ                                 # (NZ, NP=3)
    NP = t.shape[1]
    c = np.repeat(f[:, None], NP, axis=1)                         # 분할 없는 슬라이스: 모든 조각 = f
    act = np.flatnonzero((t > t_drop).sum(1) > 1)                 # 실제로 나뉘는 슬라이스만 계산
    r = np.zeros(1)
    if act.size:
        fa, ta, pa, ca_, ga = f[act], t[act], pts[act], cand[act], gc[act]
        # 3. 연성 배정: 후보 b (계면 β_b, 신뢰도 g_b) 또는 '균질'(분할 안 함, P = f).
        #    logit_b = -(τ_v - β_b)^2 / 2h^2 + log g_b,  logit_균질 = SNAP_HOMOG (τ_v 가 모든 β 에서 ~0.2 이상
        #    떨어진 테이퍼 voxel). 수평 계면은 셀 공통이므로 대비 있는 voxel 은 가까운 실제 β 에 붙는다.
        # 커널 폭은 τ_v 의 불확도에 맞춘다: 테이퍼(이웃과 측면 형상 차 ~SNAP_DRIFT)가 만드는 τ 오차 ~ drift/|d|.
        # 대비가 작은 voxel 은 폭이 넓어 β 쪽으로 부드럽게 붙고(배정이 뒤집히지 않음 -> 연속), 대비가 큰 voxel 만
        # τ_v 로 후보를 가린다.
        hv2 = SNAP_H ** 2 + SNAP_DRIFT ** 2 / (dd[act] + TAU_EPS)                    # (A, NY, NX)
        lg = -0.5 * (tau[act][:, None] - ca_[:, :, None, None]) ** 2 / hv2[:, None] \
            + np.log(np.maximum(ga, 1e-300))[:, :, None, None]                     # (A, 2, NY, NX)
        lg = np.concatenate([lg, np.full((lg.shape[0], 1) + lg.shape[2:], SNAP_HOMOG)], axis=1)
        lg -= lg.max(axis=1, keepdims=True)
        a = np.exp(lg)
        a /= a.sum(axis=1, keepdims=True)
        # 조각 j 가 후보 b 의 계면보다 위 <=> p_{j+1} <= β_b
        above = (pa[:, 1:, None] <= ca_[:, None, :] + 1e-12).astype(float)      # (A, NP, 2)
        o = np.einsum("ajb,abyx->ajyx", above, a[:, :2])
        ah = a[:, 2][:, None, ..., None]
        P = ah * fa[:, None] + (1.0 - ah) * L[act][:, None] + o[..., None] * dvec[act][:, None]
        ca = np.clip(P, 0.0, None) + IPF_SEED * fa[:, None]
        # 4. IPF: 물질 부피 (Σ_j t_j c_jm = f_m) <-> 하위층 합 1
        tw = (ta / DZ)[:, :, None, None, None]
        for it in range(IPF_ITERS):
            tot = (tw * ca).sum(1, keepdims=True)
            if it % 10 == 9 and np.abs(tot[:, 0] - fa).max() < 1e-12:
                break
            ca = ca * np.where(tot > 1e-300, fa[:, None] / np.maximum(tot, 1e-300), 0.0)
            ca = ca / np.maximum(ca.sum(-1, keepdims=True), 1e-300)
        ca = _transfer_fix(ca, tw, fa)
        r = fa - (tw * ca).sum(1)                                 # 보정 후 잔차 (~1e-16)
        c[act] = ca
    lay = c.reshape((-1, NY, NX, N_MAT))
    lm, tm = _merge(lay, t.reshape(-1), merge_tol, t_drop)
    if not return_info:
        return lm, tm
    vol_l = (lm * tm[:, None, None, None]).sum(0)
    vol_v = f.sum(0) * DZ
    info = dict(vol_residual=np.abs(vol_l - vol_v).max() / DZ, n_layers=len(tm), tau=tau, beta=pts[:, 1:-1],
                ipf_residual=float(np.abs(r).max()), min_frac=float(lm.min()), active=act,
                ipf_res_slice=np.abs(r).max(axis=(1, 2, 3)) if act.size else np.zeros(0))
    return lm, tm, info


def _transfer_fix(c, tw, f):
    """IPF 가 덜 수렴해 남은 물질 부피 잔차 r = f - Σ_j t_j c_j (Σ_m r = 0) 를 비음수·층 합 = 1 을 지키며
    정확히 없앤다 (v2.2, 검증 G-F1). 과잉 물질(r_m < 0)은 각 하위층에서 기존 양에 비례해 덜어내고
    (c_jm (1 + r_m / tot_m) >= 0, tot_m = f_m - r_m), 그 층에서 덜어낸 양 R_j 를 부족 물질(r_m > 0)에
    r_m 비율로 채운다 -> Σ_j t_j c_jm = f_m (정확), Σ_m c_jm 불변, c >= 0. r 에 대해 연속."""
    c = np.clip(c, 0.0, None)
    c = c / np.maximum(c.sum(-1, keepdims=True), 1e-300)
    tot = (tw * c).sum(1, keepdims=True)                           # (A,1,NY,NX,M)
    r = f[:, None] - tot
    neg = np.minimum(r, 0.0)
    pos = np.maximum(r, 0.0)
    take = c * np.where(tot > 1e-300, -neg / np.maximum(tot, 1e-300), 0.0)   # 각 층에서 덜어낼 양 (<= c)
    take = np.minimum(take, c)
    R = take.sum(-1, keepdims=True)
    D = pos.sum(-1, keepdims=True)
    c = c - take + R * np.where(D > 1e-300, pos / np.maximum(D, 1e-300), 0.0)
    return np.clip(c, 0.0, None)


def isotropic_layers(frac):
    """비교 기준: 슬라이스를 그대로 한 층(측면 등방 선형 혼합)으로 쓰는 단순 분할 (연속 동일층 병합)."""
    f = _sanitize(frac)
    return _merge(f, np.full(NZ, DZ))


# --------------------------------------------------------------------------- misc
def cross_section(frac, axis: str = "x", index=None) -> np.ndarray:
    """중심 단면 (NZ, N, 5): axis='x' -> y 중심 행 평균의 x-z 단면, 'y' -> x 중심 열 평균의 y-z 단면."""
    f = _sanitize(frac)
    if axis == "x":
        rows = _ROWS_C if index is None else np.atleast_1d(index)
        return f[..., :, rows, :, :].mean(axis=-3)
    cols = _COLS_C if index is None else np.atleast_1d(index)
    return f[..., :, :, cols, :].mean(axis=-2)
