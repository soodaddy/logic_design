"""GAA 나노시트 게이트 형상 정의 (SPEC v2.0, 담당: ocd-logic-expert).

공정 단계: **채널 릴리스 직후** (더미 poly 제거 + SiGe 희생층 선택 식각 완료, RMG 이전).
  게이트 캐비티(트렌치 + 시트 사이 공간)가 비어 있어(air) 최종 게이트 형상(상부 게이트 CD,
  SWA, 푸팅, 시트별 게이트 길이 = 내부 스페이서 사이 간격)이 그대로 드러난다.
  금속이 없으므로 물질은 유전체·반도체 5종뿐이고 RCWA 수렴이 쉽다.

좌표 (모두 nm)
  * x = CPP 방향 (게이트 라인은 y로 뻗음), y = 시트(스택) 피치 방향. 셀 [0,PX]x[0,PY].
  * 게이트 중심 x = PX/2, 시트 스택 중심 y = PY/2 (셀 중앙 정규화). 이하 X = |x-PX/2|, Y = |y-PY/2|
    (사분면 좌표). 구조는 x, y 거울 대칭.
  * z = 0 : 서브핀(Si) 상면 = 최하단 SiGe(gap1) 바닥. 위로 gap1, sheet1, gap2, sheet2, gap3, sheet3.
    z_ts = 3(t_gap+t_sh) 최상단 시트 상면, z_ild = z_ts + h_tr ILD 상면(트렌치 입구),
    z_sti = -h_sf STI 상면. voxel 격자 z ∈ [Z_BOT, Z_TOP] = [-20, 100], k=0 이 최상단 슬라이스.
  * 격자 밖: z > Z_TOP air(상부매질), z < Z_BOT Si 기판(반무한; STI 깊이는 격자 바닥에서 잘림).

물질 인덱스: 0 air, 1 Si (시트·서브핀·기판·S/D 에피 Si:P), 2 SiO2 (ILD·STI), 3 Si3N4 (게이트
  스페이서·내부 스페이서), 4 SiGe (릴리스 잔류물, Si0.7Ge0.3 가정).

단면 정의 (사분면 좌표, 높이 z):
  z > z_ild            : air
  z_ts < z <= z_ild    : (모든 Y) X < Lt(z)/2 air | < Lt(z)/2 + t_spc SiN | 그 밖 SiO2
  z_sti < z <= z_ts    : Y >= W(z)/2 (스택 옆): X < Lb/2 air | < Lb/2 + t_spc SiN | 그 밖 SiO2
                         Y <  W(z)/2 (스택 안): z<=0 이거나 시트 층 -> Si (모든 X)
                                               gap i 층 -> X < Lg_i/2 : (Y < res_w/2 ? SiGe : air)
                                                           X < Xsd    : SiN (내부 스페이서)
                                                           그 밖      : Si (S/D 에피)
  z <= z_sti           : Y < W(z)/2 Si | 그 밖 SiO2 (STI)
  Lt(z) = cd_bot - 2 (z - z_ts) cot(swa) + foot exp(-((z - z_ts)/foot_h)^2)   (게이트=트렌치 CD)
  Lb = Lt(z_ts) = cd_bot + foot, Xsd = Lb/2 + t_spc (S/D 리세스 벽 = 바깥 스페이서 면, 수직)
  t_isp_i = t_spc + off_i, off_i = isp_off + isp_tilt c_i + isp_crv q_i,
     c = (+1, 0, -1), q = (-1/3, +2/3, -1/3) for gap (1 bottom, 2 mid, 3 top)
  Lg_i = 2 (Xsd - t_isp_i) = Lb - 2 off_i
  W(z) = w_sh + w_tap (z_ts - z) / z_ts   (최상단 시트 상면에서 w_sh, z=0 에서 w_sh + w_tap)
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- constants
MATERIALS = ("air", "Si", "SiO2", "Si3N4", "SiGe")
AIR, SI, SIO2, SIN, SIGE = 0, 1, 2, 3, 4
N_MAT = len(MATERIALS)

PX = 48.0   # CPP (x)
PY = 64.0   # 시트 스택 피치 (y)
NX = 32     # 1.5 nm
NY = 32     # 2.0 nm
NZ = 48
DZ = 2.5
Z_TOP = 100.0
Z_BOT = Z_TOP - NZ * DZ  # -20.0
DXV = PX / NX
DYV = PY / NY
N_SHEETS = 3

PARAM_NAMES = (
    "t_sh",      # 0  시트 두께 (모든 시트 공통)
    "t_gap",     # 1  시트 간격 = SiGe 희생층 두께 (gap 높이)
    "w_sh",      # 2  최상단 시트 폭 (y)
    "w_tap",     # 3  스택 폭 테이퍼: W(z=0) - W(z_ts)
    "h_tr",      # 4  게이트 트렌치 깊이 (최상단 시트 상면 -> ILD 상면)
    "cd_bot",    # 5  트렌치(게이트) CD 직선부를 시트 상면까지 외삽한 값 (푸팅 제외)
    "swa",       # 6  게이트 측벽각 [deg], 게이트 관점 (<90: 게이트가 아래로 넓음)
    "foot",      # 7  푸팅(+)/노칭(-) 진폭: 시트 상면에서 CD 증감 [nm]
    "foot_h",    # 8  푸팅 높이 척도 (가우시안 σ√2) [nm]
    "t_spc",     # 9  게이트 스페이서 두께 (x 방향, 한쪽)
    "isp_off",   # 10 내부 스페이서 두께 평균 - t_spc (+: 내부 Lg 가 상부보다 짧음)
    "isp_tilt",  # 11 내부 스페이서 깊이 기울기: (t_isp_bottom - t_isp_top)/2
    "isp_crv",   # 12 내부 스페이서 곡률: 중간 gap 의 편차 (q = -1/3, 2/3, -1/3)
    "h_sf",      # 13 노출 서브핀 높이 (STI 상면이 z=0 아래로 내려간 깊이)
    "res_w",     # 14 SiGe 잔류 코어 폭 (y, 릴리스 미완; 0 = 완전 릴리스)
)
PARAM_LO = np.array([5.0, 8.0, 16.0, 0.0, 24.0, 13.0, 86.0, -1.5, 2.0, 4.5, -2.0, -1.0, -1.0, 2.0, 0.0])
PARAM_HI = np.array([7.0, 11.0, 36.0, 6.0, 36.0, 19.0, 90.5, 2.5, 5.0, 7.5, 2.0, 1.0, 1.0, 10.0, 10.0])
N_PARAMS = len(PARAM_NAMES)
P_RES_ZERO = 0.5  # sample_params: 완전 릴리스(res_w = 0) 확률

NOMINAL = np.array([6.0, 9.5, 26.0, 2.0, 30.0, 16.0, 88.5, 0.5, 3.0, 6.0, 0.0, 0.0, 0.0, 6.0, 0.0])

# 고전 OCD 모델: 사다리꼴 트렌치 + 모든 gap 의 내부 스페이서(=Lg) 동일 + 푸팅 없음
CLASSIC_FIXED = (7, 11, 12)          # foot = isp_tilt = isp_crv = 0
CLASSIC_IRRELEVANT = (8,)            # foot_h (foot = 0 이면 무의미, NOMINAL 값 고정)
CLASSIC_FREE = tuple(i for i in range(N_PARAMS) if i not in CLASSIC_FIXED + CLASSIC_IRRELEVANT)

# 물리 제약 상수
MIN_TRENCH_CD = 8.0     # 트렌치(게이트) CD 최소 (RMG 충전 가능)
MIN_LG = 9.0            # 시트 사이 게이트 길이 최소
MIN_ISP = 2.5           # 내부 스페이서 최소 두께 (게이트-S/D 단락 방지)
MIN_SD_X = 12.0         # 스페이서 바깥 S/D(에피/ILD) 최소 x 폭
MIN_W = 10.0            # 스택 폭 최소
RES_MARGIN = 6.0        # res_w <= w_sh - RES_MARGIN (양쪽 최소 3 nm 식각)
EDGE_CLEAR = 4.0        # 스택 반폭 <= PY/2 - EDGE_CLEAR (셀 y 가장자리 행이 스택 밖)
TOP_MARGIN = 5.0        # z_ild <= Z_TOP - TOP_MARGIN
STI_MARGIN = 5.0        # z_sti >= Z_BOT + STI_MARGIN

_C = np.array([1.0, 0.0, -1.0])
_Q = np.array([-1.0, 2.0, -1.0]) / 3.0


def z_edges() -> np.ndarray:
    """(NZ+1,) 슬라이스 경계, 내림차순 100, 97.5, ..., -20."""
    return Z_TOP - DZ * np.arange(NZ + 1, dtype=np.float64)


def z_centers() -> np.ndarray:
    return Z_TOP - DZ * (np.arange(NZ, dtype=np.float64) + 0.5)


def fine_edges(dz: float = 0.05) -> np.ndarray:
    """해석적 정답 지표용 미세 z 경계 (같은 범위, 내림차순)."""
    n = int(round((Z_TOP - Z_BOT) / dz))
    return Z_TOP - (Z_TOP - Z_BOT) / n * np.arange(n + 1, dtype=np.float64)


# --------------------------------------------------------------------------- derived geometry
def _P(params) -> np.ndarray:
    p = np.asarray(params, dtype=np.float64)
    if p.shape[-1] != N_PARAMS:
        raise ValueError(f"params last dim must be {N_PARAMS}, got {p.shape}")
    return p


def derived(params) -> dict:
    """파라미터 -> 파생 치수 (벡터화, params (..., 15)). 배열 형상 (...,) 또는 gap/sheet 별 (..., 3),
    gap/sheet 인덱스 0 = 최하단."""
    p = _P(params)
    t_sh, t_gap, w_sh, w_tap, h_tr = p[..., 0], p[..., 1], p[..., 2], p[..., 3], p[..., 4]
    cd_bot, swa, foot, foot_h, t_spc = p[..., 5], p[..., 6], p[..., 7], p[..., 8], p[..., 9]
    period = t_gap + t_sh
    j = np.arange(N_SHEETS)
    z_gap_bot = j * period[..., None]
    z_gap_top = z_gap_bot + t_gap[..., None]
    z_sh_bot = z_gap_top
    z_sh_top = (j + 1) * period[..., None]
    z_ts = N_SHEETS * period
    z_ild = z_ts + h_tr
    cot = 1.0 / np.tan(np.deg2rad(swa))
    Lb = cd_bot + foot
    cd_top = cd_bot - 2.0 * h_tr * cot + foot * np.exp(-(h_tr / foot_h) ** 2)
    Xsd = 0.5 * Lb + t_spc
    off = p[..., 10, None] + p[..., 11, None] * _C + p[..., 12, None] * _Q
    t_isp = t_spc[..., None] + off
    Lg_gap = Lb[..., None] - 2.0 * off
    return dict(
        period=period, z_gap_bot=z_gap_bot, z_gap_top=z_gap_top, z_sh_bot=z_sh_bot, z_sh_top=z_sh_top,
        z_ts=z_ts, z_ild=z_ild, z_sti=-p[..., 13], h_tr=h_tr, cot=cot, Lb=Lb, cd_top=cd_top, Xsd=Xsd,
        t_isp=t_isp, Lg_gap=Lg_gap, off=off, t_spc=t_spc, w_top=w_sh, w_bot=w_sh + w_tap,
        res_w=p[..., 14], sd_x=PX - 2.0 * Xsd,
    )


def trench_cd(params, z) -> np.ndarray:
    """게이트(트렌치) CD Lt(z). z >= z_ts: 테이퍼+푸팅 식, z < z_ts: Lb (스택 옆 수직 연장).
    params (15,) 또는 (n,15), z (m,) -> (m,) 또는 (n,m)."""
    p = _P(params)
    z = np.asarray(z, dtype=np.float64)
    d = derived(p)
    zts = d["z_ts"][..., None] if p.ndim > 1 else d["z_ts"]
    ex = lambda a: a[..., None] if p.ndim > 1 else a  # noqa: E731
    s = np.maximum(z - zts, 0.0)
    return ex(p[..., 5]) - 2.0 * s * ex(d["cot"]) + ex(p[..., 7]) * np.exp(-(s / ex(p[..., 8])) ** 2)


def stack_width(params, z) -> np.ndarray:
    """스택(시트·서브핀) y 폭 W(z) = w_sh + w_tap (z_ts - z)/z_ts (z > z_ts 에서는 정의상 w_sh)."""
    p = _P(params)
    z = np.asarray(z, dtype=np.float64)
    d = derived(p)
    ex = lambda a: a[..., None] if p.ndim > 1 else a  # noqa: E731
    zts = ex(d["z_ts"])
    return ex(p[..., 2]) + ex(p[..., 3]) * (zts - np.minimum(z, zts)) / zts


# --------------------------------------------------------------------------- constraints
def _violations(P: np.ndarray) -> list[tuple[np.ndarray, str]]:
    P = np.atleast_2d(_P(P))
    d = derived(P)
    zz = np.linspace(0.0, 1.0, 65)
    ztr = d["z_ts"][:, None] + d["h_tr"][:, None] * zz[None, :]
    Lt = trench_cd(P, ztr[0]) if len(P) == 1 else np.stack([trench_cd(P[i], ztr[i]) for i in range(len(P))])
    Lt = np.atleast_2d(Lt)
    w_low = P[:, 2] + P[:, 3] * (d["z_ts"] - Z_BOT) / d["z_ts"]  # 격자 바닥에서의 스택 폭
    pos = (P[:, [0, 1, 2, 4, 5, 8, 9]] > 0).all(1)
    out = [
        (~np.isfinite(P).all(1), "non-finite"),
        (~pos, "t_sh,t_gap,w_sh,h_tr,cd_bot,foot_h,t_spc must be > 0"),
        ((P[:, 6] <= 80) | (P[:, 6] >= 100), "swa outside (80, 100) deg"),
        ((P[:, 13] < 0), "h_sf < 0"),
        ((P[:, 14] < 0) | (P[:, 14] > P[:, 2] - RES_MARGIN), f"res_w outside [0, w_sh-{RES_MARGIN}]"),
        ((d["z_ild"] > Z_TOP - TOP_MARGIN), f"ILD top z_ild > {Z_TOP - TOP_MARGIN}"),
        ((d["z_sti"] < Z_BOT + STI_MARGIN), f"STI top z_sti < {Z_BOT + STI_MARGIN}"),
        ((np.minimum(P[:, 2], w_low) < MIN_W), f"stack width < {MIN_W}"),
        ((np.maximum(P[:, 2], w_low) > PY - 2 * EDGE_CLEAR), f"stack width > PY-{2 * EDGE_CLEAR}"),
        ((Lt.min(1) < MIN_TRENCH_CD), f"trench CD < {MIN_TRENCH_CD}"),
        ((Lt.max(1) + 2 * P[:, 9] > PX - MIN_SD_X), f"spacer outer width > PX-{MIN_SD_X} (S/D too narrow)"),
        ((d["t_isp"].min(1) < MIN_ISP), f"inner spacer < {MIN_ISP}"),
        ((d["Lg_gap"].min(1) < MIN_LG), f"inner gate length < {MIN_LG}"),
    ]
    return out


def constraint_ok(P) -> np.ndarray:
    """(n,15) -> (n,) bool, 모든 물리 제약 만족 여부."""
    bad = np.zeros(np.atleast_2d(P).shape[0], bool)
    for m, _ in _violations(P):
        bad |= m
    return ~bad


def validate_params(params) -> np.ndarray:
    """(15,) 검사. 공정상 불가능/표현 불가 조합이면 ValueError. 범위(PARAM_LO..HI) 밖이라도 물리적으로
    가능하면 허용 (회귀 탐색용)."""
    p = _P(params)
    if p.shape != (N_PARAMS,):
        raise ValueError(f"params must have shape ({N_PARAMS},), got {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError(f"non-finite parameter(s): {p}")
    msgs = [msg for m, msg in _violations(p) if m[0]]
    if msgs:
        raise ValueError("invalid GAA parameters: " + "; ".join(msgs))
    return p


def sample_params(rng: np.random.Generator, n: int | None = None, max_iter: int = 100) -> np.ndarray:
    """[PARAM_LO, PARAM_HI] 균일 샘플 + 물리 제약 보정(위반 행 재추첨 = 가능 영역 내 균일).
    res_w 는 확률 P_RES_ZERO 로 0 (완전 릴리스), 나머지는 0..10 균일. (15,) 또는 (n,15)."""
    m = 1 if n is None else int(n)
    out = np.empty((m, N_PARAMS))
    need = np.arange(m)
    for _ in range(max_iter):
        k = len(need)
        P = PARAM_LO + (PARAM_HI - PARAM_LO) * rng.random((k, N_PARAMS))
        P[rng.random(k) < P_RES_ZERO, 14] = 0.0
        ok = constraint_ok(P)
        out[need[ok]] = P[ok]
        need = need[~ok]
        if len(need) == 0:
            break
    else:
        raise RuntimeError("sample_params: rejection sampling did not converge")
    return out[0] if n is None else out


# --------------------------------------------------------------------------- structure
def layer_breakpoints(params) -> np.ndarray:
    """수평 계면 z (내림차순): z_ild, z_ts, 시트/gap 계면들, 0, z_sti. 이 사이에서는 측면 경계가
    z 에 대해 연속(트렌치 구간만 Lt(z) 로 변함, 스택 폭 W(z) 는 선형)."""
    d = derived(validate_params(params))
    zs = np.concatenate([[d["z_ild"], d["z_ts"]], d["z_sh_bot"], d["z_gap_top"], d["z_gap_bot"][1:], [0.0, d["z_sti"]]])
    return np.unique(zs)[::-1]


def slice_rects(params, z: float) -> list[tuple[float, float, float, float, int]]:
    """높이 z(스칼라)의 측면 단면을 사분면 [0,PX/2]x[0,PY/2] (X=|x-PX/2|, Y=|y-PY/2|) 안의
    축정렬 직사각형 목록 (X0, X1, Y0, Y1, material) 으로 반환. 직사각형들은 사분면을 정확히 분할.
    voxel 전문가: 각 직사각형과 voxel 의 겹침 면적으로 측면 분율을 정확히 계산할 수 있음."""
    p = validate_params(params)
    d = derived(p)
    z = float(z)
    hx, hy = 0.5 * PX, 0.5 * PY
    t_spc = p[9]

    def strips(xt, y0, y1):
        xs = xt + t_spc
        return [(0.0, xt, y0, y1, AIR), (xt, xs, y0, y1, SIN), (xs, hx, y0, y1, SIO2)]

    if z > d["z_ild"]:
        return [(0.0, hx, 0.0, hy, AIR)]
    if z > d["z_ts"]:
        return strips(0.5 * float(trench_cd(p, z)), 0.0, hy)
    w2 = min(0.5 * float(stack_width(p, z)), hy)
    rects = []
    if z > d["z_sti"]:
        rects += strips(0.5 * d["Lb"], w2, hy)
    else:
        rects.append((0.0, hx, w2, hy, SIO2))
    gi = _gap_index(d, np.array([z]))[0]
    if gi < 0:  # 시트 층 / 서브핀
        rects.append((0.0, hx, 0.0, w2, SI))
    else:
        xg = 0.5 * d["Lg_gap"][gi]
        r2 = min(0.5 * p[14], w2)
        if r2 > 0:
            rects.append((0.0, xg, 0.0, r2, SIGE))
        rects += [(0.0, xg, r2, w2, AIR), (xg, d["Xsd"], 0.0, w2, SIN), (d["Xsd"], hx, 0.0, w2, SI)]
    return [r for r in rects if r[1] > r[0] and r[3] > r[2]]


def _gap_index(d: dict, z: np.ndarray) -> np.ndarray:
    """z 가 gap i 안 (z_gap_bot_i < z <= z_gap_top_i) 이면 i, 아니면 -1. d 는 단일 파라미터 파생값."""
    z = np.asarray(z, dtype=np.float64)
    gi = np.full(z.shape, -1, dtype=int)
    for i in range(N_SHEETS):
        gi = np.where((z > d["z_gap_bot"][i]) & (z <= d["z_gap_top"][i]), i, gi)
    return gi


def material_at(params, x, y, z) -> np.ndarray:
    """점 분류기 (벡터화). x, y 는 셀 절대좌표 [0,PX], [0,PY], z 는 nm. 브로드캐스트된 형상의 int8.
    slice_rects 와 같은 정의 (경계 위 점은 측정 0 집합)."""
    p = validate_params(params)
    d = derived(p)
    X = np.abs(np.asarray(x, dtype=np.float64) - 0.5 * PX)
    Y = np.abs(np.asarray(y, dtype=np.float64) - 0.5 * PY)
    z = np.asarray(z, dtype=np.float64)
    X, Y, z = np.broadcast_arrays(X, Y, z)
    t_spc = p[9]
    Lt = trench_cd(p, z.ravel()).reshape(z.shape)
    xt = np.where(z > d["z_ts"], 0.5 * Lt, 0.5 * d["Lb"])
    side = np.where(X < xt, AIR, np.where(X < xt + t_spc, SIN, SIO2))
    W2 = 0.5 * stack_width(p, z.ravel()).reshape(z.shape)
    gi = _gap_index(d, z)
    xg = 0.5 * np.where(gi >= 0, d["Lg_gap"][np.maximum(gi, 0)], 0.0)
    cav = np.where(Y < 0.5 * p[14], SIGE, AIR)
    gap_mat = np.where(X < xg, cav, np.where(X < d["Xsd"], SIN, SI))
    in_stack = np.where(gi >= 0, gap_mat, SI)
    m = np.where(Y < W2, in_stack, np.where(z > d["z_sti"], side, SIO2))
    m = np.where(z > d["z_ts"], side, m)
    m = np.where(z > d["z_ild"], AIR, m)
    return m.astype(np.int8)


# --------------------------------------------------------------------------- analytic profile
PROFILE_KEYS = ("lg_c", "isp_c", "w_c", "res_c", "lt_e", "sp_e", "si_c")


def gate_profile(params, z) -> dict:
    """해석적 정답 profile (점별, 단일 파라미터 (15,), z (m,)).

    lg_c : 스택 중심면 y=PY/2 에서 게이트 물질(air+SiGe, 즉 RMG 후 게이트가 될 공간)의 x 폭.
           트렌치 구간 Lt(z), gap i 구간 Lg_i, 시트·서브핀(Si) 구간 0, z > z_ild 는 NaN (균일 air).
    isp_c: y=PY/2 에서 SiN 의 x 폭(한쪽): 트렌치 구간 t_spc(게이트 스페이서), gap i 는 t_isp_i, 그 밖 0.
    w_c  : 게이트 중심면 x=PX/2 에서 Si 의 y 폭: 시트·서브핀 W(z), gap·트렌치 0.
    res_c: x=PX/2 에서 SiGe 의 y 폭: gap 안 min(res_w, W), 그 밖 0.
    lt_e : 스택 사이 y=0(셀 가장자리)에서 air 의 x 폭: 트렌치 Lt(z), z_sti<z<=z_ts 는 Lb, STI 0.
    sp_e : y=0 에서 SiN x 폭(한쪽): z_sti<z<=z_ild 에서 t_spc, 그 밖 0.
    si_c : 스택 중심축 (x,y)=(PX/2,PY/2) 이 Si 이면 1 (시트·서브핀), 아니면 0.
    zone : 0 air, 1 trench, 2 sheet, 3 gap, 4 노출 서브핀, 5 STI 구간.
    """
    p = validate_params(params)
    d = derived(p)
    z = np.asarray(z, dtype=np.float64)
    Lt = trench_cd(p, z)
    W = stack_width(p, z)
    gi = _gap_index(d, z)
    above = z > d["z_ild"]
    trench = (z > d["z_ts"]) & ~above
    stack = (z > 0.0) & (z <= d["z_ts"])
    gap = stack & (gi >= 0)
    sheet = stack & (gi < 0)
    sub = (z <= 0.0)
    exposed = sub & (z > d["z_sti"])
    gidx = np.maximum(gi, 0)
    lg = np.where(trench, Lt, np.where(gap, d["Lg_gap"][gidx], 0.0))
    isp = np.where(trench, p[9], np.where(gap, d["t_isp"][gidx], 0.0))
    w = np.where(sheet | sub, W, 0.0)
    res = np.where(gap, np.minimum(p[14], W), 0.0)
    lte = np.where(trench, Lt, np.where(stack | exposed, d["Lb"], 0.0))
    spe = np.where(trench | stack | exposed, p[9], 0.0)
    si = (sheet | sub).astype(float)
    zone = np.select([above, trench, sheet, gap, exposed], [0, 1, 2, 3, 4], 5)
    nan = np.nan
    return dict(
        z=z, lg_c=np.where(above, nan, lg), isp_c=np.where(above, nan, isp), w_c=np.where(above, nan, w),
        res_c=np.where(above, nan, res), lt_e=np.where(above, nan, lte), sp_e=np.where(above, nan, spe),
        si_c=si, zone=zone,
    )


def reference_profile(params, edges=None, nsub: int = 200) -> dict:
    """슬라이스 평균 해석적 profile (voxel 추출과 같은 정의). edges: 내림차순 슬라이스 경계
    (기본: voxel 격자 z_edges()). 각 슬라이스를 nsub 개 중점으로 적분.

    a_u    : 슬라이스 중 z > z_ild (균일 air) 비율.
    폭 량(lg_c, isp_c, w_c, res_c, lt_e, sp_e): ILD 상면 아래 부분에 대한 평균 폭
             = (1/((1-a_u) dz)) ∫_{slice, z<=z_ild} q(z) dz.  1-a_u < 1e-3 (전부 air) 이면 NaN.
    valid  : a_u < 0.5 (표시용; 지표는 폭×(1-a_u) 면적으로 계산하므로 부분 슬라이스도 손실 없음).
    si_c   : 슬라이스 평균 Si 분율 (중심축).
    voxel 에서의 대응: SPEC 보고서 reports/logic_expert.md 4절.
    """
    p = validate_params(params)
    e = z_edges() if edges is None else np.asarray(edges, dtype=np.float64)
    K = len(e) - 1
    dz = e[:-1] - e[1:]
    s = (np.arange(nsub) + 0.5) / nsub
    zs = (e[:-1, None] - dz[:, None] * s[None, :]).ravel()
    g = gate_profile(p, zs)
    above = (g["zone"] == 0).reshape(K, nsub)
    below = (~above).sum(1) / nsub
    a_u = 1.0 - below
    out = dict(z_edges=e, z=0.5 * (e[:-1] + e[1:]), a_u=a_u)
    ok = below >= 1e-3
    for key in PROFILE_KEYS:
        v = np.nan_to_num(g[key]).reshape(K, nsub)
        if key == "si_c":
            out[key] = v.mean(1)
        else:
            with np.errstate(invalid="ignore", divide="ignore"):
                out[key] = np.where(ok, v.mean(1) / np.maximum(below, 1e-12), np.nan)
    out["valid"] = a_u < 0.5
    out["top_z"] = float(e[0] - (a_u * dz).sum())
    return out


# --------------------------------------------------------------------------- logic metrics
METRIC_NAMES = (
    "Lg_gap1", "Lg_gap2", "Lg_gap3", "Lg_top5", "Lg_spread", "dLg_gap1", "dLg_gap2", "dLg_gap3",
    "tisp_gap1", "tisp_gap2", "tisp_gap3", "t_spc", "cd_mid", "cd_top5", "swa", "foot5", "h_tr",
    "t_sh1", "t_sh2", "t_sh3", "t_gap1", "t_gap2", "t_gap3", "W_sh1", "W_sh2", "W_sh3",
    "res_w", "cd_side", "z_ts", "z_ild",
    # SPEC G6 (v2.3) 추가 — 기존 이름·순서 뒤에만 덧붙임 (DB·캐시 호환)
    "Lg_gap_mean", "tisp_mean", "dLg_tb",
)
# 3σ 관리 한계 (|예측 - 정답| 의 3σ 목표 = 총오차, nm 또는 deg). reports/logic_expert.md 6절, 11.2절.
# L0 = 원래 한계(v2.0, 변경 없음) + G6 신규 지표 3개의 한계. L1 = 정의 일관성 수정(11.2절):
#   swa 0.5 -> 1.0 deg (맞춤 창 17.5 nm 에서 0.5 deg = 창 양끝 CD 차 0.31 nm, cd_mid 한계의 절반),
#   foot5 0.6 -> 1.0 nm (swa 1 deg 의 외삽 오차 0.57 nm 와 Lg_top5 0.8 의 합성) + 푸팅/노칭 판정(foot_detection),
#   Lg_spread 1.0 -> 1.4 (Lg 두 개의 차 = sqrt(2) x 1.0).  평가표에는 L0·L1 을 함께 싣는다.
CONTROL_LIMITS_L0 = {
    "Lg_gap1": 1.0, "Lg_gap2": 1.0, "Lg_gap3": 1.0, "Lg_top5": 0.8, "Lg_spread": 1.0,
    "dLg_gap1": 1.0, "dLg_gap2": 1.0, "dLg_gap3": 1.0,
    "tisp_gap1": 0.6, "tisp_gap2": 0.6, "tisp_gap3": 0.6, "t_spc": 0.5,
    "cd_mid": 0.6, "cd_top5": 0.8, "swa": 0.5, "foot5": 0.6, "h_tr": 1.0,
    "t_sh1": 0.3, "t_sh2": 0.3, "t_sh3": 0.3, "t_gap1": 0.4, "t_gap2": 0.4, "t_gap3": 0.4,
    "W_sh1": 1.0, "W_sh2": 1.0, "W_sh3": 1.0, "res_w": 1.0, "cd_side": 0.8,
    "Lg_gap_mean": 1.0, "tisp_mean": 0.6, "dLg_tb": 1.4,
}
CONTROL_LIMITS_L1 = {**CONTROL_LIMITS_L0, "swa": 1.0, "foot5": 1.0, "Lg_spread": 1.4}
CONTROL_LIMITS = CONTROL_LIMITS_L0          # 하위 호환 별칭 (기존 코드는 L0 로 판정)
LIMIT_SETS = {"L0": CONTROL_LIMITS_L0, "L1": CONTROL_LIMITS_L1}

# 핵심 지표 (11.4절). A1 = 범위 prior 없이 관측 가능(15 부동 CRB 가 L0 이내), A2 = 범위 prior 조건부 관측.
OBSERVABLE_METRICS = ("t_sh2", "t_gap2", "W_sh2", "t_spc", "h_tr", "cd_side", "res_w")      # A1
PRIOR_METRICS = ("Lg_gap_mean", "Lg_top5", "cd_mid", "tisp_mean")                          # A2
KEY_METRICS = PRIOR_METRICS + OBSERVABLE_METRICS                                           # 대시보드 요약 = A1 + A2
# B = 약관측: 범위 prior 를 줘도 CRB 가 L0 초과 (참조/하이브리드 계측 필요, 별도 패널 '약관측' 표시)
WEAK_METRICS = ("Lg_gap1", "Lg_gap2", "Lg_gap3", "dLg_tb", "Lg_spread", "tisp_gap1", "tisp_gap2", "tisp_gap3",
                "swa", "foot5")
# v2.0~v2.2 요약 세트 (이전 결과와 비교용)
KEY_METRICS_V20 = ("Lg_gap1", "Lg_gap2", "Lg_gap3", "Lg_top5", "Lg_spread", "tisp_gap2", "cd_mid", "swa", "foot5",
                   "t_sh2", "W_sh2", "res_w")

# 푸팅/노칭 판정 (L1 foot5 보조). foot5 ~= 0.57 x foot (foot_h 2-5 의 5 nm 창 평균) 이므로 생성 분포에서
# foot5 범위는 약 -1.1 ~ +1.8 nm. 임계 0.75 nm = Lg_top5 한계(0.8)에 해당하는 상부 Lg 변화
# (생성 분포에서 |foot5| >= 0.75 비율 약 34 %: 푸팅 28 %, 노칭 5 %).
FOOT_DETECT_NM = 0.75

FOOT_WIN = 5.0     # Lg_top5 / foot5 창 (최상단 시트 상면 위 5 nm)
TOP_WIN = 5.0      # cd_top5 창 (ILD 상면 아래 5 nm)
FIT_SKIP_BOT = 10.0  # SWA 직선 맞춤에서 제외하는 하단 구간 (푸팅 영향)
FIT_SKIP_TOP = 2.5
MID_WIN = (0.3, 0.7)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs, k, K = [], 0, len(mask)
    while k < K:
        if mask[k]:
            a = k
            while k + 1 < K and mask[k + 1]:
                k += 1
            runs.append((a, k))
        k += 1
    return runs


def logic_metrics(prof: dict) -> dict:
    """로직 지표 (정답·예측 profile 공통). prof: reference_profile 또는 voxel 추출 profile
    (키 z_edges, a_u, lg_c, isp_c, w_c, res_c, si_c; lt_e 선택). 단일 구조 (1D 배열).

    분할: si_c >= 0.5 인 연속 구간(run). 맨 아래 슬라이스를 포함하는 run = 서브핀, 그 위 run 들 =
    시트 (정확히 N_SHEETS 개여야 ok=True). 각 시트의 core = run 안 si 최대 슬라이스(동률이면 가운데).
    gap i 창 = 아래 경계 core(서브핀은 run 최상단 바로 아래 슬라이스) ~ 위 시트 core, 양끝 core 가중 0.5.
      t_gap_i  = Σ w (1 - si) dz,  Lg_gap_i = Σ w lg dz / t_gap_i,  tisp_i, res 도 같은 방식.
    시트 j: run ±1 슬라이스 창에서 t_sh_j = Σ si dz, W_sh_j = Σ w_c dz / t_sh_j.
    z_ts = (최상단 시트 core 의 윗경계) + Σ_{core 위 창} si dz.  z_ild = top_z = z_edges[0] - Σ a_u dz.
    트렌치(최상단 시트 core 위 슬라이스): 슬라이스 k 의 트렌치 내용은 [하단+si·dz, 상단-a_u·dz]
      구간에 균일 분포한다고 보고 ∫ lg dz 를 계산 (해석적 정답에서는 정확).
      Lg_top5 = ∫_{z_ts}^{z_ts+5} lg / 5,  cd_top5 = ∫_{z_ild-5}^{z_ild} lg / 5,
      cd_mid = 트렌치 높이 30–70 % 구간 평균,  swa: [z_ts+10, z_ild-2.5] 가중 직선 맞춤 기울기 b
      -> swa = 90 + atan(b/2) [deg],  foot5 = Lg_top5 - 직선(z_ts+2.5),  t_spc = 트렌치 isp_c 평균.
    Lg_spread = max - min of (Lg_gap1..3, Lg_top5),  dLg_gap_i = Lg_gap_i - Lg_top5.
    (G6) Lg_gap_mean = mean(Lg_gap1..3), tisp_mean = mean(tisp_gap1..3),
    dLg_tb = Lg_gap1 - Lg_gap3 (하단 - 상단 gap; 정답 = -4·isp_tilt, isp_crv 무관).
    cd_side = 스택 구간(서브핀 core ~ 최상단 시트 core) lt_e 평균 (정답 Lb).
    """
    e = np.asarray(prof["z_edges"], dtype=np.float64)
    dz = e[:-1] - e[1:]
    K = len(dz)
    g = {k: np.nan_to_num(np.asarray(prof[k], dtype=np.float64)) for k in ("lg_c", "isp_c", "w_c", "res_c", "si_c")}
    a_u = np.clip(np.nan_to_num(np.asarray(prof["a_u"], dtype=np.float64)), 0.0, 1.0)
    si = np.clip(g["si_c"], 0.0, 1.0)
    out = {k: np.nan for k in METRIC_NAMES}
    out["z_ild"] = float(e[0] - (a_u * dz).sum())
    runs = _runs(si >= 0.5)
    if not runs or runs[-1][1] != K - 1:
        out.update(ok=False, n_sheets=len(runs))
        return out
    sub = runs[-1]
    sheets = runs[:-1][::-1]  # 아래 -> 위
    out["n_sheets"] = len(sheets)
    if len(sheets) != N_SHEETS:
        out["ok"] = False
        return out

    def core(a, b):
        seg = si[a:b + 1]
        idx = np.nonzero(seg >= seg.max() - 1e-9)[0]
        return a + int(idx[len(idx) // 2])

    cores = [min(sub[0] + 1, K - 1)] + [core(a, b) for a, b in sheets]
    one_m = 1.0 - si
    for i in range(N_SHEETS):
        hi_k, lo_k = cores[i + 1], cores[i]  # 위 경계 core (작은 k), 아래 경계 core
        w = np.zeros(K)
        w[hi_k:lo_k + 1] = 1.0
        w[hi_k] = w[lo_k] = 0.5
        tg = float((w * one_m * dz).sum())
        out[f"t_gap{i + 1}"] = tg
        for key, name in (("lg_c", "Lg_gap"), ("isp_c", "tisp_gap")):
            out[f"{name}{i + 1}"] = float((w * g[key] * dz).sum() / tg) if tg > 0 else np.nan
        out.setdefault("_res", []).append(float((w * g["res_c"] * dz).sum() / tg) if tg > 0 else np.nan)
    out["res_w"] = float(np.nanmean(out.pop("_res")))
    for j, (a, b) in enumerate(sheets):
        lo, hi = max(a - 1, 0), min(b + 1, K - 1)
        ts = float((si[lo:hi + 1] * dz[lo:hi + 1]).sum())
        out[f"t_sh{j + 1}"] = ts
        out[f"W_sh{j + 1}"] = float((g["w_c"][lo:hi + 1] * dz[lo:hi + 1]).sum() / ts) if ts > 0 else np.nan
    c3 = cores[-1]
    a3 = max(sheets[-1][0] - 1, 0)
    z_ts = float(e[c3] + (si[a3:c3] * dz[a3:c3]).sum())
    out["z_ts"] = z_ts
    z_ild = out["z_ild"]
    h = z_ild - z_ts
    out["h_tr"] = h
    if "lt_e" in prof:
        lte = np.nan_to_num(np.asarray(prof["lt_e"], dtype=np.float64))
        ks = slice(c3 + 1, sub[0])  # 최상단 시트 core 아래 ~ 서브핀 run 위 (스택 구간만)
        out["cd_side"] = float((lte[ks] * dz[ks]).sum() / dz[ks].sum())

    # 트렌치: 슬라이스 k < c3 의 점유 구간 [lo_k, hi_k]
    kk = np.arange(c3)
    lo_z = e[kk + 1] + si[kk] * dz[kk]
    hi_z = e[kk] - a_u[kk] * dz[kk]
    L = hi_z - lo_z
    good = L > 1e-6

    def dens(key):
        area = g[key][kk] * (1.0 - a_u[kk]) * dz[kk]
        return np.where(good, area / np.where(good, L, 1.0), 0.0)

    def integ(dn, z1, z2):
        ov = np.clip(np.minimum(hi_z, z2) - np.maximum(lo_z, z1), 0.0, None)
        return float((dn * ov * good).sum())

    d_lg, d_sp = dens("lg_c"), dens("isp_c")
    out["Lg_top5"] = integ(d_lg, z_ts, z_ts + FOOT_WIN) / FOOT_WIN
    out["cd_top5"] = integ(d_lg, z_ild - TOP_WIN, z_ild) / TOP_WIN
    m1, m2 = z_ts + MID_WIN[0] * h, z_ts + MID_WIN[1] * h
    out["cd_mid"] = integ(d_lg, m1, m2) / (m2 - m1)
    out["t_spc"] = integ(d_sp, z_ts, z_ild) / h if h > 0 else np.nan
    zm = 0.5 * (lo_z + hi_z)
    sel = good & (zm >= z_ts + FIT_SKIP_BOT) & (zm <= z_ild - FIT_SKIP_TOP)
    if sel.sum() >= 2:
        wt, xx, yy = L[sel], zm[sel] - z_ts, d_lg[sel]
        xm, ym = np.average(xx, weights=wt), np.average(yy, weights=wt)
        b = float(np.sum(wt * (xx - xm) * (yy - ym)) / np.sum(wt * (xx - xm) ** 2))
        a = ym - b * xm
        out["swa"] = float(90.0 + np.degrees(np.arctan(0.5 * b)))
        out["foot5"] = out["Lg_top5"] - (a + b * 0.5 * FOOT_WIN)
    lgs = [out[f"Lg_gap{i + 1}"] for i in range(N_SHEETS)] + [out["Lg_top5"]]
    out["Lg_spread"] = float(np.max(lgs) - np.min(lgs))
    for i in range(N_SHEETS):
        out[f"dLg_gap{i + 1}"] = out[f"Lg_gap{i + 1}"] - out["Lg_top5"]
    out["Lg_gap_mean"] = float(np.mean([out[f"Lg_gap{i + 1}"] for i in range(N_SHEETS)]))
    out["tisp_mean"] = float(np.mean([out[f"tisp_gap{i + 1}"] for i in range(N_SHEETS)]))
    out["dLg_tb"] = out["Lg_gap1"] - out[f"Lg_gap{N_SHEETS}"]
    out["ok"] =bool(np.all(np.isfinite([out[k] for k in METRIC_NAMES])))
    return out


def logic_metrics_batch(profs: list[dict]) -> dict:
    """profile 리스트 -> {지표: (n,) 배열} (ok 포함)."""
    ms = [logic_metrics(p) for p in profs]
    keys = list(METRIC_NAMES) + ["ok"]
    return {k: np.array([m.get(k, np.nan) for m in ms]) for k in keys}


def foot_class(foot5, thr: float = FOOT_DETECT_NM) -> np.ndarray:
    """푸팅/노칭 판정: +1 = 푸팅 (foot5 >= thr), -1 = 노칭 (foot5 <= -thr), 0 = 없음. NaN -> 0 이 아니라 NaN 유지."""
    f = np.asarray(foot5, dtype=np.float64)
    c = np.where(f >= thr, 1.0, np.where(f <= -thr, -1.0, 0.0))
    return np.where(np.isfinite(f), c, np.nan)


def foot_detection(pred_foot5, true_foot5, thr: float = FOOT_DETECT_NM) -> dict:
    """L1 foot5 보조 판정. 정답 등급(+1/0/-1) 대비 예측 등급:
    accuracy, miss_rate = 정답 푸팅·노칭(≠0) 중 예측 0 또는 반대 부호 비율, false_alarm_rate = 정답 0 중 예측 ≠0 비율,
    sign_flip = 정답 ≠0 중 반대 부호 비율. 유한한 쌍만 사용."""
    cp, ct = foot_class(pred_foot5, thr), foot_class(true_foot5, thr)
    m = np.isfinite(cp) & np.isfinite(ct)
    cp, ct = cp[m], ct[m]
    pos, neg = ct != 0, ct == 0
    rate = lambda a, b: float(np.mean(a[b])) if b.any() else float("nan")
    return dict(n=int(m.sum()), thr=float(thr), n_true_foot=int((ct > 0).sum()), n_true_notch=int((ct < 0).sum()),
                accuracy=float(np.mean(cp == ct)) if m.any() else float("nan"),
                miss_rate=rate(cp != ct, pos), false_alarm_rate=rate(cp != 0, neg),
                sign_flip=rate(cp == -ct, pos))


def true_metrics(params) -> dict:
    """미세 격자(0.05 nm) 해석적 profile 에서 계산한 '정답' 지표 (voxel 해상도 한계 없는 기준)."""
    return logic_metrics(reference_profile(params, fine_edges(0.05), nsub=4))


# --------------------------------------------------------------------------- self-check
if __name__ == "__main__":
    import time

    rng = np.random.default_rng(0)
    t0 = time.time()
    raw = PARAM_LO + (PARAM_HI - PARAM_LO) * rng.random((20000, N_PARAMS))
    print(f"[1] 균일 원샘플 제약 통과율: {constraint_ok(raw).mean():.3f}")
    for m, msg in _violations(raw):
        if m.mean() > 0:
            print(f"     위반 {m.mean() * 100:5.2f}%  {msg}")
    P = sample_params(rng, 1000)
    nbad = 0
    for p in P:
        try:
            validate_params(p)
        except ValueError:
            nbad += 1
    print(f"[2] sample_params 1000개: 제약 위반 {nbad}, 범위 밖 {int(((P < PARAM_LO - 1e-12) | (P > PARAM_HI + 1e-12)).sum())},"
          f" res_w=0 비율 {np.mean(P[:, 14] == 0):.2f}  ({time.time() - t0:.2f}s)")
    validate_params(NOMINAL)
    d = derived(P)
    for name, v in [("z_ts", d["z_ts"]), ("z_ild", d["z_ild"]), ("Lb(top gate)", d["Lb"]), ("cd_top", d["cd_top"]),
                    ("Lg_gap(all)", d["Lg_gap"]), ("t_isp(all)", d["t_isp"]), ("S/D x폭", d["sd_x"]),
                    ("W bottom", d["w_bot"]), ("Lg_gap max-min", d["Lg_gap"].max(1) - d["Lg_gap"].min(1))]:
        print(f"     {name:16s} min {np.min(v):7.2f}  mean {np.mean(v):7.2f}  max {np.max(v):7.2f}")

    # [3] 점 분류기 vs 직사각형 분할 일치
    for p in P[:20]:
        zz = rng.uniform(Z_BOT, Z_TOP, 30)
        for z in zz:
            rects = slice_rects(p, z)
            area = sum((r[1] - r[0]) * (r[3] - r[2]) for r in rects)
            assert abs(area - PX * PY / 4) < 1e-9, area
            for r in rects:
                xm, ym = 0.5 * PX + 0.5 * (r[0] + r[1]), 0.5 * PY + 0.5 * (r[2] + r[3])
                assert material_at(p, xm, ym, z) == r[4], (r, z)
    print("[3] material_at == slice_rects (600 단면), 사분면 면적 합 = PX*PY/4  OK")

    # [4] 지표: 파라미터 정답 vs 미세격자 vs voxel 격자
    t0 = time.time()
    rows = []
    for p in P[:200]:
        dd = derived(p)
        mf = true_metrics(p)
        mv = logic_metrics(reference_profile(p))
        rows.append((dd, mf, mv))
    print(f"[4] 200 샘플 지표 계산 {time.time() - t0:.1f}s; ok(미세) {np.mean([r[1]['ok'] for r in rows]):.2f},"
          f" ok(voxel격자) {np.mean([r[2]['ok'] for r in rows]):.2f}")
    exact = {
        "Lg_gap1": lambda dd: dd["Lg_gap"][0], "Lg_gap2": lambda dd: dd["Lg_gap"][1],
        "Lg_gap3": lambda dd: dd["Lg_gap"][2], "tisp_gap2": lambda dd: dd["t_isp"][1],
        "t_spc": lambda dd: dd["t_spc"], "h_tr": lambda dd: dd["h_tr"], "cd_side": lambda dd: dd["Lb"],
        "z_ts": lambda dd: dd["z_ts"], "res_w": lambda dd: dd["res_w"],
    }
    exact.update({"Lg_gap_mean": lambda dd: np.mean(dd["Lg_gap"]), "tisp_mean": lambda dd: np.mean(dd["t_isp"]),
                  "dLg_tb": lambda dd: dd["Lg_gap"][0] - dd["Lg_gap"][-1]})
    print("     지표          |미세-파라미터정답| max   |voxel격자-미세| max / rms    3σ한계 L0 / L1")
    for k in METRIC_NAMES:
        mf = np.array([r[1][k] for r in rows])
        mv = np.array([r[2][k] for r in rows])
        e1 = (np.max(np.abs(mf - np.array([exact[k](r[0]) for r in rows]))) if k in exact else np.nan)
        e2 = np.abs(mv - mf)
        print(f"     {k:12s} {e1:12.4f}        {np.nanmax(e2):8.4f} / {np.sqrt(np.nanmean(e2 ** 2)):7.4f}"
              f"      {CONTROL_LIMITS_L0.get(k, float('nan')):4.1f} / {CONTROL_LIMITS_L1.get(k, float('nan')):4.1f}")
    pr = gate_profile(NOMINAL, z_centers())
    print("[5] NOMINAL 점별 profile (z, zone, lg_c, isp_c, w_c, lt_e):")
    for k in range(0, NZ, 3):
        print(f"     z={pr['z'][k]:6.2f} zone={pr['zone'][k]} lg={pr['lg_c'][k]:6.2f} isp={pr['isp_c'][k]:5.2f}"
              f" w={pr['w_c'][k]:6.2f} lt_e={pr['lt_e'][k]:6.2f}")
    m = true_metrics(NOMINAL)
    print("[6] NOMINAL 지표:", {k: round(float(m[k]), 3) for k in KEY_METRICS + WEAK_METRICS})
    assert set(KEY_METRICS + WEAK_METRICS) <= set(CONTROL_LIMITS_L0) == set(CONTROL_LIMITS_L1)
    assert set(CONTROL_LIMITS_L0) <= set(METRIC_NAMES) and CONTROL_LIMITS is CONTROL_LIMITS_L0
    f5 = np.array([r[1]["foot5"] for r in rows])
    print(f"[7] 푸팅 판정 (thr {FOOT_DETECT_NM} nm, 200 샘플 정답): 푸팅 {np.mean(f5 >= FOOT_DETECT_NM):.2f},"
          f" 노칭 {np.mean(f5 <= -FOOT_DETECT_NM):.2f}; 자기 일치 {foot_detection(f5, f5)['accuracy']:.2f}")
