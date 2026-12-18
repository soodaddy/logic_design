"""DRAM BCAT 셀 어레이 — 매립 WL 게이트 트렌치 형상 정의 (SPEC v3.0 D1–D2, 담당: ocd-dram-expert).

공정 단계 (STAGE = "wl_trench_etch"): **BCAT 매립 워드라인(WL) 게이트 트렌치 식각 직후**
  (하드마스크 잔막이 남아 있고, 게이트 산화·금속 매립 이전). Si 활성영역(AA)과 STI 산화막을 함께 식각하며
  STI 쪽이 더 깊이 파여(식각 선택비 차) 새들 핀(saddle fin)이 노출된다. 금속이 없어 RCWA 수렴이 쉽다.
  (WL 금속 매립·리세스 단계는 reports/dram_expert.md 1절·10절의 확장안 참조 — 이 모듈은 구현하지 않음.)

좌표 (모두 nm)
  * x = WL 피치 방향 (WL 트렌치는 y 로 뻗음), y = WL 을 따라가는 방향 (AA / STI 교번). 셀 [0,PX]x[0,PY].
  * 트렌치 중심 x = PX/2, AA 중심 y = PY/2 (셀 중앙 정규화), STI 중심 y = 0 (= PY). 사분면 좌표
    X = |x - PX/2|, Y = |y - PY/2|.  구조는 x, y 거울 대칭.
  * **AA 는 x 방향으로 연속인 선**(6F² 의 기울어진 섬 대신 대칭 근사; 섬 끝 STI·기울기 무시 — 한계 문서화).
  * z = 0 : 원래 Si(AA) 상면 = STI 상면 (평탄). 위로 패드 산화막 (0, t_pad], Si3N4 하드마스크 (t_pad, z_top],
    z_top = t_pad + t_hm. 아래로 트렌치: AA 행에서 깊이 d_si, STI 행에서 깊이 d_sti = d_si + h_fin.
  * voxel 격자 z ∈ [Z_BOT, Z_TOP] = [-200, 50], k = 0 이 최상단 슬라이스. 격자 밖: z > Z_TOP air(상부매질),
    z < Z_BOT Si 기판(반무한; STI 바닥(실제 ~250–300 nm)은 격자 바닥에서 잘림 — GAA 와 같은 단순화).

물질 인덱스: 0 air, 1 Si (AA·기판), 2 SiO2 (STI·패드 산화막), 3 Si3N4 (하드마스크 잔막).

단면 정의 (사분면 좌표, 높이 z):
  z > z_top             : air
  t_pad < z <= z_top    : (모든 Y) X < cd_hm/2 air | 그 밖 Si3N4            cd_hm  = cd_top + hm_dcd (수직)
  0 < z <= t_pad        : (모든 Y) X < cd_pad/2 air | 그 밖 SiO2            cd_pad = CDs(0) (트렌치 상단 CD, 수직)
  z <= 0, Y <  W(z)/2   : (AA 행)  X < x_aa(z)  air | 그 밖 Si
  z <= 0, Y >= W(z)/2   : (STI 행) X < x_sti(z) air | 그 밖 SiO2
  CDs(z)  = cd_top + 2 z cot(swa) + bow exp(-((u - bow_pos)/BOW_W)^2 / 2),   u = -z / d_si   (z <= 0)
  a_r(z)  = (CDs(z) + δ_r)/2,  δ_aa = 0, δ_sti = dcd_sti;  바닥 깊이 D_aa = d_si, D_sti = d_si + h_fin
  x_r(z)  = a_r(z) R(z + D_r; h_r),  h_r = rnd · a_r(-D_r)   (바닥 라운딩 높이 = rnd × 바닥 반폭)
  R(s; h) = 0 (s <= 0),  sqrt(s (2h - s)) / h (0 < s < h, 타원 사분원),  1 (s >= h)     [h = 0 이면 평평한 바닥]
  W(z)    = w_aa + aa_tap · (-z) / 100   (AA 의 y 폭, STI 측벽 테이퍼; z > 0 은 정의상 w_aa)
모든 경계는 파라미터에 대해 연속이다 (임계값 분기 없음; rnd -> 0 에서 라운딩 구간 두께 -> 0).
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- constants
STAGE = "wl_trench_etch"     # 공정 단계 (DB 는 이 한 단계만 생성)
MATERIALS = ("air", "Si", "SiO2", "Si3N4")
AIR, SI, SIO2, SIN = 0, 1, 2, 3
N_MAT = len(MATERIALS)

PX = 40.0   # WL 피치 (x)   — D1z~1α 급 (CXMT G4 41.7 nm, 추정 범위 36–42)
PY = 32.0   # WL 을 따라 AA 선 피치 (y) = AA 피치 / cos(AA 기울기 ~21°) ≈ 29.8/0.933 (D1z 급)
NX = 32     # DXV = 1.25 nm
NY = 32     # DYV = 1.0 nm
NZ = 50
DZ = 5.0
Z_TOP = 50.0
Z_BOT = Z_TOP - NZ * DZ  # -200.0
DXV = PX / NX
DYV = PY / NY

PARAM_NAMES = (
    "t_hm",      # 0  Si3N4 하드마스크 잔막 두께
    "t_pad",     # 1  패드 SiO2 두께 (Si 상면 위)
    "hm_dcd",    # 2  하드마스크 개구 CD - cd_top (하드마스크 벽은 수직)
    "cd_top",    # 3  Si 상면(z=0) 트렌치 CD (직선 사다리꼴 기준, 보잉 제외)
    "swa",       # 4  트렌치 측벽각 [deg] (<90: 아래로 좁아짐)
    "bow",       # 5  보잉(+)/넥킹(-) 진폭: CD 증감 [nm] (가우시안, 깊이 비율 u 기준)
    "bow_pos",   # 6  보잉 위치 (u = 깊이/d_si)
    "rnd",       # 7  바닥 라운딩: 라운딩 높이 / 바닥 반폭 (0 = 평평, 1 = 반원)
    "d_si",      # 8  AA(Si) 안 트렌치 깊이 (Si 상면 -> 트렌치 최저점)
    "h_fin",     # 9  새들 핀 높이 = STI 쪽 트렌치 깊이 - Si 쪽 트렌치 깊이
    "dcd_sti",   # 10 STI(산화막) 안 트렌치 CD - Si 안 트렌치 CD (z<=0 전 구간 일정)
    "w_aa",      # 11 AA 의 y 폭 (WL 을 따라, Si 상면)
    "aa_tap",    # 12 AA 폭 증가 / 100 nm 깊이 (STI 측벽 테이퍼)
)
PARAM_LO = np.array([18.0, 3.0, -2.0, 17.0, 88.0, -1.0, 0.20, 0.0, 105.0, 15.0, -1.0, 12.0, 0.0])
PARAM_HI = np.array([32.0, 8.0, 3.0, 23.0, 90.0, 2.5, 0.60, 1.2, 135.0, 45.0, 3.0, 18.0, 4.0])
N_PARAMS = len(PARAM_NAMES)
# NOMINAL: 매개변수 의존 계면이 슬라이스 경계(5 nm 배수)에 놓이지 않도록 선택 (z_top 28.7, -121.3, -149.2)
NOMINAL = np.array([24.1, 4.6, 0.5, 20.0, 88.8, 0.8, 0.35, 0.7, 121.3, 27.9, 1.0, 15.0, 2.0])
P_IDX = {n: i for i, n in enumerate(PARAM_NAMES)}

# 고전 OCD 모델: 단순 사다리꼴 트렌치 (평평한 바닥, 보잉 없음, Si·STI 트렌치 CD 동일)
CLASSIC_FIXED = (5, 7, 10)          # bow = rnd = dcd_sti = 0
CLASSIC_IRRELEVANT = (6,)           # bow_pos (bow = 0 이면 무의미, NOMINAL 값 고정)
CLASSIC_FREE = tuple(i for i in range(N_PARAMS) if i not in CLASSIC_FIXED + CLASSIC_IRRELEVANT)

BOW_W = 0.12          # 보잉 가우시안 σ (u 단위)
AA_TAP_REF = 100.0    # aa_tap 기준 깊이 [nm]

# 물리 제약 상수
MIN_CD_BOT = 8.0      # Si 트렌치 바닥(직선 프로파일) CD 최소 — 게이트 산화 + TiN/W 매립 가능
MIN_CD_STI = 4.0      # STI 트렌치 바닥(직선) CD 최소 및 전 구간 최소 직선 CD
MIN_SI_X = 12.0       # 트렌치 사이 Si/산화막 x 폭 최소 (BL·SN 컨택 랜딩) -> max 트렌치 CD <= PX - MIN_SI_X
MIN_HM_CD = 8.0       # 하드마스크 개구 최소
MIN_AA = 8.0          # AA y 폭 최소 (격자 전 구간)
MIN_STI = 4.0         # STI y 폭 최소 (격자 전 구간) -> W <= PY - MIN_STI
TOP_MARGIN = 5.0      # z_top <= Z_TOP - TOP_MARGIN
BOT_MARGIN = 10.0     # STI 트렌치 바닥 >= Z_BOT + BOT_MARGIN


def z_edges() -> np.ndarray:
    """(NZ+1,) 슬라이스 경계, 내림차순 50, 45, ..., -200."""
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


def _ex(p: np.ndarray):
    """params (...,13) 의 열을 z 축과 브로드캐스트: p.ndim > 1 이면 마지막에 축 추가."""
    return (lambda a: a[..., None]) if p.ndim > 1 else (lambda a: a)


def straight_cd(params, z) -> np.ndarray:
    """라운딩 전 트렌치 CD CDs(z) (Si 기준, z <= 0 식; z > 0 은 CDs(0)).
    params (13,) 또는 (n,13), z (m,) 또는 (n,m) -> (m,) 또는 (n,m)."""
    p = _P(params)
    ex = _ex(p)
    z = np.minimum(np.asarray(z, dtype=np.float64), 0.0)
    cot = 1.0 / np.tan(np.deg2rad(ex(p[..., 4])))
    u = -z / ex(p[..., 8])
    g = np.exp(-0.5 * ((u - ex(p[..., 6])) / BOW_W) ** 2)
    return ex(p[..., 3]) + 2.0 * z * cot + ex(p[..., 5]) * g


def derived(params) -> dict:
    """파라미터 -> 파생 치수 (벡터화, params (..., 13)). 배열 형상 (...,)."""
    p = _P(params)
    t_hm, t_pad, hm_dcd, cd_top = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    d_si, h_fin, rnd, dcd_sti = p[..., 8], p[..., 9], p[..., 7], p[..., 10]
    d_sti = d_si + h_fin
    single = p.ndim == 1
    zs = np.stack([np.zeros_like(d_si), -d_si, -d_sti], axis=-1)       # (..., 3)
    if single:
        cds = straight_cd(p, zs)
    else:
        cds = straight_cd(p.reshape(-1, N_PARAMS), zs.reshape(-1, 3)).reshape(zs.shape)
    cd0, cdb_si, cdb_sti = cds[..., 0], cds[..., 1], cds[..., 2] + dcd_sti
    a_si, a_sti = 0.5 * cdb_si, 0.5 * cdb_sti
    w_aa, aa_tap = p[..., 11], p[..., 12]
    return dict(
        z_pad=t_pad, z_top=t_pad + t_hm, d_si=d_si, d_sti=d_sti, z_si_bot=-d_si, z_sti_bot=-d_sti,
        cd_hm=cd_top + hm_dcd, cd_pad=cd0, cd_bot_si=cdb_si, cd_bot_sti=cdb_sti,
        h_rnd_si=rnd * a_si, h_rnd_sti=rnd * a_sti, h_fin=h_fin,
        w_top=w_aa, w_si_bot=w_aa + aa_tap * d_si / AA_TAP_REF, w_sti_bot=w_aa + aa_tap * d_sti / AA_TAP_REF,
        w_grid_bot=w_aa + aa_tap * (-Z_BOT) / AA_TAP_REF,
    )


def aa_width(params, z) -> np.ndarray:
    """AA y 폭 W(z) = w_aa + aa_tap·max(-z,0)/100."""
    p = _P(params)
    ex = _ex(p)
    z = np.asarray(z, dtype=np.float64)
    return ex(p[..., 11]) + ex(p[..., 12]) * np.maximum(-z, 0.0) / AA_TAP_REF


def _round(s, h):
    """바닥 라운딩 인자 R(s; h) (s = 바닥 위 높이). h = 0 이면 계단 (s>0 -> 1)."""
    hs = np.maximum(h, 1e-300)
    inner = np.sqrt(np.clip(s * (2.0 * h - s), 0.0, None)) / hs
    return np.where(s <= 0.0, 0.0, np.where(s >= h, 1.0, inner))


def trench_halfwidth(params, z, region: str = "aa") -> np.ndarray:
    """트렌치(air) 반폭 x_r(z) (사분면 X 경계). region 'aa' (Si 행) 또는 'sti' (STI 행).
    z > z_top: 0 (트렌치 없음, 전부 air 인 구간 — 경계 의미 없음), 하드마스크 cd_hm/2, 패드 cd_pad/2,
    z <= 0: a_r(z)·R(z + D_r; h_r). params (13,) 또는 (n,13)."""
    p = _P(params)
    ex = _ex(p)
    z = np.asarray(z, dtype=np.float64)
    d = derived(p)
    cds = straight_cd(p, z)
    if region == "aa":
        a, D, h = 0.5 * cds, ex(d["d_si"]), ex(d["h_rnd_si"])
    elif region == "sti":
        a, D, h = 0.5 * (cds + ex(p[..., 10])), ex(d["d_sti"]), ex(d["h_rnd_sti"])
    else:
        raise ValueError(region)
    below = a * _round(z + D, h)
    x = np.where(z <= 0.0, below, np.where(z <= ex(d["z_pad"]), 0.5 * ex(d["cd_pad"]),
                                            np.where(z <= ex(d["z_top"]), 0.5 * ex(d["cd_hm"]), 0.0)))
    return x


def trench_cd(params, z, region: str = "aa") -> np.ndarray:
    """트렌치 CD = 2·trench_halfwidth (하드마스크·패드 개구 포함, 바닥 아래 0, z > z_top 0)."""
    return 2.0 * trench_halfwidth(params, z, region)


# --------------------------------------------------------------------------- constraints
_NZC = 241  # 제약 검사용 깊이 샘플 수


def _violations(P: np.ndarray) -> list[tuple[np.ndarray, str]]:
    P = np.atleast_2d(_P(P))
    d = derived(P)
    uu = np.linspace(0.0, 1.0, _NZC)
    zz = -d["d_sti"][:, None] * uu[None, :]                     # (n, m) 0 .. -d_sti
    cds = straight_cd(P, zz)
    in_si = zz >= -d["d_si"][:, None]
    cd_sti_line = cds + P[:, 10:11]
    min_si = np.where(in_si, cds, np.inf).min(1)
    min_sti = cd_sti_line.min(1)
    max_tr = np.maximum(np.maximum(cds.max(1), cd_sti_line.max(1)), d["cd_hm"])
    w_min = np.minimum(d["w_top"], d["w_grid_bot"])
    w_max = np.maximum(d["w_top"], d["w_grid_bot"])
    pos = (P[:, [0, 1, 3, 8]] > 0).all(1)
    out = [
        (~np.isfinite(P).all(1), "non-finite"),
        (~pos, "t_hm, t_pad, cd_top, d_si must be > 0"),
        ((P[:, 4] <= 80) | (P[:, 4] > 92), "swa outside (80, 92] deg"),
        ((P[:, 6] <= 0) | (P[:, 6] >= 1), "bow_pos outside (0, 1)"),
        ((P[:, 7] < 0), "rnd < 0"),
        ((P[:, 9] < 0), "h_fin < 0"),
        ((P[:, 12] < -2.0), "aa_tap < -2"),
        ((d["z_top"] > Z_TOP - TOP_MARGIN), f"hard-mask top > {Z_TOP - TOP_MARGIN}"),
        ((-d["d_sti"] < Z_BOT + BOT_MARGIN), f"STI trench bottom < {Z_BOT + BOT_MARGIN}"),
        ((d["cd_bot_si"] < MIN_CD_BOT) | (min_si < MIN_CD_BOT), f"Si trench CD < {MIN_CD_BOT}"),
        ((d["cd_bot_sti"] < MIN_CD_STI) | (min_sti < MIN_CD_STI), f"STI trench CD < {MIN_CD_STI}"),
        ((d["cd_hm"] < MIN_HM_CD), f"hard-mask opening < {MIN_HM_CD}"),
        ((max_tr > PX - MIN_SI_X), f"max trench CD > PX-{MIN_SI_X}"),
        ((w_min < MIN_AA), f"AA width < {MIN_AA}"),
        ((w_max > PY - MIN_STI), f"AA width > PY-{MIN_STI} (STI too narrow)"),
    ]
    return out


def constraint_ok(P) -> np.ndarray:
    """(n,13) -> (n,) bool, 모든 물리 제약 만족 여부."""
    bad = np.zeros(np.atleast_2d(P).shape[0], bool)
    for m, _ in _violations(P):
        bad |= m
    return ~bad


def validate_params(params) -> np.ndarray:
    """(13,) 검사. 공정상 불가능/표현 불가 조합이면 ValueError. 범위(PARAM_LO..HI) 밖이라도 물리적으로
    가능하면 허용 (회귀 탐색용)."""
    p = _P(params)
    if p.shape != (N_PARAMS,):
        raise ValueError(f"params must have shape ({N_PARAMS},), got {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError(f"non-finite parameter(s): {p}")
    msgs = [msg for m, msg in _violations(p) if m[0]]
    if msgs:
        raise ValueError("invalid DRAM parameters: " + "; ".join(msgs))
    return p


def sample_params(rng: np.random.Generator, n: int | None = None, max_iter: int = 200) -> np.ndarray:
    """[PARAM_LO, PARAM_HI] 균일 샘플 + 물리 제약 보정(위반 행 재추첨 = 가능 영역 내 균일). (13,) 또는 (n,13)."""
    m = 1 if n is None else int(n)
    out = np.empty((m, N_PARAMS))
    need = np.arange(m)
    for _ in range(max_iter):
        k = len(need)
        P = PARAM_LO + (PARAM_HI - PARAM_LO) * rng.random((k, N_PARAMS))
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
    """수평 계면·형상 꺾임 z (내림차순): z_top, t_pad, 0, 라운딩 시작(-D+h)과 바닥(-D) (Si, STI).
    이 사이에서 측면 경계는 z 에 대해 연속·매끄러움 (트렌치 CDs(z) 는 비선형(보잉) -> 중점 적분 필요,
    라운딩 구간은 바닥에서 기울기 무한(sqrt) — voxel 전문가: 라운딩 구간은 조밀한 중점 또는 해석 적분 권장).
    AA 폭 W(z) 는 z <= 0 에서 선형 (y voxel 경계 교차점은 aa_width 로 계산)."""
    p = validate_params(params)
    d = derived(p)
    zs = [d["z_top"], d["z_pad"], 0.0, -d["d_si"] + d["h_rnd_si"], -d["d_si"],
          -d["d_sti"] + d["h_rnd_sti"], -d["d_sti"]]
    return np.unique(np.array(zs, dtype=np.float64))[::-1]


N_RECT = 4  # 단면당 최대 직사각형 수 (z <= 0: AA 행 air|Si, STI 행 air|SiO2)


def slice_rects_arrays(params, z):
    """높이 샘플 z (S,) 의 사분면 직사각형 분할 (벡터화). 반환 X0, X1, Y0, Y1 (S, N_RECT) float64,
    mat (S, N_RECT) int64. 쓰지 않는 칸은 면적 0 (X0 = X1). 사분면 [0,PX/2]x[0,PY/2] 을 정확히 분할.
    slice_rects 의 정의 그대로 (voxel 전문가는 이 함수를 직접 써도 됨)."""
    p = validate_params(params)
    d = derived(p)
    z = np.atleast_1d(np.asarray(z, dtype=np.float64))
    S = z.size
    hx, hy = 0.5 * PX, 0.5 * PY
    X0 = np.zeros((S, N_RECT)); X1 = np.zeros((S, N_RECT)); Y0 = np.zeros((S, N_RECT)); Y1 = np.zeros((S, N_RECT))
    mat = np.zeros((S, N_RECT), dtype=np.int64)
    above = z > d["z_top"]
    hm = ~above & (z > d["z_pad"])
    pad = (z <= d["z_pad"]) & (z > 0.0)
    sub = z <= 0.0
    xa = trench_halfwidth(p, z, "aa")
    xs = trench_halfwidth(p, z, "sti")
    w2 = np.minimum(0.5 * aa_width(p, z), hy)
    top_y = np.where(sub, w2, hy)                     # 위층(하드마스크·패드)은 모든 Y
    # slot 0: air (AA 행 또는 전체), slot 1: 벽 물질 (AA 행 또는 전체)
    X1[:, 0] = np.where(above, hx, xa)
    Y1[:, 0] = top_y
    X0[:, 1] = np.where(above, hx, xa)
    X1[:, 1] = hx
    Y1[:, 1] = top_y
    mat[:, 1] = np.where(hm, SIN, np.where(pad, SIO2, SI))
    # slot 2, 3: STI 행 (z <= 0 만)
    X1[:, 2] = np.where(sub, xs, 0.0)
    Y0[:, 2] = w2
    Y1[:, 2] = hy
    X0[:, 3] = np.where(sub, xs, hx)
    X1[:, 3] = hx
    Y0[:, 3] = w2
    Y1[:, 3] = np.where(sub, hy, w2)
    mat[:, 3] = SIO2
    return X0, X1, Y0, Y1, mat


def slice_rects(params, z: float) -> list[tuple[float, float, float, float, int]]:
    """높이 z(스칼라)의 측면 단면을 사분면 [0,PX/2]x[0,PY/2] (X=|x-PX/2|, Y=|y-PY/2|) 안의
    축정렬 직사각형 목록 (X0, X1, Y0, Y1, material) 으로 반환. 직사각형들은 사분면을 정확히 분할.
    voxel 전문가: 각 직사각형과 voxel 의 겹침 면적으로 측면 분율을 정확히 계산할 수 있음."""
    X0, X1, Y0, Y1, mat = slice_rects_arrays(params, np.array([float(z)]))
    out = [(float(X0[0, j]), float(X1[0, j]), float(Y0[0, j]), float(Y1[0, j]), int(mat[0, j])) for j in range(N_RECT)]
    return [r for r in out if r[1] > r[0] and r[3] > r[2]]


def material_at(params, x, y, z) -> np.ndarray:
    """점 분류기 (벡터화). x, y 는 셀 절대좌표 [0,PX], [0,PY], z 는 nm. 브로드캐스트된 형상의 int8.
    slice_rects 와 같은 정의 (경계 위 점은 측정 0 집합). slice_rects 와 독립 구현 (교차 검증용)."""
    p = validate_params(params)
    d = derived(p)
    X = np.abs(np.asarray(x, dtype=np.float64) - 0.5 * PX)
    Y = np.abs(np.asarray(y, dtype=np.float64) - 0.5 * PY)
    z = np.asarray(z, dtype=np.float64)
    X, Y, z = np.broadcast_arrays(X, Y, z)
    zf = z.ravel()
    cot = 1.0 / np.tan(np.deg2rad(p[4]))
    zc = np.minimum(zf, 0.0)
    cds = p[3] + 2.0 * zc * cot + p[5] * np.exp(-0.5 * ((-zc / p[8] - p[6]) / BOW_W) ** 2)
    in_aa = Y.ravel() < 0.5 * (p[11] + p[12] * np.maximum(-zf, 0.0) / AA_TAP_REF)
    a = 0.5 * (cds + np.where(in_aa, 0.0, p[10]))
    D = np.where(in_aa, d["d_si"], d["d_sti"])
    h = np.where(in_aa, d["h_rnd_si"], d["h_rnd_sti"])
    s = zf + D
    # 점 판정은 반폭 비교 대신 타원 식으로 직접: s < h 구간에서 (X/a)^2 + ((h - s)/h)^2 < 1
    Xf = X.ravel()
    straight = (s >= h) & (Xf < a)
    hpos = h > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rz = np.where(hpos, (h - s) / np.where(hpos, h, 1.0), 0.0)
        ell = hpos & (s > 0) & (s < h) & ((Xf / a) ** 2 + rz ** 2 < 1.0)
    trench = straight | ell
    wall = np.where(in_aa, SI, SIO2)
    m = np.where(trench, AIR, wall)
    m = np.where(zf > 0.0, np.where(Xf < 0.5 * d["cd_pad"], AIR, SIO2), m)
    m = np.where(zf > d["z_pad"], np.where(Xf < 0.5 * d["cd_hm"], AIR, SIN), m)
    m = np.where(zf > d["z_top"], AIR, m)
    return m.reshape(z.shape).astype(np.int8)


# --------------------------------------------------------------------------- analytic profile
# 모든 profile 키는 "voxel 창" 정의: 창은 voxel 격자의 대칭 2 행/열과 정확히 같은 영역이다.
#   AA 중심 행  : Y < DYV        (voxel 행 iy = NY/2-1, NY/2)  — 항상 AA 안 (W/2 >= MIN_AA/2 >= DYV)
#   STI 중심 행 : Y > PY/2 - DYV (voxel 행 iy = 0, NY-1)       — 항상 STI 안 ((PY-W)/2 >= MIN_STI/2 >= DYV)
#   트렌치 중심 열: X < DXV       (voxel 열 ix = NX/2-1, NX/2)
#   x 가장자리 열 : X > PX/2-DXV  (voxel 열 ix = 0, NX-1)        — 항상 트렌치 밖 (MIN_SI_X/2 >= DXV)
# 폭(nm)은 행/열 평균 분율 × voxel 크기의 합, 분율은 창 평균 (정규화 없음: a_u 보정 불필요).
PROFILE_KEYS = ("si_a", "ox_a", "sn_a", "ox_s", "si_c", "ox_c", "w_c", "w_e", "sn_e", "ox_e", "si_e")
PROFILE_DOC = {
    "a_u": "z > z_top (균일 air) 비율 — x 가장자리 열 × AA 중심 행 의 air 분율",
    "si_a": "AA 중심 행 Si x 폭 [nm] (z<=0: PX - 2 x_aa)",
    "ox_a": "AA 중심 행 SiO2 x 폭 (패드: PX - cd_pad)",
    "sn_a": "AA 중심 행 Si3N4 x 폭 (하드마스크: PX - cd_hm)",
    "ox_s": "STI 중심 행 SiO2 x 폭 (패드 PX - cd_pad, z<=0: PX - 2 x_sti)",
    "si_c": "트렌치 중심 열 × AA 중심 행 Si 분율 = clip(1 - x_aa/DXV, 0, 1) (z<=0)",
    "ox_c": "트렌치 중심 열 × STI 중심 행 SiO2 분율 = clip(1 - x_sti/DXV, 0, 1) (z<=0)",
    "w_c": "트렌치 중심 열 Si y 폭 [nm] = W(z)·si_c (새들 핀 폭)",
    "w_e": "x 가장자리 열 Si y 폭 [nm] = W(z) (z<=0) (AA 폭)",
    "sn_e": "x 가장자리 열 Si3N4 분율 (하드마스크 지시자)",
    "ox_e": "x 가장자리 열 × AA 중심 행 SiO2 분율 (패드 지시자)",
    "si_e": "x 가장자리 열 × AA 중심 행 Si 분율 (Si 상면 지시자)",
}


def trench_profile(params, z) -> dict:
    """해석적 정답 profile (점별 z, 단일 파라미터 (13,), z (m,)). 키 정의: PROFILE_DOC.
    zone: 0 air(z>z_top), 1 하드마스크, 2 패드, 3 Si 트렌치 구간(-d_si<z<=0), 4 새들(-d_sti<z<=-d_si), 5 그 아래."""
    p = validate_params(params)
    d = derived(p)
    z = np.asarray(z, dtype=np.float64)
    xa = trench_halfwidth(p, z, "aa")
    xs = trench_halfwidth(p, z, "sti")
    W = aa_width(p, z)
    above = z > d["z_top"]
    hm = ~above & (z > d["z_pad"])
    pad = (z <= d["z_pad"]) & (z > 0.0)
    sub = z <= 0.0
    one = np.ones_like(z)
    si_a = np.where(sub, PX - 2.0 * xa, 0.0)
    ox_a = np.where(pad, PX - d["cd_pad"], 0.0)
    sn_a = np.where(hm, PX - d["cd_hm"], 0.0)
    ox_s = np.where(pad, PX - d["cd_pad"], np.where(sub, PX - 2.0 * xs, 0.0))
    si_c = np.where(sub, np.clip(1.0 - xa / DXV, 0.0, 1.0), 0.0)
    ox_c = np.where(sub, np.clip(1.0 - xs / DXV, 0.0, 1.0),
                    np.where(pad, np.clip(1.0 - 0.5 * d["cd_pad"] / DXV, 0.0, 1.0), 0.0))
    w_c = W * si_c
    w_e = np.where(sub, W, 0.0)
    zone = np.select([above, hm, pad, z > -d["d_si"], z > -d["d_sti"]], [0, 1, 2, 3, 4], 5)
    return dict(
        z=z, a_u=above.astype(float), si_a=si_a, ox_a=ox_a, sn_a=sn_a, ox_s=ox_s, si_c=si_c, ox_c=ox_c,
        w_c=w_c, w_e=w_e, sn_e=hm * one, ox_e=pad * one, si_e=sub * one, zone=zone,
        cd_a=np.where(above, np.nan, 2.0 * xa), cd_s=np.where(above, np.nan, 2.0 * xs), W=W,
    )


gate_profile = trench_profile   # GAA API 이름 호환 별칭


def display_profile(prof: dict) -> dict:
    """표시용 트렌치 CD (슬라이스 고체부 평균): cd_a (AA 행), cd_s (STI 행). profile 키만으로 계산하므로
    voxel 추출 profile 에도 같은 식을 쓴다. 1 - a_u < 1e-3 이면 NaN."""
    a_u = np.asarray(prof["a_u"], dtype=np.float64)
    below = 1.0 - a_u
    ok = below >= 1e-3
    inv = np.where(ok, 1.0 / np.maximum(below, 1e-3), np.nan)
    cd_a = PX - (np.asarray(prof["si_a"]) + prof["ox_a"] + prof["sn_a"]) * inv
    cd_s = PX - (np.asarray(prof["ox_s"]) + prof["sn_a"]) * inv
    return dict(cd_a=cd_a, cd_s=cd_s)


def reference_profile(params, edges=None, nsub: int = 200) -> dict:
    """슬라이스 평균 해석적 profile (voxel 추출과 같은 정의). edges: 내림차순 슬라이스 경계
    (기본: voxel 격자 z_edges()). 각 슬라이스를 nsub 개 중점으로 적분 (모든 키는 선형 평균).
    + a_u, valid (a_u < 0.5), top_z, cd_a, cd_s (display_profile)."""
    p = validate_params(params)
    e = z_edges() if edges is None else np.asarray(edges, dtype=np.float64)
    K = len(e) - 1
    dz = e[:-1] - e[1:]
    s = (np.arange(nsub) + 0.5) / nsub
    zs = (e[:-1, None] - dz[:, None] * s[None, :]).ravel()
    g = trench_profile(p, zs)
    out = dict(z_edges=e, z=0.5 * (e[:-1] + e[1:]))
    for key in ("a_u",) + PROFILE_KEYS:
        out[key] = g[key].reshape(K, nsub).mean(1)
    out["valid"] = out["a_u"] < 0.5
    out["top_z"] = float(e[0] - (out["a_u"] * dz).sum())
    out.update(display_profile(out))
    return out


# --------------------------------------------------------------------------- DRAM metrics
METRIC_NAMES = (
    "t_hm", "t_pad", "cd_hm", "cd_t", "cd_m", "cd_b", "cd_b10", "swa", "bow_dev",
    "d_si", "d_sti", "h_fin", "w_aa", "w_fin", "cd_sti_m", "cd_sad", "z_top", "cd_max",
)
METRIC_DOC = {
    "t_hm": "하드마스크(Si3N4) 잔막 두께 = ∫ sn_e dz",
    "t_pad": "패드 SiO2 두께 = ∫ ox_e dz",
    "cd_hm": "하드마스크 개구 CD = PX - ∫ sn_a dz / t_hm",
    "cd_t": "Si 트렌치 상부 CD: Si 상면 아래 깊이 [3, 13] nm 평균 (AA 행)",
    "cd_m": "Si 트렌치 중간 CD: 깊이 [0.4, 0.6]·d_si 평균",
    "cd_b": "Si 트렌치 하부 CD: 깊이 [0.75, 0.85]·d_si 평균 (라운딩 구간 위)",
    "cd_b10": "Si 트렌치 바닥 10 nm 평균 CD (바닥 라운딩 지표; 평평한 바닥이면 ≈ 바닥 CD, 반원이면 작아짐)",
    "swa": "측벽각: 깊이 [10, 0.85·d_si] CD(z) 가중 직선 맞춤 기울기 b -> 90 - atan(b/2) [deg]",
    "bow_dev": "측벽 곡률: cd_m - (cd_t, cd_b 를 잇는 직선의 0.5·d_si 값)",
    "d_si": "Si(AA) 트렌치 깊이 = z0 - Z_BOT - ∫ si_c dz  (z0 = Si 상면)",
    "d_sti": "STI 트렌치 깊이 = z0 - Z_BOT - ∫ ox_c dz",
    "h_fin": "새들 핀 높이 = d_sti - d_si",
    "w_aa": "AA y 폭: Si 상면 아래 깊이 [3, 13] nm 의 w_e 평균",
    "w_fin": "새들 핀 폭: 핀 구간 [z0-d_sti, z0-d_si] 에서 ∫ w_c dz / ∫ si_c dz",
    "cd_sti_m": "STI 행 트렌치 중간 CD: 깊이 [0.4, 0.6]·d_si 평균",
    "cd_sad": "새들 구간(핀 노출 높이) STI 행 트렌치 평균 CD (게이트가 핀을 감싸는 x 폭)",
    "z_top": "하드마스크 상면 높이 = Z_TOP - ∫ a_u dz",
    "cd_max": "Si 트렌치 최대 CD: 깊이 [3, 0.85·d_si] 안 슬라이스 조각 평균 CD 의 최대 (보잉 -> WL 사이 Si 최소 폭 = PX - cd_max)",
}
# 3σ 관리 한계 (|예측 - 정답| 의 3σ 목표 = 총오차, nm 또는 deg). 근거: reports/dram_expert.md 6절 (추정 포함).
CONTROL_LIMITS_L0 = {
    "t_hm": 1.0, "t_pad": 0.5, "cd_hm": 1.0, "cd_t": 0.8, "cd_m": 0.8, "cd_b": 0.8, "cd_b10": 1.0,
    "swa": 0.4, "bow_dev": 0.8, "d_si": 2.0, "d_sti": 2.5, "h_fin": 1.5, "w_aa": 0.8, "w_fin": 0.8,
    "cd_sti_m": 1.0, "cd_sad": 1.2, "z_top": 1.0, "cd_max": 1.0,
}
CONTROL_LIMITS_L1 = dict(CONTROL_LIMITS_L0)   # TODO: CRB·정의 검토 후 (GAA G6 처럼 정의 보정만)
CONTROL_LIMITS = CONTROL_LIMITS_L0
LIMIT_SETS = {"L0": CONTROL_LIMITS_L0, "L1": CONTROL_LIMITS_L1}

# 핵심 지표 (DRAM 관리 우선순위). TODO: A1/A2/B 관측성 분류는 CRB(OCD 전문가) 후 확정 — 아래는 임시.
KEY_METRICS = ("d_si", "h_fin", "w_fin", "cd_m", "cd_b", "cd_t", "swa", "t_hm", "w_aa", "cd_sad")
OBSERVABLE_METRICS: tuple = ()   # TODO A1
PRIOR_METRICS: tuple = ()        # TODO A2
WEAK_METRICS: tuple = ()         # TODO B

TOP_WIN = (3.0, 13.0)         # cd_t, w_aa 깊이 창 [nm]
MID_WIN = (0.40, 0.60)        # cd_m, cd_sti_m (d_si 비율)
BOT_WIN = (0.75, 0.85)        # cd_b
B10_WIN = 10.0                # cd_b10 창 (바닥 위 높이; 5 nm 창은 DZ=5 격자 오차 최대 0.9 nm 라 기각)
FIT_WIN = (10.0, 0.85)        # swa 맞춤: 깊이 10 nm ~ 0.85·d_si


def _dens(content, lo, hi):
    """슬라이스별 내용(적분량) 을 점유 구간 [lo, hi] 에 균일 분포시킨 밀도. 점유 길이 0 이면 0."""
    L = hi - lo
    good = L > 1e-9
    return np.where(good, content / np.where(good, L, 1.0), 0.0), good


def _integ(dn, lo, hi, good, z1, z2):
    ov = np.clip(np.minimum(hi, z2) - np.maximum(lo, z1), 0.0, None)
    return float((dn * ov * good).sum())


def dram_metrics(prof: dict) -> dict:
    """DRAM 지표 (정답·예측 profile 공통). prof: reference_profile 또는 voxel 추출 profile
    (키 z_edges, a_u, PROFILE_KEYS). 단일 구조 (1D 배열). 정의: METRIC_DOC.

    부분 슬라이스 처리: 슬라이스 k 의 Si 트렌치 내용(AA 행 air 폭 적분)은 점유 구간
    [max(하단, z0 - d_si), min(상단, z0)] 에 균일 분포한다고 보고 깊이 창 적분 (해석적 미세 격자에서 정확).
    STI 행은 산화막 폭에서 패드 몫(ox_a)을 빼고 [z0 - d_sti, z0] 구간에 같은 방식.
    """
    e = np.asarray(prof["z_edges"], dtype=np.float64)
    dz = e[:-1] - e[1:]
    top, bot = e[:-1], e[1:]
    g = {k: np.nan_to_num(np.asarray(prof[k], dtype=np.float64)) for k in PROFILE_KEYS}
    a_u = np.clip(np.nan_to_num(np.asarray(prof["a_u"], dtype=np.float64)), 0.0, 1.0)
    out = {k: np.nan for k in METRIC_NAMES}
    z_bot = float(e[-1])
    out["z_top"] = float(e[0] - (a_u * dz).sum())
    z0 = z_bot + float((np.clip(g["si_e"], 0, 1) * dz).sum())
    out["z0"] = z0
    t_hm = float((g["sn_e"] * dz).sum())
    t_pad = float((g["ox_e"] * dz).sum())
    out["t_hm"], out["t_pad"] = t_hm, t_pad
    out["cd_hm"] = PX - float((g["sn_a"] * dz).sum()) / t_hm if t_hm > 1e-6 else np.nan
    d_si = z0 - z_bot - float((np.clip(g["si_c"], 0, 1) * dz).sum())
    d_sti = z0 - z_bot - float((np.clip(g["ox_c"], 0, 1) * dz).sum())
    out["d_si"], out["d_sti"], out["h_fin"] = d_si, d_sti, d_sti - d_si
    if not (d_si > 1.0 and d_sti > 1.0):
        out["ok"] = False
        return out

    # Si 트렌치 (AA 행): 내용 = PX·L_sub - si_a·dz, 점유 [max(bot, z0-d_si), min(top, z0)]
    sub_lo, sub_hi = np.maximum(bot, z_bot), np.minimum(top, z0)
    L_sub = np.clip(sub_hi - sub_lo, 0.0, None)
    tr_lo, tr_hi = np.maximum(bot, z0 - d_si), np.minimum(top, z0)
    c_aa = PX * L_sub - g["si_a"] * dz
    d_aa, ok_aa = _dens(c_aa, tr_lo, tr_hi)

    def cd_aa(dep1, dep2):
        z1, z2 = z0 - dep2, z0 - dep1
        return _integ(d_aa, tr_lo, tr_hi, ok_aa, z1, z2) / (z2 - z1)

    # STI 트렌치 (STI 행): 산화막 중 z<=z0 몫 = ox_s - ox_a
    st_lo, st_hi = np.maximum(bot, z0 - d_sti), np.minimum(top, z0)
    c_st = PX * L_sub - (g["ox_s"] - g["ox_a"]) * dz
    d_st, ok_st = _dens(c_st, st_lo, st_hi)

    def cd_st(dep1, dep2):
        z1, z2 = z0 - dep2, z0 - dep1
        return _integ(d_st, st_lo, st_hi, ok_st, z1, z2) / (z2 - z1)

    out["cd_t"] = cd_aa(*TOP_WIN)
    out["cd_m"] = cd_aa(MID_WIN[0] * d_si, MID_WIN[1] * d_si)
    out["cd_b"] = cd_aa(BOT_WIN[0] * d_si, BOT_WIN[1] * d_si)
    out["cd_b10"] = cd_aa(d_si - B10_WIN, d_si)
    out["cd_sti_m"] = cd_st(MID_WIN[0] * d_si, MID_WIN[1] * d_si)
    out["cd_sad"] = cd_st(d_si, d_sti) if d_sti - d_si > 0.5 else np.nan
    # AA 폭 (x 가장자리 열, z<=z0 에 Si 가 있으므로 점유 [bot, min(top, z0)])
    d_we, ok_we = _dens(g["w_e"] * dz, sub_lo, sub_hi)
    z1, z2 = z0 - TOP_WIN[1], z0 - TOP_WIN[0]
    out["w_aa"] = _integ(d_we, sub_lo, sub_hi, ok_we, z1, z2) / (z2 - z1)
    # 핀 폭: Si 는 트렌치 중심 열에서 슬라이스 아래쪽 si_c·dz 를 점유
    f_lo, f_hi = bot, bot + np.clip(g["si_c"], 0, 1) * dz
    d_wc, ok_wc = _dens(g["w_c"] * dz, f_lo, f_hi)
    d_sc, ok_sc = _dens(np.clip(g["si_c"], 0, 1) * dz, f_lo, f_hi)
    zf1, zf2 = z0 - d_sti, z0 - d_si
    if zf2 - zf1 > 0.5:
        num = _integ(d_wc, f_lo, f_hi, ok_wc, zf1, zf2)
        den = _integ(d_sc, f_lo, f_hi, ok_sc, zf1, zf2)
        out["w_fin"] = num / den if den > 1e-9 else np.nan
    # SWA: 깊이 [10, 0.85 d_si] 안의 점유 구간 조각별 평균 CD 를 가중 직선 맞춤
    f1, f2 = z0 - FIT_WIN[1] * d_si, z0 - FIT_WIN[0]
    lo = np.maximum(tr_lo, f1)
    hi = np.minimum(tr_hi, f2)
    L = hi - lo
    sel = ok_aa & (L > 1e-6)
    if sel.sum() >= 2:
        wt, zz, yy = L[sel], 0.5 * (lo + hi)[sel], d_aa[sel]
        zm, ym = np.average(zz, weights=wt), np.average(yy, weights=wt)
        b = float(np.sum(wt * (zz - zm) * (yy - ym)) / np.sum(wt * (zz - zm) ** 2))
        out["swa"] = float(90.0 - np.degrees(np.arctan(0.5 * b)))
    # 최대 CD: 깊이 [3, 0.85 d_si] 안 점유 조각의 평균 CD 최대
    lo2, hi2 = np.maximum(tr_lo, f1), np.minimum(tr_hi, z0 - TOP_WIN[0])
    s2 = ok_aa & (hi2 - lo2 > 1e-6)
    if s2.any():
        out["cd_max"] = float(d_aa[s2].max())
    ct, cb = 0.5 * (TOP_WIN[0] + TOP_WIN[1]), 0.5 * (BOT_WIN[0] + BOT_WIN[1]) * d_si
    line_mid = out["cd_t"] + (out["cd_b"] - out["cd_t"]) * (0.5 * d_si - ct) / (cb - ct)
    out["bow_dev"] = out["cd_m"] - line_mid
    out["ok"] = bool(np.all(np.isfinite([out[k] for k in METRIC_NAMES])))
    return out


metrics = dram_metrics   # 구조 공통 이름 별칭


def dram_metrics_batch(profs: list[dict]) -> dict:
    """profile 리스트 -> {지표: (n,) 배열} (ok 포함)."""
    ms = [dram_metrics(p) for p in profs]
    keys = list(METRIC_NAMES) + ["ok"]
    return {k: np.array([m.get(k, np.nan) for m in ms]) for k in keys}


def true_metrics(params) -> dict:
    """미세 격자(0.05 nm) 해석적 profile 에서 계산한 '정답' 지표 (voxel 해상도 한계 없는 기준)."""
    return dram_metrics(reference_profile(params, fine_edges(0.05), nsub=4))


def param_metrics(params) -> dict:
    """파라미터에서 직접 계산되는 지표 기준값 (자가 검증용; 창 평균 지표는 수치 적분)."""
    p = validate_params(params)
    d = derived(p)
    out = dict(t_hm=p[0], t_pad=p[1], cd_hm=d["cd_hm"], d_si=d["d_si"], d_sti=d["d_sti"], h_fin=p[9],
               z_top=d["z_top"])
    zz = lambda a, b: -np.linspace(a, b, 20001)  # noqa: E731
    avg = lambda f, a, b: float(np.mean(f(zz(a, b))))  # noqa: E731
    cda = lambda z: trench_cd(p, z, "aa")  # noqa: E731
    cdsti = lambda z: trench_cd(p, z, "sti")  # noqa: E731
    ds = d["d_si"]
    out["cd_t"] = avg(cda, *TOP_WIN)
    out["cd_m"] = avg(cda, MID_WIN[0] * ds, MID_WIN[1] * ds)
    out["cd_b"] = avg(cda, BOT_WIN[0] * ds, BOT_WIN[1] * ds)
    out["cd_b10"] = avg(cda, ds - B10_WIN, ds)
    out["cd_sti_m"] = avg(cdsti, MID_WIN[0] * ds, MID_WIN[1] * ds)
    out["cd_sad"] = avg(cdsti, ds, d["d_sti"])
    out["w_aa"] = avg(lambda z: aa_width(p, z), *TOP_WIN)
    out["w_fin"] = avg(lambda z: aa_width(p, z), ds, d["d_sti"])
    zmx = -np.linspace(TOP_WIN[0], FIT_WIN[1] * ds, 20001)
    out["cd_max"] = float(trench_cd(p, zmx, "aa").max())
    return out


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
    nbad = sum(1 for p in P if not constraint_ok(p[None])[0])
    print(f"[2] sample_params 1000개: 제약 위반 {nbad}, 범위 밖 "
          f"{int(((P < PARAM_LO - 1e-12) | (P > PARAM_HI + 1e-12)).sum())} ({time.time() - t0:.2f}s)")
    validate_params(NOMINAL)
    d = derived(P)
    for name in ("z_top", "cd_hm", "cd_pad", "cd_bot_si", "cd_bot_sti", "d_sti", "h_rnd_si", "w_si_bot", "w_grid_bot"):
        v = d[name]
        print(f"     {name:12s} min {np.min(v):7.2f}  mean {np.mean(v):7.2f}  max {np.max(v):7.2f}")

    # [3] 점 분류기 vs 직사각형 분할 일치
    nchk = 0
    for p in P[:20]:
        for z in rng.uniform(Z_BOT, Z_TOP, 30):
            rects = slice_rects(p, z)
            area = sum((r[1] - r[0]) * (r[3] - r[2]) for r in rects)
            assert abs(area - PX * PY / 4) < 1e-9, area
            for r in rects:
                xm, ym = 0.5 * PX + 0.5 * (r[0] + r[1]), 0.5 * PY + 0.5 * (r[2] + r[3])
                assert material_at(p, xm, ym, z) == r[4], (r, z)
                nchk += 1
    print(f"[3] material_at == slice_rects ({nchk} 직사각형, 600 단면), 사분면 면적 합 = PX*PY/4  OK")

    # [4] 지표: 파라미터 기준 vs 미세격자(정답) vs voxel 격자 해석 profile
    t0 = time.time()
    rows = [(param_metrics(p), true_metrics(p), dram_metrics(reference_profile(p))) for p in P[:200]]
    print(f"[4] 200 샘플 지표 {time.time() - t0:.1f}s; ok(미세) {np.mean([r[1]['ok'] for r in rows]):.2f},"
          f" ok(voxel격자) {np.mean([r[2]['ok'] for r in rows]):.2f}")
    print("     지표        |미세-파라미터| max   |voxel격자-미세| max / rms   3σ한계 L0")
    for k in METRIC_NAMES:
        mf = np.array([r[1][k] for r in rows])
        mv = np.array([r[2][k] for r in rows])
        ex = np.array([r[0].get(k, np.nan) for r in rows])
        e1 = np.nanmax(np.abs(mf - ex)) if np.isfinite(ex).any() else np.nan
        e2 = np.abs(mv - mf)
        print(f"     {k:9s} {e1:12.4f}        {np.nanmax(e2):8.4f} / {np.sqrt(np.nanmean(e2 ** 2)):7.4f}"
              f"      {CONTROL_LIMITS_L0[k]:4.1f}")
    m = true_metrics(NOMINAL)
    print("[5] NOMINAL 지표:", {k: round(float(m[k]), 3) for k in METRIC_NAMES})
    assert set(KEY_METRICS) <= set(CONTROL_LIMITS_L0) == set(METRIC_NAMES)
