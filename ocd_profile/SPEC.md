# Voxel-OCD 통합 사양 (SPEC) — v1

목표: 3D voxel 구조 → RCWA 광학 계산으로 스펙트럼 DB 생성 → **스펙트럼에서 물질별 voxel 배치(=단면 profile)를 직접 복원**하는 OCD 레서피.
기존 OCD(파라미터 모델 + 라이브러리/회귀)와 비교하고, 물리 검증 에이전트가 전수 검사한다.

모든 코드는 `ocdvox/` 패키지, Python 3.12 가상환경 `.venv/bin/python` (numpy, scipy, torch(MPS 가능), scikit-learn, matplotlib, pytest).
실행은 항상 프로젝트 루트에서: `cd /Users/soodaddy/claude-lesson/ocd_profile && .venv/bin/python ...`

---

## 1. 데모 구조: 3D 컨택 홀 어레이 (2D 주기)

| 항목 | 값 |
|---|---|
| 주기 | 정사각 격자 `PX = PY = 120 nm` |
| 층 (위→아래) | air / Si3N4 하드마스크 / SiO2 / Si 기판(반무한) |
| z 기준 | z = 0 이 원래 Si 표면. 산화막 0..t_ox, 마스크 t_ox..t_ox+t_mask, 그 위 air |
| 홀 | 셀 중앙 (PX/2, PY/2)에 **정규화(canonical) 위치**. 타원 단면, Dy = ell·Dx |
| 물질 인덱스 | `0 = air, 1 = Si, 2 = SiO2, 3 = Si3N4` (`MATERIALS = ("air","Si","SiO2","Si3N4")`) |

### 생성 파라미터 (`PARAM_NAMES`, 순서 고정, 단위 nm 또는 무차원)
| # | 이름 | 범위 | 의미 |
|---|---|---|---|
| 0 | t_mask | 15–35 | Si3N4 두께 |
| 1 | t_ox | 80–140 | SiO2 두께 |
| 2 | d_rec | 0–8 | Si 리세스 깊이 (홀이 Si로 파고든 깊이) |
| 3 | cd_top | 45–80 | 산화막 상단 홀 직경 (x) |
| 4 | taper_r | 0.45–1.0 | cd_bot = cd_top·taper_r |
| 5 | bow_amp | 0–12 | 보잉(직경 증가량) |
| 6 | bow_pos | 0.15–0.6 | 보잉 위치 (산화막 상단에서의 깊이 비율 u) |
| 7 | bow_w | 0.12–0.30 | 보잉 폭 (u 단위 가우시안 σ) |
| 8,9,10 | a2,a3,a4 | −2.5–2.5 | 자유형 잔차: Legendre P2..P4(2u−1) 계수 (nm) |
| 11 | mask_dcd | −6–8 | 마스크 홀 직경 − cd_top (마스크 홀은 수직) |
| 12 | ell | 0.88–1.12 | Dy/Dx (모든 z 공통) |

산화막 직경 프로파일 (u = (t_ox − z)/t_ox ∈ [0,1]):
`Dx(u) = cd_top + (cd_bot − cd_top)·u + bow_amp·exp(−((u−bow_pos)/bow_w)²/2) + Σ_j a_j·P_j(2u−1)`, `clip(8, PX−12)`.
리세스(−d_rec<z<0) 직경 = Dx(u=1). 마스크 홀 직경 = cd_top + mask_dcd (clip 동일).

**고전 OCD 모델(비교 기준)**: bow_amp = a2 = a3 = a4 = 0 으로 고정한 사다리꼴 모델 (파라미터 0,1,2,3,4,11,12).
→ 실제 구조가 보잉/자유형 잔차를 가지면 모델 오차(bias)가 생김을 보여주는 것이 데모의 핵심 비교 중 하나.

---

## 2. Voxel 격자 (`ocdvox/voxel.py`, 담당: voxel 전문가)

| 항목 | 값 |
|---|---|
| 측면 | `NX = NY = 32` (3.75 nm) — 인덱스 `[iy, ix]`, voxel 중심 x = (ix+0.5)·PX/NX |
| 수직 | `NZ = 40`, `DZ = 5 nm`, z ∈ [−10, 190]; **k = 0 이 최상단 슬라이스** [190,185], k = 39 가 [−5,−10] |
| 위/아래 | z > 190: air 상부매질, z < −10: Si 기판 |
| 저장 | `frac: float32 (NZ, NY, NX, 4)` 물질 부피분율, 합 = 1 (측면: 타원–voxel 정확 면적, 수직: 0.5 nm 구간 + 계면 정확 분할) |

**v1.1 결정 (매니저, voxel 전문가 제안 수용)**
- `extract_profile` 기본 `edge_model="radial"`(부분 점유 voxel 위치 보정). 계면 슬라이스 값은 슬라이스 평균 직경, 상단 슬라이스는 코너 air ≥ 0.5면 NaN, D_eq는 슬라이스 평균 면적 기준.
- **모든 profile 평가(ML·OCD·검증)는 `extract_profile(frac_pred)` vs `extract_profile(frac_true)`로 비교**한다 (`diameter_profile`과 직접 비교 금지 — 정의 차이 최대 ~0.6 nm).
- 예측 frac에서 profile을 뽑기 전 대칭화 + 작은 air 분율 잘라내기(노이즈 air가 2차 모멘트를 부풀림) 권장.

필수 API:
```python
MATERIALS, PX, PY, NX, NY, NZ, DZ, Z_TOP, Z_BOT, PARAM_NAMES, PARAM_LO, PARAM_HI, CLASSIC_FREE  # 상수
z_edges() -> (NZ+1,) 내림차순; z_centers() -> (NZ,)
sample_params(rng, n=None) -> (13,) 또는 (n,13)   # 균일 샘플 (+ 물리 제약 보정)
diameter_profile(params, z) -> (Dx, Dy)            # 해석적 정답 프로파일 (산화막+마스크+리세스, 홀 없는 z는 NaN)
voxelize(params) -> frac (NZ,NY,NX,4) float32
extract_profile(frac) -> dict(z=(NZ,), Dx=(NZ,), Dy=(NZ,), D_eq=(NZ,), t_mask, t_ox, d_rec, top_z)
    # 슬라이스별 air(홀) 2차 모멘트로 Dx=4·sqrt(<x²>), Dy=4·sqrt(<y²>) (타원에 정확); 홀이 없거나 전체가 air인 슬라이스는 NaN
    # 막 두께는 홀 바깥(코너) 컬럼의 물질 분율 적분
iou(frac_a, frac_b) -> dict 물질별 soft IoU
cross_section(frac, axis="x", index=None) -> (NZ, N) 물질 라벨 맵(argmax) 및 분율 — 대시보드용
```

---

## 3. 광학 (`ocdvox/materials.py`, `ocdvox/rcwa.py`, `ocdvox/tmm.py`, 담당: 광학 전문가)

- 시간 관례 `exp(−iωt)`, 굴절률 `N = n + ik (k ≥ 0)`, `ε = N²`.
- Fresnel 관례(Fujiwara): `r_s = (n_i cosθ_i − n_t cosθ_t)/(n_i cosθ_i + n_t cosθ_t)`, `r_p = (n_t cosθ_i − n_i cosθ_t)/(n_t cosθ_i + n_i cosθ_t)` → 수직입사에서 r_p = −r_s, Brewster 각 아래에서 Δ ≈ 180°.
- 수직입사(θ=0, φ=0)에서 **p ≡ x 편광, s ≡ y 편광**.

```python
# materials.py
eps(name, wl_nm) -> complex ndarray          # "air","Si","SiO2","Si3N4" 분산 모델 (Si는 문헌 표 보간)
eps_table(wl_nm, names=MATERIALS) -> (W, n_mat) complex

# rcwa.py  — 2D 주기 RCWA, S-행렬, 파장 축 배치(batched) 고유값
reflect_zero_order(wl_nm, frac_layers, thick_nm, eps_mat, eps_sup, eps_sub,
                   px, py, theta_deg, phi_deg, harmonics=(2,2)) -> (W,2,2) complex
    # frac_layers (L,ny,nx,n_mat) 위→아래, thick_nm (L,), eps_mat (W,n_mat)
    # 반환 Jones 반사행렬 [[r_ss, r_sp],[r_ps, r_pp]] (0차, 위 Fresnel 관례)
    # 균일층 빠른 경로, 연속 동일층 병합, 모든 air 최상단층 생략 가능
reflect_orders(...) (선택) -> 전체 회절차수 반사/투과 효율 (에너지 보존 검증용)

# tmm.py — 박막 전달행렬 (검증 기준)
tmm_r(wl_nm, n_layers (W,L), d_nm (L,), n_sup (W,), n_sub (W,), theta_deg) -> (r_s, r_p) complex (W,)
```
**v1.2 결정 (매니저, 광학 전문가 제안 수용)**: RCWA 기본 Fourier 인수분해 = **정규벡터법 `factorization="nv"`** (Laurent는 이 고대비 홀 구조에서 (5,5)까지도 미수렴, NV (2,2)는 λ≥400 nm에서 노이즈 수준 오차). DB·"측정"·폐루프 모두 동일 설정 (DB: nv (2,2), 수렴성 참고: nv (3,3)). Δ는 exp(−iωt) 관례라 흡수 기판에서 Δ>180° (장비 관례 exp(+iωt)와 비교 시 S → −S).

성능 목표: 위 데모 구조 1개, W=49, 두 입사조건 합계 **≤ ~1.5 s / 샘플 (단일 스레드)**. 기본 harmonics=(2,2); 수렴성(2,2)→(4,4) 표를 보고서에 남김.

---

### v1.3 결정 — 검증 Round 1 결함 반영 (DB 재생성 전 필수)
- **F1 (rcwa.py, 광학)**: NV 정규벡터장은 파라미터에 대해 **연속**이어야 한다(임계값 분기 금지). 수용 기준: cd_top을 0.02 nm씩 변화시킨 1차차분 max/median 비 ≤ 1.5, FD Jacobian h vs h/2 차이 ≤ 0.5 %, 32↔64 격자 동일 계단구조 차이 축소. NV의 수렴 이점(Laurent 대비)은 유지.
- **F2 (z 방향 계면 혼합, voxel 담당 신규 함수)**: 5 nm 슬라이스 안의 막 계면을 선형·등방 ε 혼합으로 처리하면 p-편광에서 수십 σ 오차. → `voxel.optical_layers(frac) -> (frac_layers (L,NY,NX,4), thick_nm (L,))` 를 도입, **voxel만으로 정의되는 2상(two-phase) 컬럼 모델**로 슬라이스를 하위층으로 분할:
  - 슬라이스마다 기준 컬럼 2개: 막 컬럼(코너 2×2 평균, 물리 순서 위→아래 air→Si3N4→SiO2→Si)과 홀 컬럼(중앙 2×2 평균, 순서 air→…→Si). 두 컬럼의 누적 분율 경계의 합집합으로 하위층 경계를 정함.
  - voxel별 홀 비율 h(v) = clip((f_air(v) − c_air^film)/(c_air^hole − c_air^film), 0, 1) (분모≈0이면 h=0).
  - 하위층 j에서 voxel 조성 = h·(홀 컬럼의 j층 물질) + (1−h)·(막 컬럼의 j층 물질).
  - 무패턴 막·직선 홀·리세스 바닥에서 정확, 마스크/산화막 홀 직경 변화 슬라이스만 근사. 연속 동일층 병합.
  - spectra.simulate_spectrum은 반드시 이 함수를 거쳐 RCWA를 호출한다 (DB·측정·폐루프·고전 라이브러리 공통).
  - **v1.4 (매니저)**: 기본 모드 `OPTICAL_LAYERS_MODE = "material"` — 막 물질별 홀 비율(h_SiN, h_SiO2 …)을 써서 마스크/산화막 직경 계단 슬라이스까지 정확(정확 분할 기준 대비 0σ, 부피 보존 1e-8). "spec"(공기 기반 단일 h)은 최악 24σ라 기각.
- **F3 (voxel.py)**: voxelize 입력 검증 (d_rec ≥ 0, t_mask, t_ox > 0, 스택 상단 ≤ Z_TOP, 위반 시 ValueError).
- recipe.NOMINAL은 슬라이스 경계에서 벗어난 값으로 이동.

## 4. 측정 스펙트럼·DB·레서피 (`ocdvox/spectra.py`, `ocdvox/database.py`, `ocdvox/recipe.py`, 담당: OCD 전문가)

- `WAVELENGTHS = np.linspace(250, 850, 49)` nm
- `CHANNELS = ("Rxx_0", "Ryy_0", "N_65", "C_65", "S_65")` → 스펙트럼 배열 `(5, W)`
  - Rxx_0 = |r_pp|², Ryy_0 = |r_ss|² (θ=0, φ=0)
  - θ = 65°, φ = 0: ρ = r_pp/r_ss = tanΨ·e^{iΔ}; N = cos2Ψ, C = sin2Ψ·cosΔ, S = sin2Ψ·sinΔ
```python
simulate_spectrum(frac, harmonics=(2,2)) -> (5, W) float64
simulate_params(params) -> (5, W)              # voxelize + simulate
add_noise(spec, rng, level=1.0) -> spec        # 장비 노이즈 모델 (문서화: R 상대 0.2%+0.0005, NCS 0.002 등)
# database.py
generate(n, seed, workers, out="data/db.npz")  # multiprocessing, OMP/MKL threads=1
    # db.npz: spectra (N,5,W) f32, params (N,13) f32, wavelengths, param_names, split (N,) int8 {0 train,1 val,2 test}
    # data/voxels.npy: uint8 (N,NZ,NY,NX,4)  (frac·255 반올림, memmap 가능)
# recipe.py
jacobian(params, step) / sensitivity_report(...)  -> 노이즈 정규화 감도, 상관행렬, CRB 정밀도
ClassicLibrary: 사다리꼴 모델 라이브러리 검색 + LM 회귀 (고전 OCD 기준선)
refine(meas_spec, init_params, free_idx) -> LM 회귀 (RCWA in the loop)
```

---

## 5. ML (`ocdvox/ml.py`, `scripts/train.py`, 담당: ML 전문가)

입력: 스펙트럼 (5, W) (채널별 표준화). 출력: **물질별 voxel 분율 (NZ,NY,NX,4)** → `extract_profile`로 CD(z).
- 제안 구조: 스펙트럼 인코더(1D CNN/MLP) → 잠재 z → voxel 디코더(물질 logits, softmax). 보조: voxel 오토인코더, 정방향 대리모델 F(z)→스펙트럼, 파라미터 회귀 헤드(기준선).
- 물리 사실(반드시 반영): ① 0차 반사는 측면 평행이동에 불변 → 위치는 정규화(중앙) 기준으로만 식별 가능. ② 구조는 x·y 거울 대칭 → 사분면 예측+미러 가능. ③ 서브파장 구조라 슬라이스별 저차 Fourier 성분만 관측됨 → 미세 voxel 디테일은 비식별, 신뢰도/불확도를 함께 출력(앙상블 또는 MC-dropout).
- 추론 시 잠재공간 보정: `z* = argmin ||F(z) − S_meas||²_W + λ||z − z0||²` → 디코딩 → RCWA로 폐루프(closure) 검증.
```python
load_db(...), train_all(db="data/db.npz", vox="data/voxels.npy", out="models/") 
predict(spectra (B,5,W)) -> dict(frac (B,NZ,NY,NX,4), frac_std, params_hat)
```

---

## 6. 산출물·대시보드

- `scripts/01_generate_db.py`, `02_train.py`, `03_evaluate.py` → `results/*.json` (대시보드용, 작은 크기)
- `dashboard/index.html` — 방법 설명 + 예제(실제 결과 데이터 인라인), Artifact로 게시
- `reports/` — 각 전문가·검증 보고서 (markdown)

## 7. 파일 소유권 (동시 수정 금지)
| 파일 | 소유자 |
|---|---|
| ocdvox/voxel.py | ocd-voxel-expert |
| ocdvox/materials.py, rcwa.py, tmm.py | ocd-optics-expert |
| ocdvox/spectra.py, database.py, recipe.py, scripts/01_*, 03_* | ocd-metrology-expert |
| ocdvox/ml.py, scripts/02_* | ocd-ml-expert |
| tests/, reports/verification_*.md | ocd-physics-verifier (코드 수정 금지, 보고만) |
| dashboard/ | ocd-dashboard-expert |
| SPEC.md, README.md, ocdvox/__init__.py | ocd-manager |

### v1.5 결정 (매니저, 2026-12-14) — 비교 실험 반영
- 비교 실험 A(고전 결과 출발, ML 없음, 13-파라미터 RCWA LM)와 B(ML 출발, 넓은 범위 prior) 추가: `04_hybrid.py --init classic|ml --prior range`.
- 결과: 정확도 향상의 대부분은 형상 모델 확장(사다리꼴 7 → 자유형 13). ML 출발점 효과는 미확정, ML prior는 약간 손해.
- 권장 설정을 ML prior → **넓은 범위 prior**로 변경. 대시보드 "최종 레서피" 표기 제거, ⓪-2 "고전 OCD와 무엇이 같고 다른가" 섹션 추가.

---

# v2.0 — 로직 GAA 게이트 형상 확장 (매니저, 2026-12-14)

목표: 같은 방법(3D voxel → RCWA 스펙트럼 DB → 스펙트럼에서 물질별 voxel 복원 → profile 추출 → RCWA 회귀)을
**로직 GAA 나노시트 트랜지스터의 게이트 형상**에 적용하고, 고전 OCD(단순 형상 모델)와 비교 평가한다.
컨택 홀 코드·데이터·결과는 그대로 두고, GAA는 별도 모듈·폴더로 만든다.

## G1. 고정 틀 (변경 시 매니저 승인)
- 단위 셀: 2D 주기. **x = 게이트 피치(CPP) 방향**(게이트 라인은 y로 뻗음), **y = 시트(핀) 피치 방향**. 셀 중앙 정규화, x·y 거울 대칭 유지.
- voxel: `frac[k, iy, ix, m]`, k=0 최상단, 물질 분율 합=1. NX, NY ≤ 32(짝수), NZ ≤ 48. 물질 수(air 포함) ≤ 7.
- 광학 채널·파장·노이즈 모델은 컨택 홀과 동일 (`spectra.WAVELENGTHS`, `CHANNELS`, `add_noise`). 수직입사 p≡x(게이트 피치 방향), s≡y.
- 계산 예산: RCWA 1 샘플(두 입사조건, W=49) ≤ ~3 s 단일 스레드, DB 4000개를 8코어로 ≤ ~40분.
- 평가는 항상 `extract_profile(frac_pred)` vs `extract_profile(frac_true)` (voxel→profile 같은 함수로 비교).

## G2. 파일 소유권 (GAA)
| 파일 | 소유자 |
|---|---|
| ocdvox/gaa_geometry.py, reports/logic_expert.md | ocd-logic-expert |
| ocdvox/gaa_voxel.py, reports/gaa_voxel_expert.md | ocd-voxel-expert |
| ocdvox/materials.py (물질 추가), ocdvox/rcwa.py, reports/gaa_optics_expert.md | ocd-optics-expert |
| ocdvox/gaa_spectra.py, gaa_database.py, gaa_recipe.py, scripts/gaa_01_*, gaa_03_*, gaa_04_*, reports/gaa_metrology_expert.md | ocd-metrology-expert |
| ocdvox/gaa_ml.py, scripts/gaa_02_*, reports/gaa_ml_expert.md | ocd-ml-expert |
| tests/test_gaa_*.py, reports/verification_gaa_*.md | ocd-physics-verifier |
| dashboard/ | ocd-dashboard-expert |
| SPEC.md, README.md, scripts/progress.py, progress/ | ocd-manager |
- 데이터·모델·결과 폴더: `data/gaa/`, `models/gaa/`, `results/gaa/`.
- 기존 모듈(voxel.py, spectra.py, ml.py, recipe.py)은 **수정하지 않고 가져다 쓴다**. 일반화가 필요하면 소유자에게 요청.

## G3. v2.1 결정 — GAA 구조 확정 (매니저, 로직 전문가 설계 승인)
상세: `reports/logic_expert.md`, 코드 기준: `ocdvox/gaa_geometry.py` (상수·파라미터·해석적 profile·지표의 **유일한 출처**, 다른 모듈은 import해서 쓴다).
- 공정 단계: **채널 릴리스 직후(RMG 직전)** — 게이트 트렌치와 시트 사이 캐비티가 air. 금속 없음.
- 물질 `("air","Si","SiO2","Si3N4","SiGe")` 인덱스 0..4. SiGe = Ge 30 % (릴리스 잔류물).
- 셀 PX=48 (CPP, x) · PY=64 (y). 격자 NX=NY=32 (1.5/2.0 nm), NZ=48, DZ=2.5, Z_TOP=100, Z_BOT=−20. z=0 = 서브핀 상면. 3시트.
- 파라미터 15개 (`PARAM_NAMES`), 고전 모델 `CLASSIC_FREE` 11개 (foot=isp_tilt=isp_crv=0 고정 → 사다리꼴 트렌치 + 모든 gap Lg 동일).
- profile 키 `PROFILE_KEYS` + a_u, 지표 `logic_metrics(prof)` / 정답 `true_metrics(params)` / 요약 `KEY_METRICS`.

### API 계약
```python
# ocdvox/gaa_voxel.py (voxel 전문가)
voxelize(params) -> frac (NZ,NY,NX,5) float32     # slice_rects 정확 측면 분율 + layer_breakpoints 정확 z 분할, x·y 거울 대칭 비트 정확
voxelize_batch(P) -> (n,NZ,NY,NX,5)
extract_profile(frac) -> dict(z, a_u, lg_c, isp_c, w_c, res_c, lt_e, sp_e, si_c)   # 보고서 4절 레시피 그대로
optical_layers(frac) -> (frac_layers (L,NY,NX,5), thick_nm (L,))   # GAA용 voxel→광학 하위층 (아래 G4)
exact_layers(params) -> (frac_layers, thick_nm)    # 파라미터에서 직접 만든 정확 분할 (검증 기준)
# ocdvox/gaa_spectra.py (OCD 전문가) — spectra.py의 채널·노이즈 재사용
HARMONICS (광학 전문가 수렴표로 확정), simulate_spectrum(frac) -> (5,W), simulate_params(params) -> (5,W)
# ocdvox/gaa_database.py: generate(n, seed, workers, out="data/gaa/db.npz") ; voxels → data/gaa/voxels.npy uint8 (N,48,32,32,5)
# ocdvox/gaa_recipe.py: jacobian/sensitivity(CRB), ClassicLibrary(CLASSIC_FREE) + LM, refine(meas, init, free_idx, prior)
# ocdvox/gaa_ml.py: train_all(db, vox, out="models/gaa/"), GAAModel.load(...).predict(spectra) -> dict(frac, frac_std, params_hat)
```
### G4. voxel → 광학층 (중요)
시트(5–7 nm)·gap 계면은 2.5 nm 슬라이스 경계와 맞지 않는다. 슬라이스 안 계면을 등방 혼합하면 p-편광 오차가 크다(컨택 홀 v1.3 F2: 42σ).
voxel 전문가는 **voxel만으로 정의되는** GAA용 하위층 분할을 만들고, `exact_layers(params)` 기준 대비 스펙트럼 차이를 노이즈 σ로 보고한다 (수용: 최악 ≤ 1σ, 중앙값 ≪ 1σ). DB·측정·ML 폐루프·회귀 모두 `optical_layers(voxelize(p))` 경로를 쓴다.

## G5. v2.2 결정 — RCWA 설정 (매니저, 광학 전문가 수렴표 반영)
- DB·"측정"·고전 라이브러리·회귀 모두 **NV, harmonics (3,2), `symmetry=True`** (x·y 거울대칭 축소, 대칭 끔 대비 J ≤ 2e-14). 1 샘플 CPU 1.3–2.2 s.
- 절대 수렴: (7,7) 기준 nominal (3,2) 오차 λ≥400 ≈ 28σ, 전체 ≈ 117σ — 이 고대비 48×64 nm 셀은 32×32 격자 상한에서도 1σ 수렴이 안 된다. 감도 방향은 보존(cos ≥ 0.986).
  → 합성 연구(DB와 측정이 같은 모델) 내부 일관성에는 영향 없음. **실측 적용 시 수십 σ 모델 편향 = 한계로 명시.** 수렴 참조: (5,4)+대칭.
- 새 물질(materials.py): SiGe(Ge30, Jellison 보간), polySi, aSi, TiN, W, HfO2 — GAA 구조는 SiGe만 사용.

## G6. v2.3 결정 — 관리 한계·지표 체계 (매니저, 로직 전문가 11절 승인)
- 관리 한계는 **L0(원래)와 L1(정의 보정)을 모두 보고**. L1 변경은 정의가 어긋난 3개만: swa 0.5→1.0°, foot5 0.6→1.0 nm(+푸팅 유무 판정), Lg_spread 1.0→1.4 nm(차이량 √2). 시트별 Lg_gap 1.0 nm, tisp 0.6 nm는 소자 기준이라 유지.
- 지표 추가: Lg_gap_mean, tisp_mean, dLg_tb(=Lg_gap1−Lg_gap3). 지표 세트: A1(prior 없이 관측) t_sh2, t_gap2, W_sh2, t_spc, h_tr, cd_side, res_w / A2(범위 prior 필요) Lg_gap_mean, Lg_top5, cd_mid, tisp_mean / B(약관측) Lg_gap1–3, dLg_tb, Lg_spread, tisp_gap, swa, foot5.
- gaa_geometry.py 반영(METRIC 추가, CONTROL_LIMITS_L0/L1, KEY_METRICS, WEAK_METRICS)은 DB 생성 완료 후 로직 전문가가 적용.
- 추가 분석(평가 단계, Jacobian만): 측정 구성 확장 CRB — (a) 65° SE φ=90°, (b) 수직입사 위상(σ_φ 1/3/10 mrad).

## G7. v2.4 결정 — 15-파라미터 RCWA 회귀 출발점 비교 (매니저, 2026-12-16)
`scripts/gaa_04_refine.py --max-nfev 4` (range prior, 고전 부분집합 24행, 같은 노이즈 측정) → `results/gaa/refine.json`.
A/B 짝 bootstrap(B=4000, 기준 A) → `results/gaa/refine_compare_AB.json`.
- χ² 중앙값: A(고전→15) 1.02, B(ML→15) 0.97, 정답 1.01 — **둘 다 노이즈 바닥까지 맞춤**. 출발 χ²: 고전 1.61, ML 투영 11.6.
- L0 통과(31 지표): 고전 11파라미터 6 → A 11 → **B 16** (A1 7/7, A2 3/4, B 0/10). B군(약관측)은 모든 방법이 0/10.
- B−A 3σ 차이가 95 % CI로 0을 넘지 않는(=B가 유의하게 나은) 지표: Lg_top5, cd_mid, tisp_mean, W_sh2, cd_side, Lg_gap3, Lg_spread, swa, foot5.
  유의하지 않음: Lg_gap_mean(−0.60, CI [−1.37, +0.07]), t_sh2, t_gap2, t_spc, h_tr, res_w, Lg_gap1·2, dLg_tb, tisp_gap1–3.
  **경계(시드 의존, 검증 G2E3w)**: Lg_gap3(유의로 분류, bootstrap 시드 200회 중 84 %만 유의), Lg_gap2(비유의로 분류, 35 %에서 유의). 나머지 17개는 시드와 무관.
  재현: `scripts/gaa_05_compare_ab.py`. refine.json의 params는 4유효숫자로 저장되어 3σ가 key_tables와 ≤ 1.9 % 다르다(G2E3p, 판정 불변, 수용).
- **해석(컨택 홀과 다름)**: 컨택 홀에서는 A≈B(n.s.)였고 이득은 형상 모델 확장에서 나왔다. GAA에서도 형상 모델 확장(고전 11 → A)이
  가장 큰 몫이지만, 두 출발점 모두 χ²≈1인데 지표가 다르다 → 스펙트럼이 구별하지 못하는(약관측) 방향에서 **최종값이 출발점에 남는다**.
  ML 출발의 추가 이득은 "더 맞는 물리"가 아니라 **학습 분포(=생성기 분포)에서 온 사전정보**다. 테스트가 같은 생성기 분포라 이 이득은
  낙관적 상한이며, 실제 공정 분포가 학습 분포와 다르면 줄어들 수 있다. 21개 지표(A1 7·A2 4·B 10) 동시 비교라 개별 p는 다중비교 보정 전 값.
- 한계: n=24, LM 4회 제한(A·B 모두 χ²가 이미 정답 수준이라 반복을 늘려도 관측 방향 외에는 바뀌지 않을 것으로 보지만 미확인).

## G8. v2.5 결정 — 측정 구성 확장 CRB (매니저, 2026-12-16)
`gaa_03_evaluate.py --crb-configs` → `results/gaa/crb_configs.json` (NOMINAL + 무작위 3 구조, 15 자유 파라미터, Jacobian만, 3.0분).
초점 지표 12개의 CRB 3σ 중앙값이 관리 한계 이하인 개수 (prior 없음 / 범위 prior, L1 기준):
| 구성 | prior 없음 | 범위 prior | 대표값 (prior 없음) Lg_gap_mean · Lg_gap2 · Lg_top5 · cd_mid |
|---|---|---|---|
| base (현행 5채널: 수직입사 + 65° φ=0) | 1/12 | 6/12 | 1.13 · 3.52 · 5.04 · 1.78 |
| a: + 65° φ=90° N/C/S | 2/12 | 8/12 | 0.56 · 2.66 · 1.89 · 0.86 |
| b: + 수직입사 위상 σφ 1 / 3 / 10 mrad | 4 / 2 / 2 | 9 / 7 / 7 | (1 mrad) 0.42 · 1.49 · 2.24 · 0.81 |
| **c: a + b (1 mrad)** | **7/12** | **10/12** | 0.29 · 1.19 · 1.47 · 0.56 |
- 결론: 현행 구성으로는 Lg 계열·Lg_top5·cd_mid가 **원리적으로**(CRB 하한부터) 한계를 넘는다. φ=90° 방위 추가가 가장 값싼 개선(Lg_gap_mean 1.13→0.56),
  위상은 σφ ≤ ~1 mrad일 때만 의미가 크고 3 mrad 이상이면 φ=90°만큼도 못 준다. 둘을 합쳐도 swa·foot5·Lg_top5·Lg_gap2·Lg_spread는 한계 밖(구조 최악 기준 3/12).
- CRB는 노이즈만의 하한(실제 추정기는 지금 2–3배), 구조 4개 중앙값이라 경향 판단용. 위상 노이즈는 백색 + 채널별 오프셋·1/λ 방해모수(비사전) 가정.

---

# v3.0 — DRAM BCAT 셀 어레이 확장 + 구조 공통 알고리즘 선별 (매니저, 2026-12-16)

목표: 같은 방법(3D voxel → RCWA 스펙트럼 DB → 스펙트럼에서 물질별 voxel 복원 → profile 추출 → RCWA 회귀)을
**DRAM BCAT(매립 채널 어레이 트랜지스터) 셀 어레이**에 적용해 평가하고, GAA·DRAM 두 구조에서 **정답과의 정합성이 가장 높은 알고리즘**을 선별해
구조 공통 Python 레서피(`ocdvox/voxel_ocd_recipe.py`)로 작성한다. 컨택 홀·GAA 코드·데이터·결과는 그대로 둔다.

## D1. 고정 틀 (변경 시 매니저 승인)
- 단위 셀: 2D 직사각 주기, 셀 중앙 정규화, **x·y 거울 대칭 유지**(RCWA `symmetry=True` 사용). x = WL 피치 방향(WL 트렌치는 y로 뻗음), y = WL을 따라가는 방향(AA/STI 교번).
  실제 6F²의 기울어진 AA는 대칭을 깬다 → 대칭 근사 배치를 쓰고 그 차이를 한계로 명시.
- voxel: `frac[k, iy, ix, m]`, k=0 최상단, 물질 분율 합=1. NX, NY ≤ 32(짝수), NZ ≤ 64. 물질 수(air 포함) ≤ 7.
- 광학 채널·파장·노이즈 모델은 컨택 홀·GAA와 동일 (`spectra.WAVELENGTHS`, `CHANNELS`, `add_noise`). 수직입사 p≡x, s≡y.
- 계산 예산: RCWA 1 샘플(두 입사조건, W=49) ≤ ~3 s 단일 스레드, DB 4000개를 8코어로 ≤ ~45분.
- 평가는 항상 `extract_profile(frac_pred)` vs `extract_profile(frac_true)` 및 `true_metrics(params)` 기준 (GAA와 같은 체계: A1/A2/B 관측성 군, L0 관리 한계 통과 수, 3σ, 짝 bootstrap).

## D2. 파일 소유권 (DRAM)
| 파일 | 소유자 |
|---|---|
| ocdvox/dram_geometry.py, reports/dram_expert.md | ocd-dram-expert |
| ocdvox/dram_voxel.py, scripts/check_dram_voxel.py, reports/dram_voxel_expert.md | ocd-voxel-expert |
| ocdvox/materials.py (필요 시 물질 추가), ocdvox/rcwa.py, scripts/check_dram_optics.py, reports/dram_optics_expert.md | ocd-optics-expert |
| ocdvox/dram_spectra.py, dram_database.py, dram_recipe.py, scripts/dram_01_*, dram_03_*, dram_04_*, dram_05_*, reports/dram_metrology_expert.md | ocd-metrology-expert |
| **ocdvox/voxel_ocd_recipe.py, scripts/select_algorithm.py, results/algorithm_selection.json** | ocd-metrology-expert (ML 전문가 협의) |
| ocdvox/dram_ml.py, scripts/dram_02_*, reports/dram_ml_expert.md | ocd-ml-expert |
| tests/test_dram_*.py, tests/test_recipe_*.py, reports/verification_dram_*.md | ocd-physics-verifier |
| dashboard/dram/, dashboard/dram_dashboard.html | ocd-dashboard-expert |
| SPEC.md, README.md, scripts/progress.py, progress/ | ocd-manager |
- 데이터·모델·결과 폴더: `data/dram/`, `models/dram/`, `results/dram/`.
- 기존 모듈은 **수정하지 않고 import해서 재사용**. 일반화가 꼭 필요하면 소유자에게 요청(하위 호환 유지, 기존 테스트 통과 필수).

## D3. v3.1 결정 — DRAM 구조·RCWA 설정 (매니저, 2026-12-17)
- 구조(DRAM 전문가, `reports/dram_expert.md`): **WL 트렌치 식각 직후**(금속 없음), 셀 PX=40(WL 피치, x)×PY=32(AA 선 간격, y), NX=NY=32, NZ=50, DZ=5, z∈[−200,50], 물질 air/Si/SiO2/Si3N4.
  파라미터 13(`CLASSIC_FREE` 9: bow=rnd=dcd_sti=0 사다리꼴), 지표 18, L0 관리 한계(추정 근거). 6F² 기울어진 AA는 x 방향 연속 선으로 대칭 근사(한계).
- voxel→광학층(`dram_voxel.optical_layers`): 정확 분할 대비 44 구조 중앙 0.54σ, 최악 1.40σ(1/44, AA 바닥 모서리) → **WARN 수용**(DB·측정·회귀가 같은 경로라 내부 일관성 영향 없음). ML 예측 voxel은 `ref_eps=0.04`.
- RCWA: **`factorization="nv2"`, harmonics (2,2), symmetry=True** (1 샘플 ≈ 1.5 s). 기존 NV는 거울선 위 법선장 0 결함으로 깊은 트렌치에서 감도 방향 cos 0.84–0.91((3,2)도 0.85–0.96) → nv2 (2,2) 0.92–0.99(nv (6,6) 기준).
  절대 수렴 편향 94–125σ(λ≥400)는 실측 적용 한계로 명시. nv2는 opt-in, 컨택 홀·GAA 기본 nv는 비트 단위 불변(106 tests pass). DB 생성 전 물리 검증 에이전트가 nv2 독립 확인.

## D4. v3.2 결정 — H_fin 인증형 레서피 + SDF-Voxel (매니저, 2026-12-19)
배경: co-verify 레드팀 리뷰(co-verify/claude_review.json) 후 사용자 요청 — "BCAT 핀 높이 H_fin을 OCD 스펙트럼에서 반드시 얻는 방법". 기존 상태: 국소 CRB 3σ(h_fin) 기본 0.32–0.78 nm, φ=90° 추가 0.15–0.37 nm(results/dram/crb_configs.json)인데 ML 단독 3σ 3.88 nm, 고전 9-파라미터 4.3 nm, 13-파라미터 RCWA 회귀는 1/72만 완료. → 정보는 있으나 풀이·검증이 없다.
- **방법(인증형 H_fin 레서피)**: ① 측정 구성 선택(CRB) ② SDF-Voxel 순방향(면적 가중 래스터화, H_fin = 레벨셋 깊이 차 D_sti − D_act) ③ 다중 출발(ML 투영 + 고전 라이브러리) 13-파라미터 RCWA LM(범위 prior) ④ 인증서: χ²_red 게이트, H_fin profile likelihood(단봉·Δχ² 구간), posterior/prior 분산비(데이터 지배), 출발점 간 일치 — 하나라도 실패하면 값 대신 "인증 불가 + 구간"을 낸다.
- 측정 구성: `base`(기존 5채널) vs `ext`(base + 65° φ=90° N/C/S). 위상 채널은 선택(비표준 장비)으로 CRB만 보고.
- 파일 소유권: `ocdvox/dram_sdf.py`, `scripts/check_dram_sdf.py`, `reports/dram_sdf_voxel.md` → ocd-voxel-expert / `ocdvox/hfin_recipe.py`, `scripts/hfin_01_solve.py`, `reports/hfin_metrology.md`, `results/dram/hfin/` → ocd-metrology-expert / `tests/test_hfin_*.py`, `reports/verification_hfin.md` → ocd-physics-verifier / co-verify 페이지 추가(`co-verify/report_template.html`, `build_report.py`) → ocd-dashboard-expert. 기존 모듈은 import만(수정 금지).
- **D4.1 (2026-12-19, 검증 반영)**:
  - ⑤ 정밀화 재시도(`scripts/hfin_02_polish.py`): 거부된 full13 파이프라인을 재적합하고 재인증한다. 이 단계를 레서피의 정식 단계로 편입한다. 인증률은 1차와 최종을 함께 보고한다(M3 5/10 → 10/10, M2 8/10 → 9/10).
  - 표시 데이터: `scripts/hfin_03_page_data.py` → `results/dram/hfin/final_cases.json`. 재시도 9건에 대해 이 파일이 `cases/*.json`을 대체한다.
  - 검증 결과(`reports/verification_hfin.md`)
    - 모델 내 헤드라인은 전부 재현됐다.
    - 모델 밖 반례가 하나 있다: AOI가 +0.04° 어긋나면 ext가 틀린 값을 인증한다. P(인증 ∧ 오답)은 0.16이다.
    - 이 반례 때문에 "반드시"의 범위를 "AOI·광학상수·RCWA 수렴이 정확할 때"로 한정한다.
  - 후속 조치(ocd-metrology-expert)
    - AOI를 방해모수로 둔 M4(ext + AOI prior)를 만들고, 결과는 `results/dram/hfin/aoi.json`과 `aoi_cases/`에 둔다.
    - χ² 게이트에서 실패하면 구간을 무효(`interval_valid: false`)로 표시한다.
    - 단일 출발로 수렴한 경우 플래그를 단다.
- **D4.2 (2026-12-19) 레서피 v2 — 최종 권고**
  - 구성: `full13a`
    - ext + AOI 방해모수(13+1 파라미터). AOI prior는 N(65°, 0.05°)로, 실제 보정 정확도보다 좁게 잡지 않는다.
    - 인증서 ⑤: |AOI−65°| ≤ 0.15°.
    - min_starts = 2.
    - 정밀화 단계를 `pipeline()`에 내장한다.
  - φ별 AOI 차이가 0.02°를 넘을 수 있으면 `full13a2`(13+2)를 쓴다. 이 모델은 아직 선형 분석만 했다.
  - v1 M3(AOI 고정)는 |ΔAOI| ≤ 0.01°가 필요하다. 생산 라인에서 보장하기 어려우므로 쓰지 않는다.
  - 결과 파일: `scripts/hfin_04_aoi.py` → `results/dram/hfin/aoi.json`, `aoi_cases/`.
- **D4.3 (2026-12-19) 레서피 v2.1 — 최종 권고 갱신**
  - 기본 레서피: `full13a2`(M5)
    - ext 구성에서 φ0와 φ90 AOI를 각각 방해모수로 맞추는 13+2 회귀.
    - 인증서 5기준과 정밀화 단계를 그대로 쓴다.
  - D-V2-1 수정: `geom_ops(model)`.
  - 직접 실행: B1–B4 4건 모두 1차에 인증되고, 3σ 구간이 참값을 포함했다. 다만 노이즈 실현이 1개뿐이다.
  - M4(13+1)는 φ0와 φ90의 AOI 차이가 0.01° 이하로 보장될 때만 쓴다.
  - v1 M3(AOI 고정)는 보장 범위에서 뺀다.
  - 최종 보장 문구는 `reports/hfin_metrology.md` §7.8을 따른다.
- **D4.4 (2026-12-19)**
  - M5를 h 18–40 nm 범위로 넓혀 실증했다. 대상은 E1/E2/E4/E5와 B5/B6이고, 독립 노이즈는 5개다.
  - 결과: 10/10이 1차 인증되었고, 10/10 모두 3σ 구간이 정답을 포함했다. RMSE 0.078, 최대 오차 0.101 nm.
  - 검증자 판정: "검증된 기본값(범위 한정)". 테스트 54개 통과.
  - M4 허용치는 h 28 nm 선형화를 기준으로 한 값이다.
