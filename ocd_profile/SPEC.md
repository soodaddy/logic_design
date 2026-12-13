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
