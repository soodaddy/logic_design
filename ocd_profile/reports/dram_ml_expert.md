# ML 전문가 보고서 — DRAM BCAT WL 트렌치: 스펙트럼 → 물질별 voxel 분율 (`ocdvox/dram_ml.py`, `scripts/dram_02_train.py`)

작성: ocd-ml-expert · 상태: **초안(DB 생성 전)**. 코드 완료, 실제 형상 voxel(스크래치 voxelizer) + **가짜 스펙트럼**으로 종단 스모크만 했다.
실제 RCWA DB(`data/dram/db.npz`, `voxels.npy`)는 아직 없다 → 본 학습·RCWA 폐루프 수치는 없다. 공식 `ocdvox/dram_voxel.py`는 작업 막바지에 생겨 profile·지표 호환만 확인했다(4.1).
이 보고서의 e2e 수치는 코드 경로 확인용이며 물리적 의미가 없다. AE 바닥 수치(4절)는 실제 형상 voxel 기준이라 참고 가치가 있다(스펙트럼과 무관).

---

## 1. 요약

- 출력: `frac (B,50,32,32,4)` (사분면 (50,16,16,4) 예측 → 정확 미러, 합 1), `frac_std`(앙상블 + 보정 aleatoric), 기준선 `params_hat (B,13)`, 잠재 판독 `params_z (B,13)`, 대리모델 잠재 보정(`refine=True`).
- 구조는 GAA 모델(`gaa_ml`)과 같다: voxel 오토인코더(잠재 고정) + 스펙트럼 인코더 앙상블 K=4 + 대리모델 F(z) + 13-파라미터 회귀 기준선, 3단계 시간 예산 학습.
  **코드는 복제하지 않고 `gaa_ml`을 구조 훅으로 일반화해 재사용**했다(6절). `dram_ml.py`는 DRAM 격자·profile·손실·지표만 정의한다(약 350줄; gaa_ml은 일반화 후 1390줄).
- DRAM 특이점 반영: **깊이 적분 손실**(z_top, Si 상면 z0, t_hm, t_pad, d_si, d_sti, h_fin과 트렌치·STI 평균 CD, 핀 평균 폭의 적분형 오차, Huber) — 5 nm 슬라이스 안의 계면 이동을 nm 단위 오차 하나로 본다. 측면은 band 디코더(행 원형 4개 혼합; 참 슬라이스 구조와 정확히 맞는 랭크).
- 하위 호환: 일반화 전후로 `models/gaa/` 로드 후 예측(frac·frac_std·params_hat·params_z·refine·지표)과 무작위 초기화 state_dict(디코더 3종), 소형 학습 실행의 에폭별 손실·최종 지표·보정값이 **비트 단위로 같다**. `tests/test_gaa_physics.py` 49/49 통과(일반화 전 49/49).

## 2. 설계

### 2.1 물리 식별성 반영
| 사실 | 처리 |
|---|---|
| 0차 반사는 측면 평행이동 불변 | DB의 셀 중앙 정규화 위치만 학습·출력 |
| x·y 거울 대칭 (SPEC D1, RCWA `symmetry=True`) | 모서리 사분면 `[iy<16, ix<16]`만 예측. ix=15가 WL 트렌치 중심선(x=PX/2), iy=15가 AA 중심선(y=PY/2), iy=0이 STI 중심 행, ix=0이 x 가장자리 열. `quadrant_to_full`로 정확 미러 (비대칭 0) |
| 서브파장(PX 40, PY 32 nm ≪ λ) → 저차 Fourier만 관측 | 측면 세부(트렌치 벽 위치의 슬라이스별 미세 변동, AA 테이퍼 등)는 비식별 → `frac_std`로 표현. 지표는 모두 적분형(dram_expert 4.1)이라 이 비식별성과 맞는다 |
| 깊이 방향이 핵심(d_si 105–135, h_fin 15–45, d_sti 121–180 nm), NZ=50 | 깊이 적분 손실(2.3), 잠재 고정(생성 파라미터 13개 중 d_si·h_fin이 잠재와 선형 정렬) |
| 깊은 트렌치 바닥은 UV가 Si에 흡수되어 장파장만 닿음 | 바닥 형상(cd_b10, rnd, bow_pos)은 약관측 예상 → 불확도 보정 대상. CRB(OCD 전문가)가 나오면 A1/A2/B 군별로 보고 |

### 2.2 네트워크 (GAA와 같은 계열, DRAM 격자로 인스턴스화)
| 모듈 | 구조 |
|---|---|
| Ev | 슬라이스별 [사분면 MLP 코드 64 + AA 중심행·STI 중심행·트렌치 중심열·**x 가장자리 열**(AA 폭 w_e) 물질 profile + 미분 가능 profile 12값/10] → 슬라이스 48차원 → z축 풀링 없이 50×48 펼쳐 MLP → z (24) |
| D | z → (96,13) → 전치 conv ×2 (52 슬라이스, 앞 50개 사용) + 슬라이스 임베딩 + z 브로드캐스트 → 슬라이스별 MLP(512×3) → **band 헤드**(기본): 슬라이스 = 행 원형 R=4개의 혼합, frac[iy,ix,m] = Σ_r Y[iy,r]·X[r,ix,m] (Y: 행 구성 softmax, X: 원형별 x-profile 물질 softmax). 선택: `raster`(x-띠 S=3 × y-밴드 T=3, 경계 위치가 연속 출력이고 부분 분율이 정확 겹침 길이), `dense`(자유 logits). 4절 실험에서 band가 스텝당 빠르고 같은 에폭에서 바닥 오차가 작아 기본값으로 정했다 |
| zhead | Linear(z→13) 잠재 고정 (`w_zsup`=1) |
| Es×4 | `gaa_ml.EnsembleSpecEncoder` (1D CNN + 원스펙트럼 skip → MLP, grouped conv로 4헤드 한 번에) |
| F | MLP z → 245 (표준화 스펙트럼), 잠재 MAP 보정 z* = argmin ½‖F(z)−S‖²_W + ½λ‖(z−z0)/σ_z‖² |
| P | `ml.SpecEncoder` → 13 sigmoid (파라미터 회귀 기준선) |

참 voxel 슬라이스는 행 유형 2개(AA 행: air|Si, STI 행: air|SiO2) + AA 경계 부분 행, 상부는 하드마스크(air|Si3N4)·패드(air|SiO2) 1유형이다. 계면이 슬라이스 중간에 있으면 위·아래 유형이 섞인다 → R=4 원형이면 정확히 표현된다.

### 2.3 손실 (`DRAMModel.profile_loss` + gaa_ml 공통 손실)
- 분율 soft cross-entropy(물질축).
- **슬라이스 profile 손실** `slice_profile_loss` [nm²]: dram_expert 4.1의 voxel 추출 레시피를 torch로 옮긴 `profile_torch`(분율에 선형, 나눗셈·clip 없음)의 12키 MSE. 분율 키(a_u, si_c, ox_c, sn_e, ox_e, si_e)는 ×DZ로 nm 환산, 폭 키(si_a, ox_a, sn_a, ox_s, w_c, w_e)는 nm. 가중 `w_prof` = 0.3.
- **깊이 적분 손실** `integral_loss` [nm²], 가중 `w_int` = 0.1: `integrals_torch`가 계산하는 10개 적분량의 2·Huber(δ = 2 nm).
  z_top = Z_TOP − DZ·Σa_u, z0 = Z_BOT + DZ·Σsi_e, t_hm = DZ·Σsn_e, t_pad = DZ·Σox_e, d_si = DZ·Σ(si_e − si_c), d_sti = DZ·Σ(si_e − ox_c), h_fin = DZ·Σ(si_c − ox_c) — **`dram_metrics`의 정의와 같다**(스크래치 voxel 8구조에서 차이 0.0).
  추가로 Si 트렌치 평균 CD = DZ·Σ(PX·si_e − si_a)/d_si, STI 트렌치 평균 CD = DZ·Σ(PX·si_e − (ox_s − ox_a))/d_sti, 핀 평균 폭 = DZ·Σ w_c(1 − ox_c)/h_fin.
  의미: 슬라이스 손실은 계면 1 nm 이동을 두 부분 슬라이스의 작은 오차로 보지만, 적분 손실은 이를 d_si 1 nm 오차 하나로 본다 → 깊이 방향 가중. Huber는 미학습 디코더의 z0·d_si 오차(~100 nm)가 기울기 클리핑 아래에서 CE를 덮지 않게 한다(첫 스모크에서 제곱형은 손실 8만으로 AE가 거의 학습되지 않았다).
- 잠재 고정 `w_zsup·‖zhead(z_v) − p̃‖²`, 대리모델 `w_F` = 0.2, 기준선 `w_param` = 1, 잠재 노이즈 0.02 (GAA와 같다).
- 단계 B: 백색화 잠재 MSE, 단계 C: CE + profile(+적분) + 잠재 MSE + aleatoric NLL. 노이즈 증강은 `gaa_ml.SpecNoise`(`spectra._white_sigma`·`noise_basis`, SPEC D1과 같은 노이즈 모델).
- 누수 없음: DB `split`, 정규화·잠재 백색화 = train, 조기종료·보정 = val, test는 최종 평가만(공통 트레이너 코드, GML3 검사 대상과 같은 코드).

### 2.4 평가
- `final_evaluation`(공통): val/test `eval_n`개에 대해 vox_floor, ae_floor, direct, refined, baseline(13 파라미터 → `project_params` → `dram_voxel.voxelize_batch`)을 **두 기준**으로 채점한다: `true_metrics(params)`(0.05 nm 해석 정답, 키 `final.<split>.<mode>`)와 voxel 정답 `dram_metrics(extract_profile(true voxels))`(SPEC D1 주 기준, 키 `final.<split>.vs_voxel.<mode>`).
- **OOD 점검**(`dram_ml.ood_errors`, 학습 스크립트가 `log["ood"]`에 저장): test에서 파라미터 하나라도 범위 양끝 2.5 %(합 5 %) 안에 있는 샘플(edge; 13개 중 하나 이상이므로 1 − 0.95¹³ ≈ 49 %)과 나머지(core)를 나눠 지표 오차를 비교한다. 생성기 분포 사전정보의 이득이 가장자리에서 줄면 ML 이득은 낙관적 상한이다.

## 3. API

```python
from ocdvox import dram_ml
model, log = dram_ml.train_all(db="data/dram/db.npz", vox="data/dram/voxels.npy", out="models/dram/",
                               device="auto", time_budget=1500)          # 그 밖의 DRAMConfig 필드는 **kw
m = dram_ml.DRAMModel.load("models/dram/", device="cpu")
r = m.predict(spectra, refine=False, with_metrics=False)   # spectra (B,5,49) 또는 (5,49), 측정 단위
r["frac"]  (B,50,32,32,4) → dram_voxel.extract_profile 에 바로 사용;  r["frac_std"], r["frac_std_epi"], r["frac_std_ale"]
r["params_hat"] (B,13) 기준선 (제약 위반 가능 → dram_ml.project_params 후 voxelize);  r["params_z"] (B,13) 잠재 판독
r["z"], r["z_refined"] (B,4,24), r["chi2_before"], r["chi2_after"]   # 대리모델 잔차 (RCWA 아님)
dram_ml.metrics_from_quadrants(q) / true_metrics_batch(P) / metric_errors(pred, true) / ood_errors(model, S, P)
dram_ml.profile_torch, integrals_torch, profile_loss, extract_profile_quadrant, project_params, set_voxelizer
```
- 저장: `models/dram/dram_ml.pt`, `dram_ml_stats.json`. 로그: `results/dram/train_log.json`(단계별 에폭 손실·val·모니터 지표, 보정값, 최종 val/test 지표 오차(두 기준)·IoU, OOD).

## 4. 스모크 결과 (가짜 스펙트럼, 스크래치 voxelizer)

데이터: `dram_geometry.sample_params` 2400개(seed 1, split 1908/264/228) → 스크래치 voxelizer(`slice_rects_arrays` 직사각형의 정확 측면 겹침 + 슬라이스당 40 중점, 정확 미러) → uint8.
스펙트럼은 **가짜**다: 슬라이스별 물질 평균·저차 Fourier 모멘트의 고정 비선형 무작위 투영이고, 깊이에 따라 UV를 감쇠시켰다. 물리가 아니므로 e2e 절대값에는 의미가 없다.
스크립트는 `/private/tmp/claude-501/s/503273313958/scratchpad/dram_ml/`(`scratch_vox.py`, `make_fake_db.py`, `exp_ae.py`)에 있다. 공식 `dram_voxel`이 생기면 같은 경로가 그것을 쓴다(`set_voxelizer` 불필요).

### 4.1 경로·형상 확인
- 미학습 모델(band/raster/dense): `frac (3,50,32,32,4)`, 합 오차 1.2e-7, 미러 비대칭 0, `params_hat (3,13)`, `z (3,4,24)`, 단일 입력 `(5,49)` → `(50,32,32,4)`, `refine=True` 동작. 파라미터 수 7.6–8.1 M.
- `profile_torch`(사분면, torch) = `reference_profile`(해석 profile, 같은 중점 규칙) — 12키 최대 차 0.0. 적분 6종(z_top, t_hm, t_pad, d_si, d_sti, h_fin) = `dram_metrics` 값, 최대 차 0.0.
- 스크래치 voxel의 지표 바닥(`true_metrics` 대비): 최대 cd_max 0.034, cd_b10 0.024, t_hm 0.025 nm — 한계의 ≤ 3.4 %.
- 학습 → 저장 → `DRAMModel.load` → `predict` → OOD 분할 → 로그까지 스크립트 종단 실행 확인(4.3).
- **공식 `ocdvox/dram_voxel.py`(작업 막바지에 생김)와 대조**: 6구조에서 `profile_torch`(사분면) vs `dram_voxel.extract_profile`(전체 격자) 12키 최대 차 4.5e-7 nm, 빠른 사분면 지표 vs 공식 지표 1.4e-7 → **코드 수정 없이 호환**. 공식 voxel과 스크래치 voxel의 분율 차는 최대 0.012(라운딩 구간 적분 정밀도), 공식 voxel 지표 바닥은 true_metrics 대비 최대 cd_b10 0.049 nm. `voxelize_batch` 0.021 s/샘플, `extract_profile` 7 ms/샘플. 4.2–4.4 실험은 스크래치 voxel로 했다.

### 4.2 AE 바닥: 디코더와 깊이 적분 손실 (A단계 시간 예산 324 s, val 64개 모니터 RMSE nm, **같은 에폭**에서 비교)
머신 부하(load 12–55)로 실행마다 에폭 수가 달라 시간이 아니라 에폭으로 맞췄다. 약 1,100–1,200 AE 스텝 시점이라 수렴 전이다(GAA 본 학습은 약 1.2만 스텝).

| 설정 (에폭) | d_si | d_sti | h_fin | z_top | t_hm | cd_m | cd_t | w_aa | cd_hm | swa(°) | cd_b10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| raster, w_int 0 (38) | 0.44 | 1.02 | 1.05 | 0.27 | 0.32 | 0.28 | 0.20 | 0.24 | 0.21 | 0.13 | 1.19 |
| raster, w_int 0.1 (33) | 0.57 | 0.47 | 0.60 | 0.24 | 0.30 | 0.85 | 1.08 | 0.90 | 1.62 | 0.56 | 1.51 |
| band, w_int 0 (39) | 0.46 | 0.62 | 0.58 | 0.21 | 0.28 | **0.18** | **0.18** | 0.17 | 0.23 | **0.11** | 1.13 |
| **band, w_int 0.1 (39, 기본)** | **0.35** | **0.29** | **0.31** | **0.12** | **0.13** | 0.39 | 0.34 | 0.18 | 0.25 | 0.24 | 1.18 |
| band, w_int 0.03 (30) | 0.39 | 0.37 | 0.46 | 0.15 | 0.21 | 0.79 | 0.66 | 0.58 | 0.28 | 0.24 | 1.29 |
| (참고) band, w_int 0 (69) | 0.38 | 0.53 | 0.45 | 0.15 | 0.21 | 0.16 | 0.16 | 0.12 | 0.16 | 0.09 | 1.00 |

- **깊이 적분 손실은 깊이 지표 오차를 절반 가까이 줄인다**(같은 39 에폭: d_sti 0.62 → 0.29, h_fin 0.58 → 0.31, t_hm 0.28 → 0.13 nm). w_int 0의 69 에폭보다도 낫다.
- 대가로 학습 초반의 측면 CD 수렴이 느리다(같은 에폭 cd_m 0.18 → 0.39, 분율 KL 약 2배). 손실 항이 늘어 기울기 클리핑(5) 안에서 CE 몫이 줄어든 것으로 본다. w_aa·cd_hm은 39 에폭에서 이미 따라잡았다.
- band가 raster보다 스텝당 약 12 % 빠르고(150 vs 170 ms, 부하 시) 같은 에폭에서 거의 모든 지표가 낫다 → 기본값 band, w_int 0.1.
- 관리 한계 대비(3σ/L0, band w_int 0.1, test 228개 AE 바닥, 45 에폭): d_si 0.46, d_sti 0.35, h_fin 0.68, w_fin 0.55, t_hm 0.43, z_top 0.39, w_aa 0.78, cd_t 1.05, cd_m 1.40, cd_b 0.88, swa 1.66, **cd_b10 3.32**. 수렴 전 값이다. cd_b10(바닥 10 nm 평균 CD, 한계 1.0)은 모든 설정에서 가장 나쁘다(RMSE ~1.0–1.4 nm). 바닥 라운딩이 슬라이스 0–2.6개에 걸친 부분 분율이라 표현이 어렵다. 이 지표는 ML이 아니라 RCWA 회귀로 판정해야 할 1순위 후보다.
- **결정이 남은 점**: 본 학습(약 1만 4천 AE 스텝 예상)에서는 두 설정 모두 수렴할 것이므로 w_int의 득실은 실제 DB로 확인해야 한다. 시간이 허락하면 `--w-int 0`과 `0.1`을 한 번씩 돌려 val 지표/한계 비로 고른다(각 약 27분).

### 4.3 가짜 스펙트럼 종단 (band, w_int 0.1, 360 s 예산, test 228개, RMSE nm, 해석 정답 true_metrics 기준)
| | d_si | d_sti | h_fin | w_fin | cd_m | cd_t | swa(°) | t_hm | w_aa | z_top |
|---|---|---|---|---|---|---|---|---|---|---|
| voxel 바닥 | 0.01 | 0.01 | 0.01 | 0.00 | 0.01 | 0.00 | 0.00 | 0.01 | 0.00 | 0.01 |
| AE 바닥 | 0.31 | 0.29 | 0.34 | 0.15 | 0.37 | 0.28 | 0.22 | 0.14 | 0.21 | 0.13 |
| voxel-ML direct | 0.95 | 1.56 | 1.30 | 0.17 | 0.39 | 0.30 | 0.22 | 0.30 | 0.30 | 0.27 |
| + 잠재 보정 | 0.89 | 1.50 | 1.19 | 0.16 | 0.35 | 0.29 | 0.22 | 0.23 | 0.26 | 0.22 |
| 13-파라미터 회귀 기준선 | 1.13 | 2.03 | 1.67 | 0.26 | 0.34 | 0.26 | 0.21 | 0.38 | 0.28 | 0.41 |

- 경로 확인용이다(B 49 에폭, C 14 에폭). 대리모델 χ²(중앙값) 1.64 → 0.38, σ_F/σ_noise = 0.039/0.026 = 1.5, IoU(direct) 평균 0.969. ok_rate 1.00.
- GAA와 같은 양상: 깊이 지표는 스펙트럼 → 잠재 단계가 지배한다(direct ≈ AE 바닥의 3–5배). 측면 CD는 AE 바닥 근처다(가짜 스펙트럼이 측면 모멘트를 직접 담기 때문이며 물리적 결론이 아니다).

### 4.4 스크립트 종단 + OOD 분할 (`scripts/dram_02_train.py`, 300 s 예산, test 200개, 가짜 스펙트럼)
A 36 / B 38 / C 18 에폭(최적 35/37/15), 학습 286 s + 최종 평가 27 s + OOD 6 s, 총 318 s. 저장·로드·로그 정상, 미러 비대칭 0/255.
OOD(파라미터 하나 이상이 범위 양끝 2.5 % 안: edge 86개 / core 114개), direct RMSE nm:

| | d_si | d_sti | h_fin | w_fin | cd_m | cd_t | swa(°) | t_hm | w_aa | z_top |
|---|---|---|---|---|---|---|---|---|---|---|
| core | 0.88 | 1.48 | 1.27 | 0.31 | 0.72 | 0.99 | 0.52 | 1.08 | 1.12 | 0.43 |
| edge | 0.86 | 1.86 | 1.81 | 0.48 | 0.78 | 1.05 | 0.54 | 1.02 | 1.26 | 0.46 |

- 가장자리에서 h_fin·w_fin·d_sti 오차가 1.3–1.5배다. 생성기 사전(범위 prior)이 가장자리에서 덜 돕는다는 예상과 맞는다. 다만 학습이 덜 된 모델·가짜 스펙트럼이라 정성적 확인일 뿐이다. 실제 DB에서 같은 표(`log["ood"]`)로 ML 이득이 낙관적 상한인지 판정한다.

## 5. 학습 예산·권장 명령

```bash
.venv/bin/python scripts/dram_02_train.py --db data/dram/db.npz --vox data/dram/voxels.npy --out models/dram/ \
    --device auto --time-budget 1500 --eval-n 400
```
- 시드 0 고정(`set_seed`, 노이즈·val·평가 생성기 고정 시드). 단, 시간 예산은 매 에폭 실측으로 에폭 수를 다시 정하므로 부하가 다르면 학습 궤적이 달라진다(GAA와 같다). 완전 재현이 필요하면 `--time-budget 0 --epochs N --epochs-enc N --epochs-e2e N`.
- 산출: `models/dram/dram_ml.pt`, `dram_ml_stats.json`, `results/dram/train_log.json`. 진행 표시: `progress.py set train …`(DRAM 프로젝트 기본) — `--no-progress`로 끈다.
- **예상 시간 (DB 4000개, split 약 3200/400/400 → 50 스텝/에폭)**:

| 항목 | 유휴 MPS (GAA 실측 기준) | 현재 부하(load 7–55) 실측 기준 |
|---|---|---|
| AE 스텝(배치 64) | ~45–50 ms | 120–170 ms |
| A 에폭(val 포함) | ~3 s → 900 s(60 %)에 ~290 에폭(~1.4만 스텝) | ~7–9 s → ~100–130 에폭(~6천 스텝) |
| B / C | 180 s / 420 s (B ~1 s/에폭, C ~3 s/에폭) | 같은 시간, 에폭 수 ⅓ |
| 로드 / 보정 + 최종 평가(400+400) / OOD | ~5 s / ~1 min / ~10 s | 같음 (+공식 extract_profile 비용) |
| **합계** | **약 26–27분** | 약 26–27분(같은 예산, 대신 덜 수렴) |
- 메모리: 장치 상주 사분면 uint8 (4000, 50, 16, 16, 4) = 205 MB, 노이즈 기저 31 MB. voxels.npy(0.82 GB)는 memmap으로 256개씩 읽는다.
- 부하가 크면 AE 바닥이 덜 수렴한다(4.2절: 1천 스텝대에서는 CD 계열이 한계의 1–1.5배). 본 학습은 DB 생성이 끝나고 다른 MPS 작업이 없을 때 돌릴 것을 권한다. 남는 시간이 있으면 `--time-budget 1620`(27분 학습 + 평가 ≈ 29분)까지 늘려도 30분 안이다.

## 6. gaa_ml 일반화 (하위 호환)

`ocdvox/gaa_ml.py`를 다음과 같이 고쳤다. 기본값은 모두 GAA 동작 그대로다.
- `VoxEncoder(..., grid, profile_fn, prof_keys, prof_scale, edge_col)`, `VoxDecoder(..., grid, px, py)` — 격자·profile·셀 피치를 인자로 받는다. nz가 4의 배수가 아니면 전치 conv 출력(4·⌈nz/4⌉)의 앞 nz 슬라이스를 쓴다(GAA 48은 그대로).
- `GAAModel`에 구조 훅(클래스 속성 `geom, config_cls, MODEL_FILE, STATS_FILE, GRID, MATERIALS_, REPORT_METRICS, MONITOR_KEYS, METRIC_NAMES`, 메서드 `_make_ev, _make_dec, profile_loss, clean, metrics_from_quadrants, true_metrics_batch, metric_errors, tune_post, project_params, voxelize_batch, load_db`)을 추가했다. GAA 기본 구현은 기존 모듈 함수를 그대로 부른다.
- `train_all(..., model_cls=None)`, `load_db(..., grid, n_params)`, `metric_errors(..., limits0, limits1)`, `_iou_np(..., materials)` — 학습·보정·평가 코드는 모델 훅을 통해 구조별 함수를 부른다.
- **확인**(일반화 전 코드 사본과 비교, `/private/tmp/claude-501/s/503273313958/scratchpad/dram_ml/gaa_ref.py`):
  `models/gaa/` 로드 후 12개 스펙트럼 예측(frac, frac_std, params_hat, params_z, chi2, refine의 frac·z_refined·chi2, 지표 전부) 42개 배열 **비트 일치**;
  디코더 3종 무작위 초기화 state_dict 해시 일치; GAA DB 160개 소형 학습(CPU, 2+2+2 에폭)의 에폭별 손실·최종 지표·SiGe 보정 결과 일치.
  `tests/test_gaa_physics.py` 전체 **49 passed**(일반화 전 49 passed; GML1–5 소스 검사 포함).

## 7. 한계·미해결

1. **실제 RCWA DB로는 학습하지 않았다.** 4절 e2e 수치는 가짜 스펙트럼이라 의미가 없다. 공식 `dram_voxel`과의 profile·지표 일치는 확인했다(4.1, ≤ 5e-7 nm). voxel 전문가가 voxelize를 바꾸면 DB와 함께 재학습만 하면 된다.
2. **w_int 득실 미확정**: 짧은 학습에서는 깊이 지표 ↓, 측면 CD 수렴 ↓(4.2). 본 학습에서 A/B로 확인할 것.
3. **cd_b10(바닥 라운딩)**은 AE 바닥부터 한계의 3배 이상이다(수렴 전). ML 출력이 아니라 RCWA 회귀에서 판정할 1순위. swa도 1.7배.
4. GAA 교훈대로 ML 단독은 대리모델 오차 때문에 RCWA 폐루프가 노이즈 바닥에 못 미칠 가능성이 크다. ML의 역할은 **라이브러리 없는 출발점**(RCWA 회귀 초기값)과 형상 진단이며, 최종 정확도는 RCWA 회귀로 판단한다. ML prior를 회귀에 넣는 것은 컨택 홀에서 약간 손해였다.
5. 잠재 고정 때문에 잠재 사전이 13-파라미터 생성기에 묶인다. 생성기 밖 형상(AA 기울기, AA cut, 핀 상부 라운딩 등 dram_expert 8절)에 대한 표현력은 검증하지 않았다. OOD 분할(4.4)은 범위 가장자리만 본다.
6. 불확도(`frac_std`, `metrics_std`)의 커버리지는 실제 DB에서 측정해야 한다(GAA에서는 aleatoric 스케일이 0.05로 과대 학습, epistemic은 과소 경향).
7. 깊이 방향 대칭 근사(dram_expert 2.1)와 STI 바닥 절단(z = −200)은 DB·모델 모두에 같은 가정이라 합성 연구 안에서는 일관되지만, 실측 적용 시 절대 편향이 된다.
