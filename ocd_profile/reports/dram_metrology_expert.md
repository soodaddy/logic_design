# DRAM BCAT OCD 레서피 전문가 보고서 (v3.0, 1단계: 스펙트럼·DB·레서피 모듈)

담당: `ocdvox/dram_spectra.py`, `ocdvox/dram_database.py`, `ocdvox/dram_recipe.py`, `scripts/dram_01_generate_db.py`,
`scripts/dram_03_evaluate.py`, `scripts/dram_04_refine.py`, `scripts/dram_05_compare_ab.py`.
공통화 때문에 내 소유인 `ocdvox/gaa_recipe.py`, `ocdvox/gaa_database.py`, `ocdvox/gaa_spectra.py`를 하위 호환으로 일반화했다(2절).
DB 본 생성(4000개)은 하지 않았다. harmonics가 확정되면 매니저가 실행한다.

## 1. 요약

- **API는 GAA와 같다.** DRAM 모듈은 구조 상수와 훅만 정의하고, 알고리즘은 `gaa_recipe`의 같은 코드를 그대로 쓴다.
  대상 알고리즘은 FD Jacobian, CRB, LM `refine`, 고전 라이브러리+LM, voxel→파라미터 투영, 측정 구성 CRB, 지표 통계다.
  그래서 GAA와 DRAM의 알고리즘 비교에 코드 차이가 끼지 않는다.
- **스모크 결과** (64개 DB, harmonics (3,2) + 대칭, NV):
  - DB: NaN 0, 광학 하위층 100–111(중앙 104), DB 행 재현 오차 3e−8.
  - LM 정답 복원: 무노이즈 자기 데이터, 13개 전부 부동, 시작점은 범위의 5 % 가우시안 섭동.
    3구조(NOMINAL, 스모크 DB 2개) 모두 χ² 120–276 → ≤ 2e−10까지 내려간다. 파라미터 오차는 범위의 1.5e−5 이하, 지표 오차는 3.5e−5 nm 이하다(5절).
  - CRB (NOMINAL): 13 파라미터 전체 부동, 사전정보 없이도 **18개 지표 모두 L0 통과**.
    가장 빡빡한 지표는 cd_b10(0.37/1.0), d_sti(0.38/2.5), h_fin(0.33/1.5)이다.
  - 약관측: **rnd**(바닥 라운딩, 3σ 0.18 = 범위의 15 %)가 가장 약하다(Fisher 최약 방향 ≈ rnd).
    큰 상관은 **rnd↔d_si 0.94**(바닥 라운딩이 깊이로 보임), **w_aa↔aa_tap −0.975**, swa↔bow_pos −0.93, hm_dcd↔bow 0.93, cd_top↔swa −0.92다.
  - **고전 9-파라미터 모델의 모델 오차가 지배적이다.** 선형화한 총 3σ는 t_hm 8.6, z_top 7.4, d_sti 5.4, cd_b10 5.2, cd_hm 5.0, cd_sti_m 4.4, h_fin 4.3 nm다.
    통과하는 지표는 18개 중 3개(swa, d_si, w_fin)뿐이고, 기대 χ² 초과는 +28.7이다.
    이유: bow·rnd·dcd_sti=0으로 고정하면 그 효과를 박막(t_hm/t_pad)·깊이 파라미터가 흡수한다.
- **GAA와의 차이**: GAA는 CRB부터 한계를 넘는 지표(Lg 계열)가 있었지만 DRAM(이 모델·이 harmonics)은 CRB로는 전부 관측 가능하다.
  DRAM에서 A/B 비교의 쟁점은 약관측 방향의 사전정보가 아니다.
  **고전 결과(편향된 출발점)에서 13-파라미터 LM이 비볼록 상관 골짜기(rnd–d_si, w_aa–aa_tap)를 빠져나오는지**가 쟁점이다.
  GAA의 해석("최종값이 출발점에 남는다")은 `dram_05`의 "출발 오차 잔존률"(파라미터별 |p_fit − p_true| / |p_start − p_true|)로 직접 검정한다.
- **예산 초과**: (3,2)+대칭, 약 104층에서 DB 4000개를 8코어로 만들면 **약 1.4시간(조용한 머신)에서 3시간(공유 머신)**이 걸린다.
  SPEC D1 예산 45분을 넘는다. (2,2)이면 약 0.5배다. 7절을 보라.

## 2. 코드 구조와 API

### 2.1 공통 엔진 (`gaa_recipe` 일반화, 하위 호환)
- 알고리즘 함수에 키워드 `ops`(구조 레서피 모듈)를 추가했다. `ops=None`이면 `gaa_recipe` 자신을 쓰므로 GAA 동작은 그대로다.
  대상: `metric_group, _judge, repair, make_feasible, _fd_points, _steps, jacobian, metric_jacobian, profile_jacobian, metric_errors, _crb_block, _metric_table, sensitivity_report, _classic_block, refine, classic_params, classic_projection, ClassicLibrary(.ops, .design 재정의), project_to_params, config_jacobians, config_crb`.
  풀 작업은 `(p, harmonics, ops 모듈 이름)`을 넘기고, 작업자가 모듈을 다시 import한다.
- 검증: 원본 사본(`scratchpad/orig/gaa_recipe.py`)과 비교했다.
  비교 항목은 metric_errors, refine(2구조, (1,1)), project_to_params, ClassicLibrary.design, jacobian, sensitivity_report 전 필드, config_jacobians+config_crb다.
  모두 **비트 단위로 같다**. `tests/test_gaa_physics.py`의 GP1–GP3, GD1–GD3, GD5도 통과했다(7 passed).
- `gaa_database.generate/benchmark/sample_db_params`에 `geometry=`·`spectra=`(모듈 이름)를 추가했다. 기본값은 GAA다.
  `gaa_spectra.voxel_module` 별칭을 추가했다. log.json의 res_w_zero_frac는 GAA일 때만 쓴다.

### 2.2 DRAM 모듈
- `dram_spectra`: gaa_spectra와 같은 API(`simulate_spectrum(frac)`, `simulate_params(p)`, `simulate_exact(p)`, `simulate_layers`, `jones_params`, `layering()`, 노이즈 = `spectra` 재사용).
  - 상수: `HARMONICS=(3,2)`, `SYMMETRY=True`, `FACTORIZATION="nv"`(매니저 변경 지점).
  - **예측 voxel**: `simulate_spectrum(frac, predicted=True)`는 `optical_layers(ref_eps=REF_EPS_PRED=0.04)`를 쓴다(voxel 전문가 권고).
    기본 ref_eps=0이면 노이즈 voxel에서 약 700층이 된다. DB·측정·회귀는 생성기 voxel 경로(기본값)를 쓴다.
- `dram_database`: `generate(n, seed, workers, out="data/dram/db.npz")` → `data/dram/voxels.npy` uint8 (N,50,32,32,4), split 80/10/10, 체크포인트 재개, 진행률 `scripts/progress.py set db ...`, `benchmark(n, workers)`.
- `dram_recipe`: DRAM ops 모듈이며 엔진 함수를 ops=DRAM으로 묶은 같은 이름의 API를 제공한다.
  - `jacobian, sensitivity_report, refine, ClassicLibrary, project_to_params, init_from_profile, metric_errors, metrics_of_frac/params, config_jacobians/config_crb, range_prior()`.
  - 구조 고유 부분: FD 스텝, FIT 경계, `feasible`(dram_geometry.constraint_ok), `init_from_profile`(DRAM 지표에서 13 파라미터 해석적 출발점), 고전 라이브러리 설계(9개 LHS), 고전 모델 오차 주석.
  - FD 스텝(물리 단위): t_hm 0.2, t_pad 0.1, hm_dcd 0.1, cd_top 0.1, swa 0.02°, bow 0.05, bow_pos 0.01, rnd 0.02, d_si 0.3, h_fin 0.3, dcd_sti 0.05, w_aa 0.1, aa_tap 0.05.
    수평 계면을 움직이는 파라미터는 0.1 nm 이상이다(GAA 교훈: 하위층 구조 변화에 따른 FD 지터).
  - FIT 경계: 생성 범위 ±10 % 범위에 물리 클립을 건다(swa ≤ 90.2, rnd ≥ 0, h_fin ≥ 12 …).
- 투영·출발점 점검(RCWA 없음, 7구조): `project_to_params(voxelize(p))`는 정답을 기계 정밀도로 복원한다(cost ≤ 1e−18, 4–12 s).
  `init_from_profile` 오차는 박막·깊이·AA 폭 ≈ 0, cd_top/hm_dcd ≤ 15 % 범위, swa·bow·bow_pos·rnd ≤ 46 % 범위다(투영의 출발점 용도로 충분).
- 스크립트:
  - `dram_01_generate_db.py`(GAA 01과 같은 CLI)
  - `dram_03_evaluate.py`(테스트 지표·IoU·깊이별 profile RMSE, 노이즈 스윕, 고전 vs ML + oracle, 폐루프, 감도/CRB, 예제, 짝 bootstrap, `--crb-configs`)
  - `dram_04_refine.py`(A: classic→13, B: ML→13, 둘 다 range prior; `--init all`이면 P: ML 투영 중심 가우시안 prior σ = 0.1×범위)
  - `dram_05_compare_ab.py`(짝 bootstrap ref = A, L0 통과 수의 bootstrap 분포, 출발 오차 잔존률)
  - 03→04→05는 `load_measurement(db, split, max_test, seed)`로 같은 측정(같은 노이즈)을 재현한다. 04는 examples.json과 대조해 재현을 확인한다.
- 파이프라인 시험: 스모크 DB, ML 스텁, harmonics (1,1)로 03(2.8분)·04(`--init all`, 2.9분)·05 전 경로를 실행했고 오류가 없다.
  수치는 의미가 없다(harmonics 불일치).

## 3. 노이즈 모델 (GAA·컨택 홀과 동일, `ocdvox/spectra.py`)
- R(수직입사 Rxx, Ryy): 백색 0.15 % 상대 + 5e−4 절대. 파장 상관 이득 0.1 % + 기울기 0.05 %(두 채널 공통).
- N, C, S(65°): 백색 1.5e−3. 채널별 상관 오프셋 8e−4 + 기울기 5e−4.
- χ² = 전체 공분산(백색 + 저랭크 상관)으로 백색화한 잔차의 평균이다. 완벽한 모델이면 ≈ 1이다.
  근거(장비 반복성 수준)는 `reports/metrology_expert.md` 3절과 같다.
- 측정 구성 확장(φ=90° N/C/S, 수직입사 위상)의 노이즈는 GAA G8과 같다. φ=90° NCS는 같은 NCS 모델(독립)이다.
  위상은 백색 σφ에 채널별 오프셋·1/λ 방해모수(비사전)를 더한 모델이다.

## 4. 스모크 DB (64개, seed 0, workers 6)
- `data/dram/db_smoke.npz`, `data/dram/voxels_smoke.npy`.
  spectra (64,5,49) float32, params (64,13), split 51/6/7, NaN 0, voxel 합 255±1.
- 광학 하위층 100–111(중앙 104)으로, voxel 전문가 보고(82–108)보다 약간 많다.
- DB 0행을 `dram_recipe._sim(params[0])`로 다시 계산한 최대 차이는 2.95e−8이다(float32 반올림).
- 시간: wall 2.81 s/샘플(6 workers). 작업자당 CPU는 16.4 s/샘플이다. 같은 시각 광학 전문가의 수렴 점검 5개 프로세스가 돌았고 load avg는 20–34였다.
  단독 1 샘플(P코어, 부하 약 2)은 8.2 s였다.

## 5. 스모크: LM 정답 복원 (무노이즈 자기 데이터, 13개 전부 부동, 사전정보 없음)
시작점은 정답 + 범위 5 % 가우시안(seed 7)이다. max_nfev 15, ftol = xtol = 1e−10, FD 열은 6 작업자 병렬이다.

| 구조 | χ² 시작 → 끝 | nsim | 시간 | 최대 |오차|/범위 | 지표 최대 |오차| |
|---|---|---|---|---|---|
| NOMINAL | 276 → 1.9e−10 | 171 | 707 s | 1.5e−5 | 3.5e−5 nm |
| db3 (스모크 DB) | 121 → 2.3e−13 | 171 | 746 s | 5.9e−8 | 1.1e−7 nm |
| db10 (스모크 DB) | 261 → 9.2e−14 | 197 | 737 s | 2.4e−8 | 1.1e−7 nm |
- 시작 오차는 최대 범위의 7–13 %다. 세 경우 모두 전역해로 수렴했고, 국소해나 실현불가 경계 문제는 없었다.
- 시간은 load avg 18–34인 공유 머신에서 6 작업자로 FD 열을 병렬화한 값이다. 실평가는 샘플 단위 병렬이다.
- 본 회귀 기본값(max_nfev 8, ftol 1e−4)은 노이즈 수준(χ² ≈ 1)에서 멈추므로 nsim이 대략 60–115일 것으로 추정한다(이 스모크에서는 측정하지 않음).

## 6. 감도·CRB (NOMINAL, harmonics (3,2)+대칭, 노이즈 level 1) — `results/dram/crb_smoke.json`

### 6.1 파라미터 CRB 3σ (13개 부동, 사전정보 없음; range prior를 넣어도 1 % 이내로 같음)
| t_hm | t_pad | hm_dcd | cd_top | swa | bow | bow_pos | rnd | d_si | h_fin | dcd_sti | w_aa | aa_tap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 0.15 | 0.17 | 0.09 | 0.043° | 0.09 | 0.020 | **0.18** | 0.18 | 0.33 | 0.10 | 0.037 | 0.026 |

- 약관측 판정(3σ > 범위 10 % 또는 |상관| > 0.95): **rnd**(범위의 15 %), **w_aa·aa_tap**(상관 −0.975)이다.
  Fisher 최약 방향(범위 정규화)은 rnd 성분이 0.93이다. 이 방향도 전 범위 변화가 노이즈 19σ라서 사실상 관측 가능하다.
- |상관| > 0.9 쌍: w_aa–aa_tap −0.975, **rnd–d_si +0.94**, swa–bow_pos −0.93, hm_dcd–bow +0.93, cd_top–swa −0.92.
  DRAM 특이점(깊이↔CD↔측벽각)이 그대로 나타난다.
  rnd–d_si는 "바닥이 둥글수록 같은 스펙트럼을 내는 깊이가 깊다"는 뜻이고, cd_top–swa는 상부 CD와 테이퍼의 교환이다.
- 깊이 지표가 특히 잘 보이는 이유(추정): 깊은 Si/air 트렌치가 장파장 R·NCS에 강한 간섭 무늬를 만든다.
  단 (3,2)는 절대 수렴이 나쁘다(dram_expert 9절: (6,5) 대비 최대 313σ). 감도 방향이 수렴 harmonics와 같은지는 광학 전문가의 감도 cos 점검이 확인해야 한다(8절).

### 6.2 지표 CRB 3σ vs L0 (13개 부동, 사전정보 없음)
| 지표 | CRB 3σ | L0 | 비 | 고전 9 CRB | 고전 모델 편향 RMS | 고전 총 3σ (L0 통과) |
|---|---|---|---|---|---|---|
| t_hm | 0.25 | 1.0 | 0.25 | 0.20 | 2.87 | 8.6 ✗ |
| t_pad | 0.15 | 0.5 | 0.31 | 0.15 | 0.46 | 1.4 ✗ |
| cd_hm | 0.11 | 1.0 | 0.11 | 0.07 | 1.65 | 5.0 ✗ |
| cd_t | 0.06 | 0.8 | 0.08 | 0.03 | 0.54 | 1.6 ✗ |
| cd_m | 0.05 | 0.8 | 0.06 | 0.03 | 0.53 | 1.6 ✗ |
| cd_b | 0.07 | 0.8 | 0.08 | 0.03 | 0.47 | 1.4 ✗ |
| cd_b10 | **0.37** | 1.0 | **0.37** | 0.03 | 1.72 | 5.2 ✗ |
| swa | 0.012° | 0.4 | 0.03 | 0.010 | 0.105 | 0.31 ✓ |
| bow_dev | 0.05 | 0.8 | 0.06 | 0.00 | 0.57 | 1.7 ✗ |
| d_si | 0.17 | 2.0 | 0.09 | 0.06 | 0.56 | 1.7 ✓ |
| d_sti | **0.38** | 2.5 | 0.15 | 0.24 | 1.81 | 5.4 ✗ |
| h_fin | **0.33** | 1.5 | **0.22** | 0.28 | 1.43 | 4.3 ✗ |
| w_aa | 0.035 | 0.8 | 0.04 | 0.03 | 0.33 | 0.98 ✗ |
| w_fin | 0.010 | 0.8 | 0.01 | 0.009 | 0.04 | 0.11 ✓ |
| cd_sti_m | 0.11 | 1.0 | 0.11 | 0.03 | 1.47 | 4.4 ✗ |
| cd_sad | 0.10 | 1.2 | 0.09 | 0.04 | 0.88 | 2.6 ✗ |
| z_top | 0.15 | 1.0 | 0.15 | 0.09 | 2.46 | 7.4 ✗ |
| cd_max | 0.08 | 1.0 | 0.08 | 0.03 | 0.63 | 1.9 ✗ |

- 13 파라미터 CRB는 **18/18 통과**다. 고전 9 파라미터는 CRB(노이즈)만 보면 18/18이지만, 모델 오차를 넣으면 **3/18**이다.
  모델 오차는 선형화 값이다. 실제 고전 피팅이 편향을 어떻게 나눠 갖는지는 03의 classic·oracle 결과로 확인한다.
- 고전 모델 편향이 박막(t_hm 2.9 nm, z_top 2.5 nm)에 크게 나타난다. bow·rnd·dcd_sti를 0으로 고정하면 그 스펙트럼 효과를 하드마스크 두께(간섭 위상)가 흡수하기 때문이다.
  DRAM 고전 OCD에서 형상 모델 확장이 필수라는 근거다.
- **관측성 군 제안(dram_geometry 소유자에게)**: NOMINAL CRB 기준으로 사전정보가 필요한 지표(A2)는 없고 약관측(B)도 없다. 모두 A1 후보다.
  단 주시 대상은 CRB/한계 비 > 0.2인 cd_b10(0.37), t_pad(0.31), t_hm(0.25), h_fin(0.22)이다.
  무작위 구조 3개를 포함한 `--crb-configs`(본 DB 평가 때 실행) 결과로 확정하기를 권한다.
  GAA처럼 실제 추정기는 CRB의 2–3배가 될 수 있으므로, cd_b10·h_fin은 실제 회귀에서 한계에 닿을 수 있다.

### 6.3 측정 구성 확장의 CRB 효과 (NOMINAL, 13개 부동, 사전정보 없음)
| 구성 | L0 통과 | cd_b10 | h_fin | d_sti | d_si | t_hm | z_top |
|---|---|---|---|---|---|---|---|
| base (5채널) | 18/18 | 0.37 | 0.33 | 0.38 | 0.17 | 0.25 | 0.15 |
| a: + 65° φ=90° N/C/S | 18/18 | 0.25 | 0.18 | 0.24 | 0.11 | 0.11 | 0.08 |
| b: + 수직입사 위상 1 / 3 / 10 mrad | 18/18 | 0.26 / 0.33 / 0.36 | 0.09 / 0.15 / 0.25 | 0.18 / 0.25 / 0.33 | 0.12 / 0.15 / 0.17 | 0.11 / 0.17 / 0.22 | 0.07 / 0.10 / 0.14 |
| c: a + b (1 mrad) | 18/18 | 0.20 | 0.07 | 0.14 | 0.10 | 0.07 | 0.04 |
- 현행 구성으로 이미 CRB가 전부 한계 안이다. 확장은 여유(precision margin)를 키울 뿐이다.
  φ=90°는 가장 값싸게 CRB를 약 30–55 % 줄인다. 위상은 σφ ≤ 1 mrad일 때 h_fin에 특히 효과가 크고(0.33 → 0.09), 10 mrad에서는 효과가 거의 없다.
- GAA(현행 구성으로 Lg 계열이 원리적으로 한계 초과)와 반대다. 무작위 구조 포함 결과는 `dram_03 --crb-configs`로 낸다.

## 7. 실행 명령과 예상 시간
```
# DB (매니저, harmonics 확정 후; 진행률 = progress.py db, 재개 가능)
.venv/bin/python scripts/dram_01_generate_db.py --n 4000 --seed 0 --workers 8
.venv/bin/python scripts/dram_01_generate_db.py --bench 16 --workers 8        # 시간만
# 평가 (ML 학습 후)
.venv/bin/python scripts/dram_03_evaluate.py --workers 8                      # results/dram/*.json
.venv/bin/python scripts/dram_03_evaluate.py --crb-configs --workers 8        # results/dram/crb_configs.json
.venv/bin/python scripts/dram_04_refine.py --workers 8 --max-nfev 8 [--init all]
.venv/bin/python scripts/dram_05_compare_ab.py
```
- 기준 단가(한 작업자 1 샘플, 약 104층, (3,2)+대칭): P코어 단독 약 7–8 s, E코어 약 2–2.5배 느림(M3: P4 + E4).
  - 조용한 머신 8 workers: 처리량 ≈ 4/7.5 + 4/18 ≈ 0.75 샘플/s → wall ≈ 1.3–1.5 s/샘플.
  - 공유 머신(이번 스모크, 6 workers, load 20+): 2.8 s/샘플.
- **DB 4000개 (3,2)+대칭: 약 85–100분(조용, 8코어) ~ 3시간(공유)**. (2,2)(1.45/2.75 ≈ 0.53배)이면 약 45–55분 ~ 1.6시간이다.
  SPEC D1 예산(≤ 45분)은 (2,2)에서 겨우 맞는다. harmonics 결정에 이 점을 반영해 달라.
- 03 평가(테스트 400, n_classic 24, n_closure 32, 라이브러리 1000):
  - 라이브러리 1000 × 7.5–18 s / 8 ≈ 20분
  - 고전 피팅 24개(9 부동, nsim 약 60–110) + oracle 24개(nfev 4) ≈ 40–60분
  - 폐루프·J 약 120 sim ≈ 3분
  - **합계 약 1.2–1.5시간**((2,2)이면 약 0.6–0.8시간)
- 04 회귀 A+B, 24행: 한 피팅에 nsim 약 60–115(13 부동, max_nfev 8) × 7.5–18 s ≈ 10–25분 CPU, 48 피팅 / 8 workers.
  **약 1.3–2시간**이다. `--init all`(ML prior 추가)이면 +50 %다.
- `--crb-configs`(NOMINAL + 무작위 3): 4 × 27점 × 3 입사 ≈ 10–15분.
- 05 bootstrap: 1분 미만.

## 8. 다른 모듈에 대한 문제 제기
1. **ocd-dram-expert (`dram_geometry`)**: `OBSERVABLE_METRICS/PRIOR_METRICS/WEAK_METRICS`가 비어 있다. 그래서 평가 JSON의 group이 "-"로 나온다.
   6.2절 제안(전부 A1, 주시 대상 cd_b10·t_pad·t_hm·h_fin)을 참고해 `--crb-configs` 결과 후 확정해 달라.
   `CONTROL_LIMITS_L1`도 L0와 같다(TODO).
2. **ocd-voxel-expert (`dram_voxel`)**:
   - 스모크 DB의 광학 하위층은 100–111층(중앙 104)으로, 보고(82–108)보다 약간 많다. 비용은 층 수에 비례한다.
   - 예측 voxel의 ref_eps=0.04 권고를 `dram_spectra.REF_EPS_PRED`로 반영했다. `OPTICAL_LAYERS_MODE`(또는 VERSION) 상수가 없어서 layering 식별자는 상수 나열로 만든다.
     voxel 모델이 바뀌면 DB·라이브러리 무효화가 이 문자열로 판정되니, 버전 상수를 하나 두면 안전하다.
3. **ocd-optics-expert (`rcwa`, 수렴표)**: (3,2)는 절대 오차가 수백 σ다(dram_expert 9절). 내부 일관성(DB = 측정 = 회귀)에는 문제가 없다.
   그러나 CRB의 감도 **방향**(특히 rnd–d_si, w_aa–aa_tap 상관)이 수렴 harmonics와 같은지 확인이 필요하다.
   감도 cos 점검 결과가 나오면 6절 결론(전 지표 A1)의 신뢰도를 갱신하겠다. DB 시간이 예산을 넘는 점도 harmonics 결정에 반영해 달라(7절).
4. **ocd-ml-expert (`dram_ml`)**: 평가 스크립트는 `DRAMModel.load(models/dram/)`와 `predict(S, refine=False|True)`의 `frac`, `frac_std`, `params_hat`를 쓴다(GAA와 같은 계약).
   폐루프에서 ML voxel은 `simulate_spectrum(frac, predicted=True)`(ref_eps 0.04)로 재계산한다.
5. **ocd-physics-verifier**: GAA 엔진을 일반화했다(ops 키워드). 원본 대비 비트 동일성 스크립트는 scratchpad `equiv.py`이고, GAA 테스트 GP·GD는 통과했다.
   `tests/test_dram_*.py`에 넣을 만한 항목을 제안한다.
   - (a) `project_to_params(voxelize(p))` 정확 복원(RCWA 없음)
   - (b) 무노이즈 LM 정답 복원(5절, (1,1)로 빠르게)
   - (c) CRB 독립 재계산
   - (d) DB 행 재현

## 9. 한계
- CRB는 NOMINAL 한 점, 노이즈만의 하한이다(실제 추정기는 GAA에서 2–3배). 무작위 구조 포함 결과는 본 평가에서 낸다.
- 고전 모델 오차는 NOMINAL에서 선형화한 값이다(고정 파라미터 bow·rnd·dcd_sti가 생성 분포를 따른다고 가정).
- 시간 측정은 다른 전문가 작업과 CPU를 나눠 쓴 상태라 범위로만 제시했다. 조용할 때 `--bench 16 --workers 8`로 확정하기를 권한다.
- 구조·광학 한계(대칭 AA 근사, STI 바닥 절단, (3,2) 미수렴)는 dram_expert 8–9절을 따른다. 합성 연구 안에서는 일관되지만 실측에는 적용할 수 없다.

## 10. 알고리즘 선별·공통 레서피 (2단계, GAA 결과로 먼저 검증; DRAM은 결과 대기)

### 10.1 구조 공통 레서피 `ocdvox/voxel_ocd_recipe.py`
- **목적**: GAA·DRAM(·컨택 홀)에서 같은 알고리즘을 같은 인터페이스로 돌리는 단일 진입점이다.
  알고리즘 코드를 새로 쓰지 않았다. 어댑터가 기존 모듈을 묶고, 전략이 그 함수를 부른다.
  - 회귀·라이브러리·투영: `gaa_recipe.refine / ClassicLibrary.fit / project_to_params / init_from_profile`. DRAM은 같은 엔진을 `ops=dram_recipe`로 묶은 것이다.
  - ML: `gaa_ml.GAAModel.predict`, `dram_ml.DRAMModel.predict`.
  - voxel·광학: `*_voxel.voxelize / extract_profile`, `*_spectra.simulate_*`.
- **API**
  ```python
  from ocdvox import voxel_ocd_recipe as V
  r = V.run("dram", meas_spec, algorithm="B", max_nfev=8)      # -> RecipeResult
  r.params, r.metrics, r.profile, r.frac, r.chi2, r.chi2_init, r.nfev, r.nsim, r.time_s, r.start, r.stages
  r.metric_errors(true_params)   # 합성 평가용: extract_profile(voxelize(p_true)) 기준 지표 오차
  r.to_dict()                    # JSON 저장용 (frac 제외가 기본)
  ```
  - opts: `harmonics`, `max_nfev`, `start`(출발 단계 생략), `ml_pred`(미리 계산한 예측), `prior`(range|none), `ml_prior_frac`·`prior_sigma`(P).
  - 고전용 opts: `classic_max_nfev`, `n_starts`, `max_retries`, `lib`, `build_library`, `workers`.
  - 그 밖: `model_dir`, `closure`(ml 단독의 RCWA 폐루프 χ²).
  - 알 수 없는 옵션은 TypeError로 막는다.
- **어댑터** `StructureAdapter`(`ADAPTERS["gaa"|"dram"|"contact"]`)가 묶는 것
  - 모듈: geometry, spectra, recipe, ml.
  - 자유 파라미터, 고전 `CLASSIC_FREE`, 지표, L0 한계, A1/A2/B 군, range prior.
  - 고전 설정(GAA는 classic_vs_ml 설정 6/1/1, DRAM은 dram_03 기본 8/1/2)과 전체 LM 기본 반복수(GAA 4 = SPEC G7, DRAM 8 = dram_04).
  - 결과 파일의 방법 라벨.
  - 컨택 홀은 옛 API(`recipe`, `ml`)용 하위 클래스다. 지표는 profile 스칼라뿐이고 관리 한계는 없다.
- **전략** `ALGORITHMS`
  - `classic`: 축소 모델 라이브러리 + LM.
  - `ml`: voxel-ML 단독.
  - `A`: 고전 → 전체 LM, range prior.
  - `B`: ML → 생성기 투영 → 전체 LM, range prior.
  - `P`: 투영 = 출발점 = prior 평균, σ = 0.1×범위 또는 보정값.
  - 각 전략의 `complexity`(1 ml, 2 classic, 3 A, 4 B, 5 P)는 선별 규칙의 동률 처리에 쓴다.
    온라인 구성요소 수와 학습 분포 의존을 반영했다. A는 학습 분포에 기대지 않는 물리 모델만 쓰므로 B보다 단순하다고 본다.
- **기본값**: 상수 `DEFAULT_ALGORITHM` 하나와 구조별 예외 `STRUCTURE_DEFAULTS`다. 현재는 `"B"`(GAA만으로 정한 잠정값, 10.3절).
- **CLI**
  ```
  .venv/bin/python -m ocdvox.voxel_ocd_recipe --list
  .venv/bin/python -m ocdvox.voxel_ocd_recipe --structure dram --algo B --spec meas.npy [--row k] [--out r.json]
  .venv/bin/python -m ocdvox.voxel_ocd_recipe --structure gaa --algo A --row 23 --noise-seed 2024 --truth
  ```
  마지막 줄은 DB test 분할에 03과 같은 시드로 노이즈를 넣어 측정을 만들고, 정답 대비 지표 오차를 함께 출력한다.

### 10.2 재현·경로 스모크 (1 worker, DRAM DB 생성과 CPU 공유)
- **GAA, A**(row 23, `start` = classic_vs_ml 고전 결과, max_nfev 4): refine.json과 **동일**하다.
  - χ² 2.913 → 1.040 (refine.json 2.913 → 1.04), nsim 64 = 64.
  - 최종 파라미터는 4유효숫자에서 15개 모두 일치한다(최대 차이/범위 0.0).
  - 걸린 시간은 481 s다. 7 workers와 CPU를 나눠 쓴 상태다.
- **GAA, B**(같은 행, ML 예측은 gaa_04처럼 24행 배치에서 torch 2 threads로, max_nfev 4): refine.json과 **동일**하다.
  - 투영 출발점은 4유효숫자에서 15개 모두 일치한다.
  - χ² 58.36 → 1.057 (refine.json 58.36 → 1.057), nsim 64 = 64. 최종 파라미터도 일치한다.
  - 걸린 시간은 505 s다.
  - 주의: ML 예측을 1행씩 따로 하면 float32 배치 순서 때문에 투영이 미세하게 다를 수 있다. 비트 재현이 필요하면 `ml_pred=`로 배치 예측을 넘긴다.
- **GAA, ml**: 같은 행 예측과 지표 35개 계산에 0.014 s가 걸렸다(모델 로드 제외).
- **DRAM**(경로 확인만; 스모크 DB test 1행에 seed 0 노이즈): 경로는 끝까지 돈다.
  - classic: scratchpad에 8개짜리 임시 라이브러리를 만들고(66 s), LM 1회를 돌렸다(nsim 10, 지표 20개).
  - A: 고전 결과에서 13-파라미터 LM 1회를 돌렸다(nsim 1 + 13). 출발점이 고전 결과와 같음을 확인했다.
  - ml / B / P: `models/dram/`이 없어서 FileNotFoundError로 깔끔하게 건너뛴다.
  - χ²는 1.1e4로 크다. 숫자 검증으로 보지 않는다. 이유는 세 가지다.
    - 스모크 DB는 옛 설정인 nv (3,2)로 만들었고, 현재 회귀는 SPEC D3의 nv2 (2,2)다. 모델 불일치다.
    - 라이브러리가 8개뿐이다.
    - scipy TRF에서 max_nfev=1이면 Jacobian만 계산하고 스텝을 받아들이지 않는다.
  - DRAM 수치 재현은 본 DB·모델이 나온 뒤 `dram_04` 결과 행으로 GAA와 같은 방식으로 확인한다.

### 10.3 정합성 기준 선별 — `scripts/select_algorithm.py` → `results/algorithm_selection.json`
**입력과 재채점**
- 구조별 입력: `results/<s>/refine.json`(A, B, P, 출발점, ML voxel, LM χ²·시간), `classic_vs_ml.json`(고전 χ²·nsim), `summary.json`(시드·시간), `closure.json`(ML 단독 폐루프 χ²).
- 이 입력으로 알고리즘별 표를 만든다. 항목은 지표별 3σ/RMSE/bias, L0 통과 수(A1/A2/B), "정규화 3σ"(한계가 있는 지표들의 3σ/L0 한계 중앙값), χ² 중앙값, 온라인 비용(RCWA 해 수·CPU s)이다.
- **짝 bootstrap**을 위해 같은 24행에서 모든 알고리즘을 다시 채점한다.
  - 저장된 파라미터를 voxelize해서 쓴다. ML은 같은 노이즈 측정에서 다시 예측한다.
  - 재채점 결과는 공식 표와 일치한다. L0 통과 수는 같고, 정규화 3σ 차이는 ≤ 0.001이다.

**선별 규칙** (제안. 근거를 함께 적는다)
- ⓪ **GOF 게이트**: χ² 중앙값 ≤ 2인 알고리즘만 레서피 후보로 둔다.
  실측 웨이퍼에서 기준 계측 없이 쓸 수 있는 정합성 점검은 피팅 품질뿐이기 때문이다. 폐루프가 맞지 않는 결과는 검증할 수 없다.
- ① **순위**: L0 통과 수(내림차순)로 먼저 정하고, 같으면 정규화 3σ 중앙값(오름차순)으로 정한다.
- ② **1위와 2위 비교**: 정규화 3σ 차이에 짝 bootstrap(행 재표본, B = 4000)을 적용한다.
  95 % CI가 0을 포함하면 동률로 보고 complexity가 낮은 쪽을 고른다. 0을 넘으면 1위를 고른다.
- ③ **구조 간 통합**
  - 두 구조의 선택이 같으면 그것을 공통 기본값으로 쓴다.
  - 다르면, 한 구조의 선택이 다른 구조에서 그 구조의 선택보다 유의하게 나쁘지 않은지(CI가 0 포함) 본다. 그런 선택이 있으면 공통 기본값으로 쓰고, 둘 다 해당하면 더 단순한 쪽을 쓴다.
  - 어느 쪽도 해당하지 않으면 구조별 기본값(`STRUCTURE_DEFAULTS`)을 둔다.

**GAA 잠정 표** (24행, 같은 노이즈 측정, L0 한계가 있는 지표 31개; DRAM은 pending)

| 알고리즘 | L0 통과 (A1 / A2 / B) | 정규화 3σ 중앙값 [95 % CI] | 군별 중앙값 A1 · A2 · B | χ² 중앙값 | RCWA 해 / CPU s* |
|---|---|---|---|---|---|
| classic (11) | 6/31 (3/7, 0/4, 0/10) | 2.70 [2.08, 3.16] | 1.12 · 2.20 · 4.16 | 1.59 | 85 / 619 |
| ml 단독 | 11/31 (5/7, 0/4, 0/10) | 1.67 [1.30, 1.95] | 0.79 · 1.52 · 3.24 | **12.2** (폐루프, 게이트 탈락) | 0 / 0.06 |
| A (고전→15) | 11/31 (5/7, 0/4, 0/10) | 1.49 [1.11, 1.85] | 0.59 · 1.52 · 2.57 | 1.02 | 148 / 1268 |
| **B (ML→15)** | **16/31 (7/7, 3/4, 0/10)** | **0.99 [0.68, 1.30]** | 0.27 · 0.89 · 2.00 | 0.97 | **64 / 426** |
| P (ML prior) | 미실행 (GAA 04는 `--init mlprior`가 없다) | – | – | – | – |

\* CPU s는 8 workers가 동시에 돈 상태에서 잰 값이라 상대 비교용이다. 하드웨어와 무관한 비용은 RCWA 해 수다. B의 CPU에는 ML 추론 0.06 s와 투영 ≈ 9 s가 들어 있다.

- **짝 bootstrap (차이 = 앞 − 뒤, 정규화 3σ 중앙값)**
  - B − A: −0.50 [−0.94, −0.10] (P = 0.997). L0 통과 수 +5 [+1, +7].
  - A − classic: −1.21 [−1.60, −0.69].
  - ml − A: +0.18 [−0.36, +0.67] (n.s.).
- **지표별로 B가 A보다 유의하게 나은 것**: Lg_gap2·3, Lg_top5, Lg_spread, dLg_gap3, cd_mid, cd_top5, swa, foot5, W_sh1–3, cd_side, tisp_mean.
  A가 유의하게 나은 지표는 없다(보정 전 개별 CI). G7의 목록과 일치하고, 경계 지표 Lg_gap2는 이번 시드에서 유의로 나왔다.
- **GAA 선택은 B**다. GOF 게이트 통과(classic·A·B) → 순위 B > A > classic → B−A가 유의하므로 1위 B를 고른다.
  B는 RCWA 해 수도 A의 43 %로 가장 적다(고전 라이브러리 피팅이 필요 없다). 정확도와 속도 모두에서 앞선다.
- **잠정 공통 기본값**: `DEFAULT_ALGORITHM = "B"`(status provisional, DRAM pending).
- **해석상의 주의** (선별 JSON의 caveats에도 기록)
  - B가 A보다 나은 이유는 SPEC G7과 같다. 두 출발점 모두 χ² ≈ 1에 도달하지만, 약관측 방향에서는 최종값이 출발점에 남는다.
    그래서 B의 이득은 **생성기 분포에서 온 사전정보**이고, 같은 분포에서 뽑은 테스트에서는 **낙관적 상한**이다.
    실제 공정 분포가 학습 분포와 다르면 B의 우위는 줄어든다. 반대로 A는 그런 의존이 없다.
  - 이 규칙은 SPEC이 정한 "정답 대비 정합성" 기준을 따르므로 B를 고른다.
    다만 분포 이동 강건성 검정(예: 생성 범위 밖 ±10 % 또는 다른 분포의 테스트 집합에서 A와 B를 비교)을 하기 전까지 B 선택은 **조건부**로 둔다.

### 10.4 DRAM 결과가 들어오면 실행할 명령
```
# (DB 완료 → dram_02 학습 완료 후)
.venv/bin/python scripts/dram_03_evaluate.py --workers 8                 # classic_vs_ml / closure / summary
.venv/bin/python scripts/dram_04_refine.py --workers 8 --init all        # A, B, P (ML prior) -> results/dram/refine.json
.venv/bin/python scripts/dram_05_compare_ab.py                           # A vs B(, P) 짝 bootstrap + 출발 오차 잔존률
.venv/bin/python scripts/select_algorithm.py                             # GAA + DRAM -> results/algorithm_selection.json
```
- `select_algorithm.py`는 DRAM 라벨(classic9, ml_voxel, classic_to_13, ml_to_13, ml_prior_13)을 어댑터에서 읽는다. 몇 초면 끝난다.
- 선택이 바뀌면 `voxel_ocd_recipe.DEFAULT_ALGORITHM` / `STRUCTURE_DEFAULTS`를 JSON의 `recipe_constants`에 맞춰 고친다. 스크립트가 차이를 경고한다.
- 공정 비교를 위해 GAA P(ML prior)도 같은 24행에서 돌리려면 GAA 04에 `--init mlprior`를 추가해야 한다(내 소유).
  24 피팅 × 약 500 s CPU / 8 workers ≈ 25분이 든다. 아직 하지 않았다.
