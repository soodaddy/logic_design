# OCD(계측) 전문가 보고서 — GAA 나노시트 게이트 (SPEC v2.0 / G3 v2.1 / G4)

담당 파일: `ocdvox/gaa_spectra.py`, `ocdvox/gaa_database.py`, `ocdvox/gaa_recipe.py`,
`scripts/gaa_01_generate_db.py`, `scripts/gaa_03_evaluate.py`, `scripts/gaa_04_refine.py`.
기존 컨택 홀 모듈(`spectra.py`, `database.py`, `recipe.py`, `01/03/04`)은 수정하지 않고 import해서 재사용.

## 1. API (SPEC G3 계약 대응)

```python
# ocdvox/gaa_spectra.py — 채널·파장·노이즈는 ocdvox.spectra 그대로 (WAVELENGTHS 49, CHANNELS 5, add_noise ...)
HARMONICS = (3, 2)                 # 유일한 스위치. DB·라이브러리·회귀가 기본값으로 읽음
simulate_spectrum(frac, harmonics=None) -> (5, W)   # gaa_voxel.optical_layers -> rcwa.reflect_zero_order_multi((0,0),(65,0)), nv
simulate_params(params, harmonics=None) -> (5, W)   # voxelize -> simulate_spectrum
simulate_exact(params, harmonics=None) -> (5, W)    # gaa_voxel.exact_layers 경로 (검증 기준)
simulate_layers(frac_layers, thick_nm), layering()  # 하위 단계 / 광학층 모델 식별자(DB·라이브러리 캐시 검증용)
# eps = materials.eps_table(wl, names=gaa_geometry.MATERIALS), 상부 air, 기판 Si, PX=48 (x=p), PY=64 (y=s)

# ocdvox/gaa_database.py
generate(n, seed=0, workers=8, out="data/gaa/db.npz", harmonics=None, progress_stage="db", progress_every=50)
benchmark(n=16, workers=8)  # 파일 없이 시간 측정 (est_4000_min 포함)

# ocdvox/gaa_recipe.py
jacobian(params, idx=None, workers=1, pool=None) -> (5, W, P)          # 중앙차분, 실행 불가 쪽은 한쪽 차분
metric_jacobian(params, source="voxel"|"true") / profile_jacobian(params)  # RCWA 없음
sensitivity_report(params=NOMINAL, J=None, pool=None) -> dict         # 15·고전11 CRB, 지표 CRB vs 관리한계, 고전 모델오차
refine(meas, init_params, free_idx, prior_mu=None, prior_sigma=None, level=1, max_nfev=10, fixed=None, pool=None)
ClassicLibrary(path="data/gaa/classic_lib.npz").build(n=1500) / .search(meas) / .fit(meas)
classic_params(x11), classic_projection(p)                            # foot=isp_tilt=isp_crv=0, foot_h=NOMINAL
init_from_profile(prof) -> (15,)    project_to_params(frac) -> dict(params, cost)   # voxel -> 15 파라미터 (하이브리드)
metrics_of_frac(frac) / metrics_of_params(p) / metric_errors(pred, true) / gof(meas, sim)
```

**실행 가능성(물리 제약) 처리**: `validate_params`가 거부하는 조합(Lg < 9, 내부 스페이서 < 2.5 등)은 회귀 중
시작점(실행 가능) → 시도점 선분 위의 마지막 실행 가능점(이분법)에서 스펙트럼을 계산하고, 거리 × 1e3 벌점 잔차를
하나 추가한다. 실행 가능 영역 안에서는 0이고 연속이라 TRF/LM이 그대로 동작한다. FD 야코비안도 실행 불가 쪽은
한쪽 차분.

## 2. 노이즈 모델 (컨택 홀과 동일, G1)

R 채널: 백색 0.15 % 상대 + 5e-4 절대, 파장 상관 이득 오차 0.1 % (오프셋) + 0.05 % (기울기, Rxx·Ryy 공통).
NCS: 백색 1.5e-3, 채널별 상관 오프셋 8e-4 + 기울기 5e-4. 점별 총 σ ≈ R 0.2 % + 5e-4, NCS ≈ 1.7e-3
(생산 장비의 편광 수직 반사계 + 회전 보상기 SE 반복 정밀도 수준; 근거는 `ocdvox/spectra.py` docstring).
χ²·CRB·감도는 모두 상관 성분을 포함한 전체 공분산(`spectra.noise_cov`)으로 백색화한다.
GAA에서 p ≡ x(게이트 피치, CPP 48 nm), s ≡ y(시트 피치 64 nm). 65° SE 입사면 = x-z (게이트 라인을 가로지름).

## 3. 계산 시간 (1 샘플 = voxelize + optical_layers + RCWA 2 입사조건, W = 49, 단일 스레드)

| 항목 | 측정 | 비고 |
|---|---|---|
| voxelize / optical_layers | 0.06 s / 0.18 s | 무시 가능 |
| 광학 하위층 수 L | NOMINAL 60 (초기 β), 소형 DB 48–54 (중앙 51.5) | 컨택 홀 26–34층 대비 약 2배 |
| RCWA (2,2) | CPU 9.3 s (부하 시) | |
| RCWA **(3,2)** | CPU 17.9 s (부하 시) → **무부하 환산 약 10 s** | 보정: 컨택 홀 NOMINAL이 같은 시각 CPU 4.1 s, 기록값 2.24 s → 경합 배율 약 1.8 |

측정 당시 다른 에이전트 작업(광학 수렴표, ML 학습)으로 load average 150–420 (8코어)이어서 wall 시간은 의미가 없고,
CPU 시간도 캐시 경합으로 부풀려졌다(배율 약 1.8은 컨택 홀 스펙트럼으로 보정). **G1 예산(1 샘플 ≤ ~3 s,
4000개/8코어 ≤ ~40분)을 (3,2)에서 약 3배 초과**: 4000 × 10 s / 6–8 워커 ≈ 85–110분 예상.
원인은 패턴층 수(시트·gap 계면이 2.5 nm 슬라이스와 어긋나 하위층이 늘어남)와 (3,2)=35 차수(2N = 70).
**기계가 한가할 때 `scripts/gaa_01_generate_db.py --bench 16 --workers 8`로 재측정 필요**
(benchmark가 `est_4000_min`을 출력). 줄일 수단: (a) harmonics (2,2) 또는 (3,1) — 광학 전문가 수렴표에 따름,
(b) STI 구간처럼 x 불변인 층, 상부 균일 공기층은 이미 rcwa가 제거/고속 처리, (c) optical_layers의 `T_DROP`
상향(얇은 하위층 병합; voxel 전문가 판단).

### 3.1 v2.2 재측정 (symmetry=True, (3,2), nv; load 3–7)

`gaa_spectra.SYMMETRY = True`(rcwa 거울 대칭 섹터 분해)를 기본으로 RCWA에 전달하고, `layering()` 끝에 `+sym`,
DB 메타데이터(`symmetry`)와 benchmark 출력에 기록. 대칭 켬/끔 차(5 구조): 최대 |ΔS| 6e-14, 노이즈 σ 대비 4e-11.
단일 스레드 CPU: 대칭 켬 1.5–3.8 s vs 끔 3.7–9.4 s (약 2.3배 빠름, L = 47–52).
`--bench 16`: 8 워커 0.93 s/샘플 wall (워커당 CPU 6.8 s; 4P+4E 코어라 병렬 시 워커당 느려짐), 4 워커 1.02, 6 워커 1.12
→ **8 워커 최적, 4000개 약 60분** (spawn 오버헤드 포함, 다른 작업 load 3–6 존재). G1 목표 40분보다 약 1.5배.
앞 표의 10 s/샘플은 부하 150–420에서의 값이라 폐기.

## 4. DB 확인 (GD5 갱신, 2026-12-15 현재 파일 기준)

- 본 DB `data/gaa/db.npz`(매니저 생성): 4000개, seed 0, 8 워커, 36.8분(0.55 s/샘플 wall, 4.4 s/샘플/워커 CPU),
  harmonics (3,2), nv, symmetry True, layering `gaa_voxel.optical_layers/TAU_EPS=0.0001,T_DROP=1e-07+sym`,
  광학 하위층 43–56(중앙 49), split 3200/400/400, res_w = 0 비율 0.513, 스펙트럼 모두 유한.
- 소형 DB `data/gaa/db_smoke.npz`(현재 파일은 seed 0, n 16, 8 워커로 다시 만든 것, 2026-12-15 04:58): 같은 layering
  문자열, 하위층 45–53, split 13/2/1, 0.44 s/샘플 wall. 형식: spectra (N,5,49) f32, params (N,15) f32,
  wavelengths, param_names, channels, materials, split int8, n_layers int16, seed, harmonics, factorization,
  symmetry, layering, sec_per_sample; `voxels*.npy` uint8 (N,48,32,32,5) memmap.
- 초판(seed 7, 구 layering `BETA_EPS=3.0,T_DROP=0.001`)에서 확인한 것: 저장 voxel = round(255·voxelize(params))
  완전 일치, 모든 params 제약 통과. (그 파일은 덮어써짐.)
- 재현성: params = `sample_params(default_rng(seed))` → float32 반올림 값으로 시뮬레이션(반올림으로 제약을 넘는
  드문 행은 `default_rng(seed+2)` 재추첨), split = `default_rng(seed+1)`; 행마다 독립 → 워커 수·재개 무관.
  재개 체크포인트는 n, seed, harmonics, layering이 같을 때만. 진행 표시: 50개마다 stage `db`.
- **GD4 (폐루프 경로)**: DB 스펙트럼은 float `voxelize(p)` → optical_layers → RCWA로 계산되고, uint8 `voxels.npy`는
  ML 학습 입력일 뿐 스펙트럼 계산에 쓰이지 않는다. 03/04의 폐루프도 ML 예측 frac(float32)와 파라미터 결과의
  float `voxelize(p)`만 RCWA에 넣는다(`closure.json`의 `closure_path`에 명시).

## 5. 감도·CRB (NOMINAL = gaa_geometry.NOMINAL, harmonics (3,2), 노이즈 level 1)

FD 스텝(물리 단위, 범위의 1–5 %): swa, foot, t_spc, isp_* 0.05 / t_sh, t_gap, cd_bot, w_tap, foot_h 0.1 /
w_sh, h_tr, h_sf, res_w 0.2. res_w = 0(경계)은 한쪽 차분. (아래 표는 t_sh·t_gap 0.05 nm로 계산; 0.1 nm와의 차는
FD 지터 크기 1–2 % 수준이라 결론 불변.)
**FD 검사 (h vs h/2, 백색화 노름 상대차)**: cd_bot 0.07 %, isp_off 0.00 % — 매끄러움. t_sh·t_gap은 NOMINAL에서 1.5 %,
슬라이스 경계에서 벗어난 점(t_gap 9.45)에서 t_gap **5.8 %**. 같은 점에서 `exact_layers` 경로는 **0.01 %**,
voxel 경로는 4.3 % → 원인은 `gaa_voxel.optical_layers`의 하위층 위상 변화(±0.05 nm 안에서 47/48/49층):
스펙트럼에 백색화 노름 약 3σ(점당 약 0.2σ)의 미세 불연속. χ²에는 작지만 FD 야코비안·LM을 흔든다
(컨택 홀 v1.3 F1의 연속성 요건에 해당). 대응: t_sh·t_gap FD 스텝을 0.1 nm로 키움(h vs 4h 0.8–1.9 %),
voxel 전문가에게 수정 요청(8절).

### 5.1 파라미터 (전체 공분산 백색화, 3σ, 단위 nm/deg)

| 파라미터 | 감도 (σ/범위) | CRB 3σ (15 부동) | CRB 3σ (범위 prior) | 단독 3σ | 고전 11 CRB 3σ |
|---|---|---|---|---|---|
| t_sh | 2327 | 0.092 | 0.057 | 0.003 | 0.053 |
| t_gap | 2148 | 0.070 | 0.050 | 0.004 | 0.047 |
| w_sh | 5346 | 0.27 | 0.22 | 0.011 | 0.20 |
| w_tap | 838 | 0.28 | 0.22 | 0.022 | 0.18 |
| h_tr | 1419 | 0.25 | 0.15 | 0.025 | 0.12 |
| cd_bot | 1400 | **7.7** | 1.48 | 0.013 | 0.28 |
| swa | 197 | **10.7°** | 2.3° | 0.07° | 0.57° |
| foot | 716 | **7.5** | 1.56 | 0.017 | (0 고정) |
| foot_h | 3.9 | **100** (비관측) | 2.6 | 2.3 | (고정) |
| t_spc | 964 | 0.12 | 0.08 | 0.009 | 0.07 |
| isp_off | 312 | 0.61 | 0.43 | 0.038 | 0.25 |
| isp_tilt | 63 | 0.88 | 0.56 | 0.096 | (0 고정) |
| isp_crv | 10.5 | **2.6** | 1.41 | 0.57 | (0 고정) |
| h_sf | 79 | 1.64 | 1.00 | 0.30 | 0.58 |
| res_w | 949 | 0.36 | 0.29 | 0.032 | 0.23 |

- 감도 크기: w_sh > t_sh ≈ t_gap > h_tr ≈ cd_bot > t_spc ≈ res_w > w_tap > foot > isp_off ≫ swa > h_sf > isp_tilt ≫ isp_crv ≫ foot_h.
  채널별로는 N/C/S(65°)가 R(0°)보다 2–4배 크다. isp_off는 N_65에서, Ryy_0(s ≡ y)는 h_sf에서 상대적으로 강함.
- Fisher 고유값(범위 정규화) √λ: 0.09, 2.1, 2.8, 13, 35, … → **비관측 방향 1개(foot_h)**, 약관측 2개
  (isp_crv + swa/foot/cd_bot 조합), isp_tilt 주도 방향 13σ.
- **상관 (로직 전문가 10절 요청 확인)**: cd_bot↔foot **−0.998**, cd_bot↔swa **−0.999**, swa↔foot +0.998,
  foot_h와도 0.92–0.94 → 트렌치 CD 형상(테이퍼 vs 푸팅)이 사실상 1자유도로만 관측된다. 합 Lb = cd_bot + foot는
  3σ 0.52 nm(prior 0.33)로 잘 결정됨. t_sh↔t_gap −0.88 (prior −0.79; 주기 = t_sh + t_gap이 더 잘 결정),
  w_sh↔w_tap −0.90, isp_off↔isp_tilt +0.80, h_sf↔isp_tilt +0.88. **t_spc↔isp_off는 −0.48로 예상보다 약함**
  (게이트 스페이서는 트렌치 구간 전체, 내부 스페이서는 gap 안에 있어 광학적으로 구별됨).

### 5.2 로직 지표 CRB 3σ vs 관리 한계 (지표 야코비안 = logic_metrics(extract_profile(voxelize(p))) 중앙차분)

| 지표 (한계) | 15 부동 | 15 + 범위 prior | 고전 11 (정밀도) | 고전 편향 RMS | 고전 총 3σ |
|---|---|---|---|---|---|
| Lg_gap1 (1.0) | 2.62 ✗ | 1.86 ✗ | 0.54 | 1.82 | 5.50 ✗ |
| Lg_gap2 (1.0) | 4.05 ✗ | 2.18 ✗ | 0.54 | 1.05 | 3.19 ✗ |
| Lg_gap3 (1.0) | 2.03 ✗ | 1.17 ✗ | 0.54 | 0.62 | 1.92 ✗ |
| *Lg_gap 평균* (1.0) | 1.05 ✗ | **0.78 ✓** | 0.54 | 0.65 | 2.0 ✗ |
| Lg_top5 (0.8) | 4.37 ✗ | **0.53 ✓** | 0.23 | 0.41 | 1.24 ✗ |
| Lg_spread (1.0)† | 4.95 ✗ | 0.97 ✓ | 0.50 | 0.87 | 2.67 ✗ |
| tisp_gap2 (0.6) | 2.11 ✗ | 1.16 ✗ | 0.24 | 0.56 | 1.70 ✗ |
| cd_mid (0.6) | 2.19 ✗ | **0.32 ✓** | 0.11 | 0.22 | 0.66 ✗ |
| swa (0.5°) | 10.7 ✗ | 2.29 ✗ | 0.57 | 1.96 | 5.90 ✗ |
| foot5 (0.6) | 10.8 ✗ | 0.84 ✗ | 0.003 | 0.65 | 1.95 ✗ |
| t_sh2 (0.3) | 0.09 ✓ | 0.06 ✓ | 0.05 | 0.02 | 0.08 ✓ |
| W_sh2 (1.0) | 0.18 ✓ | 0.15 ✓ | 0.14 | 0.05 | 0.21 ✓ |
| res_w (1.0) | 0.36 ✓ | 0.29 ✓ | 0.23 | 0.20 | 0.64 ✓ |

(전 지표: t_sh1–3, t_gap1–3, W_sh1–3, h_tr, t_spc, cd_side, res_w는 모든 경우 통과. †Lg_spread는 NOMINAL에서
Lg 4개가 같아 max−min의 꺾임점 — 선형 CRB는 참고값.) gap 차이 Lg_gap1 − Lg_gap3의 3σ는 3.5 (prior 2.2) nm.

**해석**: 막두께·시트 폭·잔류 SiGe·스페이서는 0차 스펙트럼으로 여유 있게 관리 한계 안. 문제는 두 가지다.
(1) **시트별 Lg 차이**(isp_tilt, 특히 isp_crv)는 감도가 작아 15-파라미터 모델로도 1 nm 3σ 불가 — 문헌에서 시트별
indent를 OCD 단독이 아니라 스펙트럼 간섭계·TEM 기반 ML로 보강하는 이유와 일치 [S3, S4 in logic_expert.md].
gap 평균 Lg는 범위 prior와 함께 한계 이내. (2) **트렌치 테이퍼 vs 푸팅**(swa·foot5)은 거의 1자유도로 얽혀 있어
prior 없이 비결정, 범위 prior로도 swa 2.3°, foot5 0.84 nm.
→ ML(학습 분포 = 사실상 prior)도 이 한계를 넘기 어렵다. 범위 prior CRB가 ML·하이브리드가 기대할 수 있는 수준의
기준선이며, 평가에서 ML 오차가 이보다 작다면 학습 분포의 정보(prior)가 그만큼 기여한 것이다.
**권장**: 대시보드 요약에 `Lg_gap 평균`(= Lb − 2·isp_off)을 추가하고, 시트별 Lg·swa·foot5는 "약관측(CRB 초과)" 표시.

## 6. 고전 OCD 기준선 (CLASSIC_FREE 11 = t_sh, t_gap, w_sh, w_tap, h_tr, cd_bot, swa, t_spc, isp_off, h_sf, res_w)

- 모델: foot = isp_tilt = isp_crv = 0, foot_h = NOMINAL(무관). 라이브러리 = 11차원 LHS(생성 범위),
  res_w = 0 비율 50 %(생성기와 동일), 실행 불가 조합 제거, 기본 1500개(약 1.25배 과샘플 후 절단)
  → 무부하 10 s/개 기준 8코어 약 30분(라이브러리는 `data/gaa/classic_lib.npz`에 캐시, harmonics·layering·지문
  스펙트럼이 바뀌면 재생성). 검색 = 백색화 χ² 최근접, 이어서 RCWA LM(11 부동, 최대 8 반복 = 12 해/반복),
  χ² > 3이면 다양한 시작점 최대 2회 재시도.
- **고전 모델의 상관 문제**: 11-파라미터 안에서는 cd_bot↔swa −0.93, w_sh↔w_tap −0.91만 0.9를 넘고, foot이
  빠져 트렌치 축퇴가 풀리므로 **정밀도는 매우 좋다**(Lg 0.54, swa 0.57°). 그러나 그 정밀도는 모델 오차를 숨긴다:
  - 선형화 모델 오차(진짜 foot ~ U(−1.5, 2.5), isp_tilt·isp_crv ~ U(−1, 1)): 자유 파라미터가 흡수 —
    foot 1 nm → cd_bot +0.97, swa −1.55°; isp_tilt 1 nm → isp_off −0.60, h_sf −0.96, res_w +0.35;
    결과적으로 Lg_gap1 오차 +3.1 nm/1 nm tilt, Lg_gap2 +1.4 nm/1 nm crv.
  - 그런데 **흡수 후 χ² 증가는 평균 +0.10**(노이즈 수준 1 대비) → GOF로 모델 오차를 검출할 수 없다
    (실제 OCD 현장의 "fit은 좋은데 TEM과 안 맞는" 상황).
  - 결과(5.2 표): 고전 총 3σ가 Lg_gap1–3, Lg_top5, tisp, swa, foot5, cd_mid에서 관리 한계 초과.
- 평가(03)는 추가로 **oracle 고전 fit**(정답의 고전 투영에서 출발한 LM)을 돌려 순수 모델 오차와 라이브러리 검색
  실패를 분리한다(컨택 홀과 같은 설계).

## 7. 평가·회귀 스크립트 (테스트 완료: ML 스텁 + harmonics (1,1), 소형 DB)

- `scripts/gaa_03_evaluate.py` → `results/gaa/{metrics_test, classic_vs_ml, closure, noise_robustness,
  sensitivity, examples, summary}.json`. 지표는 항상 `logic_metrics(extract_profile(frac))`; 기준은
  `voxelize(p_true)`(SPEC G1, `metrics`)와 0.05 nm 해석적 `true_metrics`(`metrics_vs_fine`; ML 전문가 학습 로그와
  같은 기준) 둘 다. **지표별 n, RMSE, bias, std, three_sigma = 3·RMSE(편향 포함 총오차), three_sigma_precision,
  abs_max, limit, ratio, pass(3·RMSE ≤ 한계)** + `_n_pass/_n_limited`, `_key_pass`, ok_rate(시트 3개 검출률).
  profile(lg_c, isp_c, w_c, res_c, lt_e, si_c, a_u) 깊이별 RMSE/bias, 물질별 soft IoU, 노이즈 0/1/2/4배,
  RCWA 폐루프 χ²(ML voxel, ML refined, ML params, 고전, oracle, 정답=노이즈 바닥), 감도/CRB(15·고전 11·지표·
  모델 오차), 예제 6개(대표/시트간 Lg 차 큼/푸팅 큼/잔류 SiGe/ML 최악/고전 모델 타당; 단면 x-z·y-z 라벨, profile,
  스펙트럼, 지표). classic_vs_ml.json에 고전 fit 파라미터를 행별로 저장(04가 재사용).
  ML API: `gaa_ml.GAAModel.load(dir, device).predict(spectra, refine=False|True)` → ml, ml_refined, ml_params
  (params_hat → 실행 가능 투영 → voxelize). `--ml-stub params`는 모델 없이 파이프라인 시험용.
- `scripts/gaa_04_refine.py` → `results/gaa/refine.json` (+ summary.json `refine` 블록). 03과 같은 행·같은 노이즈
  측정(시드 재현, examples.json으로 검증). **A**: 고전 결과 → 15 파라미터 RCWA LM, **B**: ML voxel →
  `project_to_params`(RCWA 없음; 시작점 init_from_profile + params_hat) → 같은 LM. 둘 다 넓은 범위 prior
  (평균 = 범위 중앙, σ = 범위/√12; `--prior none` 가능). 지표 표는 03과 동일 형식.
- 검증: `project_to_params(voxelize(p))` 3/3 정확 복원(cost ~1e-19), `init_from_profile`은 foot·foot_h 외
  정확(20개, 최대 오차 0.6 % 범위). **무노이즈 자기 데이터 LM** (harmonics (1,1), 15 부동, 시작 오차 최대 10 % 범위):
  χ² 190 → 4.6e-5, 17 반복, 실행 불가 평가 0회; 11개 파라미터 ≤ 3e-4 범위로 복원, cd_bot/swa/foot/foot_h만
  0.7–2 % 범위 잔차 = 5.1절의 스펙트럼 평탄 방향(χ² 영향 없음).
- 예상 비용(무부하 10 s/해 기준): 고전 fit 1개 ≈ 100–250 해 ≈ 20–40 CPU분 → 16개/8코어 ≈ 1시간(+라이브러리
  30분). 04는 행당 2 × (1 + 8×16) 해 ≈ 45 CPU분 → 16행/8코어 ≈ 1.5시간. 03 감도 31해.

## 8. 미해결 사항 / 요청

1. **계산 시간** (3.1절 재측정): (3,2)+대칭, 8 워커 0.93 s/샘플 wall → DB 4000개 약 60분(G1 40분의 약 1.5배).
2. **약관측 지표**: 시트별 Lg(차이), tisp_gap, swa, foot5는 범위 prior CRB로도 관리 한계 초과 — 로직 전문가에게
   지표 정의(gap 평균 Lg 추가)와 한계의 현실성 검토 요청. 고전 모델은 GOF로 검출 안 되는 편향(위 6절).
3. **voxel 전문가 요청 — optical_layers 연속성**: 수평 계면(t_sh, t_gap)이 움직일 때 하위층 수가 47/48/49로
   바뀌며 스펙트럼이 미세하게 불연속(위 5절: exact 경로 0.01 % vs voxel 경로 4–6 % FD 지터). 임계값 기반 병합/삭제
   (`T_DROP`, β 경계 병합)를 두께 0 층 유지 등 연속 방식으로 바꾸는 것 권장. 수용 기준 제안: h vs h/2 ≤ 0.5 %
   (컨택 홀 F1과 동일).
4. CRB는 NOMINAL 한 점의 선형 근사(다른 형상점에서는 다를 수 있음). res_w = 0(경계, 데이터의 50 %)에서는 가우시안
   CRB가 검출 성능을 대변하지 못하므로 03이 방법별 `res_w_detection`(임계 2 nm 오검출·미검출률)을 따로 기록한다.
5. ML 실모델 연결은 미시험(현재 스텁). `GAAModel.predict(..., refine=True)` 지원 확인됨.
6. 진행 표시: DB 단계는 자동 갱신, 03/04는 `--progress-stage eval` 지정 시에만 갱신.

## 9. SPEC G6 반영 (v2.3; 03·04 결과 JSON)

- `gaa_recipe.metric_errors`·CRB 표: 지표마다 `limit_L0/L1`, `ratio_L0/L1`, `pass_L0/L1`, `group`(A1/A2/B/-), 기존
  `limit/ratio/pass` = L0(하위 호환). 집계 `_n_pass_L0/_L1`, `_pass_L0_A1` 같은 그룹별 "통과/전체" 문자열.
- 03/04 JSON: `scoring` 라벨(주 기준 = voxel 정답 `logic_metrics(extract_profile(voxelize(p_true)))`, 보조 =
  `true_metrics` 미세 기준 → `metrics` / `metrics_vs_fine` 둘 다), `key_tables` = KEY(A1+A2)+WEAK(B) 지표의 3σ·bias·
  L0/L1 판정·그룹, `foot_detection`(miss·오경보·부호 반전, voxel 정답/미세 정답 두 기준), `res_w_detection`(2 nm).
- **페어드 부트스트랩**(B = 2000, 같은 행 재표본): 방법별 3σ(=3·RMSE)의 95 % CI, 기준 방법(03: classic, 04:
  classic11) 대비 차 d = 3σ(방법) − 3σ(기준)의 95 % CI와 P(d < 0). `classic_vs_ml.json`·`refine.json`의 `bootstrap`,
  summary.json에 요약.
- 진행 표시: 03은 stage `eval`의 0–0.55, 04는 0.55–1.0을 갱신하고 04가 끝날 때 done(`--progress-stage ""`로 끔).
- 측정 구성 CRB: `gaa_spectra.jones_params(p, angles)`, `gaa_recipe.config_jacobians` / `config_crb`,
  실행은 `scripts/gaa_03_evaluate.py --crb-configs` → `results/gaa/crb_configs.json` (10절).
- 시험: 실제 GAAModel + 소형 DB(harmonics (1,1), 작은 설정)로 03·04를 끝까지 실행해 확인.

## 11. 본 평가 실행 계획 (8 워커, 고전 라이브러리 1500개 미리 캐시)

```
.venv/bin/python scripts/gaa_03_evaluate.py --workers 8 --n-classic 24 --n-closure 48 --n-cases 6 \
    --max-nfev 6 --retries 1 --oracle-nfev 4 --noise-max-n 200 --lib-size 1500
.venv/bin/python scripts/gaa_04_refine.py --workers 8 --max-nfev 5
.venv/bin/python scripts/gaa_03_evaluate.py --crb-configs --workers 8 --progress-stage ""
```
비용(8 워커 0.55 s/해 wall): 03 = 고전 24 × ~85해 + oracle 24 × ~49해 + 폐루프 48 × 3 + J 31 ≈ 3300해 ≈ 30분
(+ ML 400개 예측·노이즈 스윕 수 분), 04 = 2 × 24 × (1 + 5 × 16)해 ≈ 3900해 ≈ 35분, CRB 구성 4 구조 × 31점 × 3 입사 ≈ 5분.
총 약 70분 — 1시간 목표에 맞추려 고전 부분집합 24(최소 요구), LM 반복 상한 6/5로 줄였다(컨택 홀은 8).

## 12. 본 평가 결과 (03: test 400, 고전 부분집합 24, harmonics (3,2)+sym, 노이즈 level 1, seed 2024)

실행: 03 총 66분(RCWA 65분; 고전 fit 평균 618 CPU s, 머신 처리율이 DB 생성 때의 약 0.6배로 떨어져 계획보다 느림).
채점 주 기준 = voxel 정답(`metrics`), 미세 기준(`metrics_vs_fine`)과의 차는 모든 지표에서 ≤ 0.03 nm.

### 12.1 ML (test 400, 3σ = 3·RMSE; * = L1 통과)
| 지표(그룹, L0/L1) | ML direct | ML refined | ML params head |
|---|---|---|---|
| Lg_gap_mean (A2, 1.0) | 2.24 | 2.16 | — |
| Lg_top5 (A2, 0.8) | 0.94 | 0.89 | 1.54 |
| cd_mid (A2, 0.6) | 0.72 | 0.64 | — |
| tisp_mean (A2, 0.6) | 1.20 | 1.14 | — |
| t_sh2 / t_gap2 (A1) | 0.26* / 0.25* | 0.25* / 0.24* | 0.44 |
| W_sh2 / t_spc / h_tr (A1) | 0.86* / 0.23* / 0.51* | 0.73* / 0.21* / 0.47* | — |
| cd_side / res_w (A1) | 1.07 / 1.33 | 1.00 / 1.20 | — |
| Lg_gap1/2/3 (B, 1.0) | 4.37/3.33/2.84 | 4.31/3.22/2.76 | 5.31/4.23/4.07 |
| dLg_tb (B, 1.4) / swa (B, 0.5/1.0°) / foot5 (B, 0.6/1.0) | 5.32 / 3.12 / 1.43 | 5.24 / 3.09 / 1.41 | — |

통과 수(L0=L1): ML A1 5/7, A2 0/4, B 0/10. 편향은 모든 지표에서 3σ의 10 % 미만(Lg_spread −0.87 제외: max−min의
정의상 양의 편향인 정답 대비 예측이 평활화됨). 푸팅 판정(0.75 nm): 정답 푸팅·노칭 146개 중 miss 54 %, 오경보 7 %,
부호 반전 0. res_w 2 nm 판정: 오검출 1.6 %, 미검출 4.6 %. soft IoU(고체 평균) 0.82, SiGe 0.38.
노이즈 0/1/2/4배: Lg_gap_mean 1.94/2.16/2.52/3.59, Lg_top5 0.83/0.87/1.08/1.41 → 노이즈 1배에서 이미 모델 오차
(0배 값)가 지배. **ML은 범위 prior CRB(Lg_gap_mean 0.78, Lg_top5 0.53, cd_mid 0.32)의 2–3배** — 정보 한계가 아니라
학습 모델의 한계.

### 12.2 고전 OCD vs ML (같은 24행, 페어드 부트스트랩 B = 2000, 기준 = classic)
| 지표 (L0/L1) | classic | classic oracle | ML refined | Δ(ML ref − classic) [95 % CI] |
|---|---|---|---|---|
| Lg_gap_mean (1.0) | 3.21 | 2.20 | 1.94 | −1.27 [−2.71, +0.34] |
| Lg_top5 (0.8) | 1.79 | 0.71* | 0.93 | −0.86 [−1.30, −0.38] |
| cd_mid (0.6) | 1.30 | 1.08 | 0.64 | −0.67 [−1.04, −0.23] |
| tisp_mean (0.6) | 1.22 | 0.85 | 1.03 | −0.18 [−0.55, +0.21] |
| W_sh2 (1.0) | 1.35 | 0.87* | 0.81* | −0.55 [−1.05, −0.09] |
| res_w (1.0) | 2.96 | 1.09 | 1.28 | −1.69 [−2.58, −0.89] |
| cd_side (0.8) | 2.53 | 1.98 | 0.81 | |
| Lg_gap1 (1.0) | 5.00 | 4.64 | 4.01 | −0.99 [−2.76, +0.80] |
| dLg_tb (1.4) | 6.02 | 6.02 | 4.18 | −1.84 [−3.31, −0.50] |
| swa (0.5/1.0) | 5.76 | 3.72 | 3.77 | −2.00 [−3.21, −0.68] |
| foot5 (0.6/1.0) | 2.45 | 2.45 | 1.41 | −1.04 [−1.54, −0.47] |

통과(L0=L1): classic A1 3/7, oracle A1 5/7 + A2 1/4(Lg_top5), ML refined A1 5/7. 폐루프 χ² 중앙값:
**classic 1.59(75 % < 2), oracle 1.21, 정답 1.01, ML voxel 12.2, ML refined 11.6, ML params 97**.
→ 고전 모델은 스펙트럼을 노이즈 수준으로 맞추면서(χ² 1.6) 지표는 크게 틀린다(GOF로 검출 불가, 5.2·6절 예측과
일치). 고전 χ²가 oracle의 2배+1을 넘는 "검색 실패"는 0건인데도 classic이 oracle보다 나쁜 것은 같은 χ²의 다른
해(축퇴)에 도달하기 때문. dLg_tb·foot5는 고전 모델 정의상 0 → oracle과 동일하고 푸팅 miss 100 %.
ML은 지표는 더 낫지만 RCWA 폐루프 χ² ≈ 12로 스펙트럼 정합이 노이즈 수준이 아니다 → 04의 회귀가 필요.
