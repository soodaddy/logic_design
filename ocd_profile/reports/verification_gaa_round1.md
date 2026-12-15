# 물리 검증 보고서 — GAA 모듈 Round 1

작성: ocd-physics-verifier · 기준: SPEC v2.0 / G3(v2.1) / G4 / G5(v2.2)
대상: `ocdvox/gaa_geometry.py`, `gaa_voxel.py`, `materials.py`(SiGe), `rcwa.py`(`symmetry=True`), `gaa_spectra.py`, `gaa_database.py`, `gaa_recipe.py`, `gaa_ml.py`, `data/gaa/db_smoke.npz`(16행)
제외: `data/gaa/db.npz`(생성 중이라 읽지 않음), 학습된 GAA 모델(`models/gaa/` 비어 있음), 절대 수렴표 재현(CPU 제약)

재현:
```bash
cd /Users/soodaddy/claude-lesson/ocd_profile
.venv/bin/python -m pytest tests/test_gaa_physics.py -q -rfEw              # 37개, 단일 프로세스, 부하 ~10에서 약 75초
.venv/bin/python -m pytest tests/test_gaa_physics.py -q -m "not rcwa"      # RCWA 없이 약 30초
GAA_VERIFY_FULL=1 .venv/bin/python -m pytest tests/test_gaa_physics.py -q  # 실사용 harmonics (3,2)·49파장 (느림)
```
결과 JSON: `results/gaa/verification_round1.json` (pytest 실행 시 자동 생성. 항목별 상태·수치·담당, 그리고 1회 측정한 무거운 검사 `heavy_measurements`).
계산 조건: 프로세스 1개, BLAS/OMP 스레드 1개. 경량 모드에서 RCWA는 harmonics (1,1)–(3,2), 파장 2–7개만 쓴다. 기준값은 모두 독립적으로 계산했다(`material_at` 미세 샘플·몬테카를로·선 스캔, 자체 Fisher 행렬, TMM, 문헌 경향).

**집계: PASS 30 / FAIL 1 / WARN 6** (pytest 35 passed, 1 failed = G-F1, VerifierWarning 5건 + 문서 WARN 1건)

---

## 1. 요약표

| ID | 항목 | 상태 | 핵심 수치 (기대 vs 실제) | 담당 |
|---|---|---|---|---|
| GV1 | voxel 분율 합=1, 0≤f≤1, x·y 대칭 (21 구조) | PASS | 합 편차 4.5e-8(float32), 범위 [0,1], 비대칭 0 | voxel |
| GV2 | 물질별 부피 | PASS | SiGe 해석식 2026.2147 vs voxel 2026.2147 nm³(상대 1e-9). voxel별 미세 샘플 오차 0.038(8×8×20) → 0.0054(32×32×80), ~1/n 수렴 → voxelize 정확. MC 2e6점 총부피 \|z\| ≤ 1.9 | voxel |
| GV3 | 물리 제약·불가능 입력 거부 | PASS | 3000 샘플: t_isp 최소 2.502(≥2.5), Lg 9.011(≥9), S/D 폭 12.12(≥12), 범위 안, res_w=0 비율 0.49–0.50. t_isp<2.5·res_w>w_sh−6·트렌치 CD<8·z_sti<−15 모두 ValueError | logic |
| GV4 | 떠 있는 물질·기판 아래 air·시트 위치 | PASS | 6-연결 고체 성분이 모두 바닥과 연결(부유 0, 31 구조), z_sti 아래·격자 바닥 air 0, 중심축 Σsi·dz − t_sh ≤ 1.1e-7 nm | voxel/logic |
| GV5 | extract_profile vs reference_profile | PASS | nsub 20000 기준 최대 0.00065 nm(w_c), a_u 2e-5 | voxel |
| GV5w | reference_profile 기본 nsub=200 | **WARN** | 최대 0.072 nm(w_c). logic_expert.md 4절의 "최대 차 0.0000 nm"와 다름(오차는 중점 규칙 1/nsub, voxel이 정확) | logic |
| GV6 | logic_metrics(extract) vs true_metrics (61 구조) | PASS | ok 100 %, 최악 foot5 = 한계의 9.0 %, Lg_top5 7.2 % | voxel/logic |
| GV7 | 지표 정의 타당성 (독립 선 스캔) | PASS | 스택 중심면 gap 중간높이 x-스캔: 캐비티(air+SiGe)가 한 구간이고 양쪽이 SiN, 바깥은 Si(S/D) — 위반 0. \|스캔 캐비티 길이 − Lg_gap_i\| ≤ 0.001 nm(스캔 해상도), tisp ≤ 0.001, Lg_top5 ≤ 0.002, t_sh ≤ 0.011 | logic |
| GV7i | true_metrics t_sh/t_gap 양자화 | **WARN**(정보) | 파라미터 대비 t_sh 0.011, t_gap 0.008 nm (0.05 nm·nsub 4 미세 격자). 한계 0.3/0.4의 약 3 % | logic |
| GV8 | material_at ≡ slice_rects | PASS | 8 구조 × 25 높이 × 4 사분면 무작위 점, 불일치 0. 분할 면적 오차 1e-13 | logic |
| GM1 | SiGe30 n,k 대표값·조성 경향 | PASS | 633 nm Si 3.874+0.016i < **SiGe30 4.099+0.039i** < Ge(n>5). Ge 15/25/30/35 %에서 n 3.974/4.058/4.099/4.144로 단조, k도 단조. 전 물질 k ≥ 0 | optics |
| GM2 | E1 임계점 이동 방향 | PASS | ε1 최대 Si 3.31 → Ge15 3.19 → **Ge30 2.96 eV** (이동 −0.35 eV, 기대 약 −0.3~−0.4). E2 4.24 eV 불변. ε2(3.0 eV) Si 2.2 → SiGe 16.3 | optics |
| GM3 | 기존 4물질 불변 | PASS | Si 633 3.8735+0.0161i, SiO2 1.4570, Si3N4 2.0105, 이름·순서 동일 | optics |
| GM3b | 컨택 홀 DB 행 재현 (rcwa 기본 경로 불변) | PASS | data/db.npz 0행: 5파장 1.7e-5σ, 49파장 2.9e-8 절대(1.8e-5σ) = float32 반올림 | optics |
| GM4 | SiGe k(λ) 단조성 500–850 nm | **WARN** | Si는 단조. SiGe는 630–840 nm에서 k가 다시 올라가는 구간 679점, 최대 요철 0.0022(k≈0.015) — 표 값 양자화 | optics |
| GR1 | 균일층(SiGe 포함) RCWA = TMM | PASS | SiGe/SiO2/SiN/SiGe/Si 5층, 0°·65°·40°φ30°, 해석 경로·급수 엔진, 대칭 on/off: 최대 \|Δr\| 6.7e-16 | optics |
| GR2 | symmetry=True = 대칭 끔 | PASS | NOMINAL (3,2), 0°/65°/65°φ30°: 3.8e-15. 3 구조 7파장(무거운 검사): 8.1e-15 (SPEC ≤2e-14). 비대칭 맵은 자동 전체 풀이: 1.6e-15 | optics |
| GR3 | 무손실 에너지 보존 | PASS | GAA NOMINAL 광학층, ε 실수, (2,2), 3 입사 × s·p: \|ΣR+ΣT−1\| ≤ 3.1e-15. 흡수 시 R+T ≤ 1 | optics |
| GR4 | 측면 평행이동 불변 (symmetry=False) | PASS | 반 셀 x 이동 0.0, (x 5, y 3) voxel 이동 2.1e-15 | optics |
| GR5 | φ=0 교차편광, 전치 대응 | PASS | 교차편광 1.5e-16. x↔y 전치 + (PX↔PY, harmonics 교환) φ=90° = 원 구조 φ=0°: 2.5e-15 | optics |
| GO1 | optical_layers 부피·합·두께 | PASS | voxel 컬럼별 물질 부피 잔차 1.3e-6 nm, Σf=1 (4e-16), 총 120 nm | voxel |
| **GO2** | **optical_layers 분율 ≥ 0, 수동성 Im ε ≥ 0** | **FAIL** | 결함 **G-F1** (2절). 정답 voxel 10/10 구조에서 음수 분율(최소 −0.0020), 8/10 구조에서 Im ε < 0(최소 −0.087). 44 구조 조사: 44/44 음수, 최소 **−0.0082**, Im ε < 0 35/44, 최소 **−0.35** | voxel |
| GO3 | optical_layers vs exact_layers | PASS | (3,2)+대칭, 49파장, 4 구조: 최대 0.062/0.034/0.188/0.258σ, 점별 중앙 ≤ 0.018σ (기준 ≤1σ, ≪1σ). 경량 (1,1) 7파장: 0.070/0.019σ. 전문가 보고(최악 0.385σ)와 같은 수준 | voxel |
| GO4 | 연속성 0.02 nm 스윕 | PASS | ‖ΔS/σ‖ 최대/중앙 (1,1) 49파장 11점: t_gap 1.004, t_sh 1.005, cd_bot(16.26) 1.001, isp_off 1.005. 경량 7점 1.012. 하위층 수가 49↔50으로 바뀌어도 점프 없음(점별 최대 비 2.0–2.7은 곡률) | voxel |
| GD1 | db_smoke 형식 | PASS | 16×5×49, NaN 없음, R ∈ [3.2e-4, 0.40], \|N²+C²+S²−1\| ≤ 7.8e-8(float32), params 범위·제약 통과, harmonics (3,2) = HARMONICS, symmetry True, layering = gs.layering() | metrology |
| GD2 | voxel 재생성·split·누수 | PASS | voxelize(params)×255 반올림 = 저장 u8 (최대 차 0), split·params 시드 재현, 중복 행 0, split [13,2,1] | metrology |
| GD3 | 스펙트럼 재계산 | PASS | 0·5행 49파장 최대 2.9e-8 절대(1.7e-5σ) | metrology |
| GD4 | uint8 voxel 저장 바닥 | **WARN** | 지표: swa 한계의 3.7 %. 스펙트럼: optical_layers(u8/255) vs DB 스펙트럼 **최대 0.62σ**, 중앙 0.07σ, χ² 0.020, 하위층 43 vs 49 | metrology/ml |
| GD5 | 계측 보고서 4절 = 실제 smoke 파일 | **WARN**(문서) | 보고서: `--seed 7`, layering `…BETA_EPS=3.0,T_DROP=0.001`. 파일: seed 0, `TAU_EPS=0.0001,T_DROP=1e-07+sym` | metrology |
| GP1 | CRB 독립 재계산 | PASS | 자체 중앙차분 J와 `noise_cov` 직접 풀이 vs `_crb_block`: 상대 1e-14. (3,2) NOMINAL 단독 3σ t_sh 0.00258 / t_spc 0.00933 / isp_off 0.0384 vs 보고서 0.003 / 0.009 / 0.038. 감도/범위 2324 / 965 / 312 vs 2327 / 964 / 312. 모듈 `jacobian` = 독립 J (3.5e-15) | metrology |
| GP2 | LM 무노이즈 자기 데이터 복원 | PASS | (1,1), 6 부동, 시작 ±3–5 % 범위: χ² 134 → 9e-14, 상대오차 < 1e-6(15 반복). 경량 3 부동: 7e-9 | metrology |
| GP3 | voxel→파라미터 투영, init_from_profile | PASS | 투영 상대오차 1.6e-8, init(트렌치 4개 제외) 9e-9 | metrology |
| GML1 | torch profile 손실 = 공식 extract_profile | PASS | 면적형(×(1−a_u)) 7 구조 최대 7e-7 nm, 빠른 사분면 지표 = 공식 4e-7 | ml |
| GML2 | 분율 합=1·대칭 보장 구조 | PASS | band/raster/dense 디코더(미학습): 합 편차 1.2e-7, [0,1], 비대칭 0 (사분면 예측 + 거울 복사, softmax/분할 합=1) | ml |
| GML3 | 데이터 누수 (코드 검토) | PASS | 스펙트럼 정규화 μ·σ = train, 잠재 백색화 = train, 보정·SiGe 임계 = val, test는 final_evaluation에서만 | ml |
| GML4 | SiGe→air 정리가 게이트 캐비티 보존 | PASS | lg_c 변화 0 | ml |
| GML5 | ML 로그의 최종 평가 기준 | **WARN** | `final_evaluation`은 `true_metrics`(0.05 nm 해석) 기준이다. SPEC G1 주 기준은 voxel 정답 추출이다(03은 둘 다 보고). 차이는 voxel 바닥(GV6 ≤ 9 %) | ml |

미실시(사유): 절대 수렴표 (7,7)/(6,6) 재현(CPU 제약. 매니저 지시로 생략), 학습된 GAA 모델의 예측 검사·폐루프 GOF·결과 JSON/대시보드 일치(모델·결과 없음 → Round 2), 전체 DB(`data/gaa/db.npz`) 검사(생성 중).

---

## 2. 결함 (FAIL)

### G-F1 — `optical_layers`가 음수 물질 분율을 만들고, 그 결과 혼합 유전율이 Im ε < 0(이득 매질)이 된다
- **담당**: ocd-voxel-expert (`ocdvox/gaa_voxel.py`, `optical_layers` 4단계 IPF + 덧셈 부피 보정)
- **심각도**: 중(Medium). 물리 제약(0 ≤ f ≤ 1, 수동성) 위반이다. 다만 스펙트럼 정확도 영향은 작다(아래).
- **재현**:
  ```bash
  .venv/bin/python -m pytest tests/test_gaa_physics.py -q -k GO2
  PYTHONPATH=. .venv/bin/python -c "
  import numpy as np; from ocdvox import gaa_geometry as G, gaa_voxel as V
  p=G.sample_params(np.random.default_rng(5),40)[7]
  for it in (100,1000,10000):
      V.IPF_ITERS=it; fl,th,info=V.optical_layers(V.voxelize(p),return_info=True); print(it, fl.min(), info['ipf_residual'])"
  ```
- **기대 vs 실제**: 기대는 모든 하위층에서 f ≥ 0이고, 그래서 Im ε_mix = Σ f_m Im ε_m ≥ 0이다. 실제는 다음과 같다.
  - 무노이즈 정답 voxel 44 구조 전부에서 f_min < −1e-6이다. 최소 −0.0082(위 p, 덮어쓰기 전 `IPF_ITERS=100`).
  - 35/44 구조에서 Im ε < 0이고 최소 −0.35이다.
  - 예: `sample_params(rng(11))` 2번째 구조, 층 23(두께 1.83 nm, z=35 아래). 스택 가장자리 voxel (iy 9, ix 9)의 조성이 [air 0.097, **Si −0.003**, SiN 0.906]이다. 287.5 nm에서 Im ε = −0.13이다.
  - voxel 전문가 보고서의 "없던 물질은 생기지 않는다", "최소 분율 −0.005는 노이즈 voxel에서만"과 다르다. 정답 voxel에서도 생긴다.
- **원인**: IPF 반복 100회로는 수렴하지 않는다(위 p의 잔차 8.5e-3). 남은 부피 잔차를 덧셈 보정 `ca + tw·r/Σtw²`가 메우면서 부호와 상관없이 분율을 옮긴다.
  - `IPF_ITERS` 1000 → f_min −3.4e-5, 10000 → 0.
  - 수렴한 IPF(2000회)는 exact 대비 오차도 0.303 → 0.239σ로 줄인다. 다만 CPU 비용이 0.13 → 2.3 s로 늘어난다(수렴 판정이 1e-12라 반복을 끝까지 돈다).
- **영향**:
  - 음수 분율을 잘라 재정규화하면 스펙트럼이 최대 0.096σ 바뀐다. 이때 부피 보존이 깨져 exact 대비 오차는 오히려 0.40σ로 커진다. 단순 clip은 해법이 아니다.
  - 현재 경로의 exact 대비 오차는 이 결함을 포함해도 ≤ 0.26–0.30σ이다(SPEC G4 수용 기준 안).
  - RCWA 에너지·수동성 검사(GR3)에서 R+T > 1은 관찰하지 않았다.
  - DB·측정·회귀가 같은 경로를 쓰므로 합성 연구의 자기 일관성에는 영향이 없다.
- **권고(voxel 전문가 판단)**:
  - (a) 덧셈 보정 대신 비음수를 보존하는 보정을 쓴다. 예: 잔차를 해당 voxel에서 양의 분율을 가진 물질 사이에만 비례 배분하거나, 하위층 사이 이동량을 분율로 제한한다.
  - (b) IPF 수렴 가속 또는 조기 종료 기준을 완화한다(예: 1e-9).
  - (c) 최소한 `return_info`에 `min_frac`과 `min_Im_eps` 경고를 둔다.
  - **주의**: 현재 생성 중인 DB의 layering을 바꾸므로 수정 시점은 매니저가 정한다. 수정하면 DB·라이브러리 재생성이 필요하고, 차이는 ≤ 0.1σ 수준이다.

---

## 3. 경고 (WARN)

| ID | 담당 | 내용 | 재현 | 심각도 / 권고 |
|---|---|---|---|---|
| GD4 | metrology / ml | `voxels.npy`가 uint8(×255)이라, 저장된 정답 voxel을 `optical_layers`에 넣으면 하위층 분할이 달라진다(43 vs 49층). DB 스펙트럼과 최대 0.62σ, 중앙 0.07σ, χ² 0.020 차이가 난다. 지표 바닥은 한계의 ≤ 3.7 %다 | `-k GD4`. 스펙트럼 수치는 `heavy_measurements.GD4_u8_voxel_floor` | 낮음. 폐루프 GOF·정답 스펙트럼은 `voxelize(p)` float를 써야 한다(03은 이미 그렇게 함). ML 목표 voxel의 바닥으로 기록 |
| GM4 | optics | SiGe k가 630–840 nm에서 비단조다(요철 ≤ 0.0022, 상대 ~15 %). Jellison 표의 k 3자리 양자화와 PCHIP 때문이다. 간접 갭 아래 흡수단에서는 물리적으로 단조 감소해야 한다 | `-k GM4` | 낮음(잔류 SiGe 부피 작음). 해당 구간 k를 단조 맞춤(예: 지수 꼬리)하거나 Ge 분율 보간을 ε2 로그 축에서 할 것 |
| GV5w | logic | `reference_profile` 기본 nsub=200은 중점 규칙 오차가 최대 0.072 nm(w_c)이고 1/nsub로 줄어든다. 보고서 4절 "최대 차 0.0000 nm"는 과장이다 | `-k GV5` | 문서. 정답 지표 `true_metrics`는 미세 격자라 영향 없음. 4절 문구 정정 또는 기본 nsub 상향 |
| GV7i | logic | `true_metrics`의 t_sh/t_gap가 파라미터 대비 0.011/0.008 nm 차이 난다(0.05 nm 격자, nsub 4) | `-k GV7` | 정보(한계의 ~3 %). 필요하면 fine_edges(0.01) |
| GD5 | metrology | 계측 보고서 4절이 예전 smoke DB(seed 7, 이전 layering 문자열)를 기술한다 | `-k GD5` | 문서 갱신 |
| GML5 | ml | `gaa_ml.final_evaluation`(학습 로그)의 지표 오차는 0.05 nm 해석 정답 기준이다. SPEC G1 주 기준(voxel 정답의 extract_profile)과 다르다 | `-k GML5` | 낮음. 대시보드·보고에서 두 기준을 섞지 말고 라벨을 명시. 차이 ≤ voxel 바닥(GV6 ≤ 9 %) |

---

## 4. 독립 계산 방법 메모
- **부피**: (a) SiGe 해석식 V = t_gap·res_w·Σ_{i=1..3} Lg_i (res_w ≤ w_sh−6 < W(z)이므로 정확). (b) `material_at`를 voxel당 n_x·n_y·n_z 격자로 계층 샘플링해 계면 슬라이스 3개와 비교했고, 세분할수록 오차가 1/n로 줄었다. (c) 2e6점 몬테카를로 총부피.
- **떠 있는 물질**: 비공기 분율 > 1e-6 voxel의 6-연결 성분이 모두 최하단 슬라이스에 닿는지 확인(`scipy.ndimage.label`).
- **Lg 정의**: y = PY/2 평면, 각 gap 중간 높이에서 x를 0.001 nm 간격으로 스캔했다. "게이트 물질(air+SiGe)이 한 구간 → 양쪽 SiN(내부 스페이서) → 바깥 Si(S/D 에피)" 위상 구조와 길이가 Lg_i = Lb − 2·off_i, `true_metrics` Lg_gap_i와 일치한다. 게이트 길이를 채널(전류 x 방향, CPP 방향)의 내부 스페이서 간 거리로 정의한 것은 GAA 관행과 맞다.
- **CRB**: J = 자체 중앙차분(t_sh 0.1, t_spc·isp_off 0.05 nm), F = Jᵀ C⁻¹ J (C = `spectra.noise_cov`, `np.linalg.solve`), CRB = 3√diag(F⁻¹). 지표 전파는 임의 G로 G F⁻¹ Gᵀ를 비교.
- **RCWA 성질**은 모두 GAA 실사용 경로의 `optical_layers(voxelize(NOMINAL))` 49층 구조로 검사했다(균일층 검사만 합성 스택).

## 5. 다음 라운드(Round 2) 예정
전체 DB(N=4000) 형식·NaN·N²+C²+S²·재생성 표본·split, 학습된 모델의 test 지표 재계산, 예측 voxel 물리 불가능성(분율 합, 떠 있는 물질, 기판 아래 air, 시트 3개 검출률), 예측 voxel RCWA 폐루프 χ², 고전 대비 결과 JSON·대시보드 수치 일치, G-F1 수정 확인.
