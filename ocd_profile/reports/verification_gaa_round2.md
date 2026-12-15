# 물리 검증 보고서 — GAA Round 2

작성: ocd-physics-verifier · 기준: SPEC v2.0 / G1–G8 (G7 v2.4 회귀 출발점 비교, G8 v2.5 측정 구성 CRB)
대상: `data/gaa/db.npz`(N=4000)·`voxels.npy`, `models/gaa/`(학습 모델), `results/gaa/{metrics_test,closure,summary,classic_vs_ml,sensitivity,refine,refine_compare_AB,crb_configs}.json`, Round 1 결함 G-F1 수정, Round 1 WARN 처리
제외: 대시보드(`dashboard/`에 GAA 내용이 아직 없음 → 미검사), 절대 수렴표 재현(Round 1과 같은 사유)

재현:
```bash
cd /Users/soodaddy/claude-lesson/ocd_profile
.venv/bin/python -m pytest tests/test_gaa_physics.py -q -rfEw -k R2      # Round 2만 (약 1.5–3분, 단일 프로세스 + torch 2스레드)
.venv/bin/python -m pytest tests/test_gaa_physics.py -q -rfEw            # Round 1 회귀 + Round 2: 49 passed, 122 s (부하 ~7)
GAA_VERIFY_FULL=1 .venv/bin/python -m pytest tests/test_gaa_physics.py -q -k R2   # 실사용 (3,2) 49파장, CRB도 자체 RCWA Jacobian
```
결과 JSON: `results/gaa/verification_round2.json` (pytest teardown에서 생성. Round 2 항목, Round 1 항목의 회귀 재실행 결과, 1회 측정한 무거운 검사 `heavy_measurements`). `verification_round1.json`은 Round 1 기록으로 고정했다(`GAA_VERIFY_WRITE_ROUND1=1`일 때만 다시 쓴다).
계산 조건: BLAS 1스레드. RCWA 재계산은 실사용 설정 (3,2)+대칭, nv, 49파장, workers 2, 총 44회(약 41 s). 모든 기준값은 독립 경로로 계산했다(자체 χ² = rᵀC⁻¹r/N, 자체 3σ·판정·집계, 자체 중앙차분 Jacobian·Fisher, 자체 bootstrap, scipy 연결성분).

**집계 (Round 2): PASS 18 / FAIL 0 / WARN 3 / 미검사 1**
pytest: 49 passed (Round 1 35 + Round 2 14), VerifierWarning 6건 = Round 2 WARN 3건 + Round 1 수용 항목 재현 3건(GM4·GD4·GML5 측정값 자체는 그대로).
Round 1 회귀: PASS 33 / FAIL 0 / WARN 4 (GO2 FAIL → PASS. 남은 WARN 4개는 모두 수용 처리됨, 5절).

---

## 1. 요약표

| ID | 항목 | 상태 | 핵심 수치 (기대 vs 실제) | 담당 |
|---|---|---|---|---|
| G2D1 | 전체 DB 형식 | PASS | (4000,5,49), NaN 0, R ∈ [1.6e-7, 0.447]. N²+C²+S² 최대 1+9.5e-8, \|·−1\| ≤ 9.8e-8(float32). 채널 정의 N=(1−\|ρ\|²)/(1+\|ρ\|²), C·S=2Re·Imρ/(1+\|ρ\|²)라 무소편이면 정확히 1이고, φ=0 거울대칭이라 교차편광이 없다. params 범위·제약 100 %, harmonics (3,2), nv, symmetry, layering = 현재 `gs.layering()` | metrology |
| G2D2 | split·재현·누수·voxel | PASS | split [3200,400,400] = `make_split(4000, 0)`, params = `sample_db_params` (차 0), 중복 params 0·스펙트럼 0. 정규화 파라미터 공간 최근접 거리: test→train 중앙 0.7147 vs train→train 0.7152, 최소 0.454 (근접 복제 없음). voxel u8 재생성 60행 차 0, 대칭 0, n_layers 재계산 차 0, u8 합 254–256(반올림) | metrology |
| G2D3 | DB 스펙트럼 재계산 | PASS | 0·1234·3999행, 49파장: 최대 1.72e-5σ (2.95e-8 절대) = float32 저장 수준. **현재 코드(G-F1 수정 포함)가 DB 생성 코드와 같다**. `gaa_voxel.py` 수정 04:52:56, DB 생성 시작 ≈ 04:59 | metrology |
| G2O1 | **G-F1 수정 확인** | PASS | Round 1의 44 구조 조사(NOMINAL + rng(11) 3 + rng(5) 40) 재현. 음수 분율 **44 → 0** 구조, 최소 분율 −0.0082 → **0.0**. Im ε < 0 **35 → 0** 구조, 최소 −0.35 → **0.0**. 부피 잔차 1.4e-6 nm(float32 입력), Σf−1 4e-16, IPF 보정 후 잔차 2.8e-16. u8 정답 voxel 20개와 노이즈 voxel(σ 0.02·0.1)도 최소 0 | voxel |
| G2M1 | test 지표 독립 재계산 | PASS | `GAAModel.predict(add_noise(test, rng(2024)))`를 독립 실행해 측정을 재현했다(examples.json 대비 차 5e-5, 4자리 반올림). 이후 extract_profile → logic_metrics, 자체 3σ = 3·RMSE. metrics_test.json 대비 최대 상대차: ml 3.9e-4(tisp_mean), ml_refined 3.8e-4, ml_params 3.7e-4 (4 유효숫자 반올림). vs_fine 동일. L0·L1 판정 불일치 0, 집계 일치: ml·ml_refined 11/31 (A1 5/7, A2 0/4, B 0/10), ml_params 0/31. ok_rate 1.0 = JSON. summary.test_set = metrics_test (차 0) | ml/metrology |
| G2M2 | 예측 voxel 물리 가능성 (400 × ml·ml_refined) | PASS | Σf−1 ≤ 1.8e-7, f ∈ [1e-10, 1], 거울 비대칭 0. 떠 있는 고체(6-연결, 바닥 미접촉) 0, 위쪽과 끊긴 air 성분 0, 격자 바닥 슬라이스 air ≤ 2.2e-4. **시트 3개 검출 400/400**(독립 계수: 스택 중심 컬럼 z>0의 Si>0.5 구간 수, 모듈 ok_rate와도 일치). 예측 voxel의 optical_layers 최소 분율 ≥ 0, Im ε ≥ 0. 정보: 16/400(ml)·15/400(refined)에서 정답 STI 상면 아래에 air > 0.5가 있다. 이는 STI 상면을 1–2.7 nm(1 슬라이스) 낮게 예측한 회귀 오차다. 이 air는 위쪽 air와 연결되어 있어 불가능한 구조가 아니다 | ml |
| G2M3 | 예측 voxel RCWA 폐루프 χ² | PASS | 독립 χ² vs closure.json: ml 367 103.77/103.8, 328 27.10/27.1, 23 79.81/79.81, ml_refined 367 6.481/6.481, ml_params 367 8.146/8.146. 정답 χ²(23) 1.0115. 중앙값(30행)·summary.closure_chi2_median 일치. 고전 23행(4자리 params) 2.913 vs 2.948 (1.2 %, 반올림) | metrology |
| G2E1 | 결과 JSON 교차 일관성 | PASS | summary ↔ classic_vs_ml (key 표·통과 집계 5 방법), summary.crb ↔ sensitivity.json (4 블록), summary.refine ↔ refine.json (key 표·집계), 행 목록, A 출발점 = classic_vs_ml per_sample params. 불일치 0 | metrology |
| G2E2 | refine.json 지표 재계산 | PASS | per_sample params(4 유효숫자) → voxelize → 지표. 3σ 최대 상대차: classic_to_15 0.6 %(h_tr), classic11 0.03 %, ml_to_15 1.9 %(t_gap1), ml_start 0.5 %, ml_voxel 0.03 %. L0·L1 판정과 집계 모두 일치 (6 → 11 → 16, ml_to_15 A1 7/7·A2 3/4·B 0/10). 한계 ±3 % 안에 있는 지표는 ml_to_15 Lg_gap_mean(0.991/1.0) 하나뿐인데, 판정은 같다 | metrology |
| G2E3 | A/B 짝 bootstrap + SPEC G7 수치 | PASS | 점추정 B−A가 AB 파일과 상대 2e-3 안에서 일치한다(19 지표). G7 수치는 모두 JSON과 일치한다. χ² 중앙값 1.019/0.967/1.01, 출발 1.6115/11.59, L0 6/11/16, B 7/7·3/4·0/10, 모든 방법 B군 0/10, Lg_gap_mean −0.596 [−1.367, +0.067], B=4000, 기준 classic_to_15, 유의 9개 목록 = AB 파일. 경계 지표는 G2E3w | metrology/manager |
| **G2E3w** | G7 유의 분류의 경계 지표 | **WARN** | 아래 3절 | metrology/manager |
| **G2E3p** | refine_compare_AB.json 출처·정밀도 | **WARN** | 아래 3절 | metrology |
| G2E5 | refine 최종 χ² RCWA 재계산 | PASS | (4자리 params) A 23 1.048/1.040, A 367 1.134/1.131, B 23 1.061/1.057, B 367 0.889/0.885 (≤ 0.8 %). 정답 χ² 1.0115/1.012, 0.9465/0.9465 | metrology |
| G2C1 | summary.json CRB 블록 독립 재계산 | PASS | 자체 RCWA 중앙차분 J(NOMINAL, DEFAULT_STEPS, res_w=0이라 한쪽 차분, 31회 풀이)와 자체 지표 Jacobian으로 계산했다. F = Jᵀ noise_cov⁻¹ J. KEY 11지표 최대 상대차: 15 no prior 4e-4, range prior 3e-4, 고전 11 2e-4, 고전 모델오차 total 2e-4 / bias_rms 3e-4. 판정 불일치 0. 자체 J vs sensitivity.json J ≤ 4.9e-4. 경량 모드(sensitivity.json J 사용)도 ≤ 0.75 % | metrology |
| G2C2 | 측정 구성 확장 CRB (crb_configs.json) | PASS | 4 구조 × 8 구성 × 31 지표 × prior 유/무에서 확인했다. ① 정보 추가 단조성: base ⊂ a, base ⊂ b, a ⊂ c, b ⊂ c, σφ 10 → 3 → 1 mrad에서 CRB가 증가한 경우 0건(최대 증가 0.0). ② prior ≤ no prior 위반 0. ③ SPEC G8 표가 모두 일치한다. 통과 개수 base 1/6, a 2/8, b 4·2·2 / 9·7·7, c 7/10. 대표값 4구성 × 4지표, c의 한계 밖 5개(swa·foot5·Lg_top5·Lg_gap2·Lg_spread), 구조 최악 3/12. ④ NOMINAL base = summary CRB (상대차 < 1e-3). config_jacobians(jones_params) 경로와 jacobian(simulate_params) 경로가 같은 값을 낸다 | metrology/manager |
| G2W-GV5w | Round 1 WARN 처리 | PASS(해소) | logic_expert.md 4절 정정 (nsub=200 최대 0.083 nm, 0.0000 nm 문구 철회) | logic |
| G2W-GD5 | Round 1 WARN 처리 | PASS(해소) | 계측 보고서 4절이 현재 smoke·본 DB(seed 0, layering 문자열)를 기술. Round 1 GD5 테스트도 이제 PASS | metrology |
| G2W-GD4 | Round 1 WARN 처리 | PASS(수용) | 계측 보고서 4절과 closure.json `closure_path`에 "u8 voxels는 스펙트럼에 쓰지 않는다"가 명시됐다. G2M3에서 폐루프가 float 경로임을 재확인했다. 바닥(0.62σ) 자체는 수용 | metrology/ml |
| G2W-GM4 | Round 1 WARN 처리 | PASS(수용) | 광학 보고서 7절 영향 평가: 단조 보정 시 스펙트럼 최악 0.17σ, 지표 편향 ≤ L0의 2 %, DB 재계산 불요 → 수용. k 비단조 자체는 남아 있다(GM4 테스트 WARN 그대로) | optics |
| G2W-GV7i | Round 1 WARN 처리 | PASS(수용) | 정보성(한계의 ~3 %) | logic |
| **G2W-GML5** | Round 1 WARN 처리 | **WARN**(잔여 1건) | 아래 3절 | ml |
| G2X-dash | 결과 JSON ↔ 대시보드 | 미검사 | `dashboard/`에 GAA 수치 없음. 대시보드 반영 후 Round 3 | dashboard |

---

## 2. 결함 (FAIL)

없음. Round 1 결함 **G-F1은 해소**됐다(G2O1, Round 1 GO2 회귀 PASS). 수정은 `gaa_voxel._transfer_fix`(비음수 보존 부피 보정)이다. 수정본이 DB 생성 전에 들어갔고, DB 행이 현재 코드로 1.7e-5σ까지 재현된다(G2D3). 따라서 **DB·라이브러리 재생성은 필요 없다**.

---

## 3. 경고 (WARN)

| ID | 담당 | 내용 | 재현 | 심각도 / 권고 |
|---|---|---|---|---|
| G2E3w | metrology / manager | SPEC G7의 "B가 유의하게 나은 지표" 분류 중 2개가 bootstrap 몬테카를로 오차 안의 경계에 있다. **Lg_gap2**(SPEC: 유의하지 않음)는 AB 파일 CI 상한이 +0.039이다. 그러나 독립 bootstrap(B=4000) 200회 중 35 %에서 상한 < 0(유의)이었고, 상한 중앙값은 +0.006이다. **Lg_gap3**(SPEC: 유의)는 AB 파일 상한이 −0.021이고, 200회 중 84 %에서 유의, 상한 중앙값은 −0.014이다. 다른 17개 지표의 판정은 시드와 무관하게 안정적이다(Lg_gap_mean 0 %, tisp_mean 100 % 등) | `-k G2E3` (40회 반복 내장). 200회 수치는 `heavy_measurements.G2E3_bootstrap_seed_robustness` | 낮음. 결론(형상 모델 확장이 가장 큰 몫, B 이득은 학습 분포 사전정보)은 바뀌지 않는다. G7 목록에서 Lg_gap2·Lg_gap3을 "경계(시드 의존)"로 표기할 것을 권장한다. 또는 B를 늘리거나 BCa/여러 시드 평균을 쓴다. 다중비교 보정을 하면 둘 다 비유의다 |
| G2E3p | metrology | `refine_compare_AB.json`을 만든 코드가 저장소에 없다(scripts·ocdvox에서 참조 0건). 값은 refine.json `per_sample` params(4 유효숫자 반올림)를 다시 voxelize해서 나온 것으로 재현된다(점추정이 내 재계산과 4자리까지 같음). 그래서 같은 방법의 3σ가 refine.json·summary.json과 최대 **1.9 %** 다르다(ml_to_15 t_gap2 0.1048 vs 0.1068, W_sh2 0.2518 vs 0.2493). 같은 반올림이 `gaa_04`의 A 출발점에도 있다. A는 classic_vs_ml.json의 4자리 params에서 출발하므로 행별 χ²_init이 고전 결과 χ²와 −1.4 %…+2.2 % 다르다. 중앙값은 1.6115 vs 1.586이다 | `-k G2E3` (`ab_vs_refine_3sigma_max_rel`) | 낮음(판정·결론 불변). AB 계산 코드를 `scripts/gaa_04_refine.py`(또는 별도 스크립트)에 넣고, 스크립트 사이 파라미터 전달을 full-precision(npz 또는 `rnd` 미적용 필드)으로 할 것. SPEC G7 "출발 χ² 고전 1.61"과 summary 고전 1.586의 차이도 이 반올림 때문이다 |
| G2W-GML5 | ml | GML5 라벨 정리는 대부분 반영됐다. 1절 머리 라벨, 8.4절 두 기준 대조표, 9절 대시보드 표기 규칙이 들어갔다. 8.4절 표의 주 기준 수치 42개는 metrics_test.json과 일치한다(≤ 0.0015). 그러나 2절 "물리 식별성 반영" 표에 무라벨 문장 하나가 남아 있다. "평가는 항상 `logic_metrics(extract_profile(frac))` vs `true_metrics(params)`"라는 문장인데, SPEC G1 주 기준(voxel 정답 추출)과 반대이다. 코드의 `final_evaluation`이 해석 정답 기준인 점(Round 1 GML5 테스트 WARN)은 라벨로 수용됐다 | `-k G2W` | 문서·낮음. 해당 문장을 "학습 로그는 true_metrics(params), 주 평가는 voxel 정답(SPEC G1)"으로 고칠 것 |

---

## 4. 정보 (결함 아님, 수치 근거만 기록)
- **폐루프 GOF**: ML voxel의 RCWA 폐루프 χ² 중앙값은 12.2(ml)와 11.6(refined)로, 정답 1.01보다 크다(재계산으로 확인). ML voxel은 노이즈 바닥까지 맞지 않는다. 15-파라미터 LM(A·B)을 거치면 ≈ 1이 된다(G2E5). 결과 해석의 문제이고 수치 오류는 없다.
- **metrics vs metrics_vs_fine 동일값**: metrics_test.json에서 33개 지표 중 17개(Lg_gap1–3, tisp_gap, res_w, cd_side 등)의 두 기준 3σ가 같다. 이 지표들은 voxel 정답 추출값과 해석 정답이 정확히 같다(max\|차\| = 0). 버그가 아니다.
- **CRB 평가점**: summary CRB의 NOMINAL은 res_w = 0, 즉 범위 경계이다. res_w Jacobian은 한쪽 차분이고, 경계에서는 CRB의 정칙 조건이 성립하지 않는다. 여기서 res_w 행 CRB는 내부점 근사로 읽어야 한다. crb_configs.json의 무작위 3구조는 내부점이다.
- **G-F1 수정의 부수 효과**: 수정 후 optical_layers는 Round 1 대비 같은 수준의 정확도를 유지한다. 전문가 보고는 exact 대비 최악 0.374σ이고, Round 1 GO3 경량 재실행도 PASS이다.

## 5. Round 1 WARN 처리 현황

| Round 1 ID | 처리 | 근거 |
|---|---|---|
| GV5w | 해소 | logic_expert.md 4절 정정 (v2.3, 0.083 nm 명시). Round 1 테스트가 이제 PASS로 기록 |
| GD5 | 해소 | gaa_metrology_expert.md 4절 갱신. Round 1 테스트의 seed 검사를 "--seed 0" 리터럴에서 "seed 0" 표기 허용으로 고쳤다(테스트 쪽 과잉 엄격 수정) |
| GD4 | 수용(문서화) | u8 바닥 0.62σ는 남는다. 정답·폐루프는 float 경로이다(closure.json `closure_path`, G2M3) |
| GM4 | 수용 | 광학 보고서 7절 영향 평가 (최악 0.17σ, 지표 ≤ L0의 2 %) |
| GML5 | 대부분 반영, 잔여 1건 | G2W-GML5 |
| GV7i | 수용(정보) | — |

## 6. 독립 계산 방법 메모
- **측정 재현**: `spectra.add_noise(test spectra, default_rng(2024), 1.0)`로 만들었고, examples.json의 measured와 비교했다(4자리 반올림 차 5e-5).
- **χ²**: `r = meas − sim`, `C = spectra.noise_cov(meas)`, `χ² = rᵀ solve(C, r) / 245`이다. 모듈 `gof`의 Cholesky 경로와 1e-14까지 같다.
- **지표·판정**: `logic_metrics(extract_profile(·))`(Round 1 GV5–GV7에서 검증) 위에 3σ = 3·RMSE(유한 행), L0/L1 판정, A1/A2/B 집계를 테스트 안에서 직접 구현했다.
- **물리 불가능성**: `scipy.ndimage.label` 6-연결로 계산했다. 고체(air < 0.5) 성분이 최하단 슬라이스에 닿는지, air(> 0.5) 성분이 최상단 슬라이스에 닿는지 봤다. 정답 voxel 400개에서 둘 다 0건이어서 판정 기준이 맞는지 확인했다. 시트 계수는 스택 중심 2×2 컬럼, z > 0에서 Si > 0.5인 구간 수이다.
- **CRB**: J는 NOMINAL ± DEFAULT_STEPS 중앙차분이다(res_w는 p0 → p0+h 한쪽). 지표 G도 같은 점에서 logic_metrics의 중앙차분으로 구했다. no prior는 pinv(F), range prior는 inv(F + diag(12/R²))이다. 고전 모델오차는 K = (J_fᵀC⁻¹J_f)⁻¹J_fᵀC⁻¹J_x, A = G_f K − G_x, E[vvᵀ] = μμᵀ + diag(R²/12)로 계산했다.
- **bootstrap**: 행 재표집 B = 4000, 차 d = 3σ_B − 3σ_A, 95 % 백분위 CI이다. 시드 안정성은 독립 반복 40회(테스트)와 200회(1회 측정)로 확인했다.

## 7. 다음 라운드(Round 3) 예정
대시보드 GAA 수치 ↔ results JSON 일치, G2E3p 수정 시 AB 재계산 확인, GML5 잔여 문장 정정 확인, (요청 시) 무작위 구조에서 CRB 독립 재계산과 φ=90°·위상 채널 Jacobian 표본 RCWA 재계산.
