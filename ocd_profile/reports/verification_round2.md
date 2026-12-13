# 물리 검증 보고서 — Round 2 (수정 확인 + DB·ML·OCD 결과 검사)

작성: ocd-physics-verifier · 기준: SPEC v1.3/v1.4 · 대상: F1–F3 수정본, `data/db.npz`·`data/voxels.npy` (N=4000), `models/`, `results/*.json`
대시보드용 결과: `results/verification.json` (Round 1+2+2b 최종 상태 64항목)

재현 테스트: `tests/test_physics.py` (53개, 단일 프로세스, RCWA는 파장 2–6개 또는 49개 1–3회만 사용).
```bash
cd /Users/soodaddy/claude-lesson/ocd_profile
.venv/bin/python -m pytest tests/test_physics.py -q -rfEw          # 전체: 부하 약 10에서 약 3분
.venv/bin/python -m pytest tests/test_physics.py -q -m "not rcwa"  # RCWA 없이: 약 45초
```
최초 실행 결과(Round 2): **52 passed, 1 failed (ML4b = 결함 F4), VerifierWarning 5건** (W3, R10L, ML3s, W7, ML6).

**Round 2b 갱신**: 매니저가 F4를 수정했다(03이 closure 행을 반복 순서로 저장, closure.json 재정렬, `_closure_order`는 정렬된 집합끼리 비교). ML4b는 이제 PASS다. 하이브리드 테스트 H1–H3, H5를 추가했다(7절). 현재 **57개 테스트 중 FAIL 0**, VerifierWarning 6건(H5 추가).

Round 2에서 바꾼 테스트
- R9–R12, D3, S1, S2: `spectra.simulate_spectrum` 실사용 경로(`voxel.optical_layers` + `rcwa`)를 검사한다. 비교 기준은 Round 1의 계면 정확 분할 스택(자체 구현)과 자체 Abeles 행렬이다.
- R10L: 구 슬라이스별 선형 ε 혼합 오차를 정보용 WARN으로만 기록한다(실패하지 않음).
- R8(W1): NV도 같은 계단의 32↔64 격자 차이가 1e-10 미만이어야 한다(기준 강화).
- D1: `data/db_smoke.npz`에 `layering` 메타가 없어(구버전) 테스트 안에서 6행 smoke DB를 새로 만들어 검사한다.
- D2: 전체 DB, float32 params에서 5행 재계산.
- S3–S5: 전체 DB를 쓴다.
- ML2–ML9: 결과 JSON을 독립적으로 다시 계산한다(아래 3절).

---

## 1. 요약표 (Round 1 → Round 2)

| ID | 항목 | R1 | **R2** | 핵심 수치 (기대 vs 실제) |
|---|---|---|---|---|
| V1–V7 | voxel 분율·부피·대칭·추출·z·회전·연속 | PASS | **PASS** | 변화 없음 (Round 1 수치 유지) |
| V8 | 불가능한 입력 거부 (F3) | FAIL | **PASS** | d_rec=−2, t_mask=−3, t_ox=180 모두 ValueError. DB 4000행 중 80행 표본 `validate_params` 통과 |
| M1–M4 | 물질상수 | PASS | **PASS** | 변화 없음 |
| T1–T6 | TMM | PASS | **PASS** | 변화 없음 |
| R1–R7 | RCWA 기본 물리 | PASS | **PASS** | 변화 없음 (F1 수정 후에도 ≤5e-15) |
| R8 / W1 | 평행이동 불변, 같은 계단 32↔64 격자 | PASS+WARN | **PASS** | NV 32↔64 **5.8e-16** (R1 7.7e-4–1.2e-3) |
| R9 | cd_top 0.02 nm 스텝 1차차분 최대/중앙 (실사용 경로) | FAIL | **PASS** | NV **1.03**, Laurent 1.03 (기준 ≤1.5. R1 NV 5.8) |
| R10 | 실사용 경로 vs 계면 정확 분할 기준, NV, 300/450/633 nm | FAIL | **PASS** | 정렬 8.6e-6σ, t_ox=97.5 **8.6e-5σ**, P_REF 6.2e-5σ, 마스크 계단 8 nm 3.8e-5σ (기준 <0.05σ. R1 42σ) |
| R10L | (정보) 구 슬라이스 선형 혼합 | FAIL | **WARN** | TMM [4.5, 4.5, 11.4, 35.5, 51.7]σ, NV t_ox=97.5 15σ. 더 이상 쓰지 않는 경로 |
| R11 | 무패턴 막, 계면이 슬라이스 안, 실사용 경로 vs 자체 Abeles (49파장) | FAIL | **PASS** | ≤**5.8e-12σ** (SiN 22.5/SiO2 100, 23.7/97.3, 31.15/131.42). 하위층 두께가 정확히 22.5/100 등으로 복원됨 |
| R12 | 계면 위치 3곳의 \|dS/dt_ox\| (실사용 vs 기준) | FAIL | **PASS** | 실사용 [33.96, 32.49, 31.70] = 기준 [33.96, 32.49, 31.70], 차 1.4e-5, max/min 1.07 (R1 NV 5.1) |
| W4 | NOMINAL이 격자 꺾임점 위 | WARN | **PASS** | top 132.9, t_ox 108.3, 리세스 −3.7. 슬라이스 경계와 1.3 nm 이상 떨어짐 |
| W2 | NV (2,2) 절단 오차 | WARN | **WARN** | NOMINAL에서 (5,5) 대비 S_65 최대 **8.4σ** (650 nm), 633 nm 7.7σ. (3,3) 3.3σ, (4,4) 0.38σ |
| S1, S2 | NCS 항등식·bare Si·원형 홀 (실사용 경로) | PASS | **PASS** | ≤1e-12 |
| S3 | 전체 DB N²+C²+S²=1 | PASS | **PASS** | 9.9e-8 (float32) |
| S4, S5 | 노이즈 통계, 정답 χ²≈1 (전체 DB) | PASS | **PASS** | 공분산 편차 ≤5 %, 평균 χ² 1.00 |
| D1 | smoke DB | PASS | **PASS** | 기존 파일은 구버전(layering 없음). 새로 만든 6행: 메타 일치, 재계산 float32 1 ulp 이내 |
| D2 | 전체 DB (N=4000) | SKIP | **PASS** | 아래 2절 |
| D3 | FD 자코비안 h vs h/2 (실사용 경로) | FAIL | **PASS** | t_ox **0.005 %**, cd_top **0.023 %**, ell 0.0002 % (기준 ≤0.5 %. R1 3.0/4.1 %) |
| D4 | LM 무노이즈 정답 복원 (실사용 경로) | PASS | **PASS** | 오차 ≤4e-8 nm |
| W5 | float32 params 재현 | WARN | **PASS** | 재계산 float64와 저장값 차 최대 3.0e-8 = float32 반올림 (5행) |
| ML1, MLR | ml.py 헬퍼·누수 코드 리뷰 | PASS | **PASS** | n_train 3200 = DB train split |
| W6 | 잠재 보정 가중 대각 | WARN | **WARN** | 미수정. 아래 ML6과 연결됨 |
| ML2 | 테스트 지표 재계산 (400행) | – | **PASS** | 아래 3.1 |
| ML3 | 예측 분율의 물리적 불가능성 | – | **PASS** | 아래 3.2 |
| ML3s | 재료 순서 연성 위반 | – | **WARN** | 최대 4.8 % |
| ML4 | 폐루프 χ² 재계산 | – | **PASS** | 아래 3.3 |
| ML4b | closure.json 행-χ² 정렬 | – | **FAIL → PASS (2b)** | F4 수정 확인 |
| ML5 | 고전 OCD χ² 재현 | – | **PASS** | 아래 3.4 |
| W7 | 고전 적합 파라미터 4자리 반올림 | – | **WARN** | 재계산 χ² 1.155 vs 1.025 |
| ML6 | ML 폐루프 χ²≈33의 원인 | – | **WARN** | 모델 한계로 판정 (3.3) |
| ML7 | 노이즈 강건성 단조성 | – | **PASS** | 3.5 |
| ML8 | 감도·CRB 타당성 | – | **PASS** | 3.6 |
| ML9 | summary.json = 상세 파일 | – | **PASS** | 3.7 |
| W8 | metrics_test param_rmse 라벨 | – | **WARN** | 3.7 |
| W3 | Si3N4 UV k=0 | WARN | **WARN** | 문서화된 단순화 |

집계(`results/verification.json`): Round 2 당시 58항목 PASS 49 · FAIL 1 · WARN 8. **Round 2b 최종 64항목: PASS 55 · FAIL 0 · WARN 9 · SKIP 0** (F4 해소 + H1–H6).
Round 1 결함 F1, F2, F3은 모두 해소됐다. W1, W4, W5도 해소됐다.

---

## 2. 전체 DB (`data/db.npz`, `data/voxels.npy`) — D2

| 검사 | 결과 |
|---|---|
| 형상·dtype | spectra (4000,5,49) f32, params (4000,13) f32, voxels (4000,40,32,32,4) uint8 |
| NaN·범위 | NaN 0. R∈[0,1], \|N,C,S\|≤1, params가 PARAM_LO/HI 안 |
| N²+C²+S²=1 | 최대 편차 9.9e-8 (float32) |
| seed 재현 | params = `sample_params(rng(0), 4000)` (float32 비트 일치). split = `make_split(4000, 0)` |
| split | 3200/400/400. 구조 중복 0. split 간 누수 0 |
| 메타 | factorization=nv, harmonics=(2,2), **layering=optical_layers/material** (= `spectra.LAYERING`) |
| voxel | 8행이 `rint(voxelize·255)`와 ≤1 count 차이. x·y 대칭 비트 일치. 전 4000행 uint8 합 255±1 |
| 재계산 | 무작위 5행(2549, 578, 381, 1303, 3177), 실사용 경로 49파장: float32로 바꾸면 저장값과 1 ulp 이내. float64 차 최대 **3.0e-8** |

요청한 "~1e-10 일치"는 저장 스펙트럼이 float32라 도달할 수 없다(값 ≈0.5의 ulp는 6e-8). 그래서 기준을 "float32 반올림 1 ulp"로 두었다. 재계산 자체는 결정적이다.

---

## 3. ML·OCD 결과 독립 검사

### 3.1 테스트 지표 재계산 (ML2)
- `03_evaluate.py`와 같은 "측정" 스펙트럼을 다시 만들었다. `add_noise(S_true, default_rng(summary.seed = 0))`를 썼다.
  - 주의: 스크립트 기본값은 `--seed 2024`이지만 실제 실행은 seed 0이었다. summary.json에 기록돼 있다.
- `models/`를 로드해 400행 전체를 예측했다. 예측은 결정적이었다(반복·스레드 수 변경 시 차이 0).

| 방법 | 항목 | 재계산 | metrics_test.json |
|---|---|---|---|
| ml_direct | IoU / D_eq RMSE z>0 / bias | 0.97678 / 1.7608 / −0.1030 | 0.9768 / 1.761 / −0.103 |
| | t_mask / t_ox / d_rec / top_z RMSE | 0.659 / 0.6285 / 0.9471 / 0.3891 | 같음 |
| ml_refined | IoU / D_eq / bias | 0.97690 / 1.7896 / −0.1261 | 0.9769 / 1.790 / −0.1261 |

- 정답 profile을 `voxelize(params)` 대신 저장된 uint8 voxel로 뽑아도 D_eq RMSE 차이는 4e-5 nm다.

### 3.2 예측 분율의 물리적 불가능성 (ML3, refined, 400행)

| 검사 | 예측 | 정답(참고) | 판정 |
|---|---|---|---|
| 분율 합 오차 / 최소값 | 2.4e-7 / 0 | – | PASS |
| x·y 거울 대칭 | 비트 일치 | – | PASS |
| 떠 있는 고체 (고체>0.5 voxel 중 기판과 연결 안 된 것, 주기 경계) | 0 | 0 | PASS |
| 홀에서 7.5 nm 이상 떨어진 막 컬럼, 스택 상단−5 nm 아래의 air | 최대 0.0100 (p99 0.0016) | 0 | PASS |
| 같은 컬럼 z<0(기판)의 air | 최대 5.8e-5 | 0 | PASS |
| 스택 위(코너 air>0.99) 고체 분율 | 최대 0.0125 | 0.0047 | PASS |
| 재료 순서 위반 (같은 컬럼에서 아래 물질이 위 물질 위에 존재) | 최대 0.048, p99 0.029, 중앙 9e-4 | 0 | WARN (ML3s) |

- 순서 위반은 모두 SiO2 흔적이 SiN 위에 나타나는 형태이고 크기는 수 %다. 예: row 77, z=137.5, 마스크 홀 가장자리. 디코더의 계면 번짐이며, 구조적으로 불가능한 출력은 아니다.
- "홀이 아닌 컬럼의 Si 아래 air"를 단순 컬럼 규칙으로 보면 정답에서도 0.27이 나온다. 홀 가장자리 voxel은 리세스 air와 Si를 측면으로 함께 담기 때문이다. 그래서 홀 밖 컬럼으로 한정해 검사했다.

### 3.3 폐루프 χ² 재계산과 원인 판정 (ML4, ML6)
- `closure.json`의 ml_* χ² 목록은 03의 반복 순서(사례 8개 → seed 7 순열)를 따른다. 이 순서를 복원해 행을 짝지었다(F4 참조).
- 예측 frac을 `spectra.simulate_spectrum`으로 다시 계산했다.

| row | refined χ² (재계산 / JSON) | direct χ² (재계산 / JSON) | 정답 χ² | 층 수 | 부피 잔차 | spec 모드 χ² | 구 슬라이스 χ² | clean 후 χ² | 정답+ML 막두께 오차만 | 정답+ML 평균 CD 오차만 | 대리모델 χ² (보정 후) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 77 | 13.560 / 13.56 | 21.763 / 21.76 | 0.902 | 255 | 1.0e-4 | 13.49 | 79.3 | 14.08 | **31.0** | 57.4 | 0.69 |
| 396 | 22.631 / 22.63 | 12.542 / 12.54 | 1.041 | 229 | 2.4e-4 | 23.01 | 17.6 | 23.99 | 2.1 | 3.8 | 0.39 |
| 0 | 45.102 / 45.10 | 50.635 / 50.63 | 1.019 | 262 | 1.5e-4 | 44.98 | 112.5 | 42.33 | **282.4** | 419.0 | 0.92 |
| 15 | 29.963 / 29.96 | 11.796 / 11.80 | 0.958 | 231 | 1.1e-4 | 34.36 | 26.1 | 31.40 | **12.9** | 5.8 | 0.15 |

- **정답 구조**: 정답 voxel을 다시 계산하면 DB 스펙트럼과 같고(χ² 차 <1e-6), 정답 χ²는 0.90–1.04다. 폐루프 χ² 중앙값 0.987도 재현했다.
- **판정: ML 폐루프 χ² ≈ 33은 평가 버그가 아니라 실제 모델 한계다.** 근거는 다음과 같다.
  1. 재계산 χ²가 JSON과 4자리까지 같다. 정답은 같은 경로에서 χ²≈1이다. 장부 처리 오류는 없다.
  2. 예측 frac의 층 분할은 부피를 보존한다(잔차 ≤2.4e-4). spec 모드도 같은 크기(13–34)이고, 작은 분율을 정리(clean)해도 ±10 %만 바뀐다. 층 분할 방식이 만든 인공물이 아니다.
  3. ML이 실제로 내는 오차 크기(막두께 0.07–1.4 nm, D_eq 평균 −0.3 – −1.7 nm)를 **정답 구조에 그대로 넣기만 해도** χ²가 2–282가 된다. 노이즈 σ_NCS≈1.7e-3에서 이 정도 오차는 분명히 관측된다. 고전 CRB(3σ)는 t_ox 0.15 nm, ML t_ox RMSE는 0.63 nm다. 즉 ML의 정밀도는 노이즈 한계보다 한 자릿수 거칠다. χ²≈33은 이 거칠기에 맞는 값이다.
  4. 원인은 ML 내부의 정방향 대리모델 F의 오차다. `models/voxel_ocd_stats.json`에서 σ_F/σ_noise는 중앙값 **3.1**이다(R 1.4–1.5, N·C·S 3.6–5.9). mean((σ_F/σ_noise)²) = 74다.
     - 잠재 보정은 F에 맞춰 대리 χ²를 0.15–0.9까지 낮춘다. 그러나 RCWA χ²는 낮아지지 않는다. refined 중앙값 34.85 vs direct 32.68이고, 48행 중 21행에서 오히려 나빠졌다.
     - 보정 가중 W = 1/(σ_noise² + σ_F²)가 σ_F를 포함하므로 대리 χ²는 RCWA χ²와 비교할 수 없다(W6).
- 고전 OCD(χ² 중앙 1.40)와 차이가 나는 이유는 다음과 같다. 고전 방법은 RCWA로 χ²를 직접 최소화하므로, 모델 오차를 관측되지 않는 방향으로 보낸다. ML은 스펙트럼 일치를 RCWA로 확인하지 않는다.
  - 개선 방향(ML 담당): 13-파라미터 하이브리드 LM, F의 정확도 향상, RCWA-in-the-loop voxel 보정. OCD 전문가의 04_hybrid가 이 방향이다.
- 참고: 예측 frac은 슬라이스마다 모든 물질이 조금씩 섞여 있어 `optical_layers`가 229–262층을 만든다(정답은 약 28층). RCWA 비용이 약 8배 든다.

### 3.4 고전 OCD (ML5)
- 사례 8개(77, 396, 344, 203, 206, 194, 19, 15) 모두 확인했다.
  - examples.json의 measured는 재생성한 S_meas와 4자리 반올림 이내로 같다(≤1.3e-4).
  - 저장된 `classic_rcwa`의 χ²는 closure/classic_vs_ml 값과 0.4 % 이내로 같다(예: 1.328 vs 1.324).
  - 고전 모델의 고정 파라미터 bow_amp, a2–a4는 모두 0이다.
- 저장된 `params_classic`를 RCWA로 다시 계산했다.
  - row 344: χ² 1.155 (적합 1.025)
  - row 77: 1.552 (1.324)
  - row 206: 1.913 (1.796)
  - 이 증가분은 JSON 4자리 반올림 때문이다. 예: t_ox 133.7은 0.05 nm 반올림이고, t_ox 감도 236 σ/nm다. 적합 자체가 틀린 것은 아니다(W7).
- 고전 χ² 중앙 1.40 > 정답 0.99이고, χ²와 bow의 상관은 0.56이다(oracle 0.62). 사다리꼴 모델 오차로 일관되게 설명된다. 라이브러리 탐색 실패는 24개 중 1개다.

### 3.5 노이즈 강건성 (ML7)
- level 0/1/2/4에서 D_eq RMSE는 다음과 같다. 세 방법 모두 단조 비감소이고, IoU는 단조 비증가다.
  - ml_direct: 1.743 / 1.766 / 1.804 / 1.995
  - ml_refined: 1.772 / 1.797 / 1.841 / 2.034
  - ml_params: 2.957 / 2.962 / 2.962 / 3.059
- level 1 값은 metrics_test와 0.05 nm 이내로 같다(독립 노이즈 추출).
- level 0과 1의 차이(0.02 nm)가 매우 작다. ML 오차는 노이즈가 아니라 모델이 지배한다. 3.3의 판정과 일치한다.

### 3.6 감도·CRB 타당성 (ML8)
- CRB 순서가 모두 성립한다.
  - 단일 파라미터 ≤ 주변(marginal)
  - prior 포함 ≤ prior 없음
  - prior CRB ≤ 3·range/√12
- 고전 7-파라미터 CRB 3σ는 모두 범위의 5.1 % 이하다(d_rec 0.41 nm 최대). 13-파라미터 관측 불가 방향은 3개다(√고유값 0.036, 0.072, 0.248 < 1).
- 관측 불가 방향은 물리적으로 타당하다. 범위 정규화 고유벡터를 물리 단위로 바꿔 보면 다음과 같다.
  - 막두께·ell 성분이 2e-3 이하다. 즉 막은 관측된다.
  - 마스크 직경 변화(cd_top + mask_dcd)가 0이다.
  - 산화막 홀 면적 변화의 0차·1차 축 모멘트(홀 부피, 무게중심)는 cd_top 변화 대비 ≤0.03이다(가장 약한 두 방향).
  - 따라서 서브파장 홀에서 관측되지 않는 것은 "부피와 중심을 보존하는 고차 직경 굴곡"(bow, a2–a4, bow_pos/w의 조합)이다. SPEC §5의 물리 사실 ③과 맞는다.
- t_mask–t_ox 상관 −0.98(13-파라미터) / −0.94(고전)는 광학 두께 보상으로 설명된다. 스택 상단 높이는 잘 결정된다.

### 3.7 summary.json 대조 (ML9) 및 라벨
- test_set, classic_subset의 n, IoU, D_eq RMSE/bias, 막 RMSE를 대조했다.
- closure 중앙값(목록에서 다시 구한 값 포함), truth χ², noise sweep, bow 층별 값, CRB(13-prior, 고전 7), weak 목록, layering/factorization도 대조했다.
- **불일치 0**이다.
- W8: `metrics_test.json`과 `classic_vs_ml.json`에서 ml_direct, ml_refined의 `param_rmse`/`param_bias`는 회귀 헤드 params_hat 값이다. 그래서 ml_params와 똑같다. voxel 경로의 파라미터 오차로 읽힐 수 있어 라벨 수정을 권장한다.

---

## 4. 결함 (FAIL)

### F4 [minor, Round 2b에서 해소] closure.json의 ml_* χ² 목록이 `rows`와 순서가 다르고, 대시보드가 행 번호를 잘못 붙인다
- **담당**: `scripts/03_evaluate.py` (OCD 전문가)
  - `clo = dict(n=..., rows=sorted(closure_rows), ...)`
  - ml_* 블록에 행별 `rows`가 없다.
- 연관: `dashboard/build_datasets.py:ds_closure`의 `rr = v.get("rows") or allrows` (대시보드 담당)
- **재현**: `.venv/bin/python -m pytest tests/test_physics.py -q -k ML4b`
- **기대**: `methods.ml_refined.chi2[k]`가 `rows[k]` 행의 χ²여야 한다. 또는 방법마다 자기 `rows`를 가져야 한다.
- **실제**:
  - `rows`는 정렬돼 있다: [0, 9, 14, 15, …].
  - ml_* χ²는 03의 반복 순서다: [77, 396, 344, 203, …].
  - 예: `chi2[0]` = 13.56은 row 77의 값이다(재계산 13.560). 그러나 row 0으로 표시된다. row 0의 실제 χ²는 45.10이다.
  - classic/oracle 블록은 자체 `rows`가 있어 정상이다.
- **영향**: 대시보드의 행별 폐루프 χ²(strip plot, 표)에서 행 라벨이 틀리다. 중앙값, 평균, p90 등 집계값과 summary.json은 영향이 없다.
- **수정 제안**: 03에서 `rows=list(closure_rows)`(반복 순서)로 저장하거나, ml_* 블록에도 `rows=closure_rows`를 넣는다. 다시 계산할 필요 없이 JSON 후처리로 고칠 수 있다.

---

## 5. WARN

| ID | 담당 | 내용 | 근거 |
|---|---|---|---|
| ML6 | ml.py | ML 폐루프 χ²≈33은 모델 한계다. 대리모델 F 오차 σ_F가 노이즈의 3–6배이고, 잠재 보정이 RCWA χ²를 개선하지 못한다 | 3.3. 고전/하이브리드와 비교할 때 "χ² 33 = 스펙트럼 불일치"라고 명시해야 한다 |
| W2 | rcwa.py / SPEC | NV (2,2) 절단 오차가 NOMINAL에서 S_65 최대 8.4σ(650 nm)다. 광학 보고서 표 (c)의 "λ≥400 NCS ≤3e-3"보다 약 4배 크다(\|ΔS\| 1.3e-2 @633–650 nm). (3,3)은 3.3σ, (4,4)는 0.38σ | 재현: `spectra.simulate_jones(voxelize(recipe.NOMINAL), harmonics=h, wl=[450,550,575,600,633,650,700,750])`, h=(2,2)…(5,5), 차이/`noise_sigma`. DB 내부는 일관적이다. 실측 적용 시에는 (4,4) 이상이 필요하다 |
| W6 | ml.py | 잠재 보정 가중이 대각이고 σ_F를 포함한다. 그래서 대리 χ²(0.15–0.9)가 실제 적합도를 과대평가한다 | 3.3 |
| W7 | 03_evaluate.py | examples.json의 고전 적합 파라미터가 4자리 반올림이다. 재계산 χ²가 +0.13–0.23 커진다 | 3.4 |
| ML3s | ml.py | 예측 frac에서 재료 순서 연성 위반이 최대 4.8 %다(SiO2 흔적이 SiN 위) | 3.2 |
| W8 | 03_evaluate.py | ml_direct/refined의 param_rmse 라벨이 실제로는 회귀 헤드 값이다 | 3.7 |
| R10L | (구 경로) | 정보용. 선형 혼합은 막 TMM에서 51.7σ, NV에서 15σ 오차를 냈다. 현재 경로에서는 해소됐다 | R10L |
| W3 | materials.py | Si3N4 UV k=0 (문서화됨) | M3 |
| 참고 | data/ | `data/db_smoke.npz`, `voxels_smoke.npy`는 v1.3 이전 광학 모델(layering 메타 없음)이다. 사용하지 않거나 다시 만드는 것을 권장한다 | D1 |

---

## 6. 작성자 자가검증과 다른 점
- 광학 보고서 §8의 F1 수용 기준(R9 1.03, D3 0.023 %/0.000 %/0.005 %, W1 5.6e-16)은 독립 테스트로 그대로 재현됐다.
- voxel 보고서 v1.3의 material 모드 "정확 분할 대비 0σ"도 재현됐다(≤8.6e-5σ, 무패턴 ≤6e-12σ).
- 다만 광학 보고서의 NV (2,2) 수렴 요약은 NOMINAL 구조의 600–700 nm S_65에 대해 약 4배 낙관적이다(W2).
- metrology §8의 W5 수정(float32 params로 시뮬레이션)과 W4(NOMINAL 이동)를 확인했다.
- §9의 프로파일 std가 앙상블(epistemic)만 담는다는 주의는 3.3 결과와 맞는다. 실제 오차는 대리모델 한계가 지배한다.

---

## 7. Round 2b — 하이브리드 레서피 (`scripts/04_hybrid.py` → `results/hybrid.json`)

주장값(metrology §10, classic 부분집합 24행): D_eq RMSE z>0 **0.83 nm**, IoU **0.994**, 폐루프 χ² 중앙 **0.97**.
`hybrid.json`, `summary.json['hybrid']`에서 0.8313 nm / 0.9937 / 0.9677을 확인했다(H3).

재현:
```bash
.venv/bin/python -m pytest tests/test_physics.py -q -k "H1 or H2 or H3 or H5"   # H2는 RCWA LM 1행, 약 70초
```

| ID | 항목 | 판정 | 근거 |
|---|---|---|---|
| H1 | 누수 없음 | PASS | 아래 (1) |
| H2 | RCWA 재계산 χ² (3행) | PASS | 아래 (2) |
| H3 | D_eq RMSE 재계산 (3행) + JSON 일치 | PASS | 아래 (3) |
| H4 | 적합 파라미터의 물리적 타당성 | PASS | 아래 (4) |
| H6 | 오차가 베이즈 CRB와 같은 수준 | PASS | 아래 (3) |
| H5 | 공정성 단서 | WARN | 아래 (5) |

**(1) 누수 (H1)**
- prior σ_cal은 val split의 앞 96행(test와 겹침 0)에 독립 노이즈(seed+555)를 넣어 구한다. 투영 결과와 val 정답의 오차 RMS로 정의된다.
- 4 프로세스로 같은 절차를 처음부터 다시 실행했다. 13개 σ가 hybrid.json과 상대 3.6e-4 이내(4자리 반올림 수준)로 같았다.
- 측정 스펙트럼은 03과 같은 seed 0 노이즈다. examples.json measured와 2e-4 이내로 같다.
- 평가 행은 classic_vs_ml.json의 24행과 같다.
- 적합 단계는 정답을 쓰지 않는다.
  - 코드상 hybrid 작업에는 `S_meas[i]`, 투영값, σ만 들어간다.
  - 정답에 접근하지 않는 내 독립 경로(ML 예측 → `project_to_params` → `refine`)로 같은 결과를 재현했다(H2).
- 참고: 24행 중 8행은 03이 정답 기준으로 고른 사례(최악 ML 사례 등)다. 그러나 모든 방법이 같은 행을 쓰므로 비교의 공정성에는 영향이 없다.

**(2) RCWA 재계산 χ² (H2)**: 정답 없는 경로로 3행을 재적합하고, 적합된 params를 `simulate_params`로 다시 계산했다.

| row | χ² 재계산 | hybrid.json | 초기 χ² (재현/JSON) | prior χ² (재현/JSON) |
|---|---|---|---|---|
| 15 | 0.9105 | 0.9105 | 28.92 / 28.92 | 0.427 / 0.4272 |
| 392 | 1.0245 | 1.024 | 36.52 / 36.52 | 2.198 / 2.198 |
| 356 | 0.9693 | 0.9693 | 4.361 / 4.361 | 0.528 / 0.5276 |

**(3) D_eq RMSE z>0 (H3, H6)**
- 정답은 `extract_profile(voxelize(true))`로 구했다.
  - row 15: 0.5414 nm, row 392: 0.4497 nm, row 356: 0.4214 nm. 모두 hybrid.json 값과 같다.
- 같은 점에서 데이터와 ML prior를 합친 베이즈 CRB를 계산했다(Fisher + diag(1/σ_cal²)를 D_eq로 전파). 1σ RMS는 0.85 / 0.64 / 0.60 nm다.
  - 실제 오차는 CRB와 같은 수준이고, 지나치게 작지 않다. 정답이 새어 들어간 징후가 없다.
  - 24행 샘플별 중앙값은 0.62 nm, 전체 RMSE는 0.83 nm다.
  - prior만 쓴 CRB는 5 nm다. 즉 프로파일 정확도는 대부분 스펙트럼 데이터에서 나온다.

**(4) 물리적 타당성 (H4)**
- 3행의 적합 params는 모두 생성 범위 PARAM_LO/HI 안에 있다(FIT 범위보다 좁은 범위).
- `voxel.validate_params`도 통과한다.
- 24행 χ²는 모두 2 미만이고(최대 1.21), 중앙값 0.968은 정답 노이즈 바닥 0.983과 같다.

**(5) 공정성 단서 (H5, WARN)**
- metrology §10 해석 2의 서술은 정확하다. 내용은 다음과 같다.
  - 하이브리드의 13-파라미터 생성기는 정답과 같은 모형 족이라 모델 오차가 원천적으로 없다.
  - classic(사다리꼴)에는 모델 오차가 있다.
  - 실제 형상이 생성기 밖이면 투영 단계에서 모델 오차가 생긴다.
- 수치도 이를 뒷받침한다.
  - classic_oracle(정답 근방에서 시작한 사다리꼴)의 χ² 중앙은 1.34이고 bow와 상관 0.62를 보인다. 하이브리드는 0.97로 노이즈 바닥이다.
  - near-trapezoid 3행에서는 classic 0.61 nm가 하이브리드 1.35 nm보다 좋다.
- 덧붙일 단서가 하나 있다. ML prior(σ_cal)와 ML 자체도 같은 생성기 분포(train/val)에서 학습·보정됐다. 즉 하이브리드의 이점은 "분포 내(in-distribution)" 결과다. classic에는 이런 데이터 기반 prior가 없다.
- 결함 수준은 아니다. 다만 이 단서는 보고서에만 있다. 대시보드 입력인 `hybrid.json`(recipe.justification)과 `summary.json['hybrid'].description`에는 없다. 그래서 0.83 nm 헤드라인이 단서 없이 표시될 수 있다.
  - 담당: OCD 전문가(04_hybrid.py), 대시보드 전문가
  - 제안: `caveat` 필드를 추가하고 대시보드에 표기한다.
