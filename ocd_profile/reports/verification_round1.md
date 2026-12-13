# 물리 검증 보고서 — Round 1 (모듈 검사)

작성: ocd-physics-verifier · 기준: SPEC v1.2 · 대상: `ocdvox/voxel.py, materials.py, tmm.py, rcwa.py, spectra.py, database.py, recipe.py, ml.py(코드 리뷰)`, `scripts/`
ML 결과·대시보드·전체 DB(`data/db.npz`)는 Round 2에서 본다. 이 보고서를 쓰는 시점에 DB 생성은 1250/4000이었다(시스템 부하 때문에 ETA 약 55분). 그래서 `test_D2_full_db`는 skip했다.

재현 테스트: `tests/test_physics.py` (42개 테스트, 단일 프로세스, RCWA는 파장 2–6개와 (2,2)만 사용).
```bash
cd /Users/soodaddy/claude-lesson/ocd_profile
.venv/bin/python -m pytest tests/test_physics.py -q -rA          # 전체: 부하 45에서 약 2.5분
.venv/bin/python -m pytest tests/test_physics.py -q -m "not rcwa" # RCWA 없이: 약 30초
```
최종 실행 결과: **35 passed, 6 failed, 1 skipped, VerifierWarning 2건**. 실패 6건의 근본 원인은 3가지다(아래 결함 F1–F3).

검증 원칙: 기준값은 모두 작성자 코드와 따로 만들었다.
- 자체 Fresnel 식, Abeles 특성행렬, SPEC 수식으로 직접 구현한 해석 프로파일과 부피 적분
- 문헌 표: Green 2008 전사 확인, Aspnes & Studna 1983 독립 대조, Malitson
- 2차 EMT
- "계면을 정확히 분할한 층 스택" 기준 모델: 같은 구조를 수직 혼합 없이 RCWA로 계산한다

작성자 자체 검증 스크립트는 실행하지 않았다.

---

## 1. 요약표

| ID | 항목 | 판정 | 핵심 수치 (기대 vs 실제) |
|---|---|---|---|
| V1 | 분율 합=1, 0≤f≤1 (랜덤 24개 + LO/HI/특수 4개) | PASS | max\|Σ−1\| < 1e-6 |
| V2 | 부피 보존 (자체 해석 적분 대비) | PASS | 상대오차 max 4.6e-7 (박스 부피 기준) |
| V3 | x·y 거울 대칭 | PASS | 비트 단위로 같음 |
| V4 | 추출 profile vs 자체 해석 profile (순수 슬라이스) | PASS | max 0.155 nm (LO 경계, D≈4 voxel). 일반 구조는 ≤0.07 nm. 막두께 ≤1e-4 nm |
| V5 | 슬라이스 순서/z 좌표, 코너 컬럼 막 분율 = 정확한 겹침/DZ | PASS | 1e-6 이내 |
| V6 | 90° 회전(전치) = ell↔1/ell 재생성 | PASS | 1.2e-14 |
| V7 | 계면이 슬라이스 경계를 넘을 때 frac 연속 | PASS | 0.01 nm 스텝 L1 변화가 일정함 |
| **V8** | 물리적으로 불가능한 입력 거부 | **FAIL (F3)** | d_rec=−2 → 산화막 안 Si 0.286; t_mask=−3 → 산화막 코너 air 0.538; top>Z_TOP → 조용히 잘림 |
| M1 | Si n,k 문헌값 (300/400/500/633/800 nm) | PASS | Green 표 전사 오차 0. Aspnes 대비 n ≤1.5 %, k 비 0.5–1.2 |
| M2 | SiO2(Malitson), Si3N4(Philipp) | PASS | SiO2 \|Δn\| < 3e-4. Si3N4 n(633)=2.010, n(400)=2.073 |
| M3 | k≥0, 무흡수 물질 k=0, Im ε≥0 | PASS (WARN W3) | Si3N4 UV k=0은 문서화된 단순화 |
| M4 | 분산 형태 | PASS | SiO2·Si3N4 정상분산. Si ε2 피크 292 nm(4.25 eV, E2), 362 nm(3.43 eV, E1). n 최대 370 nm |
| T1 | 단일 계면 Fresnel (자체 식) | PASS | ≤8e-16. 수직입사 r_p=−r_s |
| T2 | 브루스터각 r_p≈0 | PASS | SiO2 55.54°, Si3N4 63.55°에서 \|r_p\| ≤ 1.2e-16 |
| T3 | 무손실 R+T=1 | PASS | ≤1.2e-15 (0/40/70°, s,p) |
| T4 | 두께 0 층 무효, 반파장(absentee) 층 무효 | PASS | ≤3.5e-16 (0°, 50°) |
| T5 | 다층 vs 자체 Abeles 특성행렬 | PASS | ≤9.6e-16 |
| T6 | bare Si Ψ,Δ (65°, 633 nm) | PASS | Ψ=17.703°, Δ=180.355° (exp(−iωt)). Aspnes N으로 구하면 Ψ=17.757° |
| R1 | 균일 스택 RCWA = TMM (복소값, 빠른 경로/급수 경로) | PASS | ≤3.4e-15. 교차편광 ≤9e-16 |
| R2 | 패턴 엔진, 광학적으로 균일한 층(같은 ε을 가진 복제 물질, 비중심 타원) | PASS | NV와 Laurent 모두 ≤1.6e-15 |
| R3 | p≡x 매핑: 선형 격자 EMT | PASS | Ryy = TE 2차 EMT(오차 0.05 %). Rxx는 TM 쪽(0.01703 vs TM 0.01768, TE 0.01390) |
| R4 | 무손실 에너지 보존 ΣR+ΣT=1 (주기 120, 400 nm, 회절 차수 최대 7개) | PASS | ≤3.6e-15 (NV, Laurent) |
| R5 | 흡수 구조 수동성, 0차 효율 = \|J\|² | PASS | R+T ≤ 1, 차이 1.1e-16 |
| R6 | φ=0 ↔ φ=90° + 전치(ell↔1/ell), Rxx↔Ryy 교환, φ↔−φ 거울, 상호성 \|r_sp\|=\|r_ps\| | PASS | ≤5e-15 (NV, Laurent) |
| R7 / S2 | 원형 홀 θ=0에서 Rxx=Ryy, r_pp=−r_ss | PASS | ≤4e-15 |
| R8 | 비정수 측면 평행이동 불변 (2× 업샘플 후 반 voxel 이동) | PASS (WARN W1) | roll 불변 ≤6e-15. Laurent 32↔64 격자 2.5e-16. **NV 32↔64 격자 7.7e-4–1.2e-3** |
| **R9** | 연속 파라미터 변화에 매끄러움 (cd_top 0.02 nm 스텝) | **FAIL (F1)** | 1차차분 최대/중앙값: Laurent 1.03, **NV 5.8** (탐색 실행에서는 10.5) |
| **D3** | FD 자코비안 안정성 (h vs h/2) | **FAIL (F1)** | NV cd_top 3.0 %, ell 4.1 % / Laurent 0.04 %, 0.0 % (기준 1 %) |
| **R10** | voxel 수직 혼합 vs 계면 정확 분할 (같은 구조) | **FAIL (F2)** | 계면이 정렬된 경우 차이 <1e-6(기준 모델 정상). t_ox=97.5: **NV 42σ**, Laurent 5.5σ |
| **R11** | (패턴 없음, TMM만) 부분 슬라이스 선형 ε 혼합 | **FAIL (F2)** | 채널별 [4.5, 4.5, 11.4, 35.5, **51.7**] σ |
| **R12** | 계면 위치에 따른 감도 \|dS/dt_ox\| | **FAIL (F2)** | max/min: **NV 5.1**, Laurent 1.06 |
| R수렴 | harmonics (1,1)→(2,2)→(3,3), NV | WARN (W2) | (2,2)→(3,3) 변화 최대 5.8σ (R 6.4e-3, 300–800 nm) |
| S1 | N²+C²+S²=1, bare Si 전 경로(전부 Si인 voxel) | PASS | ≤1e-12. Ψ=17.70°, Δ∈(180°,181°) |
| S3 | smoke DB에서 N²+C²+S²=1 | PASS | 8.6e-8 (float32) |
| S4 | 노이즈 모델 통계 (2만 샘플) | PASS | 경험 공분산 vs noise_cov 최대 편차 2.3 %. 백색화 후 평균 χ² 0.9995. σ_R/(0.2 %R+5e-4)=0.90–0.94. σ_NCS=1.70–1.77e-3. level 2 → 2.006배 |
| S5 | 정답 구조 χ² ≈ 1 | PASS | 평균 0.999 (1280 실현, 기대 표준오차 0.0025) |
| D1 | smoke DB 일관성 | PASS (W5) | 파라미터·split이 seed로 재현됨. split 간 중복 0. uint8 voxel = voxelize (차이 0 count). 재계산 차이 ≤4.6e-6 |
| D2 | 전체 DB (N=4000) | SKIP | 생성 중. Round 2에서 같은 테스트를 다시 실행 |
| D4 | LM이 무노이즈 자기 데이터에서 정답 복원 (t_ox+1.5, cd_top−2, ell+0.01에서 시작) | PASS | 오차 6e-9 / 3.6e-8 nm / 1e-9. χ²=2e-15 |
| ML1 | ml.py 대칭 헬퍼, 평가 파이프라인 바닥값 | PASS | quadrant 왕복 0. 완벽한 예측일 때 Dx 0.07 nm, D_eq(z>0) 0.010 nm, t_mask 0.008 nm |
| ML-리뷰 | 정규화는 train만 사용, 조기종료는 val, test는 최종 평가에만 사용 | PASS (W6) | 코드상 누수 없음 |

집계(검사 항목 기준): **PASS 33 · FAIL 6 (근본 원인 3) · WARN 6 · SKIP 1**

---

## 2. 결함 (FAIL)

### F1 [major] NV 정규벡터장이 구조에 대해 불연속이다 → 스펙트럼 점프, FD 자코비안 불안정
- **담당**: `ocdvox/rcwa.py` (`_normal_field`: `ok = tr > thr²·tmax` 임계 전환과 다중 blur 스케일 덮어쓰기)
- **재현**: `.venv/bin/python -m pytest tests/test_physics.py -q -k "R9 or D3"`
- **기대**: 연속 파라미터를 0.02 nm씩 바꾸면 1차차분 크기가 거의 일정해야 한다(Laurent 1.03). FD 자코비안은 h와 h/2에서 1 % 이내로 일치해야 한다(Laurent 0.04 %).
- **실제 (NV)**:
  - P_ALIGNED에서 cd_top 62.00→62.20을 0.02 nm씩 바꾸면, C_65(450 nm) 1차차분은 보통 4.2e-5인데 한 스텝에서만 **2.07e-4**다. 반대 방향 스텝에서는 1.37e-5다.
  - 최대/중앙 비는 5.8이다(다른 파장 조합 탐색에서는 10.5).
  - 자코비안 |J(h)−J(h/2)|/|J|는 cd_top 3.0 %, ell 4.1 %다. h/2 vs h/4에서도 4.3 % / 4.2 %로 줄지 않는다. 즉 절단오차가 아니라 점프다.
- **영향**: 점프 크기는 약 0.1σ_NCS로 작다. 그러나 미분 기반 도구가 영향을 받는다.
  - LM(전방차분), 감도/CRB(`recipe.jacobian`)의 열이 수 % 흔들린다.
  - TRF가 수렴 판정을 잘못할 수 있다.
  - DB와 측정이 같은 모델을 쓰므로 내부 일관성은 유지된다.
- **제안**: 법선장을 연속 함수로 만든다. 예: 임계 대신 `w = tr/(tr+ε·tmax)` 가중 혼합, 또는 하나의 blur 스케일에 |∇|로 가중한 smooth n을 쓰고 n n^T 크기를 |∇f|로 감쇠한다.

### F2 [major] 부분 점유 슬라이스(막 계면이 5 nm 슬라이스 안에 있음)의 선형·등방 ε 혼합이 비물리적이다
- **담당**: `ocdvox/spectra.py` (voxel 슬라이스 → RCWA 층 변환), `ocdvox/rcwa.py` (NV가 수직 혼합 voxel을 측면 직렬 혼합으로 다룸), `ocdvox/recipe.py` (NOMINAL이 격자 꺾임점 위에 있음). SPEC 결정이 필요하다(매니저).
- **재현**: `.venv/bin/python -m pytest tests/test_physics.py -q -k "R10 or R11 or R12"`
- **기준 모델**: 같은 구조를 슬라이스 경계와 실제 계면(top, t_ox, −d_rec)에서 나눈 층 스택이다(수직 혼합 없음, 측면은 voxel.py와 같은 정확 면적).
  - 계면이 격자에 정렬된 경우 voxel 모델과 <1e-6로 일치한다. 기준 모델 자체는 정상이다.
- **실제**:
  - (R11, RCWA 없이 TMM만) Si3N4 22.5 nm / SiO2 100 nm / Si를 voxel식 [5 nm에 ε=0.5ε_SiN+0.5] + SiN 20 nm로 표현하면 채널별 오차가 **[4.5, 4.5, 11.4, 35.5, 51.7] σ**다(S_65 최대 0.090, 325 nm). 원인은 얇은 층상 혼합의 유효 ε이 면내는 산술평균, z축은 조화평균인 이방성인데 등방 선형 혼합으로 처리한 것이다.
  - (R10) P_ALIGNED에서 t_ox만 97.5로 바꾸면(두 계면이 슬라이스 중앙), voxel 모델과 기준 모델의 차이가 NV **42σ**, Laurent 5.5σ다.
  - 랜덤 4개 구조(파장 5개)에서 NV 16–145σ, Laurent 10–62σ였다. 계면별로 나누면 다음과 같다(NV 최대 \|ΔS\|).
    - 상단 SiN/air: 0.076 (Laurent 0.074)
    - 리세스 바닥 Si/air: Rxx 0.028 (Laurent 0.003)
    - SiN/SiO2: 0.025
  - (R12) t_ox 스윕(95→105 nm)에서 NV 스펙트럼은 슬라이스 주기의 톱니 모양이다.
    - S_65(600 nm) 기울기는 슬라이스 시작에서 0.010/nm, 끝에서 0.13/nm이고, 슬라이스 경계에서 리셋된다.
    - Rxx(450 nm) 기울기는 슬라이스 안에서 부호가 바뀐다.
    - 0.25 nm 중앙차분 감도 \|\|dS/dt_ox\|\|/σ의 max/min은 NV 5.1, Laurent 1.06이다.
    - 기준 모델은 매끄럽다.
- **파생 영향**:
  1. `recipe.NOMINAL`(t_ox=110, top=135)은 두 계면이 모두 슬라이스 경계 위에 있다. 즉 꺾임점이다. 13개 파장 NV 탐색에서 t_ox 감도 노름은 110 nm에서 311, 슬라이스 중앙(112.5)에서 156이다(t_mask도 355 vs 192). 따라서 `results/sensitivity.json`의 t_mask/t_ox CRB는 계면 위치에 따라 약 2배 달라진다(대표값이 아니다).
  2. 광학 보고서의 수렴표(NV (5,5) 기준)는 voxel 모델의 극한으로 수렴한 것이다. 연속 구조로 수렴한 것이 아니다. 이산화 오차는 그 표보다 한 자릿수 크다.
  3. DB·"측정"·폐루프가 같은 voxel 모델을 쓰므로 데모 내부는 자기일관적이다. 따라서 ML/고전 비교 자체는 무효가 아니다. 다만 "실측 스펙트럼에 적용 가능"하다는 주장과 막두께 감도/CRB 해석은 이 오차를 전제로 해야 한다.
- **제안**:
  - (a) `spectra.simulate_spectrum`: 코너 컬럼이 혼합된 슬라이스를 물리적 순서(air→SiN→SiO2→Si)에 따라 분율 두께의 하위 층으로 나눈다. 홀 분율은 하위 층에 그대로 둔다. ML이 예측한 frac에도 같은 규칙을 적용할 수 있다.
  - (b) 또는 z 성분에 조화 혼합 `[[1/ε]]`을 쓰는 단축(uniaxial) 처리를 한다.
  - (c) NV에서는 수직 혼합 성분을 Δ 계산에서 빼야 한다.
  - 어떤 방법을 고르든 DB를 다시 생성해야 한다. 최소한 NOMINAL을 격자에서 벗어난 값(예: t_ox 112.5, t_mask 22.5)으로 바꾸거나 위치 평균 CRB를 보고하길 권한다.

### F3 [minor] voxelize가 범위 밖·불가능한 파라미터를 검사하지 않는다
- **담당**: `ocdvox/voxel.py` (`voxelize`, `_as_params`)
- **재현**: `.venv/bin/python -m pytest tests/test_physics.py -q -k V8`
- **기대**: ValueError를 내거나 물리적으로 clip한다(d_rec≥0, t_mask>0, t_ox+t_mask<Z_TOP).
- **실제** (경고 없이 결과를 반환한다):
  - d_rec=−2 → z=2.5 nm 슬라이스(산화막 안)에 Si 분율 0.286
  - t_mask=−3 → 산화막 코너에 air 0.538
  - t_ox=180 (top 204 nm > 190) → 잘려서 extract_profile t_mask=10.0 (정답 24.3)
- **영향**: 현재 경로는 이 입력을 만들지 않는다. recipe FIT_LO d_rec=0, FIT_HI top ≤183, ML params_hat은 sigmoid로 범위 안이다. 그러나 외부 호출이나 범위를 넓혔을 때 위험하다. OCD 전문가의 지적이 사실임을 확인했다.

---

## 3. WARN

| ID | 담당 | 내용 | 근거 |
|---|---|---|---|
| W1 | rcwa.py | NV 결과가 같은 계단 구조의 격자 샘플링(32 vs 64)에 따라 다르다. 법선장 blur가 픽셀 단위로 정의되어 있기 때문이다 | R8: max\|ΔJ\| 7.7e-4–1.2e-3. Laurent는 2.5e-16 |
| W2 | rcwa.py / SPEC | NV (2,2) 절단 오차가 노이즈보다 크다(300–800 nm 6파장) | (1,1)→(2,2) 5.1σ, (2,2)→(3,3) 5.8σ (\|ΔR\| 6.4e-3). DB 내부는 일관적이다. 광학 보고서 수치와 같은 수준 |
| W3 | materials.py | Si3N4 k=0 (250 nm 부근의 약한 흡수 무시, 문서화됨). Si는 Green k를 쓰며 Aspnes보다 400–500 nm에서 25–40 % 낮다(문서화됨) | M1, M3 |
| W4 | recipe.py | `sensitivity_report`/03의 NOMINAL이 슬라이스 격자 꺾임점 위에 있다(F2 파생) | t_ox 감도 노름 311(110 nm) vs 156(112.5 nm) |
| W5 | database.py | params를 float32로 저장하지만 스펙트럼·voxel은 float64 params로 계산했다. 저장된 params로 재계산하면 최대 4.6e-6 차이가 난다(≪σ) | smoke row 5 |
| W6 | ml.py | 잠재 보정 가중 W=1/(σ_noise²+σ_F²)가 대각이라 노이즈의 파장 상관 성분(R gain, NCS offset/tilt)을 무시한다. OCD 전문가도 지적했다. 평가 정답은 uint8 양자화 voxel(load_db)인데 03은 정확한 voxelize를 쓴다(차이 ≤0.01 nm) | 코드 리뷰, ML1 |
| 참고 | spectra.py | `noise_basis`의 x축이 W와 무관하게 250–850 선형 격자를 가정한다. 기본 격자에서는 문제가 없다 | 코드 리뷰 |

---

## 4. 작성자 자가검증과 다른 점
- 광학 보고서는 "NV (2,2)는 λ≥400 nm에서 노이즈 수준"이라고 했다. 그러나 이것은 같은 voxel 입력의 harmonics 수렴만 본 것이다. 부분 슬라이스 혼합에 의한 이산화 오차(F2)는 검사하지 않았다. 이 오차는 최대 수십 σ다.
- 광학 보고서의 대칭성·에너지·TMM 일치 주장은 독립 테스트로 모두 재현됐다(R1–R8).
- voxel 보고서의 부피 보존·대칭·추출 정확도 주장은 재현됐다(V1–V7). 경계 사례 최대 0.155 nm도 보고값(0.17 nm)과 맞는다.
- OCD 보고서의 노이즈 통계·χ²≈1·재현성 주장은 재현됐다(S4, S5, D1, D4). 다만 sensitivity의 막두께 CRB는 W4 단서가 붙는다.

## 5. Round 2 예정
- `data/db.npz` 완료 후: `test_D2_full_db` (N=4000, NaN, 범위, split 80/10/10, 누수, voxel 행 일치, 재계산)
- ML: 테스트셋 지표 재계산, 예측 voxel의 RCWA 폐루프 GOF, 불가능한 출력 탐지(분율 합, 떠 있는 물질, 기판 아래 air), 결과 JSON과 대시보드 수치 일치
- F1/F2가 수정되면 R9–R12와 D3를 다시 실행
