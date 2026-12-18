# Voxel-OCD — 스펙트럼에서 물질별 voxel 배치(구조 profile)를 복원하는 OCD 레서피

3D voxel 구조 → RCWA 광학 계산 → 스펙트럼 DB → **ML이 스펙트럼에서 물질별 voxel 배치를 직접 복원** → **RCWA 물리 정밀화**.
고전 OCD(사다리꼴 파라미터 모델 + 라이브러리/LM 회귀)와 같은 데이터·같은 노이즈로 비교했다.

## 핵심 아이디어

1. **voxel이 곧 profile**: 구조를 (z 40 × y 32 × x 32 × 물질 4) 부피분율 voxel로 표현. 모델은 파라미터가 아니라 "어느 voxel이 어떤 물질인가"를 예측하고, CD(z)·막두께는 voxel에서 추출한다. 사다리꼴 같은 고정 형상 가정이 없다.
2. **물리적 식별성 반영**
   - 0차 반사는 측면 평행이동에 불변 → 위치는 셀 중앙 정규화 기준으로만 의미가 있다.
   - x·y 거울 대칭 → 사분면만 예측하고 미러(정확한 대칭 보장).
   - 서브파장 구조 → 슬라이스별 저차 Fourier 성분만 관측. 감도 분석 결과 13개 생성 파라미터는 퇴화(Fisher 조건수 ~1e11, 비관측 방향 3개)하지만 **profile D(z)는 관측 가능**(CRB 3σ ≈ 1–2 nm) → 파라미터 대신 voxel/profile을 직접 복원하는 근거.
3. **2단계 레서피 (권장)**: ML voxel 예측은 형상 초기값으로 우수하지만 스펙트럼 폐루프는 노이즈 수준에 못 미친다(χ²≈33). → 예측 voxel을 자유형 생성기에 투영한 뒤 RCWA LM(val로 보정한 prior)으로 정밀화하면 노이즈 바닥(χ²≈1)까지 맞춘다.

## 결과 (테스트셋, 노이즈 포함 측정 스펙트럼)

| 방법 | D_eq RMSE (산화막, z>0) | IoU | RCWA 폐루프 χ² 중앙값 |
|---|---|---|---|
| voxel-ML (400개) | 1.76 nm | 0.977 | 32.7 |
| 파라미터 회귀 기준선 (400개) | 2.96 nm | 0.936 | 729 |
| 고전 OCD 사다리꼴 (24개 부분집합) | 2.04 nm | 0.981 | 1.40 |
| voxel-ML (같은 24개) | 1.98 nm | 0.975 | — |
| **ML → RCWA 정밀화 (같은 24개)** | **0.83 nm** | **0.994** | **0.97** (정답 0.98) |

- 보잉 ≥ 8 nm: 고전 3.51 nm → ML 2.48 nm → 하이브리드 1.03 nm. 거의 사다리꼴인 구조에서는 고전 OCD(0.61 nm)가 가장 좋다(모델이 맞으면 자유도가 적은 쪽이 유리).
- **공정성 단서**: 하이브리드의 자유형 생성기는 정답 구조와 같은 모형 족이다. 실제 형상이 생성기 밖이면 투영 단계에서 모델 오차가 생긴다.
- 세부 수치: `results/*.json`, 각 보고서: `reports/`.

## 비교 실험: 정확도는 어디서 나왔나 (2026-12-14)

같은 24개 구조·같은 측정값에서 하나씩만 바꿔 비교 (`scripts/04_hybrid.py --init {ml,classic} --prior {ml,range}`, `results/ablation_*.json`).

| 방법 | D_eq RMSE | χ² |
|---|---|---|
| 고전 OCD (사다리꼴 7개) | 2.04 nm | 1.40 |
| A: 고전 결과 → 13-파라미터 RCWA 회귀 (ML 없음) | 0.93 nm | 0.99 |
| ML 시작 + ML prior (하이브리드) | 0.83 nm | 0.97 |
| **B: ML 시작 + 넓은 범위 prior** | **0.75 nm** | **0.96** |

- 형상 모델 확장(고전 → A): −1.14 nm, 95% CI [−1.67, −0.63] → **정확도 향상의 대부분**.
- ML 출발점(A → B): −0.17 nm, CI [−0.49, +0.17] → 24개로는 유의하지 않음.
- ML prior(B → 하이브리드): +0.09 nm, CI [+0.03, +0.15] → 오히려 약간 나쁨.

**결론**: 최종 단계(RCWA 회귀)는 고전 OCD와 같다. 핵심은 자유형 형상 모델로 회귀하는 것이고, voxel·ML의 역할은
(1) 라이브러리 없이 출발점 제공, (2) voxel 그림으로 형상 모델 선택(보잉 등) 진단, (3) 모델에 묶이지 않는 결과다.
현재 권장: ML voxel 출발점 + 넓은 범위 prior + 13-파라미터 RCWA 회귀 (고전 결과 출발과의 차이는 미확정).

## 물리 검증 (전수 검사, 2라운드)

`ocd-physics-verifier`가 독립 계산으로 검사 → `reports/verification_round1.md`, `verification_round2.md`, `results/verification.json`.
Round 1에서 발견된 결함 3건(NV 법선장 불연속, 슬라이스 내 막 계면 선형 혼합 42σ 오차, 입력 검증 누락)을 수정 후 DB를 재생성했고, Round 2에서 결과 파일 행 정렬 결함 1건을 수정했고, Round 2b에서 하이브리드 결과(누수 없음, χ²·D_eq 재현)를 확인했다. 최종 집계: **PASS 56 · FAIL 0 · WARN 8** (WARN은 문서화된 단순화·한계).

대시보드: https://claude.ai/artifact/8tfiwwBZtBqKKrWEvnmsNi (비공개, 공유 메뉴에서 공유해야 다른 사람이 열람 가능)
주요 확인: 균일층 RCWA = TMM (≤3.5e-15), 무손실 에너지 보존 (≤1.5e-13), 대칭·상호성·평행이동 불변, 계면 정확 분할 기준 대비 8.6e-5σ, 정답 구조 χ² ≈ 0.99, 지표 독립 재계산 일치.

## 실행

```bash
cd /Users/soodaddy/claude-lesson/ocd_profile
.venv/bin/python scripts/01_generate_db.py --n 4000 --seed 0 --workers 6          # ~25 min (RCWA, NV (2,2))
.venv/bin/python scripts/02_train.py --db data/db.npz --vox data/voxels.npy --out models/ --epochs 200 --device auto --time-budget 1500   # ~12 min (MPS)
.venv/bin/python scripts/03_evaluate.py --db data/db.npz --models models/ --out results/ --workers 6 --n-classic 24 --n-closure 48 --n-cases 8 --lib-size 800 --seed 0   # ~32 min
.venv/bin/python scripts/04_hybrid.py      # ML → RCWA 정밀화, ~22 min (옵션은 --help)
.venv/bin/python -m pytest tests/test_physics.py -q                                 # 물리 검증 ~3 min
python3 dashboard/build_datasets.py results/ --out dashboard/datasets               # 대시보드 데이터
```

새 측정 스펙트럼 추론:
```python
from ocdvox import ml, voxel
m = ml.VoxelOCDModel.load("models/", device="cpu")
r = m.predict(spectrum)                 # spectrum: (5, 49) = [Rxx_0, Ryy_0, N_65, C_65, S_65] × 250–850 nm
prof = ml.extract_profile_pred(r["frac"])   # z별 Dx, Dy, D_eq, 막두께
# 정밀화: scripts/04_hybrid.py 의 project → recipe.refine(prior_mu, prior_sigma) 흐름 참고
```

## GAA 나노시트 게이트 확장 (2026-12-16)

로직 GAA 3-시트 게이트(채널 릴리스 직후, RMG 직전), 15 파라미터, 5 물질(air/Si/SiO2/Si3N4/SiGe) voxel 48×32×32.
결정 기록은 `SPEC.md` G1–G8, 결과는 `results/gaa/`, 보고서는 `reports/gaa_*.md`·`logic_expert.md`·`verification_gaa_round*.md`.

- 24개 구조 L0 통과 지표 수: 고전 11-파라미터 OCD 6 → A(고전 → 15 회귀) 11 → B(ML → 15 회귀) 16 (31개 중).
  가장 큰 몫은 형상 모델 확장이다. B의 추가 이득은 학습(생성기) 분포의 사전정보라 낙관적 상한이고, Lg_gap_mean 차이는 유의하지 않다.
- 약관측 B군 지표는 모든 방법이 0/10이고, 현행 5채널 구성은 CRB부터 초점 지표 12개 중 1개만 한계 이하다. φ = 90° 방위 + 수직입사 위상(1 mrad)을 추가하면 7/12.
- 물리 검증 Round 2: PASS 18 · FAIL 0 · WARN 3(처리), pytest 49개 통과.

```bash
.venv/bin/python scripts/gaa_01_generate_db.py --help     # DB 생성 (RCWA), 이어서 gaa_02_train → gaa_03_evaluate → gaa_04_refine → gaa_05_compare_ab
.venv/bin/python -m pytest tests/test_gaa_physics.py -q
.venv/bin/python dashboard/gaa/build_datasets.py          # 대시보드 데이터 (dashboard/gaa/datasets/)
python3 dashboard/gaa/build_standalone.py                 # 공유용 단일 HTML → dashboard/gaa_dashboard.html
python3 scripts/progress.py                               # 진행 바
```

**공유용 대시보드: `dashboard/gaa_dashboard.html`**. 데이터와 d3를 모두 넣은 단일 파일이라 메일·메신저로 보내 브라우저에서 바로 열 수 있다(인터넷 불필요, 약 1 MB).
claude.ai 버전: https://claude.ai/artifact/GiudTVd1dbMfGQ3rwZiYci (비공개).

## DRAM BCAT 셀 어레이 확장 (2026-12-17)

WL 트렌치 식각 직후의 DRAM BCAT(매립 채널) 6F² 셀 어레이를 다룬다. 단위 셀은 PX 40 × PY 32 nm이고, voxel은 NZ 50 × 32 × 32, 물질은 air/Si/SiO2/Si3N4 네 가지다.
- 형상 파라미터는 13개이고, 고전 OCD는 그중 9개(사다리꼴)만 쓴다. 지표 18개에 L0 관리 한계를 정했다.
- 구조·RCWA 설정은 `SPEC.md` D1–D3에 있다. RCWA는 `nv2` 인수분해, (2,2) 고조파, 대칭 사용이다.
- 결과는 `results/dram/`, 보고서는 `reports/dram_*.md`.
- ML 단독 결과(테스트 400개): 18개 지표 중 12개가 L0를 통과했다. 핀 높이 H_fin은 3σ 3.88 nm로 L0 한계 1.5 nm를 넘는다. 이 공백을 아래 H_fin 레서피가 다룬다.

```bash
.venv/bin/python scripts/dram_01_generate_db.py --help    # 이어서 dram_02_train → dram_03_evaluate → dram_04_refine → dram_05_compare_ab
.venv/bin/python -m pytest tests/test_dram_rcwa.py -q
```

## Co-Verify 레드팀 리뷰 (2026-12-19)

외부 제안서 `co-verify/review_dossier.md`와 `review_data.json`을 검토했다. 제안은 6F² BCAT Saddle-Fin OCD + SDF-Voxel 아키텍처이고, 제안서 자체 판정은 CONDITIONAL GO다.
- 방법: 에이전트 5명(광학·계측·DRAM·ML·검증)이 독립 계산 31건으로 비판 검토했다. 수치 233개를 대조해 PASS 150 / WARN 38 / FAIL 34 / N/A 11이 나왔다.
- 지적 72건: fatal 3, high 35, medium 24, low 10.
- 우리 판정은 **현 형태로는 NO-GO**다. 1a 노드의 Window A 핵심만 조건부 GO로 본다.
- 산출물:
  - `co-verify/claude_review.json`: 통합 판정
  - `co-verify/findings/`: 에이전트별 지적
  - `co-verify/calc/`: 계산 스크립트
- **리뷰 페이지 `co-verify/review_report.html`**: 오프라인 단일 HTML이다. 상단 탭으로 "리뷰"와 "H_fin 해법"을 오간다. 다시 빌드하려면 `python3 co-verify/build_report.py`.

## BCAT 핀 높이 H_fin: 인증형 레서피 (2026-12-19)

목표는 OCD 스펙트럼에서 H_fin(= STI 식각 깊이 − AA 식각 깊이)을 **"반드시"** 얻는 것이다. 여기서 "반드시"는 둘 중 하나를 뜻한다.
- 인증된 값을 내고, 그 3σ 구간이 정답을 포함한다.
- 값 대신 "인증 불가"와 그 사유를 낸다. 조용히 틀린 값은 내지 않는다.

결정 기록은 `SPEC.md` D4–D4.3에 있다.

**레서피 (권장: v2.1, M5 = `full13a2`)**
1. 측정 구성은 ext다. 기존 5채널(Rxx, Ryy, 65° φ=0° N/C/S)에 65° φ=90° N/C/S를 더한다.
2. 출발점은 두 개다. 하나는 ML voxel을 투영한 값, 다른 하나는 고전 회귀 결과다.
3. 13개 형상 파라미터에 방위별 AOI 2개를 방해모수로 더해 RCWA Levenberg–Marquardt로 회귀한다. AOI prior는 N(65°, 0.05°)다.
4. 인증서 5기준을 모두 통과해야 값을 낸다.
   1. χ²_red가 99% 게이트를 넘지 않는다. 넘으면 구간도 무효로 표시한다.
   2. profile likelihood 구간이 단봉이다.
   3. 사후/사전 분산비가 기준 이하다.
   4. 두 출발점의 해가 일치한다.
   5. |AOI − 65°| ≤ 0.15°다. 넘으면 재보정을 요청하며 거부한다.
5. 거부되면 정밀화 재시도를 한 번 하고 다시 인증한다.

**결과** (모델 내 시뮬레이션, 단위 nm)

| 방법 | 사례 | H_fin RMSE | 최대 오차 | 인증 | 비고 |
|---|---|---|---|---|---|
| M0 ML 단독 | 10 | 0.83 | 1.38 | — | 인증 불가 |
| M1 고전 9-파라미터 | 10 | 2.14 | 3.97 | — | 형상 모델 불완전 |
| M3 ext, AOI 고정 (v1) | 10 | 0.050 | 0.099 | 1차 5 → 재시도 후 10 | AOI가 0.04° 어긋나면 틀린 값을 인증한다(P 0.16) → 보장에서 제외 |
| M4 ext + AOI 1개 (v2) | 10 (노이즈 5개) | 0.085 | 0.103 | 9 → 10 | 공통 AOI 오차 해결. 방위별 AOI 차이가 0.01° 이하일 때만 사용 |
| **M5 ext + AOI 2개 (v2.1)** | 10 (노이즈 5개, h 18–40) | 0.078 | 0.101 | **10/10** (전부 1차) | 방위별 AOI 오차(실증 ±0.07°)까지 해결. 3σ 반폭 0.155–0.202 |

- 형상 모델이 틀린 경우(고전 모델로 풀기)와 AOI가 어긋난 경우는 χ² 게이트가 거부했다. 인증서 없이 보고했다면 정밀하지만 틀린 값이 나갔을 사례다.
- SDF-Voxel 검토 결론(`reports/dram_sdf_voxel.md`):
  - 순방향 모델은 기존 voxelize를 유지한다.
  - SDF의 가치는 레벨셋 H_fin 추출(노이즈에 5–6배 강건), 단면 시각화, 확장 경로에 있다.
  - H_fin의 병목은 형상 표현이 아니라 역문제 풀이와 인증이다.
- 보고서:
  - `reports/hfin_metrology.md`: 방법과 결과
  - `reports/verification_hfin.md`: 독립 검증. v1/v2/v2.1 판정과 반례 포함
- **한계**
  - 측정과 회귀가 같은 RCWA 경로를 쓰는 모델 내 결과다.
  - 방해모수로 넣지 않은 계통 오차(편광·파장·NA·광학상수), 모델 밖 형상, RCWA 수렴 편향은 보장 밖이다. 이 부분은 STEM 감사와 장비 보정 사양으로 관리해야 한다.
  - M5는 "검증된 기본값(범위 한정)"이다: 모델 내 + AOI 각도 계통 오차, 독립 노이즈 5개. 99.7 % 구간 보정의 통계적 확인은 표본이 작아 아직 못 했다.
  - M4의 허용치(방위 차 ≲ 0.01°)와 선형 P ≤ 0.003은 h 28 nm 선형화 기준이다.

```bash
.venv/bin/python scripts/hfin_01_solve.py --help      # E/T/S 사례 풀이 → results/dram/hfin/solve.json, cases/
.venv/bin/python scripts/hfin_02_polish.py --help     # 정밀화 재시도
.venv/bin/python scripts/hfin_04_aoi.py --help        # AOI 방해모수 (M4/M5) → aoi.json, aoi2.json, aoi_cases/
.venv/bin/python -m pytest tests/test_hfin_results.py tests/test_hfin_aoi.py tests/test_hfin_aoi_verify.py -q   # 1초 이내
```

## 저장소 안내

- 저장소에서 뺀 것(`.gitignore`): `.venv/`, `data/`(시뮬레이션 DB, 약 3 GB), `models/`(학습 가중치).
- DB와 모델은 `scripts/01_*`·`gaa_01_*`·`dram_01_*`(DB 생성)와 `*_02_train`(학습)으로 다시 만든다.
- `results/`, `reports/`, 대시보드 HTML은 저장소에 들어 있어서 다시 계산하지 않아도 결과를 볼 수 있다.
- 환경: Python 3 + numpy/scipy/PyTorch(MPS). RCWA는 자체 구현(`ocdvox/rcwa.py`)이다.

## 구성

| 경로 | 내용 | 담당 에이전트 |
|---|---|---|
| `ocdvox/voxel.py` | 구조 생성, 안티에일리어싱 voxel화, profile 추출, `optical_layers` | ocd-voxel-expert |
| `ocdvox/materials.py`, `tmm.py`, `rcwa.py` | Si/SiO2/Si3N4 분산, TMM, 2D RCWA(NV 인수분해) | ocd-optics-expert |
| `ocdvox/spectra.py`, `database.py`, `recipe.py`, `scripts/01,03,04` | 측정 채널·노이즈, DB, 감도/CRB, 고전 OCD, 하이브리드 | ocd-metrology-expert |
| `ocdvox/ml.py`, `scripts/02_train.py` | voxel 오토인코더, 스펙트럼 인코더 앙상블, 대리모델, 잠재 보정 | ocd-ml-expert |
| `tests/test_physics.py`, `reports/verification_*.md` | 물리 전수 검사 | ocd-physics-verifier |
| `dashboard/` | 대시보드 (claude.ai Data artifact) | ocd-dashboard-expert |
| `ocdvox/gaa_*.py`, `scripts/gaa_*.py` | GAA 형상·voxel·스펙트럼·DB·ML·레서피 | ocd-logic-expert 외 각 담당 |
| `dashboard/gaa/`, `dashboard/gaa_dashboard.html` | GAA 대시보드 소스, 공유용 단일 HTML | ocd-dashboard-expert |
| `ocdvox/dram_*.py`, `scripts/dram_*.py` | DRAM BCAT 형상·voxel·스펙트럼·DB·ML·레서피 | ocd-dram-expert 외 각 담당 |
| `ocdvox/dram_sdf.py` | SDF-Voxel (부호 거리장, 레벨셋 H_fin, 단면) | ocd-voxel-expert |
| `ocdvox/hfin_recipe.py`, `scripts/hfin_*.py`, `results/dram/hfin/` | H_fin 인증형 레서피와 실험 | ocd-metrology-expert |
| `tests/test_hfin_*.py`, `reports/verification_hfin.md` | H_fin 독립 검증 | ocd-physics-verifier |
| `co-verify/` | 외부 제안 레드팀 리뷰, 리뷰·H_fin 해법 페이지 | ocd-manager, 각 전문가, ocd-dashboard-expert |
| `SPEC.md` | 통합 사양·결정 기록 (v1.0–v3.2, GAA G1–G8, DRAM D1–D4.3) | ocd-manager |

에이전트 정의: `.claude/agents/*.md`.

## 한계

- 합성 데이터 연구: 측정 = 같은 RCWA 모델 + 노이즈 모델. 실측 적용 시 광학상수·장비 오차·모델 밖 형상이 추가 오차원.
- RCWA NV (2,2): λ≥400 nm에서 절단 오차 ≈ 노이즈 수준, UV에서는 수 σ(DB 내부 일관성에는 영향 없음). 실측 피팅에는 (3,3) 이상 권장.
- Si3N4 k=0 (250 nm 부근 약한 흡수 무시).
- ML 단독 예측은 대리모델 오차(σ_F/σ_noise ≈ 3) 때문에 스펙트럼 폐루프가 노이즈 수준에 미치지 못함 → 물리 정밀화 단계 필수.
