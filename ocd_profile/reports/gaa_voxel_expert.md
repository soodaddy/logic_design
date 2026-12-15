# voxel 전문가 보고서 — GAA 나노시트 voxel 표현 (SPEC v2.0 G3/G4)

담당 파일: `ocdvox/gaa_voxel.py`, `scripts/check_gaa_voxel.py`, 이 보고서.
구조 정의는 모두 `ocdvox/gaa_geometry.py`(로직 전문가)에서 가져다 쓴다 (상수·slice_rects·layer_breakpoints·reference_profile·logic_metrics·true_metrics).
재현: `.venv/bin/python scripts/check_gaa_voxel.py --sections basic,profile` / `--sections optical --harm 3,2` / `--sections smooth,noise --harm 1,1`
(스크립트가 BLAS 스레드를 1개로 고정, 동시 프로세스 `--workers 2`, 시간은 CPU 시간).

## 1. API

```python
voxelize(params) -> (48,32,32,5) float32          # gaa_geometry.validate_params 로 검사 (ValueError)
voxelize_batch(P) -> (n,48,32,32,5)
extract_profile(frac) -> dict(z_edges, z, a_u, lg_c, isp_c, w_c, res_c, lt_e, sp_e, si_c, valid, top_z)
                                                   # 배치 차원 허용, 음수·합≠1 자동 정리
extract_metrics(frac) = gaa_geometry.logic_metrics(extract_profile(frac))
clean_frac(frac, symmetrize=True)                  # 음수 자르기 + x·y 거울 평균 + 합=1 (예측 voxel 용)
exact_layers(params, dz_max=0.5, dz_stack=1.0)    -> (frac_layers (L,32,32,5), thick_nm (L,))  # 검증 기준
optical_layers(frac, return_info=False)           -> (frac_layers, thick_nm)                     # DB·측정·ML 경로
isotropic_layers(frac)                             # 비교용: 슬라이스 그대로(등방 혼합)
cross_section(frac, axis="x"|"y")
```
모든 층 함수: 위→아래, 두께 합 = 120 nm(= NZ·DZ, 위상 기준면 동일), 연속 동일층 병합, 물질별 부피 보존.

## 2. voxelize

- 측면: 높이 샘플마다 `slice_rects` 와 같은 사분면 직사각형 분할을 벡터화(`_rects`)해 만들고, 직사각형∩voxel 면적 = (x 겹침)×(y 겹침) 으로 정확 계산. `_rects ≡ slice_rects` 를 45 구조×25 높이에서 확인 (max 차 2e-16).
- 수직: 슬라이스를 `layer_breakpoints`(수평 계면) + 스택 폭 W(z)/2 가 y voxel 경계를 지나는 높이에서 나눔 → 조각 안에서 측면 경계가 z 에 선형 → 중점 1개로 정확. 트렌치 조각(Lt(z) 테이퍼+가우시안 푸팅)만 16 중점.
- 사분면 계산 후 거울 복사 → x·y 대칭 비트 정확. 합=1 은 분할이 사분면을 정확히 덮으므로 자동.

## 3. extract_profile

`reports/logic_expert.md` 4절 표를 그대로 구현 (행 15·16 / 열 0·31 / 열 15·16 / 행 0·31 / 중앙 2×2, 1−a_u<1e-3 이면 폭 NaN). 입력은 음수 0 으로 자르고 합으로 정규화한 뒤 사용.

## 4. optical_layers (SPEC G4) — 이웃 슬라이스 컬럼 모델 + IPF

배경: 시트(5–7 nm)·gap 계면이 2.5 nm 슬라이스 안에 있으면 슬라이스를 그대로 쓰는 등방 혼합은 **최악 ~150σ** (아래 표). 컨택 홀의 2상 컬럼 모델은 GAA 에 부족(컬럼 종류가 많고 계면 순서가 컬럼마다 다름).

원리: GAA 의 수평 계면은 셀 전체에서 같은 z 에 있고, 한 voxel 컬럼 안 층은 ≥ 2·DZ 이므로 계면을 품은 슬라이스 k 의 각 voxel 은 `f_k = τ·f_{k−1} + (1−τ)·f_{k+1}` (τ 는 슬라이스 공통) 로 분해된다.
1. voxel 별 τ_v = 위·아래 이웃 슬라이스로의 사영, 일관성 q_v(상대 잔차).
2. 슬라이스 계면 후보 β 를 두 행 묶음(스택 중심 행 |Y|<4 nm, 스택 사이 행 |Y|≥28 nm; z=0 과 z_sti 처럼 서로 다른 컬럼의 계면이 같은 슬라이스에 와도 분리)에서 대비·일관성 가중 τ 의 **최빈값**(담금질 mean-shift)으로 추정, 신뢰도 게이트 g (Σ가중: 실제 계면 ≥357, 테이퍼·푸팅뿐 ≤21 → 30–150 사이 C1 전이). 계면 위치 복원 오차 ≤ 0.0005 nm (45 구조 전 계면).
3. voxel 을 가까운 실제 β 에 연성 배정(커널 h_v² = 0.05² + 0.05²/|d|², logit += log g; 균질 선택지 logit −30) → 각 하위층의 사전 조성 P (계면 위 = 위 이웃, 아래 = 아래 이웃).
4. **IPF(반복 비례 맞춤)**: P 를 물질별·층별로 곱해 물질 부피(voxel 마다)와 층 합=1 을 동시에 맞춤 (P 에 대한 KL 최소). 테이퍼·푸팅으로 이웃이 대표성이 없는 쪽만 고쳐지고 **없던 물질은 생기지 않음**(예: z_ts 위 트렌치 조각에 Si 누출 없음). 마지막 덧셈 보정으로 부피 잔차 1e-14.
- 시도 후 기각: 선형 τ-보간 조성(최악 12σ), χ² 덧셈 보정(2.9σ, 물질 누출), 두께가중 KL(2.9σ), 이웃의 이웃 선형 외삽(개선 미미).

연속성 장치 (매니저 요구): 모든 단계가 연속(대부분 C1). 임계 병합은 1e-7 nm 미만 조각뿐. float32 반올림이 만드는 1e-4 nm 조각은 C1 데드밴드(0.0005 nm)·근접 후보 묶기로 제거. 게이트 S 는 계면 위치와 무관 → 계면이 슬라이스 끝을 지나도 매끄러움.

## 5. 검증 결과

### 5.1 voxel·profile·지표 (45 구조: NOMINAL + 무작위 30 + 극단 14)
| 항목 | 결과 |
|---|---|
| \|Σf−1\| / 범위 / 대칭 위반 | 4.5e-8 / [0,1] / 0·0 구조 |
| 물질별 부피 \|voxel−해석\| (slice_rects 면적의 Gauss-Legendre z 적분) | 1.5e-7 (격자 부피 대비, float32 수준) |
| profile vs reference_profile (nsub 200 / 20000) | lg_c 0.054 / 0.0005, w_c 0.084 / 0.0009, a_u 0.0025 / 2e-5 nm — 기준 쪽 중점 규칙 오차가 1/nsub 로 줄어 voxel 값으로 수렴(voxel 이 정확) |
| logic_metrics(추출) vs true_metrics | Lg_gap·tisp·t_spc·res_w·cd_side 0.0000, W_sh 0.0004, t_sh ≤0.012, t_gap ≤0.011, cd_mid 0.008, cd_top5 0.021, swa 0.020°, Lg_top5 0.057, foot5 0.070 nm → 최대 **3σ 한계의 11.7 %** (foot5; voxel 해상도 한계, 로직 전문가 6절과 같은 수준), ok 100 % |
| 추출 vs logic_metrics(reference_profile) | ≤ 0.012 nm |
| 노이즈 voxel(σ 0.01–0.1, 합≠1) | profile 유한, clean_frac 후 지표 ok, \|ΔLg_gap2\| 0.10/0.36/0.88 nm |
| 속도 (CPU) | voxelize ~2–7 ms/구조 (목표 0.2 s), optical_layers ~0.06–0.1 s, exact_layers ~12 ms |

### 5.2 optical_layers 정확도 (exact_layers 기준, |ΔS|/σ, spectra.noise_sigma, NV, 0°+65°)
exact_layers 수렴: 트렌치 0.5 nm·스택 1.0 nm 계단 vs 0.25 nm 계단 차 ≤ 0.013σ.

**DB 설정 harmonics (3,2), rcwa symmetry=True**, 45 구조 (NOMINAL + 무작위 30 + 극단 14):
| 방법 | 최악 | 구조별 최대의 중앙값 | 점별 중앙값 | 층 수 (중앙) | RCWA CPU (NOMINAL) |
|---|---|---|---|---|---|
| **optical_layers (최종)** | **0.385σ** (rand09) | **0.115σ** | 0.009σ | 35–55 (49) | 2.1 s |
| 등방 단순 혼합 (슬라이스 그대로) | 186σ (thin_sheet_gap) | 96σ | 12σ | 27–45 (40) | ~1.7 s |
| exact_layers (기준) | 0 | 0 | 0 | 69–145 | 4.0 s |
채널별 최악 (optical): Rxx 0.36, Ryy 0.34, N 0.35, C 0.27, S 0.39σ. 극단 구조(얇은/두꺼운 시트·gap, h_sf 2/2.3/10, swa 86/90.5, 푸팅 최대·노칭, w_tap 6, 잔류 SiGe 최대, 내부 스페이서 비대칭, 계면이 슬라이스 경계 위) 모두 ≤ 0.24σ. 수용 기준(최악 ≤1σ, 중앙 ≪1σ) 통과.

harmonics (1,1) 같은 45 구조 (개발용):
| 방법 | 최악 | 구조별 최대의 중앙값 | 점별 중앙값 | 층 수 (중앙) |
|---|---|---|---|---|
| optical_layers (최종) | **0.43σ** (rand07) | 0.105σ | 0.005σ | 35–55 (49) |
| 등방 단순 혼합 (슬라이스 그대로) | 153σ (thin_sheet_gap) | 82σ | 11.7σ | 27–45 (40) |

### 5.3 연속성 (±0.1 nm, 0.01 nm 간격 21점, harmonics (3,2) symmetry=True; t_sh·t_gap 중심 NOMINAL 은 gap2 상면 z=25.0 이 슬라이스 경계 위 = 최악 위치, cd_bot 중심 16.26 = 광학 전문가 보고 지점)
| 파라미터 @중심 | 1차차분 max/median (voxel / exact) | FD h=0.02 vs 0.01 (voxel / exact) |
|---|---|---|
| t_sh @6.00 | 1.005 / 1.005 | 0.083 % / 0.021 % |
| t_gap @9.50 | 1.001 / 1.002 | 0.085 % / 0.002 % |
| cd_bot @16.26 | 1.005 / 1.004 | 0.001 % / 0.001 % |
| isp_off @0.00 | 1.020 / 1.020 | 0.001 % / 0.001 % |
수용 기준(≤1.5, ≤0.5 %) 통과. 층 출력 자체(0.01 nm z 격자로 펼친 조성, RCWA 없이)의 단계 변화 max/median 은 15 파라미터 전부 ≤ 1.25 (`--sections lsmooth`).

수정 이력 (매니저·OCD·광학 전문가 보고 결함):
- t_gap FD 4–6 %: 단측 경계 추정의 게이트가 계면 위치 τ* 에 의존(τ*→0 에서 급변) + 1e-3 nm 조각 병합 임계값 → 게이트를 τ* 와 무관한 Σ가중으로, 병합 임계 1e-7 nm 로, float32 조각은 C1 데드밴드로.
- cd_bot≈16.26 N_65 0.10σ 점프(1차차분 비 26.8): z_ild 슬라이스의 트렌치 가장자리 voxel 은 대비 |d| 가 작아 τ_v 가 테이퍼로 크게 흔들리고, 좁은 배정 커널에서 '균질'↔β 배정이 뒤집힘 → 커널 폭을 τ 불확도에 맞춤(h_v² = 0.05² + 0.05²/|d|²). 수정 후 1.005.

노이즈 voxel(정답+N(0,σ²), clean_frac): σ=0.02/0.05/0.1 에서 부피 잔차 ≤4e-14, 합=1, 대칭 0, 층 63–65, 최소 분율 −0.005 (IPF 미수렴 잔차의 덧셈 보정; RCWA 는 선형이라 무해), CPU 0.09 s.

## 6. 하위층 수 (RCWA 시간)
- 최종 optical_layers 35–55 (중앙 49) = 등방 분할(~40) + 계면 조각(~9). exact_layers 69–145.
- 0.3 nm 미만 하위층을 이웃과 섞는 축소는 **기각**: 계면 조각은 물질 대비가 커서, 등방 오차가 혼합 두께에 비례(2.5 nm 등방 ≈ 90σ → 0.1 nm 혼합 ≈ 수 σ)하므로 정확도 기준을 깬다. 이전 판의 47–60 개 중 얇은 가짜 조각(1e-4–1e-2 nm)은 데드밴드·후보 묶기·게이트로 이미 제거.
- 남은 층은 대부분 서로 다른 순수 슬라이스(트렌치 테이퍼 ~12, 스택 W 테이퍼). 줄이려면 순수 슬라이스 두 개를 묶는 z 거칠게 하기가 필요한데 임계 없이 하기 어렵고 정확도 영향(트렌치 계단 1 nm→2.5 nm 는 작음, 스택 테이퍼 무분할 0.07σ)을 따로 재야 함 → 매니저 판단 사항. 시간 예산은 rcwa 쪽(대칭 축소, harmonics) 이 더 효과적일 것.

## 7. 미해결·요청
- gaa_geometry.py 버그 없음. 참고: `reference_profile`(nsub=200) 은 중점 규칙 때문에 profile 키에서 최대 0.05–0.08 nm 차가 난다(4절 "0.0000 nm" 는 지표 수준 또는 같은 중점 규칙 voxel 기준으로 보임). 지표 차는 ≤ 0.012 nm 라 영향 작음.
- SiGe 는 materials.py 에 이미 있어 대체 없이 계산함.
- 노이즈가 큰 예측 voxel 에서는 계면 게이트가 열리지 않는 슬라이스가 생겨 그 슬라이스는 등방 처리로 돌아간다(연속적 퇴화). ML 예측 voxel 의 실제 분포로 한 번 더 확인 필요.

## 8. v2.2 수정 — 검증 G-F1 (하위층 음수 분율·Im ε < 0)
- 원인: IPF 100회 미수렴 잔차(≤8e-3)를 부호와 무관한 덧셈으로 보정 → 음수 분율(최소 −0.0082), 혼합 ε 이득 매질.
- 수정 `_transfer_fix`: 하위층마다 과잉 물질(r_m<0)을 기존 양에 비례해 덜어내고 그만큼을 부족 물질(r_m>0)에 r_m 비율로 채움 → 물질 부피 정확(잔차 ≤5e-14), 층 합 = 1(≤4e-16), 비음수, r 에 대해 연속.
- 결과: 정답 voxel 85 구조(검사 45 + rng(5) 40) 하위층 분율 최소 0.0, Im ε 최소 0.0; 노이즈 voxel(σ 0.02–0.1)도 0.0. optical_layers CPU 0.04–0.05 s.
- (3,2)+symmetry exact 대비: 최악 0.374σ (rand09), 구조별 최대 중앙값 0.111σ (수정 전 0.385/0.115). 연속성: 1차차분 max/median ≤ 1.02, FD h vs h/2 ≤ 0.11 % (t_sh, t_gap, cd_bot@16.26, isp_off), 층 출력 15 파라미터 ≤ 1.25. `pytest tests/test_gaa_physics.py -k GO2` 통과.
