# voxel 전문가 보고서 — DRAM BCAT voxel 표현 (SPEC v3.0 D1–D2)

담당 파일: `ocdvox/dram_voxel.py`, `scripts/check_dram_voxel.py`, 이 보고서.
형상은 모두 `ocdvox/dram_geometry.py`(DRAM 전문가)에서 가져다 쓴다 (상수, `slice_rects_arrays`, `layer_breakpoints`, `derived`, `reference_profile`, `display_profile`, `dram_metrics`, `true_metrics`). 상수는 복제하지 않았다.
재현 (프로젝트 루트):
`.venv/bin/python scripts/check_dram_voxel.py --sections basic,profile,smooth,smooth_edge,noise`
`.venv/bin/python scripts/check_dram_voxel.py --sections optical --n 30 --harm 3,2 --workers 2 --methods exact,optical,optical:plr=False,iso`
스크립트는 BLAS 스레드를 1개로 고정한다. 시간은 모두 CPU 시간이다.

## 1. API

```python
voxelize(params, nsub_trench=16, nsub_round=64) -> (50,32,32,4) float32   # validate_params 로 검사 (ValueError)
voxelize_batch(P) -> (n,50,32,32,4)
extract_profile(frac) -> dict(PROFILE_KEYS + a_u, z_edges, z, valid, top_z, display_profile 키)  # 배치 차원 허용
extract_metrics(frac) = dram_geometry.dram_metrics(extract_profile(frac))
clean_frac(frac, symmetrize=True)                  # 음수 자르기 + x·y 거울 평균 + 합=1 (예측 voxel 용)
exact_layers(params)  -> (frac_layers (L,32,32,4), thick_nm (L,))   # 검증 기준 (파라미터 사용)
optical_layers(frac, plr=True, ramp=True, ref_eps=None, return_info=False) -> (frac_layers, thick_nm)  # voxel 만 사용
isotropic_layers(frac)                             # 비교용 (슬라이스 = 한 층, 등방 혼합)
n_optical_layers(frac), cross_section(frac, axis)
```
모든 층 함수는 위에서 아래 순서이고 두께 합은 250 nm(= NZ·DZ, 위상 기준면이 같음)이다. 연속된 동일 층은 병합하고 물질별 부피를 보존한다.

## 2. voxelize

- 측면: 높이 샘플마다 `slice_rects_arrays`(사분면 직사각형 4개)와 voxel 의 겹침 면적 = (x 겹침)×(y 겹침) 을 einsum 으로 정확히 계산한다. 사분면만 계산한 뒤 거울 복사하므로 x·y 대칭은 비트 단위로 정확하다.
- 수직: 슬라이스를 `layer_breakpoints`(수평 계면, 라운딩 시작점)와 AA 폭 W(z)/2 가 y voxel 경계를 지나는 높이에서 조각으로 나눈다. 조각 안에서 측면 경계가 z 에 매끄러우므로 적은 수의 점으로 적분한다.
  - 트렌치 조각(테이퍼, 보잉): 16 중점.
  - 바닥 라운딩 조각(반폭이 √(s) 꼴로 변하는 특이점): s = v² 치환 후 v 균일 64점. 특이점이 사라지므로 수렴이 빠르다.
  - 나머지 (수평 막, 직선 측벽): 1점.
- 결과: 1 구조 13 ms (목표 0.2 s).

## 3. extract_profile

`reports/dram_expert.md` 4.1 표의 정의를 그대로 구현했다 (행 15·16 = AA 중심, 행 0·31 = STI 중심, 열 15·16 = 트렌치 중심, 열 0·31 = 셀 가장자리; 폭은 물질 분율 × voxel 폭의 합). `dram_metrics(prof)` 에 바로 넣을 수 있다. 입력은 음수를 0 으로 자르고 합으로 정규화한 뒤 사용한다. 정답 파라미터는 쓰지 않는다.

## 4. optical_layers — voxel 만으로 정의한 하위층 분할

배경: 패드 산화막(3–8 nm)은 DZ = 5 nm 보다 얇다. 깊은 트렌치(~150 nm, 30 슬라이스)에서는 슬라이스 안의 선형 변화(테이퍼)가 만드는 2차 오차도 누적된다. 슬라이스를 그대로 쓰는 등방 혼합은 **최악 79σ, 구조별 최대의 중앙값 33σ** 다(5.2절).

단계 (모두 voxel 만 사용, 모든 게이트는 C1 smoothstep):
1. **기준 컬럼 4개 + 물질 순서 절단.** AA 행(사분면 행 0–3)과 STI 행(14–15)의 트렌치 중심 블록(열 12–15)과 셀 가장자리 열(0)을 평균한다. 슬라이스 안에서 air → SiN → SiO2 → Si 순서로 누적 분율을 계산해 수평 계면 위치를 정한다. 패드·하드마스크 계면은 정확히 복원된다. 측벽 voxel 은 물질별로 h_m = (F_m − f_m)/T_m 꼴의 2상 x-모델로 하위층에 분배하고, STI 행의 패드는 AA 행의 패드 높이를 쓴다.
2. **바닥 계단(경사) 모델.** 트렌치 바닥과 라운딩이 걸친 슬라이스의 컬럼마다 위·아래 이웃 슬라이스(U, L)로 사영해 τ 를 구한다. 게이트 α 는 대비, 계단성(이웃의 이웃과 비교), 2상 일관성, 위 air/아래 고체, τ 가 슬라이스 경계에서 떨어져 있는지를 곱해 만든다. 경사 폭은 이웃 컬럼의 절대 계면 높이에서 얻고(±1 슬라이스 창), ∫ = τ 를 만족하는 경사 중심 위치에서만 절단한다.
3. **행 분해.** AA 폭 W(z) 경계에 걸친 행은 voxel 마다 β·(AA 행 모델) + (1−β)·(STI 행 모델) + 잔차로 분해한다.
4. **PLR(슬라이스 안 선형 재구성).** 슬라이스를 0.5 에서 반으로 나누고, 이웃 슬라이스로부터 van Albada 제한 기울기를 구해 위·아래 절반에 ∓0.25·s 를 더한다([0,1] 가능 범위로 축소). 계단 모델이 켜진 곳과 이미 비균질한 하위층에서는 끈다. 테이퍼 측벽의 2차 오차를 줄이는 단계다.
5. **마무리.** `_transfer_fix` 로 음수 없이 물질별 부피를 정확히 맞춘다(잔차 2e-14). 1e-6 미만 조각을 제거하고 연속 동일 층을 병합한다.

시도 후 기각한 것:
- 행별 기준 컬럼: 6–11σ, 90 층.
- 슬라이스 국소 경사 폭: 정확도가 나빠졌다.
- 경사 양끝 절단: 130 층인데 정확도 이득이 없었다.
- 하위층 절단 묶기(mean-shift): 0.5 → 1.4σ 로 나빠졌다. 얇은 조각을 두꺼운 층과 섞으면 1차 번짐이 생긴다.

## 5. 검증 결과

### 5.1 voxel 기본 (44 구조: NOMINAL + 무작위 30 + 극단 13)
극단 13개: rnd0_flat, rnd_max, pad_thin, pad_thick, bow_max, neck, swa90_flat, swa88_deep, hfin_min, dcd_sti_max, aa_tap0, aa_wide, on_grid.

| 항목 | 결과 |
|---|---|
| \|Σf − 1\| max / 범위 | 4.5e-8 / min 0, max−1 = 0 |
| x / y 거울 대칭 위반 | 0 / 0 구조 (비트 비교) |
| 물질별 부피 \|voxel − 해석\| / 격자 | 1.7e-7 (float32 수준) |
| 적분 수렴 \|기본(16/64) − 조밀(256/1024)\| | 분율 2.2e-4 (라운딩 voxel) |
| 속도 (CPU) | voxelize 13 ms, optical_layers 0.11–0.17 s, exact_layers 0.07–0.09 s |
| 입력 검증 | cd_top = 5 (트렌치 CD < 8) → ValueError |

### 5.2 profile·지표 (NOMINAL / 극단 13 / 무작위 200)
- `dram_metrics(extract_profile)` vs `true_metrics`(0.05 nm 격자): 최대 오차 / 3σ 한계 = **2.1 % / 3.5 % / 6.5 %** (각각 cd_max, cd_max, cd_b10). ok 100 %.
- 지표별 무작위 200 최대 오차 (nm):
  - 0.01 nm 미만: t_hm 0.012, t_pad 0.006, swa 0.005°, d_si 0.006, d_sti 0.005, h_fin 0.009, w_fin 0.006, z_top 0.006.
  - 0.01–0.07 nm: cd_t 0.017, cd_m 0.022, cd_b 0.023, cd_b10 0.065, bow_dev 0.026, cd_sti_m 0.022, cd_sad 0.012, cd_max 0.040.
  - 0: cd_hm, w_aa.
- profile 키 max |추출 − reference_profile| (nsub 200 / 4000): ox_a 0.052 / 0.0026, sn_a 0.053 / 0.0027, w_c 0.036 / 0.0007, 나머지 ≤ 0.006. 기준 쪽 중점 규칙 오차가 1/nsub 로 줄면서 voxel 값으로 수렴하므로 voxel 쪽이 정확하다.

### 5.3 optical_layers 정확도 — exact_layers 기준 |ΔS|/σ
조건: harmonics (3,2), rcwa symmetry=True, NV, 0°+65°, `spectra.noise_sigma`, 5채널.
- exact_layers: 트렌치 ≤1 nm 계단, 라운딩 θ 균일(반폭 ≤0.25 nm), AA 테이퍼 ≤2.5 nm.
- exact_layers 수렴: exact_fine(0.5 nm 계단 등, 495–564 층) 대비 **≤ 0.07σ** (NOMINAL, rand007, rnd_max).

**44 구조 (NOMINAL + 무작위 30 + 극단 13), 최종 코드:**
| 방법 | 최악 | 구조별 최대의 중앙값 | 점별 중앙값의 중앙값 | 층 수 (중앙) | RCWA CPU 중앙 |
|---|---|---|---|---|---|
| **optical_layers (최종)** | **1.40σ** (rand003) | **0.54σ** | **0.023σ** | 82–108 (103) | 7.3 s |
| optical_layers plr=False | 1.82σ (rand003) | 0.78σ | 0.037σ | 47–68 (62) | 5.7 s |
| 등방 혼합 (이전 코드 실행) | 79σ (rand007) | 33σ | 1.3σ | 35–45 (44) | 6.5 s |
| exact_layers (기준) | 0 | 0 | 0 | 174–307 | 13.9 s |

- 채널별 최악 (optical): Rxx 1.08, Ryy 0.12, N 0.90, C 1.40, S 0.93σ.
- 1σ 초과는 44 구조 중 **1개뿐**이다: rand003 1.40σ.
  - rand003 의 파라미터: d_sti 125 nm(얕음), bow 2.17, dcd_sti 2.99, h_fin 19.8.
  - 나머지 43 구조는 ≤ 0.93σ 이고, 0.8σ 를 넘는 것은 rand008 0.93, dcd_sti_max 0.81, rand027 0.80 이다.
  - 극단 13 구조는 모두 ≤ 0.81σ 다.
- rand003 오차를 (2,1) 에서 구역별로 나누면 AA 바닥 구역 0.70σ, 트렌치 0.25σ, 나머지 ≤ 0.07σ 다 (전체 0.83σ).
- 따라서 **수용 기준(최악 ≤ 1σ)은 1/44 구조에서 미달**이다. 중앙값 기준(≪ 1σ: 점별 0.023σ, 구조별 최대 0.54σ)은 통과한다.
- 개선 이력 (같은 44 구조, (3,2)):
  - 계단 게이트 수정 전: 최악 3.50σ (rand007), 중앙 0.55σ.
  - 대비 게이트를 0.05–0.15 로 낮추고 바닥 모서리 계단성을 넣은 뒤: 1.65σ (rand004).
  - τ 경계 게이트(TAU_EDGE 0.02)를 넣은 뒤: 1.40σ.

### 5.4 연속성 — 층 출력 1차차분 max/median
방법: 21점, 0.02 nm 간격(swa 는 0.01°, bow_pos·rnd 는 0.0005). 층 스택 사이의 정확한 L1 거리로 계산했고, z 격자 샘플링은 쓰지 않았다.
- **NOMINAL 13 파라미터: voxel ≤ 1.001, optical_layers ≤ 1.135** (bow).
- 경계 사례 7개 (계면이 슬라이스 경계를 지나는 곳, 게이트 전이 근처): d_si@125, h_fin@28.7, t_pad@5, t_hm@25.4, rnd@0.005, cd_top@20(swa 90, bow 0), aa_tap@0.01. **voxel ≤ 1.001, optical_layers ≤ 1.161** (h_fin@28.7).
- 수용 기준 ≤ 1.5 를 통과했다. 임계값 분기는 없다(병합 임계 1e-9, 조각 제거 1e-6 의 비율 단위뿐).

### 5.5 노이즈 voxel (정답 + N(0, σ²), clean_frac)
| σ | ref_eps = 0 (기본) | ref_eps = 0.04 |
|---|---|---|
| 0 | 102 층 | 102 층 |
| 0.02 | 696 층 | 141 층 |
| 0.05 | 699 층 | 119 층 |
| 0.10 | 693 층 | 283 층 |
- 모든 경우 부피 잔차 ≤ 1e-13, 최소 분율 0, 대칭 0, CPU 0.11–0.19 s 다.
- ref_eps > 0 은 기준 컬럼의 작은 분율(노이즈 조각)을 C1 게이트로 0 으로 만들어 가짜 수평 절단을 막는다. 그러나 게이트 구간에서 경계 이동이 빨라져 정답 voxel 연속성이 2.9 까지 나빠진다(t_pad). 그래서 **기본값은 0** 으로 두었다. ML 예측 voxel 을 RCWA 에 넣을 때는 `ref_eps=0.04` 를 권장한다.
- 지표 쪽: σ = 0.01 / 0.05 에서 |Δd_si| = 3.5 / 9.4 nm, |Δcd_m| = 0.34 / 0.83 nm. d_si 는 si_c 를 전 슬라이스에 적분하므로 clip 편향에 민감하다(ML 전문가 참고).

## 6. 층 수와 RCWA 시간
- 최종 optical_layers 는 82–108 층(중앙 103)이고 RCWA (3,2) CPU 중앙 7.3 s 다. exact_layers 는 174–307 층, 13.9 s 다.
- `plr=False` 를 쓰면 62 층, 5.7 s 로 줄지만 최악 1.82σ, 구조별 최대의 중앙값 0.78σ 로 나빠진다.
- 층 수 증가의 원인: PLR 이 슬라이스마다 절반 절단 1개(+~40 층)를 더하고, 바닥 경사 중심 절단이 컬럼마다 하나씩 생긴다.
- `dram_expert.md` 의 46 층, 2.75 s 예산과 비교하면 시간은 약 2.6 배다. 시간이 더 중요하면 plr=False 가 대안이다 (정확도 0.78σ 중앙).
- 하위층 묶기(mean-shift)로 층을 줄이는 방법은 정확도를 깨서 기각했다 (4절).
- 측정 시간은 부하가 섞인 머신에서 잰 값이다. 더 줄일 여지는 rcwa 쪽(대칭 축소, harmonics)이 크다.

## 7. 얇은 막의 voxel 표현 한계
- 패드 산화막(3–8 nm)과 하드마스크 바닥은 DZ = 5 nm 슬라이스 안에서 분율로만 남는다. 수평 계면이라 물질 순서 누적 절단(4절 1단계)으로 위치가 정확히 복원된다(패드 영역 스펙트럼 오차 ≤ 0.05σ).
- 같은 슬라이스에 측벽까지 걸리면(트렌치 벽의 패드 끝) 2상 x-모델은 근사다. 패드 끝의 측면 형상(수 nm)은 voxel 1–2개로만 표현된다.
- 트렌치 바닥 라운딩(h ~1–9 nm)은 1–2 슬라이스 안에 있다. 컬럼별 경사 모델로 복원하지만, 남은 오차의 대부분은 AA 바닥과 그 근처 벽 열이다 (rand003 의 구역별 오차: AA 바닥 0.70σ / 전체 0.83σ). 바닥 라운딩이 슬라이스 경계를 가로지르고 측벽 테이퍼가 바닥 모서리까지 이어지면, 이웃 슬라이스로부터의 2상 사영이 근사가 된다.
- 노이즈 섞인 voxel 에서는 위 복원 정보(작은 분율 차이)가 노이즈에 묻힌다 → 5.5절.

## 8. dram_geometry 에 대한 의견
- 버그는 찾지 못했다. `slice_rects_arrays`, `layer_breakpoints`, `reference_profile`, `true_metrics` 를 사용한 모든 검사가 일치했다.
- `reference_profile(nsub=200)` 은 중점 규칙 때문에 ox_a, sn_a, ox_s 에서 최대 0.05 nm, w_c 에서 0.036 nm 차가 난다(nsub 4000 이면 ≤ 0.003). 지표 비교는 `true_metrics` 를 쓰는 것이 좋다.
- `dram_expert.md` 의 RCWA 예상 46 층은 등방 분할 기준이다. 등방 분할은 30σ 대 오차를 낸다. 1σ 기준을 맞추는 하위층 분할은 6절의 층 수가 필요하다.

## 9. 미해결
- 1σ 를 넘는 구조가 1/44 남았다 (rand003 1.40σ). 원인은 AA 바닥 모서리다. 후보 개선책은 두 가지다.
  - 바닥 컬럼에서 경사 폭을 이웃 2 슬라이스로 외삽.
  - AA 바닥 슬라이스에만 PLR 을 4분할로 확장 (층 +~10).
- 노이즈 voxel 에서 ref_eps = 0 이면 ~700 층이 된다 → 예측 voxel 에는 `ref_eps=0.04` 를 권장한다 (5.5절).
