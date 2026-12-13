# OCD 레서피 전문가 보고서 — 스펙트럼 모델 · DB · 감도/CRB · 고전 OCD · 평가

담당: ocd-metrology-expert · 기준: SPEC v1.2 §1, §4, §6, §7
담당 파일: `ocdvox/spectra.py`, `ocdvox/database.py`, `ocdvox/recipe.py`, `scripts/01_generate_db.py`, `scripts/03_evaluate.py`

> **갱신 (검증 Round 1 반영, SPEC v1.3/v1.4)**: F2, W4, W5를 반영했다(아래 §8).
> **아래 §3.1 감도 수치와 smoke/라이브러리 결과는 옛 층 구성(슬라이스당 5 nm 층, 선형 ε 혼합) 기준이라 무효다.** optics F1 수정 후 재생성한다.
> `data/classic_lib.npz`, `data/db_smoke.npz`도 옛 층 구성이다. 라이브러리는 `layering` 키가 없어서 `is_valid`에서 자동으로 거부되고, 03 실행 시 다시 만든다.

상태: 구현 완료. smoke DB(n=64, NV)로 01 → 02(2 에폭 모델) → 03 종단 실행을 확인했다. **전체 DB 생성과 최종 평가는 매니저가 실행한다**(명령은 §7).
고전 OCD 라이브러리 `data/classic_lib.npz`(600개, NV, (2,2))는 미리 만들어 두었다. RCWA 결과가 바뀌면 fingerprint 검사에서 걸려 자동으로 다시 만든다.

---

## 1. 스펙트럼 모델 (`ocdvox/spectra.py`)

| 항목 | 내용 |
|---|---|
| `WAVELENGTHS` | `linspace(250, 850, 49)` nm |
| `CHANNELS` | `("Rxx_0","Ryy_0","N_65","C_65","S_65")` → `(5, W)` |
| 수직입사 | θ=0, φ=0: Rxx = \|r_pp\|², Ryy = \|r_ss\|² (p ≡ x, s ≡ y) |
| 65° SE | φ=0: ρ = r_pp/r_ss, N = (1−\|ρ\|²)/(1+\|ρ\|²), C = 2Re ρ/(1+\|ρ\|²), S = 2Im ρ/(1+\|ρ\|²) |
| RCWA 층 | **v1.3/v1.4**: `frac_layers, thick = voxel.optical_layers(frac)`(2상 컬럼 모델, mode "material", 구조당 약 23–35층). 슬라이스 내부의 막 계면을 voxel로 정의된 높이에 놓는다. 이전의 슬라이스당 5 nm 선형 ε 혼합은 p-편광에서 최대 약 50σ 오차가 있었다(검증 F2). 상부 air, 기판 Si. `spectra.LAYERING = "optical_layers/material"` |
| 호출 | `rcwa.reflect_zero_order_multi(..., angles=((0,0),(65,0)), harmonics=(2,2), factorization="nv")`. 두 입사각이 FFT/convolution 전처리를 공유한다. **SPEC v1.2에 따라 NV를 명시적으로 넘긴다**(`spectra.FACTORIZATION`) |
| API | `simulate_spectrum(frac, harmonics=(2,2))`, `simulate_params(params)`, `simulate_jones`, `jones_to_channels`, `add_noise(spec, rng, level)`, `noise_sigma(spec, level)`, `noise_cov(spec, level)`, `noise_basis` |

### 1.1 기초 검증
- bare Si: RCWA 경로(voxel 격자 전체 Si)와 TMM Fresnel의 차이가 5채널 최대 6.7e−16이다. 633 nm에서 N = 0.815, C = −0.579, S = −0.004이고, Ψ ≈ 17.7°, Δ ≈ 180°로 Brewster 각 아래의 Fujiwara 관례와 맞는다.
- SiO2 100 nm / Si 균일막: TMM과의 차이가 최대 2.7e−15이다.
- 장비 노이즈의 실측 표준편차(add_noise, level 1)는 R 약 1.0e−3, NCS 약 1.5–1.7e−3이다.

### 1.2 장비 노이즈 모델 (근거)
실제 양산 OCD 장비(편광 수직입사 반사계 + 회전보상기 분광 엘립소미터)의 1σ 반복성 수준으로 잡았다. 성분은 **백색 + 파장 상관(저차, low-rank)** 두 가지다.

| 채널 | 백색(파장별 독립) | 파장 상관 성분(스펙트럼마다 한 번 추출) | 근거 |
|---|---|---|---|
| Rxx, Ryy | σ = 0.15 %·R + 5e−4 | 곱셈 이득 R·(g0 + g1·x), g0 ~ N(0, 0.1 %), g1 ~ N(0, 0.05 %). x = (λ−550)/300. **Rxx·Ryy 공통** | 분광 반사계의 반복성은 보통 0.1–0.3 % 상대 오차다. 절대 바닥(5e−4)은 UV·반사방지 dip에서 dark/stray-light 잔차를 나타낸다. 이득·기울기 오차는 램프 드리프트와 기준 웨이퍼 보정 오차에서 온다 |
| N, C, S | σ = 1.5e−3 | 채널별 오프셋 + 기울기 c0 + c1·x, c0 ~ N(0, 8e−4), c1 ~ N(0, 5e−4) | RCE의 NCS 정밀도는 대략 1–2e−3이다. 상관 성분은 편광자/보상기 방위각·지연 보정 잔차와 작은 입사각 오차를 나타낸다 |

- 점별 총 σ는 R이 약 0.2 %·R + 5e−4, NCS가 약 1.7–1.8e−3이다. SPEC §4 명목값(R 0.2 %+0.0005, NCS 0.002)과 같은 수준이다.
- `noise_cov`는 전체 공분산 Σ = diag(백색²) + G·Gᵀ (5W×5W, G는 8개 상관 기저)를 정확히 돌려준다. **χ², 회귀, CRB는 모두 Σ의 Cholesky로 백색화(whitening)해서 계산한다**(`recipe.Whitener`). 그래서 상관 성분이 "공짜 정보"로 취급되지 않는다.
- 검증: 정답 구조의 noise-free 스펙트럼과 noisy 측정 스펙트럼 사이의 χ²(백색화 평균)는 1.01(smoke 10개 중앙값)이다. 노이즈 모델과 백색화가 서로 일관된다.
- `level`은 모든 성분을 선형으로 키운다(0이면 노이즈 없음). ML 학습(`ml.make_noise_fn("auto")`)이 이 함수를 그대로 쓴다.

## 2. DB 생성 (`ocdvox/database.py`, `scripts/01_generate_db.py`)

- `generate(n, seed, workers, out="data/db.npz", vox_out=None, harmonics=(2,2), checkpoint_every=200, resume=True)`
- db.npz 키: `spectra (N,5,49) f32` (**노이즈 없음**, 노이즈는 소비자가 add_noise로 붙인다), `params (N,13) f32`, `wavelengths`, `param_names`, `channels`, `split int8` (0/1/2 무작위 80/10/10, seed+1 독립 스트림), `seed`, `harmonics`, `factorization`, `sec_per_sample`
- `voxels.npy`: uint8 (N,40,32,32,4) = round(frac·255). `np.lib.format.open_memmap`으로 쓰고 행 순서는 db.npz와 같다. 경로는 out에서 유도한다(`db.npz → voxels.npy`, `db_smoke.npz → voxels_smoke.npy`).
- RCWA 입력은 voxelize의 float frac(정확값)이다. uint8 양자화는 ML 학습용 저장 형식에만 쓴다.
- 병렬화: spawn Pool. 워커는 OMP/OPENBLAS/MKL/VECLIB/NUMEXPR 스레드를 1로 두고, threadpoolctl도 시도한다.
- **재개 가능**: `<out>.partial.npz`(spectra + done mask)를 200개마다 체크포인트한다. voxel은 memmap에 바로 쓴다. 같은 명령을 다시 실행하면 이어서 진행한다. 검증: 25/40까지 된 부분 체크포인트에서 재개한 결과가 한 번에 생성한 결과와 비트 단위로 같았다.
- 재현성: params는 `sample_params(default_rng(seed), n)`으로 미리 뽑으므로 결과가 worker 수와 재개 여부에 무관하다. 4 워커와 8 워커 결과가 비트 단위로 같음을 확인했다.
- 로그: 50개마다 진행률, wall s/sample, 워커당 s/sample, ETA를 출력한다. 끝나면 `<out>.log.json`을 남긴다.
- smoke DB: `data/db_smoke.npz` + `data/voxels_smoke.npy` (n=64, seed 7, NV). `ml.load_db`로 로드할 수 있다(사분면 (64,40,16,16,4), 거울 비대칭 0).

### 2.1 속도 벤치마크 (NV, (2,2), W=49, 두 입사각, 랜덤 구조)

| workers | wall s/sample | 워커당 s/sample |
|---|---|---|
| 1 | 0.67 | 0.64 |
| 4 | 0.38 | 1.44 |
| 6 | **0.35** | 1.91 |
| 8 | 0.35 | 2.49 |

- 6 워커에서 포화된다. 행렬곱이 공유 AMX 유닛으로 몰리기 때문이다(옵틱스 전문가 지적과 일치). 4 성능 코어 + 4 효율 코어 머신이다.
- 다른 에이전트의 RCWA 작업이 동시에 돌면 단일 스레드가 1.6 s/sample까지 느려지는 것을 관측했다. **DB 생성 중에는 다른 무거운 작업을 피해야 한다.**
- Laurent 대비: 같은 조건에서 8 워커 0.31 s/sample → NV 0.35 s/sample (+13 %).

## 3. 레서피 도구 (`ocdvox/recipe.py`)

| API | 내용 |
|---|---|
| `Whitener(meas, level)` | Σ = noise_cov의 Cholesky L. 잔차/자코비안을 L⁻¹로 백색화 |
| `gof(meas, sim, level)` | `chi2` (전체 Σ 백색화 평균, 완벽한 모델이면 약 1), `chi2_diag`, `gof_r2` = 1 − Σ(r/σ)² / Σ((m − 채널 평균)/σ)², 채널별 rms |
| `jacobian(params, steps, rel, idx, workers)` | simulate_params 중앙차분. 기본 스텝 `DEFAULT_STEPS`(두께/CD 0.25 nm, taper 0.004, ell 0.002 등). 경계(d_rec = 0 등)에서는 한쪽 차분 |
| `profile_jacobian(params)` | extract_profile(voxelize(p±h)) 미분 (RCWA 없음) |
| `sensitivity_report(params=NOMINAL, level, J=None, free_idx)` | 노이즈 정규화 감도(채널별/전체/범위당), CRB 3σ(전체 부동 / 단독), 상관행렬, **범위 사전분포를 넣은 Bayesian CRB**, CRB를 프로파일 D(z)와 막두께로 전파한 값, Fisher 고유값, 약관측 플래그(`weak`, `weak_prior`) |
| `refine(meas, init, free_idx, level, max_nfev, fixed, bounds)` | RCWA-in-the-loop 가중 비선형 최소제곱(scipy TRF = 경계 있는 LM형 trust region, x_scale='jac'). 잔차 캐시 + 전방차분 자코비안이라 반복 1회 = 1 + n_free 회 RCWA. 경계는 생성 범위 ±10 % |
| `ClassicLibrary(path)` | `.build(n=600, seed, workers)` 7차원 LHS 사다리꼴 라이브러리. 캐시에 fingerprint(명목 스펙트럼, 1e−7) + factorization + harmonics 검사. `.search` 백색화 χ² 최근접. `.fit` 라이브러리 시작점 → 7-파라미터 LM, χ² > 3이면 **다른 시작점 재시도**(아래) |

### 3.1 감도 분석 (명목 구조, NV (2,2), 노이즈 level 1)
명목 구조: t_mask 25, t_ox 110, d_rec 4, cd_top 62, taper 0.75, bow_amp 6, bow_pos 0.35, bow_w 0.20, a2..a4 = 0, mask_dcd 1, ell 1.0.

| 파라미터 | 범위 전체 변화의 감도 [σ] | CRB 3σ 단독 | CRB 3σ 13개 모두 부동 | CRB 3σ 13개 + 범위 사전 | 고전 7개 CRB 3σ |
|---|---|---|---|---|---|
| t_mask | 10 610 | 0.006 nm | 0.34 nm | 0.31 nm | 0.17 nm |
| t_ox | 25 860 | 0.007 nm | 0.33 nm | 0.31 nm | 0.18 nm |
| d_rec | 177 | 0.14 nm | 1.9 nm | **1.07 nm** | 0.49 nm |
| cd_top | 4 393 | 0.024 nm | 24 nm | **7.0 nm** | 0.48 nm |
| taper_r | 1 125 | 0.0015 | 0.93 | 0.115 | 0.015 |
| bow_amp | 544 | 0.066 nm | 29 nm | **5.8 nm** | – |
| bow_pos | 300 | 0.0045 | 3.3 | 0.19 | – |
| bow_w | 173 | 0.0031 | 3.1 | 0.14 | – |
| a2 / a3 / a4 | 133 / 54 / 26 | 0.11 / 0.28 / 0.59 nm | 62–82 nm | **3.8 / 3.3 / 3.3 nm** | – |
| mask_dcd | 1 018 | 0.041 nm | 25 nm | **7.1 nm** | 0.52 nm |
| ell | 733 | 0.001 | 0.011 | 0.008 | 0.005 |

채널별 기여(단위 변화당 σ)는 모든 파라미터에서 S_65가 가장 크고 N_65, C_65가 그다음이다. Rxx/Ryy는 ell(Rxx ≠ Ryy)과 taper에서만 비슷한 크기로 기여한다.

**핵심 해석**
1. **개별 파라미터는 퇴화(degenerate)되어 있다.** 13-파라미터 Fisher 행렬의 조건수는 약 1e11이다. 범위 전체를 바꿔도 χ 변화가 1σ 미만인 고유방향이 **3개**다. 주요 상관(사전 포함): cd_top–mask_dcd −0.997(마스크 홀 직경 cd_top+mask_dcd만 잘 정해짐), t_mask–t_ox −0.99(총 높이만 잘 정해짐), cd_top–bow_amp −0.88, cd_top–taper −0.87, taper–bow_pos −0.83. 산화막 상단 직경이 일정하게 이동하는 것을 bow/Legendre 조합이 거의 흉내 낼 수 있다.
2. **반면 프로파일 D(z)는 관측된다.** 범위 사전을 넣은 CRB를 D_eq(z)로 전파하면 산화막 내부 3σ = 1.0–2.0 nm(z>0 중앙값 1.5 nm)다. 이보다 큰 곳은 마스크/산화막 계면 슬라이스(5.5 nm), 바닥 근처(2.6–3.1 nm), 마스크 구간(0.47 nm)이다. 즉 ML이 파라미터가 아니라 voxel/프로파일을 직접 복원하는 접근은 물리적으로 타당하다. 파라미터 오차는 커도 프로파일 오차는 작을 수 있다.
3. **약하게 관측되는 양**(범위 사전을 넣어도 3σ가 범위의 10 %를 넘는 것): d_rec(1.07 nm, 리세스는 χ 기여가 작다), 자유형 잔차 a2..a4(범위의 약 70 %: 단독일 때는 관측되지만 bow와 상관되어 사실상 사전이 결정), bow 형상(bow_amp/pos/w), cd_top/mask_dcd 분리, taper.
4. 고전 7-파라미터 모델은 퇴화가 풀려 CRB가 작다(D_eq 3σ 0.17–0.55 nm). 그러나 **실제 구조에 bow/잔차가 있으면 이 작은 정밀도가 정확도를 뜻하지 않는다**(모델 오차, §4). 이것이 데모의 핵심 비교다.

## 4. 고전 OCD 기준선 (library + LM)

- 모델: bow_amp = a2 = a3 = a4 = 0, 자유 파라미터 (t_mask, t_ox, d_rec, cd_top, taper_r, mask_dcd, ell).
- 라이브러리: 600개 LHS(생성 범위). 8 워커로 247 s 걸렸다(경쟁 부하 포함). `data/classic_lib.npz`.
- 회귀: 백색화 χ² 최근접 → TRF/LM 7 파라미터(최대 8 반복).
- **실무형 재시도**: χ² > 3이면 다양한 라이브러리 시작점(범위 정규화 거리 > 0.2) 최대 2개를 5 반복씩 추가로 시도하고, 승자가 반복 상한에 걸렸으면 한 번 더 다듬는다. 이렇게 한 이유: smoke 시험에서 bow가 거의 없는 구조(#56)가 t_mask/t_ox 맞바꿈(총 높이는 같음) 국소 최소에 빠져 χ² = 182가 나왔다. 이것은 모델 오차가 아니라 검색 실패이므로, 비교를 공정하게 하려면 고전 OCD를 실무 수준으로 강하게 만들어야 한다.

  | 사례 | 재시도 전 χ² | 재시도 후 χ² |
  |---|---|---|
  | #8 (큰 자유형 잔차) | 181 | 1.53 |
  | #56 (bow 0.8, 거의 사다리꼴) | 182 | 14.0 (시작점 3개 + polish, RCWA 142회) |
  | #15 (bow 9.7) | 23.3 | 18.5 |

  #56은 재시도 후에도 국소 최소(mask_dcd 부호 반전, ell 0.99 vs 0.965)에 남는다. 정답의 사다리꼴 투영에서 시작하면 χ² = 1.23으로 수렴한다. 즉 **7차원 600개 라이브러리는 너무 성기다.** 실무 라이브러리는 1e5개 이상이다. 국소 선형 라이브러리 회귀로 시작점을 잡는 방법도 시험했지만 결과가 들쭉날쭉해서 채택하지 않았다.
- **그래서 03에 "oracle" 사다리꼴 적합을 함께 넣었다.** 정답 파라미터의 사다리꼴 투영(bow = a = 0)에서 LM을 시작하는 적합으로, 순수 **모델 오차의 하한**이다. `classic`(실무형 검색) − `classic_oracle`(모델 오차만)의 차이가 검색 실패분이다. 샘플별 `search_failure` 플래그는 classic χ² > 2·oracle χ² + 1일 때 켠다. 이렇게 하면 ML과의 비교에서 "고전 OCD가 원래 못하는 것(모델 오차)"과 "우리 라이브러리가 작아서 생긴 것(검색 실패)"을 분리해 공정하게 보여 줄 수 있다.
- smoke에서 관찰한 핵심 현상: 강한 bow(#18, bow 11.3)에서 oracle 적합의 χ²는 3.5로 1에 가깝지만 D_eq z>0 RMSE는 **4.5 nm**다. 퇴화된 파라미터(cd_top, taper, mask_dcd, d_rec)가 bow를 보상하기 때문에 **모델 오차가 χ²에 잘 드러나지 않고 프로파일 bias로 숨는다.** 고전 OCD의 전형적인 위험이다.
- 시간: 8 워커 부하에서 RCWA 1회 약 3.3 s(전체 처리량 약 0.35 s/RCWA). classic 적합 1회는 RCWA 57–64회(재시도 없음)에서 100–180회(재시도 포함), oracle은 최대 6 반복(약 25–45회).

## 5. 평가 스크립트 (`scripts/03_evaluate.py`)

출력(`results/`, 4 유효숫자, NaN → null):

| 파일 | 내용 |
|---|---|
| `metrics_test.json` (a) | 테스트셋 전체: ml_direct / ml_refined / ml_params(기준선 P → voxelize). 물질별 IoU, CD(z) RMSE·bias·count를 깊이별로(Dx, Dy, D_eq), 전체 및 z>0, 막두께(t_mask, t_ox, d_rec, top_z) bias/RMSE/p95, 유효 슬라이스 불일치율, 샘플별 RMSE 분포, 파라미터 RMSE/bias, bow 강도별 층화 |
| `classic_vs_ml.json` (b) | 같은 부분집합에서 classic, classic_oracle(정답 투영 시작, 모델 오차만), ML 3종(+ 선택 hybrid)의 같은 지표. classic 샘플별 χ², GOF, 시작 라이브러리 χ², RCWA 횟수, bow/잔차, χ²–bow 상관 |
| `closure.json` (c) | 예측 voxel(ml_refined, ml_direct)과 ml_params를 RCWA로 재계산해 측정 스펙트럼과 비교한 χ²/GOF 분포. classic 적합 χ²와 정답 기준(노이즈 바닥 약 1)도 포함 |
| `noise_robustness.json` (d) | 노이즈 0, 1, 2, 4×에서 ML 3종의 IoU, D_eq z>0 RMSE, Dx/Dy, 막두께 |
| `sensitivity.json` (e) | §3.1 전체(13개, 고전 7개). 상관행렬, 프로파일 CRB, 노이즈 정규화 감도 스펙트럼(파라미터별 범위 10 % 변화) |
| `examples.json` (f) | 사례 8개: typical, strongly bowed, strongly elliptical, worst ML, large free-form, near-trapezoid, strong taper, large mask/oxide CD step. 정답/ML/classic 파라미터, x–z·y–z 단면(labels + frac %, ML은 frac_std×1000), 프로파일(true/ml/ml_direct/ml_params/classic), 스펙트럼(measured noisy, true, σ, ML-RCWA, ml_params-RCWA, classic-RCWA), 사례별 GOF |
| `summary.json` (g) | 헤드라인 수치, 감도 요약, 노이즈 모델, 단계별 시간 |

- 측정 스펙트럼 = DB 노이즈 없는 스펙트럼 + add_noise(level 1, seed 2024). 모든 방법이 같은 측정값을 쓴다.
- 정답 프로파일은 `extract_profile(voxelize(params))`(정확값)이다. ML voxel 예측은 `ml.extract_profile_pred`로 처리한다(SPEC v1.1). 파라미터에서 나온 구조(classic, ml_params)는 정확히 voxelize한다.
- 사례는 테스트셋 극단값에서 고르고, classic 부분집합에 우선 포함한다. 나머지는 seed로 무작위 채운다.
- RCWA 작업(라이브러리, classic, closure, 감도 J 26회)은 한 Pool에서 처리한다. 오래 걸리는 classic을 먼저 제출한다.
- JSON 크기: 사례 8개 기준 examples 1.26 MB, 전체 1.34 MB (< 2 MB).
- smoke 종단 실행 1(n=64 전체, 2 에폭 모델, classic 8 · closure 8 · 사례 8, 600 라이브러리 생성 포함): 8.3분, 오류 없음. smoke 2(oracle 포함, classic 3, 캐시된 라이브러리 사용): 2.8분, 오류 없음. (모델이 2 에폭이라 ML 수치 자체는 의미가 없다.)

## 6. 다른 담당자 코드에서 발견한 사항 (수정하지 않음)

1. **voxel.py**: `voxelize`가 d_rec < 0(범위 밖)을 검사하지 않는다. lo/hi 층이 겹쳐 Si가 산화막 안으로 올라온다(z = 2.5 nm 슬라이스 코너에 Si 0.375, 경고 없음). recipe는 FIT_LO로 d_rec ≥ 0을 강제하고 차분도 경계에서 한쪽으로 하므로 내 쪽 영향은 없다. 그래도 `voxelize`에 assert 또는 clip(0)을 권장한다.
2. **ml.py**: 잠재 보정 가중치 W = 1/(σ_noise² + σ_F²)가 **대각**이다(경험적 점별 σ). 내 노이즈 모델의 파장 상관 성분(R 이득, NCS 오프셋/기울기)은 반영되지 않는다. 영향은 작을 것으로 보지만, 엄밀하게 하려면 저차 상관 성분을 투영해 제거하거나 Σ 백색화를 권장한다. 대리모델 χ²(`chi2_after`)는 RCWA 폐루프가 아니다. 03의 closure.json이 진짜 폐루프 값이다.
3. **rcwa.py**: bare Si와 균일막은 TMM과 1e−15 수준으로 일치한다. 문제는 발견하지 못했다. 처리량은 공유 AMX 때문에 6 워커 이상에서 포화된다(0.35 s/sample).
4. 13-파라미터 생성 모델 자체의 퇴화(§3.1-1)는 버그가 아니라 물리다. 다만 ML 파라미터 회귀 헤드(P)의 파라미터별 RMSE가 cd_top, mask_dcd, bow, a_j에서 크게 나올 것이다. 이것은 정상이며, 프로파일 지표로 판단해야 한다.

## 8. 검증 Round 1 반영 내역 (2026-12-12)

| 항목 | 조치 | 확인 |
|---|---|---|
| F2 | `simulate_spectrum`이 `voxel.optical_layers(frac)`의 하위층으로 RCWA를 부른다. DB, 측정 스펙트럼, closure, 라이브러리, recipe 모두 이 함수 하나를 거치므로 일괄 적용된다. DB 메타 `layering="optical_layers/material"`. 라이브러리 캐시는 layering 불일치 시 무효 처리 | 슬라이스 경계와 어긋난 막 스택(Si3N4 23.7 / SiO2 97.3 / Si)이 TMM과 최대 4.5e−15(2.6e−12σ)로 일치한다. 이전 방식은 수십 σ 차이였다 |
| W4 | `recipe.NOMINAL` = t_mask 24.6, t_ox 108.3, d_rec 3.7(top 132.9, 리세스 바닥 −3.7). 계면이 모두 5 nm 경계 밖에 있다 | NOMINAL 28층 |
| W5 | `generate`/`benchmark`가 params를 float32로 반올림한 다음 시뮬레이션한다 | 저장된 params로 다시 계산하면 스펙트럼(float32) 차이 0, uint8 voxel 차이 0 |

속도(NV (2,2), optical_layers, 머신 유휴 상태): 단일 스레드 0.56–0.79 s/sample. **6 워커 0.30 s/sample**(24개). 층 수가 줄어 이전 0.35 s/sample보다 빠르다. N=4000이면 약 20분이다.

## 9. 예제 사례의 프로파일 불확도 (대시보드 요청, 2026-12-12)

- `examples.json`의 `cases[].profiles.ml`에 `Dx_std`, `Dy_std`, `D_eq_std`(NZ,)를 추가했다. 무효인 곳은 null이다.
- 계산 방법: 03 안의 `per_head_fracs`가 `ml.predict`의 단계(standardize → 헤드별 인코딩 → 잠재 보정 → decode → 미러)를 모델 메서드로 그대로 재현해 헤드별 frac을 만든다. ml.py는 수정하지 않았다. 각 헤드 frac에 `extract_profile_pred`를 적용하고 헤드 간 std를 구한다. 헤드 하나라도 무효이거나 평균 프로파일이 무효인 슬라이스는 NaN으로 둔다.
- 검증(smoke 모델): 헤드 평균이 `predict`의 frac과 정확히 같다(최대 차이 0). 사례마다 `metrics.head_mean_vs_predict_maxdiff`로 기록한다.
- 주의: 이 값은 **앙상블(epistemic) 불확도만** 담는다. ML 보고서에 따르면 epistemic은 aleatoric보다 훨씬 작으므로, 프로파일 std는 실제 오차보다 작게 나올 수 있다. 대시보드에 "앙상블 분산"이라고 표기해야 한다.

## 10. 최종 레서피 제안: 하이브리드 "ML voxel → 물리 정밀화" (`scripts/04_hybrid.py`)

배경: 전체 평가에서 voxel-ML의 D_eq RMSE(z>0)는 우수했다(test 1.76 nm, bow ≥ 8에서는 classic보다 좋음). 그러나 RCWA 폐루프 χ² 중앙값은 약 33(정답 0.99, classic 1.40)이었다. ML 출력은 좋은 초기값이지만 계측 등급 해는 아니다.

절차(측정 1개당):
1. voxel-ML 예측(잠재 보정 포함).
2. **투영 (RCWA 없음)**: `recipe.project_to_params` = argmin_p ‖voxelize(p) − frac_ML‖²(코너 사분면, 부피분율 L2). 시작점은 두 개다: `recipe.init_from_profile(extract_profile_pred(frac_ML))`(막두께는 그대로, cd_top/taper는 산화막 Dx 1차 적합, mask_dcd는 마스크 Dx, ell은 Dy/Dx 중앙값)과 ML 파라미터 헤드. 결과는 항상 물리적으로 유효한 13-파라미터 구조다. 자기 검증: 정답 voxel을 투영하면 파라미터를 1e−3 이내로 복원한다(mid-range 시작점 하나만 쓰면 t_ox가 17 nm 틀린 국소 최소에 빠진다. 그래서 프로파일 기반 시작점이 필요하다).
3. **RCWA LM (13개 전부)**: 잔차는 전체 노이즈 공분산으로 백색화하고, Gaussian prior N(p_proj, σ_cal²)를 잔차로 덧붙인다(`recipe.refine(..., prior_mu, prior_sigma)`). 반복은 최대 8회(1회 = RCWA 14번).
   - **prior 선택 근거**: σ_cal은 2단계 투영 결과의 파라미터 오차 RMS를 **검증(val) split** 96개(독립 노이즈)에서 잰 값이다(바닥값 범위의 2 %). 즉 prior는 "ML 사후분포"의 Gaussian 근사이고, 테스트 데이터로 튜닝하지 않았다. Fisher 분석(§3.1)에서 스펙트럼으로 안 보이는 방향이 3개(cd_top/mask_dcd/bow/Legendre 조합)다. prior는 이 방향만 ML 기하로 고정하고, 관측 가능한 방향은 스펙트럼이 결정한다(관측 방향의 데이터 정보량이 prior보다 수 자릿수 크다). 범위 prior(σ = range/√12, 중앙 중심, `--prior range`)는 null 방향을 범위 중앙 쪽으로 끌어 bias를 만들고 폭이 너무 넓다. 그래서 기본값으로 쓰지 않았다.
   - 측정값 재현: 03과 같은 seed(summary.json)로 노이즈를 다시 뽑고, examples.json의 측정 스펙트럼과 대조한다(4자리 반올림 내 일치, 상대 4.5e−4).

### 결과 (classic 부분집합 24개, 같은 행과 같은 측정 노이즈, `results/hybrid.json`)

| 방법 | IoU | D_eq RMSE z>0 | bias | Dx / Dy RMSE | t_mask / t_ox / d_rec RMSE | 샘플별 p90 / max | 폐루프 χ² 중앙값 |
|---|---|---|---|---|---|---|---|
| **hybrid (ML→투영→RCWA LM+prior)** | **0.994** | **0.83 nm** | −0.04 | 0.86 / 0.84 | **0.23 / 0.24 / 0.30** | 1.36 / 2.00 | **0.97** |
| hybrid_init (투영만) | 0.976 | 2.04 | −0.32 | 2.40 / 2.37 | 0.52 / 0.55 / 1.28 | 3.17 / 4.12 | 28.0 |
| ML refined (voxel) | 0.975 | 2.07 | −0.32 | 2.53 / 2.62 | 0.56 / 0.56 / 1.23 | 3.18 / 4.14 | 34.9 |
| classic (라이브러리+LM) | 0.981 | 2.04 | +0.33 | 2.24 / 2.15 | 0.60 / 0.57 / 0.94 | 3.09 / 4.67 | 1.40 |
| classic_oracle | 0.983 | 2.02 | +0.26 | 2.21 / 2.14 | 0.51 / 0.53 / 0.59 | 3.06 / 4.68 | 1.34 |
| 정답 (노이즈 바닥) | | | | | | | 0.98 |

bow 강도별 D_eq RMSE z>0 [nm]:

| 층 | n | hybrid | ML refined | classic | classic_oracle |
|---|---|---|---|---|---|
| bow < 4 | 11 | **0.79** | 1.62 | 1.39 | 1.33 |
| bow 4–8 | 8 | **0.75** | 2.11 | 1.63 | 1.55 |
| bow ≥ 8 | 5 | **1.03** | 2.81 | 3.51 | 3.57 |
| near-trapezoid (bow<3, Σ\|a\|<2) | 3 | 1.35 | 2.14 | **0.61** | 0.61 |

- 폐루프: 24개 모두 χ² < 2이고 중앙값 0.97로 정답의 노이즈 바닥(0.98)과 같다. 즉 **계측 등급**이다. 초기값 χ² 중앙값 28에서 출발해 LM 8회 이내(RCWA 평균 101회)에 수렴했다.
- 파라미터 RMSE(hybrid): 막두께 0.23–0.30 nm, ell 0.003. 퇴화 방향의 파라미터(cd_top 2.6, mask_dcd 2.5, bow_amp 2.7, a_j 1.0–1.6 nm)는 여전히 크다. 그래도 프로파일은 정확하다. §3.1의 "파라미터는 퇴화, 프로파일은 관측" 결론과 일치한다.
- prior σ_cal(val 96개): t_mask 0.73, t_ox 1.2, d_rec 0.84, cd_top 3.7, taper 0.073, bow_amp 3.7, a_j 1.7–2.1, mask_dcd 3.7 nm, ell 0.028.
- 시간: 전체 21.7분(6 워커). 내역은 val 보정 3.1분, 투영 0.8분, RCWA LM 17.9분(샘플당 CPU 262 s). classic 적합(222 s/샘플 CPU)과 비슷한 비용이다. 별도 라이브러리가 필요 없다.

**해석과 단서**
1. 하이브리드는 ML의 기하 사전지식(관측되지 않는 방향)과 RCWA의 정확한 물리(관측되는 방향)를 결합한다. 그 결과 D_eq 오차가 ML·classic 대비 약 2.5배 줄었다(2.07/2.04 → 0.83 nm). bow ≥ 8에서는 3.4배(3.51 → 1.03 nm) 줄었다. 막두께도 2–4배 좋아졌다.
2. **공정성 단서**: 이 데모에서는 하이브리드의 13-파라미터 생성기가 정답과 **같은 모형 족**이다. classic(사다리꼴)에는 모델 오차가 있고 하이브리드에는 없다. 실제 공정 형상이 이 생성기 밖에 있으면, 투영 단계에서 그만큼 모델 오차가 생긴다. 그 경우 대안은 voxel 공간에서 직접 정밀화하는 것이다(예: ML 잠재공간 z를 RCWA로 보정. 비용이 더 크다). 데모 결론은 "자유도 높은 파라미터화 + 데이터 기반 prior가 사다리꼴보다 낫다"로 쓰는 것이 정확하다.
3. near-trapezoid(n=3)에서는 classic이 더 좋다(0.61 vs 1.35 nm). 모델이 정확히 맞으면 자유도가 적은 쪽이 유리하다. 하이브리드는 null 방향의 잔여 불확도(prior 한계, §3.1 prior CRB의 D_eq 3σ 약 1.5 nm ≈ 1σ 0.5 nm)를 그대로 가진다.
4. prior가 χ²에 기여한 양은 0.4–22(합)로 작아서, 데이터와 prior가 크게 충돌하지 않는다.

실행: `.venv/bin/python scripts/04_hybrid.py --workers 6` (기본 max_nfev 8, prior "ml", n_cal 96). summary.json에는 `hybrid` 블록만 추가했다.

## 7. 실행 명령 (매니저용)

```bash
cd /Users/soodaddy/claude-lesson/ocd_profile
# DB (권장 N=4000, 6 워커, 약 20분 @0.30 s/sample, 중단 시 같은 명령으로 재개) — optics F1 수정 후
.venv/bin/python scripts/01_generate_db.py --n 4000 --seed 0 --workers 6
# 평가 (02_train 후). classic 라이브러리는 캐시됨(RCWA fingerprint 불일치 시 자동 재생성 +약 4분)
.venv/bin/python scripts/03_evaluate.py --db data/db.npz --models models/ --out results/ --workers 8 \
    --n-classic 16 --n-closure 48 --n-cases 8
# 예상: RCWA 약 2 800회 × 0.35 s ≈ 15–18분 + ML 약 2분
# 빠른 모드: --n-classic 8 --n-closure 24 --retries 1  (약 8–10분)
# 선택: --no-oracle (classic 비용 약 −30 %), --n-hybrid 8 (ML params_hat → 13-파라미터 RCWA LM)
# 03 실행 중에는 다른 RCWA 작업을 돌리지 말 것(AMX 공유)
```

RCWA 시간은 `--n-classic`에 거의 비례한다(샘플당 classic + oracle 약 160회 RCWA). 시간이 부족하면 이 값부터 줄인다.
