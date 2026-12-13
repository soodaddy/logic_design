# ML 전문가 보고서 — 스펙트럼 → 물질별 voxel 분율 역문제 (`ocdvox/ml.py`, `scripts/02_train.py`)

작성: ocd-ml-expert · 상태: 구현·가짜(fake) 데이터 종단 검증 완료, **실제 RCWA DB 학습은 아직 안 함** (data/db.npz 생성 대기)

---

## 1. 요약

- 입력: 측정 스펙트럼 `(5, 49)` (Rxx_0, Ryy_0, N_65, C_65, S_65). 출력: 물질 분율 `frac (B, 40, 32, 32, 4)`, 불확도 `frac_std`, 기준선 13-파라미터 `params_hat`, 잠재 `z`, 보정 잠재 `z_refined`.
- 구조: voxel 오토인코더(Ev, D) + 스펙트럼 인코더 앙상블(Es×4) + 정방향 대리모델 F(z)→스펙트럼 + 기준선 파라미터 회귀(P). 한 루프에서 함께 학습.
- 물리 반영: 정규화(중앙) 위치만 예측(평행이동 불변), **사분면 (40,16,16,4)만 예측 후 정확한 x·y 거울 복제**, 비식별 세부는 `frac_std`(앙상블 + 학습된 aleatoric + 선택적 노이즈 TTA)로 표현.
- 추론 시 잠재공간 MAP 보정 `z* = argmin ½‖F(z)−S‖²_W + ½λ‖(z−z0)/σ_z‖²` — W와 σ_z는 모두 검증 세트에서 측정한 값(튜닝 상수 없음).
- 학습 시간: 3500개 가짜 DB(train 2771)에서 MPS 기준 에폭당 ~2.5 s, 기본 120 에폭 총 6.1 분 (7절). 시간 예산 `--time-budget 840 s` 초과 시 1 에폭 후 에폭 수 자동 축소.

## 2. 물리적 식별성 → 설계 결정

| 물리 사실 | 결과 | 모델에서의 처리 |
|---|---|---|
| ① 0차 반사는 측면 평행이동 불변 (주기 셀 안에서 홀을 옮겨도 0차 Jones 행렬 동일) | 홀의 절대 위치는 비식별 | DB가 정규화 위치(셀 중앙)로만 생성 → 모델은 중앙 기준 구조만 출력. 위치에 대한 증강/추정 없음. 결과 해석 시 "정규화 좌표계" 명시 |
| ② 구조의 x·y 거울 대칭 | 대칭 짝 voxel은 같은 값이어야 함, 출력 자유도 4배 중복 | 학습 타깃을 `symmetrize` 후 모서리 사분면 `[:16,:16]`으로 축소 (데이터 비대칭 최대값을 로그에 기록, voxel.py 데이터는 0.0000). 출력은 `quadrant_to_full`로 **정확한 미러** (테스트: `np.array_equal(f, f[..., ::-1, :])` True). x↔y 교환(90° 회전)은 증강하지 않음: Rxx↔Ryy가 바뀌고 φ=0 엘립소메트리도 변해 대칭이 아님 |
| ③ 서브파장 주기(120 nm < 250–850 nm): 0차만 전파, 각 슬라이스는 유효 유전율 텐서 + 저차 Fourier 성분으로만 스펙트럼에 기여 | 슬라이스 내부의 미세 형상(모서리 픽셀, 홀 안 작은 요철)은 거의 비식별; 슬라이스 평균 분율·2차 모멘트(Dx, Dy)·막 두께가 주로 관측됨 | (a) 디코더는 슬라이스 단위 생성기 → 관측 가능한 슬라이스 저차 정보 중심의 매끈한 출력; (b) 분율은 soft(소프트맥스) → 비식별 경계는 흐릿하게; (c) `frac_std`로 신뢰도 출력; (d) 프로파일 비교는 `extract_profile`의 모멘트 기반 Dx/Dy/D_eq (저차 Fourier와 직접 연결) |
| 노이즈 하의 관측성 | 감도가 노이즈보다 작은 방향은 사전분포(학습 데이터)가 결정 | 학습 중 장비 노이즈 증강, 보정 시 W = 1/(σ_noise²+σ_F²) 가중, 잠재 사전 σ_z |

## 3. 데이터 처리

- `load_db(db, vox)`: `db.npz`의 `spectra (N,5,W) f32`, `params (N,13) f32`, `split (N,) int8`, `wavelengths` 사용. `voxels.npy`는 uint8 memmap으로 128개씩 읽어 `v/255` → 물질 합으로 재정규화 → 대칭화 → 사분면 `float16 (N,40,16,16,4)` (4000개 ≈ 330 MB; 전체 격자 float32였다면 2.6 GB).
- 분할: DB의 `split` 그대로 (0 train / 1 val / 2 test). **정규화 통계는 train만**: 스펙트럼 평균 μ[c,w], 채널별 표준편차 sd[c] (파장·샘플 통합). 파라미터는 SPEC 범위 `PARAM_LO/HI`로 [0,1] 정규화.
- 노이즈 증강(플러그형 `make_noise_fn`): `ocdvox.spectra.add_noise(spec, rng, level)`가 있으면 그것을, 없으면 가우시안(R: 0.2 % 상대 + 0.0005 절대, N/C/S: 0.002 절대). 학습 배치마다 새 노이즈, 검증은 고정 시드 노이즈. 노이즈 σ는 노이즈 함수에서 경험적으로 추정(train 512개 × 8회) → 표준화 단위로 저장.

## 4. 모델

모든 모듈은 `VoxelOCDModel(nn.Module)` 안에 있음.

| 모듈 | 구조 | 비고 |
|---|---|---|
| Ev (voxel 인코더) | 슬라이스별 MLP(4·16·16→256→48) → z축 1D conv ×3 (stride 2 두 번) → MLP → z (20) | |
| D (voxel 디코더) | z → MLP → (64, 10) → 1D 전치conv ×2 (z: 10→40) → 슬라이스별 MLP(48→256→256→4·16·16) → 소프트맥스 | "MLP-to-slices". 처음엔 3D 전치conv였으나 Apple CPU/MPS에서 3D conv backward가 느린 fallback 커널(배치 64에 0.6 s)이라 교체 → 스텝당 37 ms(MPS) |
| D.ale | 분리된(detach) 특징 → MLP → 물질별 log-분산 | Gaussian NLL로 오차 크기 학습; 기울기 clip 분리 |
| Es_k ×4 (앙상블) | 1D CNN(5ch, k5,k5,k3/s2,k3) flatten + 원시 스펙트럼 skip → MLP(256,256, dropout 0.1) → z | 서로 다른 초기화·노이즈 샘플 |
| F (대리모델) | MLP z→256×3→5·49 (표준화 스펙트럼) | |
| P (기준선) | Es와 같은 구조, 출력 13 + sigmoid | 별도 early stopping |

### 손실 (한 스텝에서 함께 최소화)

```
L = L_vox(D(Ev(V)+ε_z), V)                       # 오토인코더 (잠재 노이즈 ε_z ~ N(0, 0.05²) → 매끈한 디코더)
  + L_vox(D(Es_k(S+n)), V)                        # 종단간: 스펙트럼 → voxel (샘플마다 임의 헤드 k)
  + ‖Es_k(S+n) − sg(Ev(V))‖²                      # 잠재 정합 (모든 헤드)
  + 0.5 ‖F(Ev(V)+ε_z) − S‖²                       # 대리모델 (잠재를 스펙트럼 관측량 쪽으로 조직)
  + 0.05 · NLL_ale + ‖P(S+n) − p‖² + 1e-3 ‖z_v‖²
L_vox = soft cross-entropy(목표 분율) + 0.5 · soft Dice(물질별)
```
AdamW(lr 2e-3, wd 1e-4), warmup 5 % + cosine, 배치 64, 기울기 clip 5. 검증 voxel 손실 최소 에폭을 저장(P는 검증 파라미터 RMSE 최소 에폭).

### 학습 후 검증 세트 보정 (calibration)
- `sig_F[c,w]`: F(Ev(V)) 의 val RMS 오차 (표준화 단위)
- `sig_z[d]`: Es(노이즈 스펙트럼) − Ev(V) 의 val RMS (차원별) → 잠재 사전 공분산
- `ale_scale`: val에서 `E[(f̂−f)²] = E[var_epi + a·var_ale]`가 되도록 aleatoric 분산 스케일 a 결정 (post-hoc 분산 보정)

## 5. 추론 API

```python
from ocdvox import ml
m = ml.VoxelOCDModel.load("models/", device="cpu")         # 또는 ml.predict(spectra, model_dir="models/")
r = m.predict(spectra, refine=True, n_tta=0)               # spectra: (B,5,49) 또는 (5,49), 측정 단위(표준화 전)
r["frac"]          # (B,40,32,32,4) 앙상블 평균 분율, 합=1, x·y 거울 정확 대칭
r["frac_std"]      # (B,40,32,32,4) sqrt(var_ensemble + a·var_aleatoric [+ var_TTA])
r["frac_std_epi"], r["frac_std_ale"]
r["params_hat"]    # (B,13) 기준선 회귀 (물리 단위, PARAM_NAMES 순서)
r["z"], r["z_refined"]   # (B,K,20)
r["chi2_before"], r["chi2_after"]  # (B,) 대리모델 잔차 mean(r²W) — RCWA 폐루프 아님!
prof = ml.extract_profile_pred(r["frac"])   # SPEC v1.1: 대칭화 + air<0.02 제거 후 voxel.extract_profile
```
- 보조 함수: `load_db`, `train_all`, `full_to_quadrant`, `quadrant_to_full`, `symmetrize`, `clean_for_profile`, `profile_metrics(frac_pred, frac_true)` (extract_profile(pred) vs extract_profile(true), **diameter_profile과는 비교하지 않음**), `make_noise_fn`, `vox_loss`.
- 잠재 보정: 헤드별 z0에서 Adam 60 스텝(lr 0.1, 백색화 좌표 δ=(z−z0)/σ_z), 목적함수 최소값을 샘플별로 추적. λ=1이 베이즈 MAP (사전 = Es 오차 분포). 샘플당 ≈ 10 ms(CPU).
- 저장: `models/voxel_ocd.pt` (state_dict + config), `models/voxel_ocd_stats.json` (μ, sd, σ_noise, σ_F, σ_z, ale_scale, 파라미터 범위, 메타).

## 6. 실행 방법

```bash
cd /Users/soodaddy/claude-lesson/ocd_profile
.venv/bin/python scripts/02_train.py --db data/db.npz --vox data/voxels.npy --out models/ --epochs 120 --device auto
# 옵션: --heads 4 --zdim 20 --batch 64 --lr 2e-3 --noise-level 1.0 --decode-all --time-budget 840 --max-n N --cd-eval-n 400 --seed 0
```
`--device auto`는 MPS 우선. CPU만 쓰면 스텝당 ~0.15 s(배치 64) → train 2800개 기준 에폭당 ~7 s, 120 에폭 ≈ 14 분이므로 `--time-budget`(기본 840 s)이 1 에폭 후 필요 시 에폭 수를 줄인다(로그 `epochs_reduced_to`).

출력: `models/voxel_ocd.pt`, `models/voxel_ocd_stats.json`, `results/train_log.json`
(에폭별 train 손실 항목, val voxel 손실/KL/물질별 IoU/잠재 오차/F 오차/파라미터 RMSE, 에폭·검증 시간; 최종 val·test에 대해 direct vs refined의 IoU, CD(z) RMSE (Dx, Dy, D_eq, D_eq z>0), 막 두께 RMSE, χ² 전/후, 그리고 기준선 파라미터→voxelize→같은 지표).

## 7. 가짜 데이터 종단 검증 (scripts/_fake_data.py — 테스트 전용)

`scripts/_fake_data.py`는 **실제 voxel.py 형상**으로 voxel을 만들고, 스펙트럼은 슬라이스별 저차 Fourier 모멘트에 깊이 의존 간섭 위상을 곱한 **가짜** 매끈한 함수로 만든다(물리 아님; 식별성 구조만 흉내). 숫자는 파이프라인 동작 확인용이며 실제 성능 주장이 아니다.

가짜 DB 3500개 (split 2771/356/373), 기본 설정(120 에폭, K=4, zdim 20), MPS:

| 항목 | 값 |
|---|---|
| 시간 | 로드 3.0 s, 학습 351 s (에폭당 2.4–3.1 s + 검증 0.3 s), 최종 평가 11 s, **총 6.1 분** |
| 손실 감소 | val voxel 손실 0.0776 (ep 9) → 0.0615 (ep 119); val KL 0.0176 → 0.0064; F 오차 0.128 → 0.040 (표준화 단위) |
| 데이터 거울 비대칭 | 0.0000 (voxel.py 데이터는 정확히 대칭) |
| test IoU 평균 (direct / refined) | 0.9809 / 0.9807 (air 0.981, Si 0.988, SiO2 0.987, Si3N4 0.968) |
| test CD RMSE D_eq 전체 / **z>0** | 1.69 / **1.03 nm** (refined 1.68 / 1.02) |
| test CD RMSE Dx / Dy | 2.42 / 2.35 nm (모멘트 기반이라 경계 흐림에 민감) |
| test 막 두께 RMSE t_mask / t_ox / d_rec / top_z | 0.41 / 0.31 / 1.34 / 0.30 nm |
| 기준선(P→voxelize) test IoU / D_eq / D_eq z>0 | 0.940 / 2.51 / 2.10 nm (t_ox 2.45 nm) — 가짜 스펙트럼에서는 파라미터 회귀가 과적합(best epoch 12) |
| 대리모델 χ² (mean r²W) | 1.18 → 0.70 (refine, 100 % 샘플 감소; 독립 재계산으로 확인) |

검증 스크립트(테스트 120개, CPU) 결과:
- `predict` 출력 형상: frac/frac_std/frac_std_epi/frac_std_ale `(B,40,32,32,4)`, params_hat `(B,13)`, z/z_refined `(B,4,20)`, chi2 `(B,)`; 단일 `(5,49)` 입력 → `(40,32,32,4)`.
- 거울 대칭: `np.array_equal(f, f[:,:,:,::-1])`, `np.array_equal(f, f[:,:,::-1])` 모두 True (정확).
- 분율 합: max |Σ−1| = 2.4e-7, 최소값 ≥ 0.
- 저장/로드 왕복 차이 5e-7. 추론 시간 샘플당 5.4 ms(direct) / 10.6 ms(refine, 60 스텝×4 헤드).
- 불확도: 전체 voxel에서 Spearman(frac_std, |오차|) = 0.57; 경계 voxel에서 |e|/σ 중앙값 1.06, |e|<2σ 비율 0.78 (꼬리가 가우시안보다 두꺼움 → 약간 과소추정). epistemic RMS 0.007 ≪ aleatoric 0.09 (예상대로 비식별성은 aleatoric이 담당). ale_scale = 0.18.
- 노이즈 TTA(n_tta=4)는 frac_std를 거의 바꾸지 않음(0.00602 → 0.00604): 장비 노이즈 수준에서 추정량이 안정적.
- z별 D_eq 오차(1500개 모델): z 0–160 nm에서 1.2–2.4 nm, 리세스 슬라이스 z=−7.5 nm는 16 nm(편향 −13.6 nm) → 8절 참조.
- 설계 비교(1500개, 60 에폭): 모든 헤드 디코딩(`--decode-all`)은 val voxel 손실 0.0682 vs 0.0695로 소폭 개선, 시간 2배 → 기본은 샘플별 임의 헤드.

## 8. 한계와 다음 단계

- **대리모델 잔차 감소는 성공 기준이 아니다.** 최종 판단은 `frac` → `ocdvox.spectra.simulate_spectrum`(RCWA) → 측정 스펙트럼과의 χ² 폐루프로 해야 함 (03_evaluate 담당과 연계).
- 리세스 슬라이스(z<0)의 D_eq는 부분 점유 슬라이스의 부피등가 직경이라 오차가 크고, SPEC v1.1의 air<0.02 제거가 부분 점유 슬라이스를 더 줄인다 → CD 지표는 `cd_rmse_D_eq_zpos`(z>0)를 주 지표로, 리세스는 `rmse_d_rec`로 볼 것을 권장.
- 데이터가 13-파라미터 생성기에서 나왔으므로, 같은 생성기를 아는 파라미터 회귀(P)는 강한 기준선이다(정확한 형상 사전). voxel 모델의 장점은 파라미터 모델 밖의 형상(자유형 잔차)에 대한 표현력과 voxel별 불확도이며, 고전 사다리꼴 모델(bias)과의 비교가 핵심.
- 앙상블 분산(epistemic)은 작다(헤드들이 같은 z_v로 수렴). 비식별성은 주로 aleatoric 항이 표현하며, val에서 분산 스케일을 보정한다.
