# DRAM 검증 Round 0 — DB용 RCWA 설정 `nv2` + (2,2) + symmetry 독립 확인

작성: ocd-physics-verifier, 2026-12-17. 대상: SPEC D3 (`factorization="nv2"`, harmonics (2,2), `symmetry=True`),
`ocdvox/rcwa.py`(opt-in nv2), `ocdvox/dram_spectra.py`(상수), DRAM DB 생성 경로(`ocdvox/gaa_database.py` 공용 엔진).
코드 수정 없음. 테스트: `tests/test_dram_rcwa.py` (18개: 빠른 17 + 무거운 opt-in 1).

## 결론
- **FAIL 없음 → 현재 생성 중인 DRAM DB(nv2 (2,2) sym)를 그대로 써도 된다.** DB 행 0·1을 nv2로 재계산하면 float32 비트 단위로 같다(0σ), nv로는 155σ 다르다 → 실제로 nv2로 생성되고 있다.
- nv2는 (i) 균일층에서 TMM과 같고 (ii) 무손실 에너지를 보존하며 (iii) lamellar 층에서 **독립 구현한 Li 역규칙과 η→0 극한에서 정확히 일치**(차이가 NV2_ETA에 정비례, 1e-6 → 8.1e-4, 1e-10 → 8.1e-8)하고 (iv) 대칭 축소·거울 교차편광·평행이동 불변이 round-off 수준이다.
- WARN 4건: 고차 수렴이 단조롭지 않다(절대 편향 84–174σ, 이미 SPEC D3에 한계로 명시됨). 감도 방향 cos가 전문가 주장(자기 기준 0.96–0.99)보다 낮다((5,5) 기준 0.92–0.97, SPEC의 "nv 기준 0.92–0.99" 범위 안). d_si FD Jacobian h/h/2가 0.62 %이다(nv도 0.64 %, voxel 경로 원인). 체크포인트 재개 조건에 factorization이 빠져 있고 문서가 낡았다.

## 판정표

| ID | 항목 | 판정 | 수치 (기대값 vs 실제값) | 담당 |
|---|---|---|---|---|
| R0-1a | 균일층 스택(패턴 엔진 강제, `uniform_fast_path=False`) nv2 = TMM, 복소 r_s·r_p, 0°/65°, 7 λ | PASS | max\|Δr\| 3.2e-15 (≤ 1e-10) | optics |
| R0-1b | 무손실화한 실제 NOMINAL 층(101층) nv2 (2,2), Σ(R+T)=1, s·p × (0,0)/(65,0)/(40,30 원추) | PASS | max\|R+T−1\| 1.1e-14 (≤ 1e-9) | optics |
| R0-2a | 독립 Li 코드의 자기 검증(격자 없음) = TMM | PASS | 3.6e-14 | verifier |
| R0-2b | 1D 깊은 트렌치(HM 30/패드 5/Si 속 air 150 nm, P 40, nx 32) nv2 vs 독립 Li, 같은 차수 | PASS | TE 1.2e-14; TM \|Δr\| 1.0e-3 (M=2), 6.1e-4 (M=4); 채널 1.21σ (M=2), 0.72σ (M=4); 교차편광 ≤ 3e-34. 비교: nv 2361σ/342σ, Laurent 521σ/310σ. Li 자체의 절단 오차는 M=2에서 4.9e-3(Li M=40 기준)라서 nv2−Li 차이는 그 ~20 % | optics |
| R0-2c | nv2 − Li가 η에 비례하는가 (η→0이면 Li와 같은가) | PASS | η 1e-6: 8.1e-4, η 1e-10: 8.1e-8 (비 9.98e3); η 1e-14: 1e-11 | optics |
| R0-3a | symmetry=True vs False (nv2 (2,2), NOMINAL, 5 λ, (0,0)/(65,0)/(65,90)) | PASS | max\|ΔJ\| 4.9e-15 (≤ 1e-12) | optics |
| R0-3b | x·y 거울 대칭 구조의 교차편광(전체 풀이) / 측면 평행이동(3 voxel x, 5 voxel y) 0차 불변((0,0)/(65,0)/(45,30)) | PASS | 교차편광 2.5e-16, 이동 max\|ΔJ\| 5.5e-15 | optics |
| R0-4a | 연속성, 0.02 nm × 21점, 실제 경로 `simulate_params`, \|\|ΔS/σ\|\| 최대/중앙 ≤ 1.5 | PASS | cd_top 1.01, d_si 1.01, h_fin 1.00 (13 λ). 최대 2차차분 0.080 / 0.011 / 0.0016σ | optics·voxel |
| R0-4b | FD Jacobian h(DEFAULT_STEPS) vs h/2 ≤ 0.5 % | **WARN** (d_si) | cd_top 0.165 %, h_fin 0.086 %, **d_si 0.62 %** (nv도 0.64 %). d_si는 h에 대해 O(h²)가 아니다(h 0.6/0.3/0.15: 0.42/0.62/0.42 %). exact_layers 경로는 0.03 %/0.007 %(정상 O(h²)) → optical_layers 부분 슬라이스 꺾임. nv2와 무관하다. 다른 점(d_si 118.4, cd_top 21.3)에서는 0.33 % | voxel (dram_voxel.optical_layers), metrology (DEFAULT_STEPS) |
| R0-5a | 수렴 경향 nv2 (2,2)→(3,3)→(4,4)→(5,5), max\|ΔS/σ\| 전체 / λ≥400 | **WARN** | nv2: 126/64 → 138/112 → 84/26σ(단조 감소 아님). nv: 158/110 → 271/208 → 80/56σ. 각 단계에서 nv2 ≤ nv | optics (한계로 명시됨) |
| R0-5b | nv와 nv2가 고차에서 가까워지는가 | PASS(경향) | nv↔nv2 max(rms): (2,2) 211 (42) → (3,3) 138 (33) → (4,4) 24 (6.0) → (5,5) 54 (10.7)σ. 대체로 줄어드나 (4,4)→(5,5)는 소폭 증가. 전문가 (7,7) 31σ와 정합 | optics |
| R0-5c | 절대 편향 nv2 (2,2) vs nv2 (5,5) | WARN(기지 한계) | 174σ (λ≥400도 174σ), rms 44σ. nv (2,2) vs nv (5,5) 339σ. 기준 (5,5) 자체가 (4,4)와 84σ 차이 → 기준 미수렴(전문가 94–125σ는 (7,7) 기준이라 직접 비교 불가) | optics |
| R0-5d | 감도 방향 cos(nv2 (2,2) vs nv2 (5,5)), 노이즈 정규화 FD(cd_top 0.5, d_si 1, h_fin 1, w_aa 0.5) | **WARN** | nv2 (2,2): cd_top 0.926, d_si 0.974, h_fin 0.933, w_aa 0.924(\|J\| 오차 +8 %, +4 %, **+34 %**, +4 %). 비교: nv (2,2) 0.755/0.889/0.894/0.846, nv (3,2) 0.874/0.939/0.896/0.838. **nv2 (2,2)가 네 파라미터 모두 nv (2,2)·(3,2)보다 낫다**(권고 근거 재현). 다만 전문가의 "자기 기준 0.96–0.99"는 (5,5) 기준으로 재현되지 않았다(0.92–0.97). SPEC D3의 "0.92–0.99"와는 하한이 맞는다 | optics |
| R0-6 | 기본 nv 불변 | PASS | 시그니처 기본값 "nv"(3개 API). nv 경로는 NV2_ETA를 읽지 않음(0.3으로 바꿔도 array_equal). 기존 테스트 재실행 `test_physics` R1·R2·R4·R6·R8·S1·S2 + `test_gaa_physics` GR1–5·GM3·GM3b(컨택 홀 DB 행 재현)·GD3(GAA 스모크 스펙트럼 재현) 등 **31 passed**(2 WARN은 기존 G2E3p 등) | optics |
| R0-7a | `dram_spectra` 상수와 실제 호출 | PASS | FACTORIZATION "nv2", HARMONICS (2,2), SYMMETRY True. `simulate_params`가 `reflect_zero_order_multi`에 factorization nv2, harmonics (2,2), symmetry True, angles ((0,0),(65,0))로 호출(spy 확인) | metrology |
| R0-7b | DB 경로 실제 설정 | PASS + WARN | partial 체크포인트 행 0·1: nv2 재계산 0σ(비트 동일), nv 재계산 155σ. dram_spectra.py 수정 04:43:09 < DB 시작 04:43:30 → 워커는 nv2 import. 최종 `db.npz`·`log.json`은 `gs.FACTORIZATION`, `symmetry`, `harmonics`를 기록하도록 코드 확인(gaa_database.py 217–230행). 생성 완료 후 R0-7b가 log/npz 메타데이터를 자동 단언 | metrology |

## WARN 상세

| # | 내용 | 담당 파일 | 재현 | 기대 vs 실제 | 심각도 |
|---|---|---|---|---|---|
| W1 | d_si FD Jacobian h vs h/2가 0.62 %다(기준 0.5 %). nv에서도 0.64 %이고 exact 경로는 0.007 %다. voxel→optical_layers 부분 슬라이스 꺾임이며 nv2와 무관하다 | `ocdvox/dram_voxel.py`(optical_layers), `ocdvox/dram_recipe.py` DEFAULT_STEPS | `pytest tests/test_dram_rcwa.py -k "4b and d_si" -s` | ≤ 0.5 % vs 0.62 % | 낮음(\|J\| 66σ/nm 대비 ~0.4σ/nm, LM에 무해. SPEC D3의 optical_layers WARN 수용 범위) |
| W2 | 고차 수렴이 단조가 아니다(nv2 (3,3)→(4,4) 138σ > (2,2)→(3,3) 126σ). 절대 편향은 (5,5) 기준 174σ다 | `ocdvox/rcwa.py` | `DRAM_VERIFY_HEAVY=1 pytest tests/test_dram_rcwa.py -k R0_5 -s` | 단조 감소 vs 126→138→84σ | 중간(합성 연구의 내부 일관성에는 무영향. 실측 적용 시 모델 편향. SPEC D3에 이미 명시됨) |
| W3 | 감도 cos가 nv2 (5,5) 기준 0.92–0.97이다. 전문가 보고는 자기 (6,6) 기준 0.96–0.99다. h_fin \|J\|가 34 % 과대다 | `reports/dram_optics_expert.md`(주장), `ocdvox/rcwa.py` | 위와 같음 | 0.96–0.99 vs 0.924–0.974 | 중간(설정 선택(nv2 > nv)은 재현됨. 감도 크기·방향의 절대 정확도 주장은 기준 미수렴만큼 불확실. CRB·관측성 해석 시 h_fin 감도가 과대평가될 수 있음) |
| W4 | (a) `generate` 재개 조건이 n·seed·harmonics·layering만 비교하고 factorization·symmetry를 비교하지 않는다. 체크포인트에도 저장하지 않는다 → 같은 harmonics의 nv 체크포인트가 남아 있으면 섞일 수 있다(현재 실행은 신규 시작이라 해당 없음). (b) `dram_spectra.py` 머리말이 "factorization 'nv'", "(3, 2) + symmetry (current default)"로 낡았다. `dram_database.py` 비용 주석도 (3,2) 기준이다 | `ocdvox/gaa_database.py` 145–147·164행 (metrology), `ocdvox/dram_spectra.py`·`dram_database.py` docstring | `pytest tests/test_dram_rcwa.py -k 7b -s` (VerifierWarning) | 재개 키에 factorization 포함 vs 미포함 | 낮음(잠재 결함) |

## 독립 참조 (요약)
- `_li_1d`(tests/test_dram_rcwa.py): 평면 회절(φ=0) lamellar RCWA. TM은 A=[[1/ε]]⁻¹(Li 역규칙), B=I−Kx[[ε]]⁻¹Kx. TE는 Laurent다. 직사각형 해석 Fourier 계수, 고유모드 임피던스 재귀(감쇠 지수만 쓰는 안정형)를 쓴다. 격자가 없을 때 TMM과 3.6e-14로 일치한다.
- nv2 법선장 진단: 1D 트렌치에서 이동 격자 Nxx의 0차는 0.99976, 비0차는 ≤ 2.3e-4다. 비이동(nv)은 0.697 / 0.19다. 거울선 위 N=0 결함이 nv에서 실재하고 nv2가 이를 제거함을 확인했다.

## 재현 명령
```
.venv/bin/python -m pytest tests/test_dram_rcwa.py -q -rfEw -s                 # 빠른 17개, 부하 하 ~5 min
DRAM_VERIFY_FULL=1  .venv/bin/python -m pytest tests/test_dram_rcwa.py -q -s -k R0_4   # 49 λ 연속성/Jacobian
DRAM_VERIFY_HEAVY=1 .venv/bin/python -m pytest tests/test_dram_rcwa.py -q -s -k R0_5   # 수렴·cos ((5,5): 샘플당 ~250–290 s)
.venv/bin/python -m pytest tests/test_physics.py tests/test_gaa_physics.py -q \
  -k "test_R1_ or test_R2_ or test_R4_ or test_R6_ or test_R8_ or test_S1_ or test_S2_ or test_GR1 or test_GR2 or test_GR3 or test_GR4 or test_GR5 or test_GM3 or test_GD3"
```
Round 0 결과는 빠른 17개 중 16 passed + d_si 원판정 FAIL(0.62 %)이었다. 원인 분리 후 0.5–1 % WARN 대역으로 바꿔 재실행했고 2 WARN이 남았다. R0-5 수치는 같은 계산을 2 프로세스로 돌린 one-off 결과다(DB 생성과 CPU를 공유했다).
