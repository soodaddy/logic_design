# DRAM 전문가 보고서 — BCAT 매립 WL 게이트 트렌치 형상 설계 (v3.0)

담당: ocd-dram-expert · 코드: `ocdvox/dram_geometry.py` · 자가 점검: `.venv/bin/python -m ocdvox.dram_geometry`
그림: `reports/figs/dram_sections.png`, `dram_voxel_profile.png`, `dram_sample_dist.png`

---

## 1. 공정 단계 선택: **(a) WL 게이트 트렌치 식각 직후** (1차 권고, 기본값 `STAGE = "wl_trench_etch"`)

| 후보 | DRAM 계측 가치 | RCWA·voxel 가능성 | 판단 |
|---|---|---|---|
| **(a) WL 트렌치 식각 직후** (하드마스크 잔막 + Si AA + STI에 트렌치, STI 쪽이 더 깊어 새들 핀 노출) | 셀 트랜지스터 형상이 **모두** 이 단계에서 정해진다. Si 트렌치 깊이(채널 길이), 새들 핀 높이·폭(구동전류·Vth·SS), 트렌치 CD·SWA·바닥 라운딩(Vth 산포), STI/Si 식각 깊이 차(선택비 서명). 실무에서도 식각 후 OCD로 깊이와 핀 높이를 인라인 관리한다. | 유전체·반도체만(air/Si/SiO2/Si3N4, 4종). Si↔air 대비가 커서 감도가 높다. 금속이 없다. 46층, (3,2)+대칭 단독 2.75 s CPU로 예산 안이다. 다만 절대 수렴은 (6,5) 기준 최대 313σ로 GAA보다 나쁘다(9절). 내부 일관성에는 문제가 없다. | **채택(기본값)** |
| (b) WL 금속 매립·리세스 후(캡 전) | **WL 리세스 깊이**(금속 상면 ↔ SN 접합 겹침 → GIDL·리텐션)가 이 단계에서만 보인다. 계측 가치가 가장 높은 단일 지표다. | TiN/W 금속 선이 40 nm 피치로 x에 늘어선다. p(x) 편광에서 금속 격자 TM 문제라 Fourier 수렴이 크게 나빠진다. 게이트 산화막(4–6 nm)과 TiN 라이너(2–3 nm)는 voxel 1–4개 수준이다. 트렌치 바닥·핀은 금속 아래에 가려진다(TiN 표피 깊이 ~20–30 nm). 금속 광학상수는 공정에 따라 달라진다. | 2차 후보. 광학 전문가의 수렴표에서 **(3,2)급 비용으로 ≤ 수 σ**가 확인되면 별도 단계로 확장한다(10절 설계안). |

**근거 요약**: (a)는 SPEC 계산 예산(1 샘플 ≤ ~3 s)을 맞출 수 있다. 셀 트랜지스터의 핵심 형상 9개(깊이 2, 핀 2, CD 4, SWA)를 모두 담는다. GAA에서 검증한 파이프라인(금속 없음)을 그대로 쓸 수 있다.
(b)의 WL 리세스는 (a)에서 직접 볼 수 없다. 그러나 실무에서는 리세스를 (a)의 트렌치 깊이 측정과 금속 에치백 후 측정(다단계 피드포워드)으로 관리한다. 따라서 (a)의 형상을 (b) 모델의 고정값이나 prior로 넘기는 하이브리드가 현실적인 경로다.
**(b)를 기본으로 하지 않는 대가**: GIDL과 직결되는 리세스 깊이 계측을 이번 데모에서 보여 주지 못한다.
**(b)를 택했을 때의 대가(참고)**: 광학 전문가의 1차 데이터(`scripts/check_dram_optics.py` 프로토타입)가 나오기 전이라 확정할 수 없다. 다만 금속 격자에서는 GAA의 절대 수렴 편향(수십 σ, SPEC G5)보다 훨씬 큰 편향과 감도 방향 왜곡이 예상된다. 합성 연구 내부의 일관성은 유지되지만, 감도 방향이 틀리면 CRB 결론 자체가 흔들린다.
광학 전문가 보고(`reports/dram_optics_expert.md`)는 아직 없다. 이 권고는 **그 결과에 따라 매니저가 재확인**해야 한다.

## 2. 단위 셀·격자·물질

### 2.1 6F² → 대칭 직사각 셀 근사
- 6F² BCAT 배치는 다음과 같다. WL 피치 2F(x). AA 섬은 BL 방향에서 약 21° 기울어져 있고, 한 섬이 WL 2개를 지난다. AA 선은 섬 끝에서 STI로 잘리며(AA cut), 잘린 자리 위로 **패싱 WL**이 지나간다.
- 한 WL을 따라가면(y) AA 선을 `AA 피치 / cos α` 간격으로 만난다. 세 번에 한 번은 AA cut(STI) 위다(활성 게이트 밀도 = 1/BL 피치 = 2/3 × AA 선 밀도).
  CXMT G4(D1z급) 공개 분석값 AA 피치 29.8, WL 피치 41.7, BL 피치 47.9 nm [S4]에서 cos α = 29.8 / (47.9 × 2/3) → **α ≈ 21°**, AA 선 간격(WL 방향) ≈ 31.9 nm.
- **근사 방법**: AA를 **x 방향으로 연속인 선**(y 폭 W(z))으로 둔다. 셀은 `PX = WL 피치`, `PY = WL 방향 AA 선 간격`이다. 트렌치 중심 x = PX/2, AA 중심 y = PY/2이고 x·y 거울 대칭이다(SPEC D1).
- **근사 때문에 빠지는 것(한계)**:
  1. AA 기울기 α ≈ 21°. 실제 트렌치 벽이 AA를 비스듬히 자르므로 핀의 x-y 단면이 평행사변형이다. 모델은 직사각형이고, 기울기만큼 대칭이 깨지는 성분(φ ≠ 0 교차 편광 등)도 없다.
  2. AA cut(섬 끝 STI). 실제로는 WL을 따라 AA 교차 3번 중 1번이 STI(패싱 게이트)다. 모델은 모든 교차가 AA다. Si 면적 비율과 패싱 WL 아래 구조(실제로는 깊은 STI 트렌치)가 다르다.
  3. 인접 WL마다 AA 섬 위치가 y로 이동하는 배치. 모델에서는 모든 WL이 같은 y에서 AA를 만난다.
  4. 모델의 y 폭은 AA 폭 / cos α를 흉내 낸 "WL 방향 AA 폭"이다(물리 AA 폭보다 약 7 % 크다).
  → 대칭 근사 셀로 계산한 스펙트럼은 실제 6F² 배열과 **절대값으로 비교할 수 없다**. 같은 모델 안의 상대 비교(고전 OCD vs voxel-ML)에만 쓸 수 있다. 실제 적용에는 기울어진 비대칭 셀(대칭 가속 없음, 비용 약 4–10배)이 필요하다.

### 2.2 상수

| 상수 | 값 | 근거 |
|---|---|---|
| PX (WL 피치, x) | **40 nm** | D1z급 WL 피치 41.7 [S4]. 1α급은 더 작다(셀 1672 nm², [S3]) → 36–42 범위의 대표값(추정) |
| PY (WL 방향 AA 선 간격, y) | **32 nm** | 29.8/cos 21° ≈ 31.9 [S4에서 유도] |
| NX, NY | 32, 32 | DXV = 1.25 nm, DYV = 1.0 nm |
| NZ, DZ | 50, 5.0 nm | Z_TOP = 50, Z_BOT = −200; k = 0 최상단 슬라이스. z = 0 (Si 상면)은 항상 슬라이스 경계다(고정 기준면, 파라미터 무관) |
| 격자 밖 | z > 50 air, z < −200 Si 기판 | STI 바닥(실제 ~250–300 nm, 추정)은 격자 바닥에서 잘린다 — GAA와 같은 단순화(한계 8절) |
| 물질 | **0 air, 1 Si, 2 SiO2, 3 Si3N4** (4종) | 컨택 홀의 `MATERIALS`와 같은 순서다. Si = AA·기판, SiO2 = STI·패드 산화막, Si3N4 = 하드마스크 잔막 |

- 하드마스크 = Si3N4, 그 아래 패드 SiO2(3–8 nm)로 두었다(**추정**). 공개 특허에는 산화막·질화막 하드마스크가 모두 나온다. 질화막을 고른 이유는 STI 산화막과 광학적으로 구별되게 해서 잔막 두께를 의미 있는 계측 대상으로 만들기 위해서다.
- 셀 크기 효과: GAA(48×64)보다 작은 주기(40×32)라 같은 harmonics에서 공간주파수 범위가 더 넓다. 반면 층 수가 많다(트렌치가 깊어 패턴 슬라이스 ~46개, GAA ~30).
- **voxel 표현 한계**: 패드 산화막 3–8 nm는 슬라이스(5 nm) 1개 이하라 항상 부분 슬라이스로만 표현된다. 두께는 분율 적분으로 정확히 복원되지만(4절), 슬라이스 안 위치는 분율로만 결정되고 SiN/SiO2/Si 3상이 한 슬라이스에 섞인다. 그래서 voxel 전문가의 optical_layers(G4형 물질별 하위층 분할)가 필수다.
  바닥 라운딩 높이는 0–12.8 nm(슬라이스 0–2.6개)라 형상 세부가 아니라 **면적(바닥 10 nm 평균 CD)으로만** 다룬다(5 nm 창은 격자 오차 0.9 nm로 기각, 5절).
  측면 1.25/1.0 nm는 트렌치 CD 8–26 nm(voxel 6–21개), 핀 폭 12–23 nm(voxel 12–23개)를 충분히 해상한다.

## 3. 생성 파라미터 (`PARAM_NAMES`, 순서 고정, 13개)

| # | 이름 | 범위 | NOMINAL | 의미 · 근거 |
|---|---|---|---|---|
| 0 | t_hm | 18–32 | 24.1 | Si3N4 하드마스크 잔막 두께(식각 후 잔량, 추정) |
| 1 | t_pad | 3–8 | 4.6 | 패드 SiO2 두께(추정) |
| 2 | hm_dcd | −2–3 | 0.5 | 하드마스크 개구 CD − cd_top. 하드마스크 벽은 수직, 음수면 Si 측면 언더컷(오버행) |
| 3 | cd_top | 17–23 | 20.0 | Si 상면 트렌치 CD(직선 사다리꼴 기준). Lgate 20 nm [S1], WL 피치 ½ 근처 |
| 4 | swa | 88.0–90.0° | 88.8 | 트렌치 측벽각(<90 = 아래로 좁아짐). 깊이 120 nm에서 바닥 CD를 0–8.4 nm 줄임 |
| 5 | bow | −1.0–2.5 | 0.8 | 보잉(+)/넥킹(−) 진폭: CD 증감 [nm], 가우시안 σ = 0.12 (깊이 비율) |
| 6 | bow_pos | 0.20–0.60 | 0.35 | 보잉 위치 u = 깊이/d_si |
| 7 | rnd | 0–1.2 | 0.7 | 바닥 라운딩 높이 / 바닥 반폭(0 평평, 1 반원) — Rfillet 개념 [S1] |
| 8 | d_si | 105–135 | 121.3 | Si(AA) 트렌치 깊이(최저점). Drecess 120 nm, AR ±17 % 스윕 [S1] |
| 9 | h_fin | 15–45 | 27.9 | 새들 핀 높이 = STI 트렌치 깊이 − Si 트렌치 깊이. 36–50 nm [S1, S2], 12.5–50 스윕 [S2] |
| 10 | dcd_sti | −1–3 | 1.0 | STI(산화막) 트렌치 CD − Si 트렌치 CD(z ≤ 0 일정). 산화막/Si 식각비 0.8–1.5 [S5]의 측면 성분(추정) |
| 11 | w_aa | 12–18 | 15.0 | Si 상면에서 WL 방향 AA 폭. 핀 폭 17 nm(11–23 스윕) [S1] |
| 12 | aa_tap | 0–4 | 2.0 | AA 폭 증가 / 100 nm 깊이(STI 측벽 테이퍼). NOMINAL 핀 폭 ≈ 17.7 |

NOMINAL은 파라미터에 따라 움직이는 계면이 5 nm 슬라이스 경계에 놓이지 않도록 골랐다(z_top 28.7, −121.3, −149.2; SPEC v1.3 교훈).

**고전 OCD 모델**(`CLASSIC_FREE`, 9개 부동 = t_hm, t_pad, hm_dcd, cd_top, swa, d_si, h_fin, w_aa, aa_tap):
`CLASSIC_FIXED = (5, 7, 10)` → bow = rnd = dcd_sti = 0, `CLASSIC_IRRELEVANT = (6,)` bow_pos(NOMINAL 고정).
즉 **평평한 바닥 + 직선 측벽 + Si·STI 같은 CD의 단순 사다리꼴 트렌치**다. 실제 구조의 라운딩(바닥 CD 최대 수 nm 차), 보잉, STI 측 CD 차가 모델 오차(bias)로 남는지가 핵심 비교다. 특히 고전 모델에서는 라운딩이 d_si·swa로 흡수될 것으로 예상한다.

**물리 제약** (`validate_params` → ValueError, `sample_params` = 위반 행 재추첨):
Si 트렌치 직선 CD ≥ 8 nm(0..−d_si 전 구간; 게이트 산화 + TiN/W 매립 가능), STI 트렌치 직선 CD ≥ 4 nm(0..−d_sti),
max 트렌치 CD(하드마스크·보잉·STI 포함) ≤ PX − 12(트렌치 사이 Si ≥ 12 nm: BL/SN 컨택 랜딩), 하드마스크 개구 ≥ 8,
AA 폭 8 ≤ W ≤ PY − 4(격자 전 구간), 하드마스크 상면 ≤ 45, STI 트렌치 바닥 ≥ −190, swa ∈ (80, 92], rnd ≥ 0, h_fin ≥ 0.
균일 원샘플 통과율은 **99.99 %**(위반 0.01 %: Si 트렌치 CD < 8)이다. 범위가 제약 안쪽에 있어 재추첨은 사실상 균일이다.

## 4. 해석적 정의 (수식)

좌표: 트렌치 중심 x = PX/2, AA 중심 y = PY/2, 사분면 X = |x − PX/2|, Y = |y − PY/2|.
```
CDs(z)  = cd_top + 2 z cot(swa) + bow·exp(−½((u − bow_pos)/0.12)²),  u = −z/d_si      (z ≤ 0; z > 0 은 CDs(0))
a_r(z)  = ½(CDs(z) + δ_r),   δ_aa = 0, δ_sti = dcd_sti;   D_aa = d_si, D_sti = d_si + h_fin
h_r     = rnd · a_r(−D_r)                                     (라운딩 높이 = rnd × 바닥 반폭)
x_r(z)  = a_r(z) · R(z + D_r; h_r),   R(s;h) = 0 (s≤0) | √(s(2h−s))/h (0<s<h, 타원 사분원) | 1 (s≥h)
W(z)    = w_aa + aa_tap·max(−z,0)/100
단면: z > z_top air | (t_pad, z_top] X<cd_hm/2 air, 그 밖 Si3N4 | (0, t_pad] X<CDs(0)/2 air, 그 밖 SiO2
      z ≤ 0: Y < W/2 (AA 행) X < x_aa air, 그 밖 Si | Y ≥ W/2 (STI 행) X < x_sti air, 그 밖 SiO2
```
- **연속성**: 모든 경계는 파라미터의 연속 함수다. rnd → 0에서는 라운딩 구간 두께가 0으로 줄며 평평한 바닥에 연속으로 수렴한다(검증: Σ|Δfrac|가 rnd에 비례, 0.2 → 47.6, 0.05 → 11.9, 0.01 → 2.38, 0.001 → 0.238). 임계값 분기가 없다.
- API: `slice_rects(params, z)`(사분면 축정렬 직사각형 ≤ 4개, 정확 분할), `slice_rects_arrays(params, z_vec)`(같은 정의의 벡터화 판 — voxel 전문가가 그대로 써도 된다), `material_at(params, x, y, z)`(**독립 구현**: 타원 식 직접 판정, 교차 검증용), `layer_breakpoints(params)` = {z_top, t_pad, 0, −d_si + h_si, −d_si, −d_sti + h_sti, −d_sti}, `trench_halfwidth / trench_cd(params, z, region="aa"|"sti")`, `straight_cd`, `aa_width`, `derived`.
- voxel화 주의: 각 계면 구간 안에서 W(z)는 선형이고, 트렌치 CDs(z)는 보잉 때문에 비선형이라 중점 적분이 필요하다. 라운딩 구간 R은 바닥에서 기울기가 무한(√)이므로 조밀한 중점(이 보고서 검증은 조각당 400점)을 쓰거나 해석 적분을 써야 한다.

### 4.1 profile 정의 (`PROFILE_KEYS`, voxel 창 = 격자 대칭 2행/열과 정확히 같은 영역)

| 키 | 해석적 정의 | voxel 추출 (frac[k, iy, ix, m]) |
|---|---|---|
| a_u | z > z_top 비율 | ix∈{0,31} × iy∈{15,16} 블록 f_air 평균 |
| si_a / ox_a / sn_a | AA 중심 행 Si / SiO2 / Si3N4 x 폭 | 행 iy∈{15,16} 평균, Σ_x f_m · DXV |
| ox_s | STI 중심 행 SiO2 x 폭 (패드 + STI 벽) | 행 iy∈{0,31} 평균, Σ_x f_SiO2 · DXV |
| si_c | 트렌치 중심 창 X<DXV × AA 행 Si 분율 = clip(1 − x_aa/DXV) | ix∈{15,16} × iy∈{15,16} f_Si 평균 |
| ox_c | 트렌치 중심 창 × STI 행 SiO2 분율 = clip(1 − x_sti/DXV) | ix∈{15,16} × iy∈{0,31} f_SiO2 평균 |
| w_c | 트렌치 중심 열 Si y 폭 = W·si_c (새들 핀) | 열 ix∈{15,16} 평균, Σ_y f_Si · DYV |
| w_e | x 가장자리 열 Si y 폭 = W (z ≤ 0) | 열 ix∈{0,31} 평균, Σ_y f_Si · DYV |
| sn_e / ox_e / si_e | x 가장자리 × AA 행 Si3N4 / SiO2 / Si 분율 | ix∈{0,31} × iy∈{15,16} 평균 |

- 폭은 **정규화하지 않은** 슬라이스 평균이다(GAA의 ÷(1−a_u) 없음). 지표가 모두 적분형이라 a_u 보정이 필요 없다.
  표시용 CD(z)는 `display_profile(prof)` → cd_a, cd_s(고체부 평균, 1−a_u<1e-3이면 NaN)로 profile 키만으로 계산한다.
- 창 유효 조건은 제약이 보장한다: W/2 ≥ 4 ≥ DYV, (PY − W)/2 ≥ 2 ≥ DYV, 트렌치 반폭 ≤ PX/2 − 6 ≤ PX/2 − DXV.
- 트렌치 중심 창 정의 때문에 깊이 지표는 파라미터보다 "끝 부족분" rnd·DXV²/(6a)만큼 얕다(≤ 0.07 nm, 한계의 3 %). 이 차이는 정의상 일관되며 정답(`true_metrics`)도 같은 정의를 쓴다.
- **검증**: 스크래치 voxelizer(정확 측면 겹침 + 조각당 400 중점)로 `extract(voxelize(p))`와 `reference_profile(p, nsub=2000)`을 12 구조에서 비교했다. profile 키 최대 차 4.9e−3 nm(ox_a·sn_a, 중점 적분 오차), 지표 최대 차 1.4e−3 nm(t_hm)이다. **voxel만으로 같은 정의를 정확히 추출할 수 있다.**

## 5. DRAM 지표와 관리 한계 (`dram_metrics(prof)`, `true_metrics(params)` = 0.05 nm 미세 격자)

z0(Si 상면) = Z_BOT + ∫si_e dz. 부분 슬라이스의 Si 트렌치 내용은 점유 구간 [max(하단, z0 − d_si), min(상단, z0)]에 균일하게 분포한다고 본다. STI 행은 ox_s − ox_a(패드 몫 제거)로 같은 방식을 쓴다.

| 지표 | 정의 | L0 3σ | DRAM 의미 · 한계 근거 (모두 추정, 출처 없는 팹 사양) |
|---|---|---|---|
| d_si | z0 − Z_BOT − ∫si_c dz | 2.0 nm | 채널 길이(트렌치 둘레 ≈ 2·d_si)·접합 겹침. 120 nm에서 공정 허용 ±8 nm(7 %) 가정, P/T 0.25 |
| d_sti | z0 − Z_BOT − ∫ox_c dz | 2.5 | 산화막 식각 깊이 (√(2² + 1.5²)) |
| h_fin | d_sti − d_si | 1.5 | 새들 핀 높이 → Ion·Vth·SS, 행 해머(핀이 높을수록 RHE↑ [S2]). 허용 ±5 nm 가정 |
| w_fin | 핀 구간 ∫w_c / ∫si_c | 0.8 | 핀 폭 → Vth (±33 % 스윕에서 큰 변화 [S1]). 허용 ±2.5 nm 가정 |
| w_aa | 깊이 3–13 nm의 w_e 평균 | 0.8 | AA 폭(SN/BL 컨택 면적) |
| cd_t / cd_m / cd_b | Si 트렌치 CD, 깊이 [3,13] nm / [0.4,0.6]·d_si / [0.75,0.85]·d_si 평균 | 0.8 | 게이트 길이(Lgate ≈ 20) ±10 % 허용 가정, GAA CD 한계(0.6–1.0)와 같은 등급 |
| cd_b10 | 바닥 10 nm 평균 CD | 1.0 | 바닥 라운딩 → Vth 산포. 5 nm 창은 voxel 격자 오차 0.9 nm라 기각 |
| cd_max | 깊이 [3, 0.85·d_si] 조각 평균 CD 최대 | 1.0 | 보잉 → WL 사이 Si 최소 폭 PX − cd_max (WL–WL 결합·행 해머) |
| swa | 깊이 [10, 0.85·d_si] 가중 직선 맞춤, 90 − atan(b/2) | 0.4° | 맞춤 높이 ~92 nm에서 0.4°는 창 양끝 CD 차 1.28 nm ≈ √2·0.8(CD 한계 2개)와 일관 |
| bow_dev | cd_m − (cd_t–cd_b 직선의 0.5·d_si 값) | 0.8 | 측벽 중간 곡률(보잉 위치가 중간 창 밖이면 작게 나옴 — cd_max가 보완) |
| cd_sti_m | STI 행 중간 CD | 1.0 | 산화막 측면 식각(dcd_sti) |
| cd_sad | 새들 구간 STI 행 평균 CD | 1.2 | 게이트가 핀을 감싸는 x 폭(유효 채널 폭 기여) |
| t_hm / t_pad / cd_hm / z_top | ∫sn_e / ∫ox_e / PX − ∫sn_a/t_hm / Z_TOP − ∫a_u | 1.0 / 0.5 / 1.0 / 1.0 | 하드마스크 잔막 = 이후 CMP 정지 여유, 패드는 참고 |

- `KEY_METRICS`(임시) = d_si, h_fin, w_fin, cd_m, cd_b, cd_t, swa, t_hm, w_aa, cd_sad.
  **TODO**: `OBSERVABLE_METRICS`(A1)/`PRIOR_METRICS`(A2)/`WEAK_METRICS`(B)는 빈 튜플이다. CRB가 나온 뒤 OCD 전문가와 함께 정한다. L1은 L0와 같다(정의 보정이 필요할 때만 바꾼다; 결과를 보고 완화하지 않는다).
- 예상(검증 전): d_si, h_fin, cd_m, w_aa는 A1 후보다. 바닥 라운딩(cd_b10)과 보잉 위치, dcd_sti 계열은 깊은 트렌치 바닥이라 B(약관측) 후보다. 깊은 곳은 UV가 Si에 흡수되어 장파장만 닿는다.

## 6. 자가 검증 결과 (`python -m ocdvox.dram_geometry` + 스크래치 `/private/tmp/claude-501/s/503273313958/scratchpad/dram_check.py`)

1. **제약**: 균일 원샘플 20000개 통과율 99.99 %. `sample_params` 1000개: 위반 0, 범위 밖 0(0.4 s).
   파생 범위: z_top 21.7–39.6, cd_hm 15.4–25.9, Si 바닥 직선 CD 8.0–22.7, STI 바닥 CD 6.2–24.9, d_sti 121–180, 라운딩 높이 0–12.8, 핀 바닥 폭 12.1–22.7, 격자 바닥 AA 폭 12.2–25.8 nm.
   정답 지표 분포(300개): w_fin 12.6–23.2, cd_m 13.7–23.6, cd_b10 8.8–22.7 nm (`dram_sample_dist.png`).
2. **material_at ≡ slice_rects**: 20 구조 × 30 높이, 직사각형 1775개 중점 판정 모두 일치. 사분면 면적 합 = PX·PY/4(1e−9). material_at은 독립 구현(타원 식)이다.
3. **지표 해상도**(200 샘플; 미세 0.05 nm vs voxel 격자 5 nm 해석 profile, max):
   t_hm 0.025, t_pad 0.013, cd_hm 0.000, cd_t 0.014, cd_m 0.030, cd_b 0.021, cd_b10 0.084, cd_max 0.044, swa 0.007°, bow_dev 0.037, d_si 0.013, d_sti 0.013, h_fin 0.018, w_aa 0.000, w_fin 0.006, cd_sti_m 0.030, cd_sad 0.015, z_top 0.013 → **모두 L0의 < 9 %**(최악 cd_b10 8.4 %).
   미세 지표 vs 파라미터: d_si·d_sti 0.06–0.07(4.1절의 끝 부족분), cd_b10 0.06, 그 밖 ≤ 0.04. bow = 0이면 swa는 파라미터와 5e−7°까지 일치한다.
4. **voxel 추출 ≡ reference_profile**: 4.1절(지표 최대 1.4e−3 nm).
5. **연속성**(NOMINAL, 파라미터별 0.02 nm[swa 0.002°, bow_pos·rnd 0.0005] × 20 스텝): voxel 분율 1차 차분 max/median = **1.00**(13개 모두, SPEC F1 기준 ≤ 1.5). 대칭·합=1 비트 정확.
   지표 1차 차분 max/median은 ≤ 1.53(h_fin→cd_sad, 절대 < 1e−3 nm). 예외인 d_si→bow_dev 2.96은 차분 자체가 1e−5 nm라 무의미하다.
6. **NOMINAL 정답 지표**: t_hm 24.10, t_pad 4.60, cd_hm 20.50, cd_t 19.72, cd_m 17.84, cd_b 15.94, cd_b10 13.49, cd_max 19.89, swa 88.63°, bow_dev 0.36, d_si 121.28, d_sti 149.18, h_fin 27.90, w_aa 15.16, w_fin 17.70, cd_sti_m 18.84, cd_sad 14.76, z_top 28.70.
7. **RCWA 비용 추정**(내 스크래치, 슬라이스 = 층의 단순 등방 혼합, NOMINAL 46 패턴층, NV + symmetry, θ 0° + 65°, W = 49, 단일 스레드 CPU):
   (2,2) 1.45 s, **(3,2) 2.75 s**, (3,3) 6.6 s, (4,3) 15.3 s. → (3,2)면 예산(≤ ~3 s) 안이지만 여유가 작다. optical_layers가 하위층을 더하면 넘을 수 있다. 수렴표는 9절.

![sections](figs/dram_sections.png)
![voxel/profile](figs/dram_voxel_profile.png)

## 7. 출처

- [S1] M. Sun, H. W. Baac, C. Shin, "Simulation Study: The Impact of Structural Variations on the Characteristics of a Buried-Channel-Array Transistor (BCAT) in DRAM", Micromachines 13(9), 1476 (2022), doi:10.3390/mi13091476 — Drecess 120 nm, Lgate 20 nm(AR 5–7), Wfin 17 nm(11–23), Hfin 48 nm, Tox 5 nm, D_BCAT(질화막 캡 두께) 36 nm(24–48), Rfillet(핀 라운딩). https://pmc.ncbi.nlm.nih.gov/articles/PMC9505224 (TCAD 값이며 팹 실측이 아님)
- [S2] "Design Strategies for BCAT Structures: Enhancing DRAM Reliability and Mitigating Row Hammer Effect", Electronics 14(3), 499 (2025) — 10 nm급 saddle-fin 모델의 핀 높이 50 nm, 12.5 nm까지 스윕. 핀이 낮으면 RHE가 줄지만 Ion도 줄고 Vth·SS가 증가한다. https://mdpi.com/2079-9292/14/3/499 (검색 요약으로 확인, 본문 표는 미확인)
- [S3] TechInsights: Micron D1α D/R 14.4 nm, 셀 1672 nm²; Micron D1z 0.00204 µm²(15.9 nm), Samsung D1z 0.00197 µm²(15.7 nm). https://www.techinsights.com/blog/memory/micron-1a-dram-technology
- [S4] SemiWiki 포럼(CXMT G4 분석 인용): AA 피치 29.8, WL 피치 41.7, BL 피치 47.9 nm, D1z급. https://semiwiki.com/forum/posts/89395 — **원문 접근 실패(403), 검색 요약으로만 확인 → 추정 등급**. α ≈ 21°는 이 값에서 유도했다.
- [S5] T. Oh (Lam Research/Coventor), "Improving DRAM Device Performance Through Saddle Fin Process Optimization", Semiconductor Engineering, 2023-06 — 새들 핀 형성의 Si/산화막 식각 선택비 0.8–1.5, 최적 1.0–1.2. https://semiengineering.com/improving-dram-device-performance-through-saddle-fin-process-optimization
- [S6] US 8,309,448 "Method for forming buried word line in semiconductor device" — WL 에치백 깊이를 키우면 리프레시 특성이 좋아지지만 WL 저항이 증가한다(60 nm급 예: 50/65 nm). (b) 단계 참고. https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8309448
- [S7] US 10,790,287 "Reducing gate induced drain leakage in DRAM wordline" — 게이트 전극 상면을 낮춰 S/D와의 거리를 늘려 GIDL을 줄인다. 이중 일함수 WL.
- 추정(출처 없음): 하드마스크 Si3N4 잔막 18–32, 패드 3–8, hm_dcd, dcd_sti, aa_tap, 보잉 범위, STI 깊이 250–300, 모든 관리 한계(공정 허용폭 가정 + P/T 0.25–0.3).

## 8. 한계

1. **대칭 근사**(2.1절): AA 기울기 21°, AA cut(패싱 WL 아래 STI), WL 간 AA 위치 이동이 없다 → 실측 스펙트럼과 절대 비교 불가.
2. **모델 밖 형상**: 핀 상부 모서리 라운딩(y 방향; [S1] Rfillet), 핀 측벽의 STI 잔류 산화막(리세스 후 남는 얇은 벽), 트렌치 바닥의 y 방향 형상(핀 위 Si 바닥은 y로 평평), STI 라이너(SiN/SiO2), STI 상면 단차, 하드마스크 테이퍼·패싯, 트렌치 CD의 z 방향 고차 잔차(보잉 1개만), LER/LWR, 트렌치마다 다른 깊이(로딩).
3. **STI 바닥 절단**: 격자 아래는 균일 Si → 실제 STI(~250–300 nm) 바닥 반사 대신 z = −200의 인위적 계면이 생긴다. 장파장 간섭에 영향을 주지만 합성 연구 안에서는 일관된다.
   대안: Z_BOT ≈ −280, NZ 64(DZ 5)로 STI 바닥을 포함하고 sti_d 파라미터를 추가 — 층이 ~16개 늘어 RCWA +35 %(예산 초과 위험).
4. **광학상수**: Si3N4 하드마스크(공정에 따른 조성·UV 흡수), 패드 산화막, 도핑 Si의 nk 변동이 모델 밖이다.
5. **분포**: 균일 독립 분포다(실제 팹은 상관·좁은 분포; 예: d_si와 h_fin은 같은 식각 단계라 상관이 있다). "측정" 정답도 같은 형상 모델 안에 있다.
6. **공정 단계**: (a)에서는 GIDL 관련 WL 리세스를 볼 수 없다(1절).

## 9. RCWA 수렴 (내 스크래치 점검 — 광학 전문가의 공식 수렴표가 우선)

조건: NOMINAL, 슬라이스 = 층 등방 혼합, NV + symmetry, 5채널, 노이즈 σ = `spectra.noise_sigma`, 기준 (6,5)(215 s).
시간 열은 다른 작업과 CPU를 나눠 쓴 상태에서 잰 값이라 단독 실행(6절 7: (3,2) 2.75 s)보다 약 3배 크다. 상대 비교용으로만 본다.

| harmonics | 시간(경합) | 최대 오차(전 파장) | 최대 오차(λ ≥ 400) | 중앙값 |
|---|---|---|---|---|
| (2,1) | 1.4 s | 501σ | 341σ | 40σ |
| (2,2) | 4.3 s | 315σ | 315σ | 18σ |
| (3,1) | 2.7 s | 417σ | 352σ | 45σ |
| (3,2) | 8.5 s | 313σ | 313σ | 18σ |
| (4,2) | 15.4 s | 242σ | 242σ | 21σ |
| (4,3) | 26.5 s | 172σ | 172σ | 15σ |
| (5,4) | 86.5 s | 74σ | 53σ | 5.9σ |

- **절대 수렴은 GAA보다 나쁘다**. GAA nominal (3,2)는 λ≥400에서 28σ, 전체 117σ였다. 이 구조의 (3,2)는 313σ이고, (6,5) 기준 자체도 미수렴일 가능성이 크다.
  원인은 깊은(150–180 nm) 고대비 Si/air 트렌치가 46층 쌓인 구조라는 점으로 본다(추정).
  y 방향을 1로 줄이면((3,1)) 오차가 커지므로 My ≥ 2가 필요하다.
- 합성 연구(DB와 측정이 같은 설정)의 내부 일관성에는 영향이 없다. 그러나 **실측 적용 시 수백 σ 모델 편향**이 생기므로 GAA G5와 같은 문구로 한계에 명시해야 한다.
  **감도 방향 보존(cos)은 확인하지 않았다** → 광학 전문가의 공식 수렴·감도 점검이 필요하다. 감도 방향이 크게 틀리면 셀(PX·깊이)이나 DZ 재검토를 매니저에게 제안한다.
- 금속 (b) 단계는 이보다 수렴이 더 나쁠 것이 거의 확실하다. 이것이 1절 권고((a) 기본)를 강화하는 근거다.

## 10. (b) 단계 확장 설계안 (구현하지 않음)

- 물질 + TiN, W (6종 ≤ 7). 새 파라미터: `t_gox`(게이트 산화 SiO2, 4–6 nm, 트렌치 벽·바닥·노출 핀에 등각; STI 쪽은 SiO2라 구별 불가), `t_tin`(TiN 라이너 1.5–3 nm), `d_rec`(**WL 리세스** = Si 상면 → 금속 상면 깊이, 30–70 nm [S6, S7]; GIDL·리텐션), (선택) 이중 일함수 상부 poly 두께.
- 정의: 등각 막은 x_r(z)에서 법선 방향 두께를 빼는 대신, 직사각형 분해를 위해 수평 두께 t/sin(swa) 근사를 쓰고 바닥은 라운딩 타원을 t만큼 축소한다(연속 유지). 리세스 공간(−d_rec < z ≤ z_top) = air.
- 지표: d_rec, 금속 상면 높이, t_gox(측벽), 나머지는 (a)와 공유. (a)의 지표를 prior로 넘기는 다단계 하이브리드를 권장한다.
- voxel: t_gox 4–6 nm = x voxel 3–5개(1.25 nm)는 표현된다. TiN 2–3 nm는 1–2개라 분율로만 표현된다. 금속/산화막 경계의 optical_layers 처리가 새 과제다.

## 11. 다른 전문가에게 넘기는 API 요약

```python
from ocdvox import dram_geometry as D
D.MATERIALS ("air","Si","SiO2","Si3N4"); D.AIR, D.SI, D.SIO2, D.SIN; D.PX=40, D.PY=32, D.NX=D.NY=32, D.NZ=50, D.DZ=5, D.Z_TOP=50, D.Z_BOT=-200
D.PARAM_NAMES (13), D.PARAM_LO/HI, D.NOMINAL, D.CLASSIC_FIXED/IRRELEVANT/FREE, D.STAGE
D.sample_params(rng, n), D.constraint_ok(P), D.validate_params(p), D.derived(P)
D.layer_breakpoints(p), D.slice_rects(p, z), D.slice_rects_arrays(p, z_vec), D.material_at(p, x, y, z)
D.trench_halfwidth(p, z, "aa"|"sti"), D.trench_cd, D.straight_cd, D.aa_width
D.trench_profile(p, z) (= gate_profile), D.reference_profile(p, edges=None, nsub=200), D.display_profile(prof), D.PROFILE_KEYS
D.METRIC_NAMES (18), D.dram_metrics(prof) (= metrics), D.dram_metrics_batch, D.true_metrics(p), D.param_metrics(p)
D.CONTROL_LIMITS_L0 / L1 / CONTROL_LIMITS / LIMIT_SETS, D.KEY_METRICS, (TODO) OBSERVABLE/PRIOR/WEAK_METRICS
```
- **voxel 전문가** (`dram_voxel.py`):
  - voxelize는 `slice_rects_arrays`(최대 4개 직사각형)와 `layer_breakpoints`(7개)를 쓰고, AA 폭 W(z)가 y voxel 경계를 지나는 z를 조각 경계에 추가한다(`aa_width` 선형: z = −100(2y − w_aa)/aa_tap). 트렌치·라운딩 조각은 조밀한 중점으로 적분한다.
  - `extract_profile`은 4.1절 표 그대로다. 평가는 `D.dram_metrics(extract_profile(frac))`.
  - optical_layers는 패드(3–8 nm)·하드마스크·Si 상면 계면이 한 슬라이스에 섞이므로 물질별 하위층 분할이 필수다. 수평 계면은 모두 같은 z에 있다(트렌치 바닥은 AA/STI 행에서 서로 다른 z).
- **광학 전문가**:
  - 셀 40 × 32 nm, 물질 4종, 패턴층 ~46개(+ 하위층)다.
  - 1 샘플 (3,2)+대칭 2.75 s(내 추정)라 예산 경계다. 9절 표와 비교해 HARMONICS를 확정해 주기 바란다. My = 1은 내 점검에서 오차가 커졌다((3,1) 417σ vs (3,2) 313σ).
  - (b) 단계 가능성 판단은 10절 구조로 부탁한다.
- **OCD 전문가**:
  - 고전 = CLASSIC_FREE 9개다.
  - 예상 상관: rnd ↔ d_si(바닥 면적), swa ↔ cd_top ↔ bow, h_fin ↔ dcd_sti(STI 쪽 air 부피), t_pad ↔ t_hm(패드가 얇아 같은 위상).
  - CRB 후 A1/A2/B 분류와 L1을 함께 정한다.
- **ML 전문가**:
  - 출력 4 물질 채널, x·y 대칭.
  - 깊은 트렌치(z −180까지)의 하부는 스펙트럼 정보가 약할 것이다 → 깊이별 불확도 출력이 중요하다.
  - si_c/ox_c(트렌치 중심 창) 기반 깊이 지표는 바닥 슬라이스의 Si 분율 정확도에 직접 좌우되므로 손실에 profile 항 가중을 권장한다.
