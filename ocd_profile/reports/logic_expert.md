# 로직 전문가 보고서 — GAA 나노시트 게이트 형상 설계 (v2.0)

담당: ocd-logic-expert · 코드: `ocdvox/gaa_geometry.py` · 자가 점검: `.venv/bin/python -m ocdvox.gaa_geometry`

---

## 1. 공정 단계 선택: **(b) 채널 릴리스 직후** (추천)

| 후보 | 공정 의미 | 계산 가능성 | 판단 |
|---|---|---|---|
| (a) RMG 이후 | 최종 게이트. 하지만 CMP 후 금속이 트렌치를 채워 윗면이 평평하고, 금속(W/TiN, 표피 깊이 ~20–30 nm)이 아래 시트를 가린다. HfO2 1–2 nm·WFM 2–4 nm는 voxel(1.5–2.5 nm) 이하 | p(x) 편광에서 48 nm 피치 금속 격자 → harmonics 크게 필요, 1 샘플 ≤3 s 예산 초과 위험 | 기각 |
| **(b) 채널 릴리스 직후** | 더미 poly 제거 + SiGe 선택 식각 직후, RMG 직전. **최종 게이트가 들어갈 공간(트렌치 + 시트 사이 캐비티)이 air로 비어 있어** 상부 게이트 CD·SWA·푸팅과 **시트별 게이트 길이(내부 스페이서 사이 간격)** 가 그대로 드러남. 릴리스 잔류 SiGe 검사도 같은 단계의 실무 OCD 항목 | 유전체·반도체만(air/Si/SiO2/SiN/SiGe). Si↔air 대비가 커서 감도 높고 금속이 없어 수렴 쉬움 | **채택** |
| (c) 더미 게이트 식각 후 | poly CD/SWA/푸팅 | 쉬움 | 시트 사이 게이트가 없어 GAA 고유 형상(시트별 Lg) 없음 → 기각 |

이 단계에서 측정한 캐비티 형상은 RMG 후 게이트 형상과 1:1 대응한다(고유전막·금속이 캐비티를 등각으로 채운다고 가정). 실무에서도 내부 스페이서 리세스(SiGe indent)·릴리스를 scatterometry로 관리한다 [S3, S4, S5].

## 2. 단위 셀·층 구조

- x = CPP 방향 (게이트 라인은 y로 뻗음), y = 시트 스택 피치 방향. 게이트 중심 x = PX/2, 스택 중심 y = PY/2. x·y 거울 대칭.
- **z = 0: 서브핀 상면 = 최하단 SiGe(gap1) 바닥.** 위로 gap1, sheet1, gap2, sheet2, gap3, sheet3. 3 시트, nFET(S/D 에피 Si:P → 광학상 Si).

| 상수 | 값 | 비고 |
|---|---|---|
| PX (CPP) | 48 nm | N2급 (42–54) |
| PY (스택 피치) | 64 nm | W 16–36 nm + 스택 사이 ≥ 22 nm |
| NX, NY | 32, 32 | DXV = 1.5 nm, DYV = 2.0 nm |
| NZ, DZ | 48, 2.5 nm | Z_TOP = 100, Z_BOT = −20; k = 0 최상단 슬라이스 |
| 격자 밖 | z > 100 air, z < −20 Si 기판 | STI 깊이는 격자 바닥에서 잘림(한계 9절) |

물질 (`MATERIALS`, 인덱스 고정): **0 air, 1 Si, 2 SiO2, 3 Si3N4, 4 SiGe** (5종 ≤ 7).
Si = 시트·서브핀·S/D 에피(Si:P)·기판, SiO2 = ILD·STI, Si3N4 = 게이트 스페이서·내부 스페이서, SiGe = 릴리스 잔류물(Si0.7Ge0.3 가정).

해상도 점검: 시트 5–7 nm = 슬라이스 2–2.8개 (항상 ≥1개 슬라이스가 시트로 완전히 채워짐 → 분할 안정), gap 8–11 nm = 3.2–4.4개. 게이트 길이 9–26 nm = x voxel 6–17개, 내부 스페이서 2.5–10 nm = 1.7–6.7개, 스페이서 4.5–7.5 nm = 3–5개. 안티에일리어싱 분율이면 모든 형상이 연속적으로 표현됨(4절 검증: voxel 격자 지표 오차 ≤ 0.06 nm).

### 단면 (NOMINAL, 사분면 좌표 X=|x−PX/2|, Y=|y−PY/2|)

```
 x-z 단면 (y = 스택 중심)                       y-z 단면 (x = 게이트 중심)
 z                                              z
 76.5 ─ air ───────────────────────── z_ild     76.5 ─ air ──────────────────────
      ILD│SiN│  air trench │SiN│ILD                   air (트렌치, 모든 y)
      Ox │   │ Lt(z) SWA   │   │Ox                      
      ...│   │\_ foot _/   │   │...                     
 46.5 ═══════ sheet3 (Si) ════════════ z_ts     46.5    ┌──sheet3 W──┐    air
      Si │SiN│ air Lg_3    │SiN│ Si  gap3              │ air (SiGe코어)│  (스택 옆
 31.0 ═══════ sheet2 (Si) ═══════════                  ├──sheet2────┤   트렌치)
      Si │isp│ air Lg_2    │isp│ Si  gap2              │ air        │
 15.5 ═══════ sheet1 (Si) ═══════════                  ├──sheet1────┤
      Si │isp│ air Lg_1    │isp│ Si  gap1              │ air        │
  0.0 ═══════ 서브핀 Si ══════════════                  │  서브핀 Si  │ air
 −6.0 ───────────────────────── z_sti                  │            │──STI SiO2──
 −20  ─ Si 기판 ─────────────────────                   Si 기판
   S/D epi(Si)     게이트 캐비티     S/D epi(Si)
   |X| > Xsd       |X| < Lg/2       (Xsd = Lb/2 + t_spc)
```
스택 옆(Y ≥ W/2, z_sti < z ≤ z_ts): air 트렌치(|X| < Lb/2) | SiN 스페이서 | SiO2 ILD.
트렌치 구간(z_ts < z ≤ z_ild, 모든 Y): air | SiN(t_spc) | SiO2. z ≤ z_sti: 서브핀 Si | STI SiO2.

## 3. 생성 파라미터 (`PARAM_NAMES`, 순서 고정)

| # | 이름 | 범위 | NOMINAL | 의미 |
|---|---|---|---|---|
| 0 | t_sh | 5.0–7.0 | 6.0 | 시트 두께(공통; 릴리스 후 박막화 포함) |
| 1 | t_gap | 8.0–11.0 | 9.5 | 시트 간격(SiGe 두께) |
| 2 | w_sh | 16–36 | 26 | 최상단 시트 폭(y) |
| 3 | w_tap | 0–6 | 2 | 스택 테이퍼 W(0) − W(z_ts) (핀 식각 SWA) |
| 4 | h_tr | 24–36 | 30 | 트렌치 깊이(최상단 시트 → ILD 상면) |
| 5 | cd_bot | 13–19 | 16 | 트렌치 직선부 CD를 시트 상면까지 외삽(푸팅 제외) |
| 6 | swa | 86.0–90.5° | 88.5 | 게이트 SWA(게이트 관점, <90 = 아래가 넓음 → 트렌치 입구가 좁음) |
| 7 | foot | −1.5–2.5 | 0.5 | 푸팅(+)/노칭(−) 진폭, 시트 상면 CD 증감 |
| 8 | foot_h | 2–5 | 3 | 푸팅 높이 척도: foot·exp(−(Δz/foot_h)²) |
| 9 | t_spc | 4.5–7.5 | 6.0 | 게이트 스페이서 두께(x, 한쪽, 높이 무관) |
| 10 | isp_off | −2–2 | 0 | 내부 스페이서 평균 두께 − t_spc (+ → 내부 Lg가 상부보다 짧음) |
| 11 | isp_tilt | −1–1 | 0 | (t_isp_bottom − t_isp_top)/2: SiGe 측면 리세스의 깊이 의존 |
| 12 | isp_crv | −1–1 | 0 | 중간 gap 편차 (가중 q = −1/3, +2/3, −1/3) |
| 13 | h_sf | 2–10 | 6 | 노출 서브핀 높이(STI 리세스) |
| 14 | res_w | 0–10 | 0 | SiGe 잔류 코어 폭(y). 샘플의 50 %는 0(완전 릴리스) |

파생: `period = t_gap+t_sh`, `z_ts = 3·period`, `z_ild = z_ts + h_tr`, `Lt(z) = cd_bot − 2(z−z_ts)cot(swa) + foot·exp(−((z−z_ts)/foot_h)²)`,
`Lb = cd_bot + foot` (= 상부 게이트 시트 상면 CD), `Xsd = Lb/2 + t_spc` (S/D 리세스 벽, 수직·자기정렬),
`off_i = isp_off + isp_tilt·(+1,0,−1)_i + isp_crv·(−⅓,⅔,−⅓)_i`, `t_isp_i = t_spc + off_i`, **`Lg_i = Lb − 2·off_i`** (i = 1 하단 … 3 상단),
`W(z) = w_sh + w_tap·(z_ts − z)/z_ts`. 잔류 SiGe는 gap 안 |Y| < res_w/2, |X| < Lg_i/2 (식각이 스택 y 측면에서 들어오므로 x 방향은 캐비티 전체).

**물리 제약** (`validate_params` → ValueError, `sample_params`는 위반 행 재추첨 = 가능 영역 안 균일):
트렌치 CD ≥ 8 (모든 z; RMG 충전), Lg_i ≥ 9, t_isp_i ≥ 2.5 (게이트–S/D 단락 방지), **max Lt + 2·t_spc ≤ CPP − 12** (S/D 최소 폭),
res_w ≤ w_sh − 6, 스택 폭 10 ≤ W ≤ PY − 8 (격자 전체), z_ild ≤ 95, z_sti ≥ −15, swa ∈ (80,100), 양수 조건.
균일 원샘플 통과율 96.5 % (위반: t_isp < 2.5 1.7 %, Lg < 9 1.8 %, S/D 폭 0.01 %). 1000 샘플: 위반 0, 범위 밖 0.
샘플 범위: Lb 11.7–21.4, Lg_i 9.0–25.8, gap 간 Lg 차 0.1–4.0 (평균 2.3), t_isp 2.5–10.2, S/D 폭 12.2–25.8, z_ild 64–89 nm.

## 4. 해석적 정답 profile 정의 (voxel 추출과 같은 정의)

API: `gate_profile(params, z)` (점별), `reference_profile(params, edges=None)` (슬라이스 평균, 기본 voxel 격자), `slice_rects(params, z)` (단면 = 사분면 축정렬 직사각형 분할, 측면 분율 정확 계산용), `material_at(params, x, y, z)` (점 분류기), `layer_breakpoints(params)` (수평 계면 z).

profile 키 (모두 슬라이스별 (K,), 폭은 nm):

| 키 | 정의 (점별) | voxel 추출 레시피 (frac[k,iy,ix,m]) |
|---|---|---|
| a_u | z > z_ild (균일 air) 비율 | S/D 컬럼 air 평균: iy ∈ {15,16}, ix ∈ {0,31} |
| lg_c | 스택 중심면 y=PY/2의 **게이트 물질(air+SiGe) x 폭**: 트렌치 Lt(z), gap i Lg_i, **시트·서브핀 0** | g = f_air+f_SiGe, 행 iy∈{15,16} 평균; h = clip((g − a_u)/(1 − a_u),0,1); Σ_x h·DXV |
| isp_c | y=PY/2 SiN x 폭(한쪽): 트렌치 t_spc, gap i t_isp_i | Σ_x f_SiN(행 15,16 평균)·DXV/2/(1−a_u) |
| w_c | x=PX/2 Si y 폭: 시트·서브핀 W(z), 그 외 0 | Σ_y f_Si(열 ix∈{15,16} 평균)·DYV/(1−a_u) |
| res_c | x=PX/2 SiGe y 폭 (gap 안) | Σ_y f_SiGe(열 15,16)·DYV/(1−a_u) |
| lt_e | 스택 사이(y=0) air x 폭: 트렌치 Lt, z_sti<z≤z_ts Lb, STI 0 | 행 iy∈{0,31}, f_air로 lg_c와 같은 정규화 |
| sp_e | y=0 SiN x 폭(한쪽) | 행 0,31, lg_c와 같은 방식 |
| si_c | 스택 중심축 Si 분율 | 중앙 2×2 블록 f_Si 평균 (정규화 없음) |

- **시트 높이에서 Lg는 0으로 둔다** (시트 자체는 게이트가 아님). 시트 사이 게이트 길이는 지표 단계에서 gap 창 적분 `Lg_gap_i = Σ w·lg_c·dz / Σ w·(1−si_c)·dz` 로 얻는다 → 시트/gap 계면이 슬라이스 안 어디에 있든 정확(부분 슬라이스 lg_c = Lg_i·(1−si_c)).
- 폭 량은 ILD 상면 아래 부분 평균(÷(1−a_u)); 1−a_u < 1e-3이면 NaN. 지표는 폭×(1−a_u) 면적으로 다시 곱해 쓰므로 부분 슬라이스 손실 없음. `valid = a_u < 0.5` (표시용).
- **일치 검증 (v2.3 정정, 검증 GV5w)**: `extract_profile(voxelize(p))` vs `reference_profile(p)` (20 구조, NOMINAL 포함).
  `reference_profile`은 슬라이스 안을 중점 규칙(nsub점)으로 평균하므로 오차가 약 1/nsub로 줄어들고, voxel 쪽이 정확하다.
  **profile 키 수준**: 기본 nsub=200에서 최대 0.083 nm(w_c; 검증 보고 0.072 nm), nsub=20000에서 0.0008 nm.
  **지표 수준**(`logic_metrics`): nsub=200에서 최대 0.012 nm(t_sh2), nsub=20000에서 0.0001 nm.
  이전 문구 '최대 차 0.0000 nm'는 [4] 자기검사의 지표 표(파라미터 정답 vs 미세 격자)와 혼동한 과장이었다.
  정답 지표 `true_metrics`는 0.05 nm 미세 격자(nsub=4)를 쓰므로 영향이 없다(voxel 지표 대비 최악 = foot5, 한계의 5.8 %). voxel 전문가는 이 표를 `gaa_voxel.extract_profile`에 그대로 구현하고 키 이름을 맞춰 주기 바람.

## 5. 고전 OCD 모델 (비교 기준)

사다리꼴 트렌치 + 모든 gap 내부 스페이서 동일 + 푸팅 없음:
`CLASSIC_FIXED = (7, 11, 12)` → foot = isp_tilt = isp_crv = 0, `CLASSIC_IRRELEVANT = (8,)` foot_h(NOMINAL 고정),
`CLASSIC_FREE = (0,1,2,3,4,5,6,9,10,13,14)` (11개 부동). 실무 고전 모델의 "시트별 Lg 동일" 가정에 해당하며,
실제 구조의 gap 간 Lg 차(평균 2.3 nm, 최대 4 nm)와 푸팅이 모델 오차(bias)로 남는지가 핵심 비교.

## 6. 로직 지표와 관리 한계 (`logic_metrics(profile)` — 정답·예측 공통)

분할: si_c ≥ 0.5 연속 구간, 맨 아래 = 서브핀, 그 위 정확히 3개 = 시트(아니면 ok=False). 정의 세부는 코드 docstring.

| 지표 | 정의 | 3σ 목표 \|예측−정답\| | 로직 의미 |
|---|---|---|---|
| Lg_gap1/2/3 | gap별 캐비티 x 길이 | 1.0 nm | 시트별 Lg → Vt·누설 편차 |
| Lg_top5 | 최상단 시트 위 5 nm 트렌치 평균 CD | 0.8 | 상부 게이트 Lg |
| dLg_gap_i, Lg_spread | Lg_gap_i − Lg_top5, 4개 Lg의 max−min | 1.0 | 시트 간 Lg 불일치 |
| tisp_gap1/2/3 | gap별 내부 스페이서 두께(한쪽) | 0.6 | SiGe indent, 게이트–S/D 용량 |
| t_spc | 트렌치 구간 스페이서 두께 | 0.5 | 기생 용량 |
| cd_mid / cd_top5 | 트렌치 30–70 % 높이 평균 / 입구 5 nm 평균 | 0.6 / 0.8 | 충전 여유 |
| swa | [z_ts+10, z_ild−2.5] 직선 맞춤, 90+atan(b/2) | 0.5° | |
| foot5 | Lg_top5 − 직선 외삽 | 0.6 | 푸팅/노칭 |
| t_sh1..3 / t_gap1..3 | 시트 두께 / gap 높이 | 0.3 / 0.4 | 정전기 제어, 게이트 충전 |
| W_sh1..3 | 시트별 폭 | 1.0 | Weff |
| res_w | gap 평균 잔류 SiGe 폭 | 1.0 (판정 임계 2 nm 권장) | 릴리스 불량 |
| cd_side, h_tr | 스택 옆 트렌치 CD(=Lb), 트렌치 깊이 | 0.8, 1.0 | |

`KEY_METRICS` (대시보드 요약용, **v2.3 / SPEC G6에서 변경**, 11.4절) = A2 (Lg_gap_mean, Lg_top5, cd_mid, tisp_mean) + A1 (t_sh2, t_gap2, W_sh2, t_spc, h_tr, cd_side, res_w).
`WEAK_METRICS` (약관측 패널) = Lg_gap1–3, dLg_tb, Lg_spread, tisp_gap1–3, swa, foot5. 이전 세트는 `KEY_METRICS_V20`.
G6 신규 지표: `Lg_gap_mean` = gap 3개 Lg 평균(1.0), `tisp_mean` = tisp 평균(0.6), `dLg_tb` = Lg_gap1 − Lg_gap3(하단 − 상단; 정답 = −4·isp_tilt, 1.4).
한계는 `CONTROL_LIMITS_L0`(원래 값 + 신규 3개; `CONTROL_LIMITS`는 L0의 별칭)와 `CONTROL_LIMITS_L1`(swa 1.0°, foot5 1.0, Lg_spread 1.4)로 둔다.
**voxel 해상도 자체의 한계** (해석적 voxel 격자 profile vs 0.05 nm 미세 profile, 200 샘플 max): Lg_gap·tisp·t_sh·t_gap·W·res 0.000, Lg_top5 0.061, foot5 0.063, t_spc 0.000, cd_mid 0.009, cd_top5 0.020, swa 0.021° → 모든 한계의 < 10 %. `true_metrics(params)`가 정답 기준(미세 격자)이다.

## 7. 대표 치수 출처

- [S1] N. Loubet et al., "Stacked nanosheet gate-all-around transistor to enable scaling beyond FinFET", VLSI 2017 (IEEE Xplore 7998183): 3 시트, CPP 44/48 nm, Lg 12 nm, 시트 두께 ~5 nm, 폭 15–45 nm(널리 인용되는 값, 원문 표 재확인 권장). https://ieeexplore.ieee.org/document/7998183
- [S2] IRDS More Moore (2022/2023판) 로직 로드맵: 2025–2028 노드 CPP 45–48 nm, Lg 12–16 nm 범위(대략값).
- [S3] D. Schmidt et al. (IBM), "Development of SiGe Indentation Process Control for Gate-All-Around FET Technology Enablement", arXiv 2201.04725 — 평균/시트별 indent를 scatterometry(+스펙트럼 간섭)·XRF로 관리, 시트별 indent는 TEM 기준 ML 필요. https://arxiv.org/abs/2201.04725
- [S4] IBM/Nova, "OCD enhanced: implementation and validation of spectral interferometry for nanosheet inner spacer indentation", Proc. SPIE 11611, 116111U (2021). https://www.novami.com/wp-content/uploads/2023/04/ocd-enhanced-implementation-and-validation-of-spectral-interferometry-for-nanosheet-inner-spacer-indentation-ibm-nova-spie2021.pdf
- [S5] "Model-free measurement of lateral recess in gate-all-around…", J. Micro/Nanopattern. Mater. Metrol. 22(3) 034001 (2023) — 캐비티 깊이가 내부 스페이서·게이트 용량을 결정, 직접 영상은 단면 EM뿐.
- 스페이서 4.5–7.5, 내부 스페이서 2.5–10, 트렌치 깊이 24–36, STI 리세스 2–10 nm는 위 자료의 단면 모식도와 일반적 N3/N2 집적 관행에 근거한 설계 범위(정확한 팹 값 아님).

## 8. 단순화 목록

1. 단일 nFET(에피 = Si:P, 광학상 Si; 고농도 도핑에 의한 nk 변화 무시). pFET SiGe:B 에피는 미포함.
2. 내부 스페이서 내측면 수직(실제는 초승달/bird's-beak 곡면), S/D 리세스 벽 수직·바깥 스페이서에 자기정렬.
3. 에피는 비병합·수직 벽(y 폭 = 시트 폭), 패싯·CESL 없음, 에피 상면 = 최상단 시트 상면.
4. 스페이서 두께 높이 무관(x 방향 수평 두께로 정의), 스택 옆 트렌치는 수직(Lb), 스택 옆 푸팅은 STI 쪽에 별도 없음.
5. 시트 두께·폭 시트 간 공통(폭은 선형 테이퍼만), 시트 모서리 라운딩·표면 산화막 없음.
6. 잔류 SiGe는 y 중앙 직육면체 코어(모든 gap 같은 폭).
7. STI 깊이 = 격자 바닥(−20 nm)에서 잘림, 아래는 균일 Si. BDI(바닥 유전체 절연) 없음.
8. 공정 단계가 릴리스 직후이므로 고유전막·금속은 없음 — RMG 후 Lg와의 차(등각 증착 가정)는 별도.

## 9. 한계 (실제 팹 적용 시 빠진 것)

- 비주기 효과(OCD 패드 크기·가장자리), 라인 거칠기(LER/LWR), 시트별 독립 두께 변동, 광학상수 변동(SiGe Ge 분율, 도핑 Si, 얇은 시트의 양자 구속에 의한 Si nk 변화)은 모델 밖.
- STI 절단으로 하부 간섭이 실제와 다름 — 절대 스펙트럼 정합보다는 상대 비교(고전 vs voxel-ML) 데모에 적합.
- 합성 데이터: 형상 변동 분포가 균일(실제 팹은 상관·좁은 분포), "측정" 정답 역시 같은 형상 모델 안.

## 10. 다른 전문가 요구사항

**voxel 전문가 (`gaa_voxel.py`)**
- 정답 형상 = `slice_rects` / `material_at`. 측면은 직사각형–voxel 겹침으로 정확, 수직은 `layer_breakpoints`로 슬라이스를 계면에서 분할 + 트렌치 구간만 중점 규칙(Lt(z) 연속). NX, NY 짝수 → 사분면 계산 후 거울 대칭.
- `extract_profile(frac)`는 4절 표의 키(z_edges, a_u, lg_c, isp_c, w_c, res_c, lt_e, sp_e, si_c, valid, top_z)와 레시피 그대로. 평가는 `logic_metrics(extract_profile(frac))`.
- optical_layers: 컨택 홀의 2상 컬럼 모델은 GAA에 부족(슬라이스 안 계면이 스택 안/밖 컬럼에서 다름). 수평 계면이 모두 같은 z에 있으므로 "물질별 h" 방식을 스택 컬럼(중심)·S/D 컬럼·스택 옆 컬럼의 다중 컬럼으로 일반화하거나, 정답 DB는 `layer_breakpoints` 기반 정확 분할을 쓰고 voxel 경로와의 차이를 보고해 주기 바람.

**광학 전문가**
- 물질 5종: air, Si, SiO2, Si3N4, **SiGe(Ge 30 %)** — 금속 없음. 셀 48 × 64 nm, p ≡ x(게이트 피치 방향)에서 Si/air 고대비 x 격자 → x harmonics가 y보다 중요할 가능성. 비등방 harmonics (Mx, My) 수렴표 요청.
- 층: 슬라이스 48개 중 상단 air(균일)·STI 구간(x 불변 y 격자)은 병합되어 실제 패턴층 ~25–35개 예상.

**OCD(계측) 전문가**
- 고전 모델 = CLASSIC_FREE 11개 부동 + foot·isp_tilt·isp_crv = 0. 상관 예상: t_spc ↔ isp_off(같은 SiN 폭), cd_bot ↔ foot, t_sh ↔ t_gap(주기 고정 아님). CRB·상관표에서 확인 요청.
- 레서피 평가는 6절 지표·관리 한계로, 특히 gap별 Lg(시트별 정확도)를 고전 대비 보고.

**ML 전문가**
- 출력 5 물질 채널. 대칭(x·y 거울)과 sum=1 유지. 시트(Si 5–7 nm)는 2–3 슬라이스라 경계 분율 정밀도가 t_sh·Lg_gap 정확도를 좌우 → 손실에 si_c·lg_c 기반 profile 항 가중 권장.
- res_w는 50 % 질량이 0(완전 릴리스) → 잔류 SiGe 채널 노이즈가 res_w 오검출로 직결, 작은 SiGe 분율 잘라내기 권장.

**물리 검증**
- 확인 항목: 제약 위반 0, material_at ≡ slice_rects, voxel 추출 ≡ reference_profile, 지표의 voxel 해상도 한계(6절 마지막 줄).

## 11. 관리 한계 검토·CRB 해석 (v2.3; SPEC G6로 승인되어 `gaa_geometry.py`에 적용됨)

입력: `reports/gaa_metrology_expert.md` 5.2절 CRB(NOMINAL 한 점의 선형 근사, 노이즈 level 1, 전체 공분산 백색화),
`reports/gaa_ml_expert.md` 4절 AE 바닥 오차, `reports/gaa_optics_expert.md` 3절 절대 수렴, SPEC G5.
원칙: 한계는 **결과를 보고 완화하지 않는다.** 아래 L1은 (a) 지표끼리 정의가 어긋나거나 (b) 참조 계측(TEM)의
분해능보다 엄격해 검증할 수 없는 경우에만 바꾼다. 평가표에는 **L0(원래, `CONTROL_LIMITS`)과 L1을 둘 다** 싣는다.

### 11.1 실제 팹 기준과 비교 (공개 문헌)

- **이 프로젝트의 '한계'는 총오차(편향 포함) 3σ다.** 팹 계측 사양은 보통 정밀도(반복·재현성 3σ, P/T ≤ 0.2–0.3)와
  정확도(TEM 대비 TMU)를 따로 둔다. 정확도 쪽이 정밀도보다 2배 이상 느슨한 것이 일반적이다.
  CRB는 모델이 완벽할 때의 **정밀도 하한**이므로 실제 달성치보다 낙관적이다(모델 오차, 광학상수 변동, G5의 절대
  수렴 편향 28–117σ가 모두 빠져 있다).
- **평균 indent(OCD + 스펙트럼 간섭계, IBM/Nova [S3])**: DOE 4.0–10.5 nm(한쪽 기준)에서 TEM과 R² = 0.945, 기울기 ≈ 1.
  저자가 밝힌 **TEM indent 불확도는 약 0.5 nm**다. R²에서 역산하면 잔차 σ ≈ 0.49 nm(한쪽), 3σ ≈ 1.5 nm다
  (DOE 수준별 표준편차 2.07 nm로 추정한 값이고, 사이트 분포는 알 수 없다). 이 잔차의 대부분은 TEM 불확도로
  설명된다. 따라서 **현재 공개된 실증의 정확도는 참조 계측이 상한을 정한다.**
- **시트별 indent [S3]**: OCD 단독으로는 어렵다고 저자들이 밝혔다. TEM 14장으로 학습한 ML을 쓰면 하단 시트 상관은
  좋아졌지만 중간·상단 시트는 R²가 오히려 약간 낮았다. 저자 결론도 "참조 데이터가 부족하다"였다. 스펙트럼
  간섭계(위상)가 약한 파라미터의 감도를 높이고 상관을 줄인다는 보고도 있다 [S4].
  → **이 프로젝트의 CRB 결론(평균 Lg는 관측, 시트별 Lg 차이는 약관측)은 공개 실증과 같은 방향이다.**
- **SWA·푸팅**: 얕은(수십 nm) 측벽에서는 산란계측의 SWA 감도가 낮고 CD와 상관된다는 것이 오래된 공통 결론이다
  (NIST/ITRS 자료 [S6]). 0.5° 3σ를 OCD로 달성한 공개 사례는 찾지 못했다. IRDS 계측 표의 SWA 수치는 이번에 원문을
  확인하지 못했으므로 인용하지 않는다.
- **소자 관점의 Lg 허용치**: Lg 12–16 nm에서 Lg 공정 변동 허용치는 대략 Lg의 10 % 수준(±1.2–1.6 nm)이다. P/T를
  0.3 이하로 잡으면 계측 정밀도는 3σ 0.4–0.5 nm가 필요하다. 시트별 Lg 1.0 nm(총오차)는 이 기준에서 **느슨한 쪽**이다.
  다만 한쪽 indent로 환산하면 0.5 nm 3σ가 되어 TEM 불확도(~0.5 nm)와 같아지므로, 실측으로는 **검증 자체가 한계선**이다.

### 11.2 지표별 판정과 수정안 (L0 → L1)

| 지표 | L0 | **L1** | 근거 | CRB 3σ (15 부동 / 범위 prior) | L1 판정 |
|---|---|---|---|---|---|
| Lg_gap1/2/3 | 1.0 | **1.0 (유지)** | 소자 기준(시트별 Vt·누설)이다. 완화하면 결과를 좋게 보이게 만드는 것이다. 대신 '참조 계측 필요' 분류로 보고한다 | 2.0–4.1 / 1.2–2.2 | ✗ 약관측 |
| Lg_gap_mean (신규) | — | **1.0** | 평균 indent는 문헌에서 관리되는 양이다(Lb − 2·isp_off) | 1.05 / 0.78 | prior 조건부 ✓ |
| dLg_tb = Lg_gap1 − Lg_gap3 (신규) | — | **1.4** | isp_tilt의 서명(SiGe 식각의 깊이 의존). 차이량이므로 √2·1.0 | 3.5 / 2.2 | ✗ |
| Lg_spread | 1.0 | **1.4** | max−min은 Lg 두 개의 차이다. 각 Lg가 1.0이면 일관된 값은 √2·1.0 ≈ 1.4다. L0는 구성 지표보다 엄격해 정의가 어긋남 | 4.95 / 0.97† | prior 조건부(꺾임점 주의) |
| tisp_gap1/2/3 | 0.6 | **0.6 (유지)** | Lg 1.0 ↔ 한쪽 0.5와 일관되며 단락 위험 지표다 | 2.1 / 1.16 (gap2) | ✗ |
| tisp_mean (신규) | — | 0.6 | 평균 inner spacer(게이트–S/D 용량) | (OCD 전문가 재계산 필요) | — |
| Lg_top5 | 0.8 | 0.8 | 유지 | 4.37 / 0.53 | prior 조건부 ✓ |
| cd_mid | 0.6 | 0.6 | 유지 | 2.19 / 0.32 | prior 조건부 ✓ |
| **swa** | 0.5° | **1.0°** | 맞춤 창 [z_ts+10, z_ild−2.5]는 NOMINAL에서 17.5 nm 높이다. 여기서 0.5°는 창 양끝 CD 차 **0.31 nm**에 해당해 cd_mid 한계(0.6)의 절반이다. 1.0°이면 0.61 nm로 cd 한계와 같아진다(h_tr 범위 24–36에서는 0.4–0.8 nm). 또 TEM 측벽 가장자리 불확도 ~0.5 nm를 17.5 nm 높이에 적용하면 0.5°는 참조로 검증할 수 없다 | 10.7° / 2.3° | ✗ (prior로도 2.3배) |
| **foot5** | 0.6 | **1.0** + 검출 | foot5 = Lg_top5 − 직선 외삽이다. 외삽 거리 16.25 nm에서 swa 1° 오차는 0.57 nm를 옮긴다. L1의 swa 1°와 Lg_top5 0.8에 일관된 값은 √(0.57² + 0.8²) ≈ 1.0이다. 공정 요구는 '푸팅/노칭 유무'이므로 \|foot5\| ≥ 0.75 nm 판정(`FOOT_DETECT_NM`, `foot_detection`)의 오검출·미검출·부호 반전률도 함께 보고한다. *정정*: 초안의 1.5 nm는 foot 파라미터 척도였다. foot5 ≈ 0.57·foot라서 foot5 기준 1.5 nm는 생성 분포의 4 %만 해당하고 노칭은 0 %다. 0.75 nm는 Lg_top5 한계(0.8)에 해당하는 상부 Lg 변화이며, 생성 분포의 푸팅 28 %·노칭 5 %가 여기에 해당한다 | 10.8 / 0.84 | **주의**: prior에서만 통과하므로 '관측 가능'으로 분류하지 않는다 |
| t_sh, t_gap, W_sh, res_w, t_spc, h_tr, cd_side | L0 | L0 유지 | — | 15 부동에서도 통과 | ✓ 관측 가능 |

†NOMINAL에서 Lg 4개가 같아 max−min의 꺾임점이다. 선형 CRB는 참고값일 뿐이다.

**정직성 메모**:
- L1로 바뀌어 통과/실패가 뒤집히는 경우는 두 가지뿐이다. (1) foot5(범위 prior)가 0.84에서 통과로 바뀐다(prior 의존이며, 15 부동에서는 10.8).
  (2) ML AE 바닥 swa 3σ ≈ 0.78°가 1.0°에서 통과로 바뀐다(이것은 스펙트럼 정보가 아니라 디코더 바닥이다).
- 시트별 Lg·tisp·swa는 L1에서도 실패다. **두 한계를 나란히 보고하고, L1 통과가 prior로만 얻어진 경우에는 그 사실을 표시한다.**
- 범위 prior는 '학습 분포 = 균일 생성 범위'다. 실제 팹의 공정 분포는 더 좁고 중심이 이동할 수 있으므로 prior가 맞지 않으면 편향이 생긴다.

### 11.3 로직 관점 해석

1. **'평균 Lg는 보이고 깊이 의존 편차는 보이지 않는다'**: 0차 스펙트럼은 gap 3개의 캐비티를 사실상 하나의 유효
   SiN/air 층으로 본다. isp_off(평균)는 감도 312σ/범위인 반면 isp_tilt는 63, isp_crv는 10.5에 불과하다.
   그런데 SiGe 측면 식각의 깊이 의존은 실제로 존재하는 계통 신호다. Ge 조성·SiGe 두께 의존과 식각액 수송 차이로
   하단 시트가 다르게 식각된다 [S3]. 이것은 레시피·챔버의 서명이라 웨이퍼 간에 느리게 변한다.
   → 실무 해법: **(a)** OCD로 평균 indent·평균 Lg를 인라인 APC로 관리한다. **(b)** 깊이 의존(tilt/crv)은 레시피 변경과
   챔버 PM 때 TEM 샘플링으로 특성화하고, 결과를 OCD 모델의 고정값이나 사전분포로 **피드포워드**한다. **(c)** indent
   직후 단계(캐비티 = air vs SiGe, 굴절률 대비가 가장 큼)에서 측정한 시트별 indent를 릴리스 후 모델의 prior로 넘긴다
   (다단계 하이브리드). **(d)** XRF(Ge 손실)로 평균을 독립 확인한다 [S3, S5].
2. **고전 모델: isp_tilt 1 nm가 Lg_gap1 +3.1 nm 편향으로 흡수되는데 χ²는 +0.10만 늘어난다**: 이는 '맞춤은 좋은데
   TEM과 어긋나는' 전형적 상황이다. 웨이퍼 간 χ² 산포보다 작아서 GOF 경보로는 잡을 수 없다. 공정상 더 위험한 점은
   **흡수가 다른 모듈로 번진다**는 것이다. tilt 1 nm가 h_sf −0.96 nm(STI 리세스), res_w +0.35 nm(릴리스 잔류),
   isp_off −0.60으로 옮겨 간다. 그러면 STI 리세스 APC가 잘못 보정되고, 잔류 SiGe 오경보가 나며, 하단 시트 inner spacer가
   얇아지는 것(tisp < 2.5 nm → 릴리스 때 S/D 손상, 수율 문제)을 놓칠 수 있다.
   → 고전 모델 결과를 쓰려면 정기 TEM 대조로 tilt 편향을 오프셋 보정해야 한다. 아니면 tilt를 부동시키되 prior로 묶은
   15-파라미터 회귀(04의 A)가 필요하다.
3. **장비·채널로 해결되는가**: Lg_gap2의 15 부동 CRB 4.05 nm를 1.0으로 낮추려면 노이즈가 4배 작아야 한다(적분 16배).
   그런데 노이즈 모델의 상관 성분(이득 오프셋·기울기)은 평균해도 줄지 않으므로 **노이즈 감소만으로는 비현실적**이다.
   정보 구조를 바꾸는 채널(11.5절)이 먼저다. 그래도 남는 부분은 참조 계측과 하이브리드로 해결한다.
4. **실측 적용 시 추가 한계**: G5 절대 수렴 편향(수십 σ), SiGe·도핑 Si 광학상수 변동, 얇은 시트의 Si nk 변화,
   패드 유한 크기. 이 중 어느 하나만으로도 약관측 방향(tilt, swa/foot)의 편향은 CRB보다 커질 가능성이 높다.

### 11.4 핵심 지표 세트 (대시보드·최종 보고 제안)

- **A1 관측 가능 (prior 불필요)**: t_sh2, t_gap2, W_sh2, t_spc, h_tr, cd_side, res_w(+ 2 nm 판정 오검출·미검출률)
- **A2 범위 prior 조건부 관측**: Lg_gap_mean, Lg_top5, cd_mid, tisp_mean — 로직의 주 관리 지표(평균 게이트 길이, 상부 Lg, 충전 여유)
- **B 약관측 (참조/하이브리드 필요, 별도 패널, '약관측' 배지)**: Lg_gap1/2/3, dLg_tb, Lg_spread, tisp_gap1–3(특히 최소값), swa, foot5
- 표마다 L0·L1 열을 두고, 방법별(ML / ML+refine / 고전 / oracle 고전) 3·RMSE와 함께 **범위 prior CRB**(기준선)를 나란히 표시한다.
  ML 오차가 prior CRB보다 작으면 '학습 분포 정보의 기여'라고 주석을 단다.

**`gaa_geometry.py` 적용 내용 (SPEC G6 승인)** — 아래 초안에서 KEY_METRICS를 A1 전체(t_gap2, h_tr, cd_side 포함)로 넓혔고, 푸팅 판정(`FOOT_DETECT_NM = 0.75`, `foot_class`, `foot_detection`)을 추가했다. 기존 이름·순서·PARAM·구조 함수는 그대로다. 신규 지표는 `METRIC_NAMES` 끝에만 붙였다. 초안:
```python
METRIC_NAMES += ("Lg_gap_mean", "tisp_mean", "dLg_tb")      # logic_metrics에서 계산 (Lg_gap1 − Lg_gap3 등)
CONTROL_LIMITS.update({"Lg_gap_mean": 1.0, "tisp_mean": 0.6, "dLg_tb": 1.4})
CONTROL_LIMITS_L1 = {**CONTROL_LIMITS, "Lg_spread": 1.4, "swa": 1.0, "foot5": 1.0}   # L0는 CONTROL_LIMITS 그대로 유지
KEY_METRICS = ("Lg_gap_mean", "Lg_top5", "cd_mid", "tisp_mean", "t_sh2", "W_sh2", "res_w", "t_spc")      # A1+A2
WEAK_METRICS = ("Lg_gap1", "Lg_gap2", "Lg_gap3", "dLg_tb", "Lg_spread", "tisp_gap2", "swa", "foot5")  # B
```
ML 전문가의 `REPORT_METRICS`(Lg_gap_mean, tisp_mean)는 정의가 같으므로, 단일 출처 원칙(G3)에 따라 나중에 위 정의로 옮긴다.
CRB와 평가 스크립트는 `G.KEY_METRICS`·`G.CONTROL_LIMITS`를 import하므로 새 세트가 자동으로 반영된다(L0로 판정). L1 열과 푸팅 판정은 OCD 전문가가 03/04에서 `G.LIMIT_SETS`·`G.foot_detection`으로 추가해야 한다. ML의 `EXTRA_LIMITS`는 이제 G와 중복이다(정의 동일, `METRICS_ALL`에 이름이 두 번 들어감 — 동작에는 문제가 없지만 ML 전문가가 정리할 것을 권장).

### 11.5 측정 구성 제안 (Jacobian만으로 CRB 재계산, DB 재생성 불필요)

1. **65° SE, φ = 90° (입사면 y-z, 게이트 라인 방향)의 N/C/S**: isp_tilt와 상관이 가장 큰 파라미터는 h_sf(+0.88)와
   isp_off(+0.80)이고, 흡수 경로는 h_sf·res_w다. 이들은 y 방향 구조(시트 스택 폭, STI 리세스, 잔류 코어 폭)다.
   현재 65° 입사면은 x-z뿐이다. φ = 90°에서 p 편광이 y 구조를 직접 보면 h_sf·res_w·w_tap이 따로 고정되어 tilt의
   상관 상대가 사라질 것으로 기대한다. x 거울 대칭이 유지되므로 대칭 가속이 부분적으로 가능할 수 있다(광학 전문가 확인).
   비용은 31해 × 1 입사조건 추가다.
2. **수직 입사 복소 반사의 위상 (arg r_xx, arg r_yy; 스펙트럼 간섭계 등가)**: 문헌에서 indent 감도를 높이고 상관을
   줄인 채널이다 [S3, S4]. 기존 RCWA 해의 복소 진폭에서 바로 얻으므로 **추가 RCWA 비용이 0**이다(기존 Jacobian
   계산 때 위상을 저장하기만 하면 된다). 위상 노이즈 모델은 정해진 값이 없으므로 σ_φ = 1, 3, 10 mrad로 스캔해
   CRB의 민감도를 보고하기를 권장한다.
- 후순위: φ = 45° Mueller 비대각 원소(대칭이 깨져 전체 계산이 필요하고 비용은 약 2.5배; 지하 리세스 MMSE 연구 [S7]).
  UV 190–250 nm 확장은 트렌치 상부(swa·foot)에는 도움이 되지만 하단 gap(tilt)에는 Si 흡수 때문에 효과가 작다.
  또 250 nm 아래의 SiGe 물성 데이터가 필요하다.
- 노이즈 0.5배·0.25배 CRB는 재계산 없이 스케일만 바꾸면 된다(상관 노이즈 성분은 별도로 고정해 보고).

### 11.6 출처 추가·갱신

- [S3] 수치 확인: D. Schmidt et al., IEEE Trans. Semicond. Manuf. (2022), arXiv 2201.04725. DOE indent 4.0–10.5 nm, 평균 indent OCD vs TEM R² = 0.945(ML 0.946), TEM indent 불확도 ≈ 0.5 nm, TEM 14장, 시트별 ML에서 중간·상단 시트 R² 저하. https://arxiv.org/abs/2201.04725
- [S6] NIST/ITRS 계측 자료: 얕은 Si 라인에서 산란계측의 SWA 감도가 낮다(2005 발표 자료). https://www.nist.gov/document/rice2005pdf
- [S7] M. Korde et al., JVST B (2020), MMSE 기반 산란계측으로 다층 나노와이어의 SiGe 선택 식각(지하 리세스)을 측정하고 TEM으로 확인. https://aminer.org/pub/5ea012a29fced0a24b9c2342
- 11.1절의 역산 잔차(0.49 nm), 11.2절의 TEM 측벽 불확도 환산, 'Lg의 10 %' 허용치는 이 보고서의 추정·관행값이다(원문 수치가 아님).
