# Co-Verify 레드팀 — DRAM 공정·소자·양산성 (ocd-dram-expert)

대상: `co-verify/review_dossier.md`, `co-verify/review_data.json`. 담당 범위는 차원 4(팹 양산성, 가정 A–D), 차원 6(대안 흐름), §5 Q1·Q2·Q3·Q5, 노드 표 일관성, 소자 감도다.
계산 스크립트(`.venv/bin/python`으로 실행):
- `co-verify/calc/dram_geometry_consistency.py`
- `co-verify/calc/dram_mat_spot.py`
- `co-verify/calc/dram_device_sensitivity.py`
- `co-verify/calc/dram_fab_budget.py`

출처 표기: computed = 위 스크립트로 계산, literature = 공개 자료, estimate = 추정.

## 판정

| 차원 | 판정 | 한 줄 |
|---|---|---|
| 4 팹 양산성 | **FLAWED** | 가정 A, B, D와 '30 µm 스폿 ±15 µm, 유출 0 %'는 기하·처리량·정보 이득 계산으로 성립하지 않는다. 가정 C는 가치가 낮은 변수를 출력으로 삼는다. 노드 표는 피치·산화·게이트 매립 계산에서 서로 모순된다. |
| 6 대안 | **QUESTIONABLE** | 핵심인 Window A OCD + 공정 제약 모델은 타당하다. 그러나 추가 장치들(Window B, SXR, 1D split prior)은 더 싼 표준 흐름보다 이득이 작다. |

## 주요 결함 (상세는 `dram.json`)

| id | 대상 | 판정·심각도 | 핵심 숫자 |
|---|---|---|---|
| DRAM-01 | ISSG Si 소모 | FLAWED·high | 1a: 2·0.44·5.8 = **5.1 nm**, 표 2.2 nm, 주장 3.8 nm. 세 값이 서로 모순된다. 소모비 0.442–0.456은 계산값이다. |
| DRAM-02 | WL/BL 피치 | FLAWED·high | Micron D1α 셀은 1672 nm²인데 표는 1176 nm²다. 1a WL 피치는 ≈38 nm로 추정되며 표의 28 nm는 **−27 %**다. 표대로면 산화 후 S/D Si가 **6.4 nm**만 남는다. |
| DRAM-03 | 게이트 매립 | FLAWED·high | 매립 공간 CD_bot − 1.12·t_ox = 5.7 / 5.2 / 4.8 nm(1a/1b/1c)다. TiN과 high-k를 넣으면 **−0.3 / −0.8 / −1.2 nm**다. |
| DRAM-04 | AR·R_top·W_Si 정의 | QUESTIONABLE·medium | AR이 dossier와 JSON에서 다르다(6.84→9.69 vs 9.0→13.3). R_top/(W/2) = 0.89/1.00/0.99라 1b/1c 핀 상부는 사실상 반원이다. W_Si 정의 차이가 0.89–1.28 nm다. |
| DRAM-05 | 가정 A, Window B | FLAWED·high | 처리량 10.8–42.3 WPH. 온도 Δn 0.002–0.018. 분산 감소는 **29 %**뿐인데 모니터 FF는 0.08–0.15 nm다. IPE 전제는 과장이다(155–800 nm SE로 게이트 유전막을 HVM에서 인라인 감시한 선례가 있다). |
| DRAM-06 | 3D 산화 미모델 | FLAWED·high | 정상부 소모 2.55 nm가 세정 +2.5 nm와 상쇄된다(1a 순 −0.05 nm). 면방위 2–10 % 차이로 ΔW_Si 0.07–0.51 nm가 생긴다. |
| DRAM-07 | 가정 B, 1D split | FLAWED·**fatal** | 1D 박스에는 새들이 없다. 중성종 투과비(슬롯/포켓)는 ≈2.4다. 식각률이 5 % 다르면 D_sti가 6.3–7.1 nm 차이 난다. TDO 편향의 50–98 %가 결과로 넘어가는데 보고 불확도는 줄어든다. DBO 비판과 이중 잣대다. |
| DRAM-08 | 매트 vs 스폿 | FLAWED·high | 매트 짧은 변은 14–39 µm인데 ≥60 µm가 필요하다. +15 µm 위치에서 유출 31–85 %, AOI 72°에서 footprint 97 µm다. |
| DRAM-09 | 가정 C | QUESTIONABLE·medium | t_dmg는 ISSG(측면당 1.85–2.55 nm)에서 소모된다. 자연산화막 0.3–1 nm가 W_Si를 0.26–0.88 nm 줄인다. 'N2 <0.1 nm' 기준은 대기 시간을 다루지 않는다. SOD Δn은 STI 모듈 변수이고 세정 리세스와 상관된다. |
| DRAM-10 | 가정 D, SXR | FLAWED·high | HVM 광원이 없다(HHG·싱크로트론 연구 단계). footprint 58–344 µm. O-K 0.02–2 WPH(Si-L은 2–75 WPH라 광자 예산만으로는 배제되지 않는다). CD-SAXS 기각은 과잉 일반화다: 열린 트렌치에서 대비는 0.90–0.95이고 상용 장비도 있다. |
| DRAM-11 | 빠진 변수 | FLAWED·high | WL 리세스 깊이(GIDL 1차 레버), WL–AA 오버레이(2–3 nm ≈ TMU의 7–10배), 마이크로트렌치·산화막 펜스, pad SiN 후퇴, AA LWR이 빠졌다. 기울기는 26.6°로 가정했지만 공개 자료로는 20–30°, ≈21°다. |
| DRAM-12 | 소자 감도 | FLAWED·medium | QC 기여는 −0.65~−9.4 mV/nm로 주장(−15~−35)보다 작고, FD 공핍 항은 +1~+40 mV/nm로 **부호가 반대**다(문헌: 좁을수록 Vth 낮음). R_top 전계 증가는 +8–20 %다. GIDL 위치는 핀이 아니라 WL 상부다. 데모 TCAD는 정확한 반대칭(GIDL 0.26×3.8 = 0.988)이라 대리모델 산물이다. |
| DRAM-13 | Step 7 FF | QUESTIONABLE·medium | 손잡이 하나(에치백)로 L_eff와 L_ov를 동시에 안정화할 수 없다. 리세스 깊이를 고정 목표로 둬야 한다. |
| DRAM-14 | TMU·WPH 투영 | QUESTIONABLE·high | 우리 DRAM 연구에서 h_fin CRB 3σ는 0.33 nm였지만 실제 ML은 3.88 nm(11.8×), 고전 모델 총 3σ는 4.3 nm였다. RCWA 절대 편향은 94–125σ였다. 자기 측정 구성의 처리량은 ~19.6 WPH로 출구 기준 '≥30 WPH'와 맞지 않는다. |

## §5 질문 답

- **Q1 (Window B)**: 현실적이지 않다. 단일 웨이퍼 세정과 FF를 쓰고 Window B는 빼는 편이 낫다.
  - 정보 이득은 분산 감소 29 %에 그친다.
  - DRAM ISSG→TiN이 진공 클러스터로 묶인다는 공개 근거가 없다. 진공 게이트 IMS는 GAA 로직용으로만 공개돼 있다.
  - 창 복굴절, 웨이퍼 온도(Δn이 SOD Δn과 같은 크기), 처리량이 모두 불리하다.
  - Q-time은 배차로 해결할 수 있는 문제다.
  - 대안: GOX 평면 SE × 3D 산화 인자 k(TEM 보정) → ΔW_Si 3σ 0.08–0.15 nm.
- **Q2 (1b 순수 광학 R2R 3σ<0.25 nm)**: 지금 제안된 형태로는 안 된다. 1D/2D 로딩 차이(D_sti 6–7 nm/5 %), TDO 편향 전달, 대기 시간에 따른 셸 변동(W_Si 0.18–0.35 nm)이 각각 사양 이상이다. 2D 셀 모사 타깃, 유효 셸 nuisance, Q-time 기록을 갖춘 고전 모델로 상대 드리프트를 관리하는 것까지는 가능성이 있다. 입증은 TEM 블라인드로 해야 한다.
- **Q3 (SXR HVM)**: 아니다. HVM 장비가 확인되지 않는다. 사입사 footprint 58–344 µm는 매트(14–39 µm)에 들어가지 못한다. O K-edge는 0.02–2 WPH다. R&D 기준 계측으로 강등해야 한다.
- **Q5 (숨은 효과)**: DRAM-06, 09, 11을 보라. 순위를 매기면 다음과 같다.
  1. WL 리세스 깊이와 WL–AA 오버레이 누락
  2. ISSG 정상부·면방위·깊이 의존 산화
  3. 자연산화막·CFx·t_dmg 셸 혼동(대기 시간)
  4. SOD Δn과 세정 리세스의 상관
  5. 마이크로트렌치·산화막 펜스, pad SiN 후퇴
  6. AA LWR(평균 OCD로는 보이지 않는다)
  7. 26.6° 가정(실제 설계 확인 필요)

## 노드별 권장 (차원 6)

| 노드 | 권장 흐름 | 비용·성숙도·처리량 |
|---|---|---|
| 1a | Window A 단일 측정 + GOX FF + 리세스 OCD + TEM(세부는 아래 목록) | 모두 HVM 성숙 기술. 계측 ≥30 WPH(추정). Window B·SXR 없음 |
| 1b | 1a에 IRSE, in-cell 오버레이·LWR, 오프라인 CD-SAXS, 어레이 테스트 키 VM을 더한다 | IRSE는 3D NAND HVM 선례가 있으나 DRAM 새들 적용은 미검증이고 스폿이 커서 더미 타깃 전용이다. CD-SAXS는 상용이지만 처리량이 낮아 PM 검증·기준용이다 |
| 1c | 1b에 전기적 VM 폐루프와 오프라인 3D 기준을 더한다. SXR은 R&D로만 둔다. 노드 표(WL 피치 ≈31–32 nm 추정)부터 다시 세운다 | 절대 TMU 0.15 nm는 어느 경로로도 입증되지 않았다. 사양을 '정밀도 + 주기적 편향 보정'으로 다시 정의해야 한다 |

1a 권장 흐름 세부:
- **측정 구성**: 2D 6F² 더미 타깃(≥60×100 µm)에서 MMSE 2방위×1AOI + SR로 측정한다. 모델은 고전 파라미터 모델(둥근 핀, STI 포켓, 유효 셸)을 쓴다.
- **ΔW_Si FF**: GOX 평면 SE로 잰 두께에서 ΔW_Si = 0.88·k·t_ox를 계산한다. k는 PM 후 TEM으로 보정한다.
- **리세스 깊이**: post-WL-recess OCD로 직접 잰다.
- **기준 계측**: TEM ≥20셀을 주간 또는 PM 후에 한다.

1b 추가 계측 세부:
- IRSE(Si–O 포논으로 STI 산화막 부피, 곧 H_fin을 Si 폭과 분리)
- in-cell 오버레이(HV-SEM)와 AA LWR(e-beam)
- Window A 시점의 오프라인 CD-SAXS
- 어레이 테스트 키 VM

## 한계 (우리 반론의 과장 방지)
- **추정값**: 처리량, IPE 선량, Clausing 투과비, 자연산화막 두께, SXR 광속, OPO는 모두 추정이다. 실제 장비·공정 값으로 갱신해야 한다.
- **피치 외삽**: 1a 피치 ≈38 nm는 Micron 셀 면적에 BL/WL 1.15를 가정해 얻은 값이다. 1b/1c는 축소율로 외삽했다.
- **재확인할 가능성**: TiN이 배치 ALD인지, 셀 게이트에 high-k가 쓰이는지는 확인하지 못했다. ISSG의 면방위 비는 특허의 정성 주장만 확인했다.
- **사용 불가 수치**: IBM 2010 인라인 UV SE는 검색 요약으로만 확인했다.
- **우리 연구의 한계**: 우리 DRAM 연구는 대칭 근사 합성 데이터라 26.6° MMSE 성능을 직접 반박하지 못한다. CRB와 실제 추정 사이의 간극만 근거로 쓴다.

## 출처
- TechInsights, Micron D1α(셀 1672 nm², D/R 14.4, 축소율 0.9–0.92 전망): https://www.techinsights.com/blog/memory/micron-1a-dram-technology
- TechInsights, Samsung 18nm WL 48/BL 54 nm: https://www.techinsights.com/ko/node/16542
- SK hynix 21nm 2세대 WL 55/BL 63 nm: https://techinsights.com/about-techinsights/overview/blog/sk-hynix-21-nm-dram-cell-technology-comparison-of-1st-and-2nd-generation/
- DRAMScope(ISCA 2024) 서브어레이 576–832행, 매트 폭 512/1024: https://arxiv.org/abs/2405.02499
- Sun et al., Micromachines 13, 1476 (2022) BCAT TCAD(t_ox 5 nm, 좁은 W_fin → Vth 감소): https://pmc.ncbi.nlm.nih.gov/articles/PMC9505224
- Electronics 14(3) 499 (2025) 핀 높이 ↔ RHE·Ion·Vth: https://www.mdpi.com/2079-9292/14/3/499
- T. Oh, 새들 핀 Si/산화막 선택비 0.8–1.5: https://semiengineering.com/improving-dram-device-performance-through-saddle-fin-process-optimization
- Applied 게이트 산화 IMS(ALD+열+플라스마+계측 단일 진공 시스템, GAA): https://investor.appliedmaterials.com/news-releases/news-release-details/applied-materials-technologies-enable-2d-scaling-euv-and-3d-gate
- Applied on-board metrology 특허 US 10,886,155: https://patents.google.com/patent/US10886155
- ISSG 방위 독립 산화 특허 US 6,358,867: https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6358867
- ISSG vs 퍼니스 트렌치 모서리 두께: https://sst.semiconductor-digest.com/issue/?id=17576
- KLA Axion T2000(CD-SAXS, 메모리): https://ir.kla.com/news-events/press-releases/detail/447/kla-launches-revolutionary-x-ray-metrology-system
- HHG EUV diffractometry(콜로라도): https://strobe.colorado.edu/wp-content/uploads/Lab-based-multi-wavelength-EUV-diffractometry-for-critical-dimensions.pdf
- EUVISION(HHG XUV 산란계측 과제): https://cordis.europa.eu/project/id/101335278
- PTB EUV 산란계측/GISAXS footprint: https://ar5iv.labs.arxiv.org/html/2103.03334
- Onto/Micron 중적외선 IRCD(SPIE 2021): https://journals.spiedigitallibrary.org/conference-proceedings-of-spie/11611/116111O/Ellipsometric-critical-dimension-metrology-employing-mid-infrared-wavelengths-for-high/10.1117/12.2583786.full
- Rexchip, recess gate 3D SCD: https://issuu.com/kla-tencor/docs/83241z
- 6F² AA 기울기 20–30°: US 10,361,358 https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10361358
- WL 리세스 ↔ 리프레시/저항: US 8,309,448. 게이트 상면 ↔ GIDL: US 10,790,287
- Morita et al., JAP 68, 1272 (1990) 자연산화막 성장 조건(O2+H2O)
- 우리 프로젝트:
  - `results/dram/summary.json` (h_fin 3σ 3.88 nm)
  - `reports/dram_metrology_expert.md` §6.2 (CRB 0.33, 고전 총 4.3 nm)
  - `SPEC.md` D3 (절대 편향 94–125σ)
