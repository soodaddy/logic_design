# Co-Verify 수치 검증 보고 (ocd-physics-verifier, 2026-12-19)

대상: `co-verify/review_dossier.md`, `co-verify/review_data.json`. 두 문서는 수정하지 않았고 보고만 한다.

재현 명령:
```
.venv/bin/python co-verify/calc/verifier_numbers.py    # 전수 검사 → findings/verifier_table.json
.venv/bin/python co-verify/calc/verifier_findings.py   # 위 계산을 import → findings/verifier.json
```
광학상수는 공개 refractiveindex.info 데이터에서 표본을 뽑아 스크립트에 넣었다(c-Si Franta 2017, W Weaver 1975, TiN Pflüger 1991). 저장소의 `ocdvox.materials`(Green 2008, ALD TiN, Rakic W)로 교차 확인했다.

## 집계
검사 233개: **PASS 150 / WARN 38 / FAIL 34 / N/A 11**. N/A는 문서만으로 재현할 수 없는 항목이며 결함으로 세지 않았다.

| 구역 | PASS | WARN | FAIL | N/A |
|---|---|---|---|---|
| A 광자 에너지↔파장 | 16 | 1 | 0 | 1 |
| B 노드 표·dossier↔JSON | 75 | 5 | 2 | 0 |
| C ΔW_Si 일관성 | 3 | 1 | 9 | 0 |
| D X선 전자밀도 대비 | 2 | 5 | 0 | 1 |
| E 침투깊이·금속 투과·ε_Si | 6 | 2 | 13 | 0 |
| F DOF·EMT | 5 | 3 | 0 | 1 |
| G 데모 사례 | 22 | 8 | 4 | 1 |
| H 트랙 투영·통과 기준 | 13 | 5 | 5 | 1 |
| I 예산·OOD·표기 | 8 | 8 | 1 | 6 |

맞는 것: 에너지 환산 16개(4.25 eV↔291.7 nm, 320 nm↔3.875 eV, 밴드 경계, Si L 12.4 nm↔100 eV, O K 2.3 nm↔539 eV, 문헌 543.1 eV와 0.7% 차이), 노드 표 항등식 전부(pitch 2·3×DR, AR_fin, D_sti = D_act + H_fin, D_sti/W_bot, 6F² = 6·DR²), arctan(1/2) = 26.565°, pitch/λ 314·1.77, ρ_e 0.70/0.66, 데모의 오차 산술 6개, PGE·GIDL 기울기.

## 결함 (FAIL/WARN, 심각도순)
| id | 심각도 | 판정 | 요지 (문서 값 → 재계산 값) |
|---|---|---|---|
| VER-01 | high | FLAWED | Step 5 기준 3σ_CRLB ≤ 0.7·TMU를 적용하면 PASS 판정 5개가 탈락한다. Track A 1a W 0.80·H 0.77, B 1b W 0.75, B 1c W 0.80·H 0.74. 데모도 W 0.24>0.21, H 0.44>0.42, R_top 0.36>0.35. √χ²_red를 반영하면 W 3σ = 0.305로 사양 0.30도 넘는다 |
| VER-02 | medium | FLAWED | ΔW_Si −3.8이 다른 출처와 맞지 않는다. 노드 표 arch−W는 2.2/2.0/2.0, 2·0.44·t_ox는 5.10/4.40/3.70(1a/1b/1c). 범위 [−5.2, −3.6]은 24σ에 해당한다. W_Si+3.8 = 14.6/12.8/11.3으로 arch 폭 13.0/11.0/9.5보다 넓다 |
| VER-03 | medium | QUESTIONABLE | 금속 왕복 투과 "<0.01%"는 문서 δ의 최악 조건에서 W 0.127%, TiN 1.83%다. 문헌 n,k로는 δ_I가 W 4.7–23.4, TiN 7.9–30.5 nm이고, d=40 nm 최대 투과는 W 3.3%, TiN 7.2%(계면 보정 후 0.62%, 4.7%) |
| VER-04 | medium | QUESTIONABLE | 1% 게이트 4개를 OR로 묶으면 3.94%로 기준 <1%를 넘는다. 게이트당 0.251%가 필요하다. 9개 사이트 웨이퍼 단위로는 30.4% |
| VER-06 | medium | QUESTIONABLE | χ²_red 1.62는 자유도 200에서 p = 6.6e-8이다. R²와 함께 보면 Var/σ² = 1246. rms 0.10은 6개 RMS 0.094로 재현되지 않는다. seed가 1개뿐이다 |
| VER-07 | medium | QUESTIONABLE | Track B TMU가 0.18→0.12로 좋아지는데 P/λ는 2.26→1.77, 최대 차수는 2→1로 줄어든다. r은 0.52로 고정, H≈2W 규칙이 보인다. 기준은 r(H, D_act)인데 보고된 것은 r(H, W) |
| VER-08 | medium | QUESTIONABLE | (Δρ)² 비는 1/200이 아니라 1/340이다(SOD 2.0/2.1이면 1/51, 1/106). Window A(open trench)의 핀 측벽은 Si/air라서 Si/SiO2 전제가 맞지 않는다 |
| VER-09 | medium | QUESTIONABLE | EMT 임계 λ는 400/357/314 nm, P/λ 변화는 1.27배뿐이라 노드 간 '벽'이 아니다. 핀 단면은 1c에서 1a의 0.54배 |
| VER-10 | medium | QUESTIONABLE | TTTM 0.25가 W TMU의 1.25배(1b), 1.67배(1c)다. 1c에서 편향 한계 0.15 = TMU, 기준 RMS 0.15 → TUR 1:1. σ 수준 미명시 |
| VER-05 | low | QUESTIONABLE | AR_trench 6.5→9.7(본문)과 JSON 9.0→13.3이 다르다. 9.7은 W_top 기준 값이고 6.5는 재현되지 않는다 |
| VER-11 | low | QUESTIONABLE | Si VUV δ 5.9–6.5(문서 4.0–5.5), DUV 4.3–32(문서 15), TiN VUV 7.9–9.1(문서 12–14). Re ε_Si<0 구간은 ≤150–295 nm. ε(260) = −13+14i(문서 −20+24i는 275 nm 값) |
| VER-12 | low | QUESTIONABLE | 1c에서 12.4 nm 기준 P/λ = 1.77이라 ±2차가 동시에 전파할 수 없다(JSON 'm=±1, ±2' 오류) |
| VER-13 | low | QUESTIONABLE | 4.25 eV는 가전자대 장벽이다. 전도대 전자 장벽은 ~3.15 eV(394 nm)로 Window B 상한 3.875 eV보다 낮다(확인 필요) |
| VER-14 | low | QUESTIONABLE | 데모 R_top 4.20 vs 노드 표 4.8. R_top/(W/2) = 1.00(1b), 0.99(1c)로 두 파라미터가 퇴화한다 |
| VER-15 | low | QUESTIONABLE | 데모 출력 6개가 정확히 반대칭(선형)인데 CRLB는 0.44/0.44/0.47로 일관되지 않는다 |
| VER-16 | low | QUESTIONABLE | 6,600×는 1e5/15이고, 문서 범위 10–25로는 4,000–10,000×다. ∂M/∂W = 0은 이진 복셀에서만 성립한다 |
| VER-17 | low | QUESTIONABLE | 'M13–M24'에 M21·M22가 포함된다. δ_p 정의가 없다. 2x 노드 tmu 누락. SXR '범위' 표기 |

## 한계
- 공진 SXR의 Si/SiO2 대비 증폭("~100×+")은 CXRO f1·f2가 필요해 재계산하지 않았다(N/A).
- 금속 투과는 벌크 흡수 × 계면 (1−R)²까지만 계산했다. 실제 매립 스택에서의 ∂M/∂H_fin은 RCWA로 확인해야 한다. 결론("post-metal 불가") 자체를 반박한 것은 아니다.
- IPE 전도대 장벽 논점(VER-13)은 문헌값 기반이고, 실제 위험은 전도대 전자 밀도와 광량에 달려 있다. confidence medium.
