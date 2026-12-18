"""Co-Verify: build co-verify/findings/verifier.json (protocol schema) from verifier_numbers.py.

All numbers below are taken from the computations in verifier_numbers.py (imported, which also rewrites
co-verify/findings/verifier_table.json).  Run:  .venv/bin/python co-verify/calc/verifier_findings.py
"""
from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import verifier_numbers as V  # noqa: E402  (runs all checks, writes verifier_table.json)

S = V.SCRIPT
T = "co-verify/findings/verifier_table.json"
R = {r["id"]: r for r in V.ROWS}
N = V.NODE
tp = V.tp
ta, tb = tp["track_A_pure_optical_mmse_sr"], tp["track_B_with_resonant_sxr_12p4nm"]
P6 = V.P6
cnt = {s: sum(1 for r in V.ROWS if r["status"] == s) for s in ("PASS", "WARN", "FAIL", "N/A")}


def qn(label, claimed, ours, source="computed", ref=S):
    return dict(label=label, claimed=str(claimed), ours=str(ours), source=source, ref=ref)


infl = math.sqrt(V.ex["chi2_red"])
wpre = {t: N[t]["si_saddle_fin_width_wSi_nm"] + 3.8 for t in ("1a", "1b", "1c")}
oxc = {t: 2 * 0.44 * N[t]["gate_ox_physical_nm"] for t in ("1a", "1b", "1c")}
arch = {t: N[t]["active_arch_width_nm"] - N[t]["si_saddle_fin_width_wSi_nm"] for t in ("1a", "1b", "1c")}
rho = lambda d: V.rho_e(d, V.Z_SIO2, V.M_SIO2)
con = lambda d: (V.rs - rho(d)) ** 2 / V.rs ** 2

F = []
F.append(dict(
    id="VER-01", dim=3, target="review_data.json track_performance_projections (A 1a, B 1b/1c) + worked_example demo_6d crlb_3sigma vs architecture step 5 exit_criteria",
    claim="Track A 1a 'PASS absolute TMU + R2R APC', Track B 1b/1c 'PASS absolute TMU'; Step 5 exit: 'Marginalized 3σ_CRLB ≤ 0.7 × TMU_spec'",
    verdict="FLAWED", severity="high",
    argument=(f"제안 자신의 Step 5 통과 기준(3σ_CRLB/TMU ≤ 0.7)을 PASS 판정 항목에 그대로 적용하면 5개가 탈락한다. "
              f"Track A 1a: W_Si 0.24/0.30 = 0.80, H_fin 0.46/0.60 = 0.767. Track B 1b W_Si 0.15/0.20 = 0.75, 1c W_Si 0.12/0.15 = 0.80, 1c H_fin 0.26/0.35 = 0.743. "
              f"데모의 1a 역산(seed 42)도 6개 중 3개가 기준을 넘는다: W_Si 0.24 > 0.21, H_fin 0.44 > 0.42, R_top 0.36 > 0.35. "
              f"같은 데모의 χ²_red가 1.62이므로, CRLB를 √1.62 = {infl:.3f}배로 늘리면 W_Si 3σ는 {0.24*infl:.3f} nm가 되어 0.7×TMU 기준은 물론 사양 0.30 nm 자체도 넘는다. "
              "따라서 '1a 순수 광학 GO' 판정은 제안의 기준으로도 근거가 없다."),
    quant=[qn("Track A 1a W_Si TMU/spec", "PASS", f"{0.24/0.30:.3f} > 0.7"),
           qn("Track A 1a H_fin TMU/spec", "PASS", f"{0.46/0.60:.3f} > 0.7"),
           qn("Track B 1b W_Si TMU/spec", "PASS", f"{0.15/0.20:.3f} > 0.7"),
           qn("Track B 1c W_Si / H_fin TMU/spec", "PASS", f"{0.12/0.15:.3f} / {0.26/0.35:.3f} > 0.7"),
           qn("demo 3σ_CRLB vs 0.7·spec (W_Si, H_fin, R_top)", "(implied pass)", "0.24>0.21, 0.44>0.42, 0.36>0.35"),
           qn("demo W_Si 3σ with sqrt(chi2_red) inflation", "0.24", f"{0.24*infl:.3f} (spec 0.30)")],
    fix="Track A 1a는 CONDITIONAL, Track B 1b/1c는 MARGINAL로 판정을 바꾸거나, 0.7 계수의 근거와 TMU의 σ 수준을 명시하고 기준을 다시 정한다. 판정에 쓰는 CRLB에는 χ²_red 보정(√χ²_red)을 적용한다.",
    better="CRLB(정밀도)를 TMU로 쓰지 말고, 노드별 TMU 예산(정밀도 ⊕ TTTM ⊕ 기준 대비 정확도 ⊕ 모델 편향)을 제곱합으로 산정한다. ≥200개 노이즈 seed와 형상 섭동에 대한 Monte-Carlo로 신뢰구간의 실제 포함률(coverage)을 확인한다.",
    nodes=["1a", "1b", "1c"], confidence="high"))

F.append(dict(
    id="VER-02", dim=4, target="review_data.json process_variation.issg_oxidation_si_consumption_delta_wSi_nm vs generation_scaling nodes (active_arch_width, W_Si, gate_ox_physical); dossier Step 1 Window B",
    claim="ISSG Si consumption ΔW_Si ≈ −3.8 ± 0.2 nm (3σ), range [−5.2, −3.6]",
    verdict="FLAWED", severity="medium",
    argument=(f"Window B 차분의 핵심 사전정보인 ΔW_Si 값이 문서 내부의 세 출처와 서로 맞지 않는다. "
              f"① 노드 표 active_arch_width − W_Si = {arch['1a']:.1f}/{arch['1b']:.1f}/{arch['1c']:.1f} nm(1a/1b/1c). "
              f"② 산화 소모 2×0.44×t_ox(gate_ox_physical 기준) = {oxc['1a']:.2f}/{oxc['1b']:.2f}/{oxc['1c']:.2f} nm로, 1c에서만 3.8과 맞는다. "
              f"③ JSON 범위 [−5.2, −3.6]의 폭은 σ = 0.2/3 nm의 24배이고, 평균 −3.8은 범위의 한쪽 끝에서 0.2 nm 떨어져 있다. 이 범위는 노드 간 차이로 보인다(2×0.44×[5.9, 4.1]). "
              f"1a에서 ①과 ②의 차이는 {oxc['1a']-arch['1a']:.1f} nm로 W_Si TMU 0.30의 {(oxc['1a']-arch['1a'])/0.30:.1f}배다. "
              f"게다가 W_Si + 3.8 = {wpre['1a']:.1f}/{wpre['1b']:.1f}/{wpre['1c']:.1f} nm로, 산화 전 핀 폭이 active arch 폭({N['1a']['active_arch_width_nm']}/{N['1b']['active_arch_width_nm']}/{N['1c']['active_arch_width_nm']})과 DR보다 넓다는 기하학적 모순이 생긴다. "
              "§2 #3의 'bare 4–5 nm ISSG'도 1a의 gate_ox 5.8 nm와 맞지 않는다."),
    quant=[qn("ΔW_Si (node table arch−W_Si) 1a/1b/1c", "-3.8", f"{arch['1a']:.1f}/{arch['1b']:.1f}/{arch['1c']:.1f}"),
           qn("ΔW_Si (2×0.44×t_ox) 1a/1b/1c", "-3.8", f"{oxc['1a']:.2f}/{oxc['1b']:.2f}/{oxc['1c']:.2f}"),
           qn("range width / σ", "[-5.2,-3.6], 3σ 0.2", "24σ"),
           qn("implied pre-GOX width vs active arch 1a/1b/1c", "-", f"{wpre['1a']:.1f}>13.0, {wpre['1b']:.1f}>11.0, {wpre['1c']:.1f}>9.5"),
           qn("Si consumed per unit oxide", "-", "0.44–0.46", "literature", "Deal & Grove, J. Appl. Phys. 36, 3770 (1965) (molar volume ratio)")],
    fix="노드별 ΔW_Si를 t_ox(ISSG 단독 두께)와 소모비 0.44–0.46으로 다시 계산한다. active_arch_width가 산화 전 폭인지 후 폭인지, W_Si와 R_top이 어느 단계의 값인지 정의한다. 사전분포 σ는 출처 간 불일치(최대 2.9 nm)를 덮을 만큼 넓히거나 측정으로 고정한다.",
    better="블랭킷 ISSG 모니터 웨이퍼의 SE 두께(정밀도 ~0.02 nm)에 2×0.45를 곱해 ΔW_Si를 웨이퍼마다 feed-forward하면 Window B 없이도 ΔW_Si 불확도를 ~0.02–0.05 nm로 줄일 수 있다(추정). TEM 몇 장으로 소모비만 노드별로 보정한다.",
    nodes=["1a", "1b", "1c"], confidence="high"))

w = R["M-04-W"]; t_ = R["M-04-TiN"]
F.append(dict(
    id="VER-03", dim=1, target="dossier §2 #1, review_data.json red_team_audit C1, bands[VUV] skin depths",
    claim="δ_p(W) ≈ 6–12 nm, δ_p(TiN) ≈ 12–20 nm (150–1000 nm); 40–80 nm 금속을 지나는 왕복 투과 < 0.01%",
    verdict="QUESTIONABLE", severity="medium",
    argument=(f"문서 자신의 δ 범위로도 '<0.01%'는 최악 조건에서 성립하지 않는다. δ를 세기 깊이로 보면 T = exp(−2d/δ)이고 W(d=40, δ=12)는 {R['M-03-W-40-2']['ours']*100:.3f}%, TiN(d=40, δ=20)은 {R['M-03-TiN-40-2']['ours']*100:.2f}%다. "
              f"δ를 진폭 깊이로 봐도 TiN(d=40, δ=20)은 {R['M-03-TiN-40-4']['ours']*100:.3f}%다. "
              f"문헌 n,k로 계산한 세기 침투깊이 λ/4πk는 W(Weaver 1975)가 150–1000 nm에서 {V.wI[0]:.1f}–{V.wI[1]:.1f} nm, TiN(Pflüger)이 {V.tI[0]:.1f}–{V.tI[1]:.1f} nm로 문서 범위보다 넓다. "
              f"그 결과 d=40 nm 최대 왕복 투과는 W {w['ours']*100:.2f}%(~900–1000 nm), TiN {t_['ours']*100:.2f}%(400 nm)다. 공기/금속 계면 (1−R)²를 곱해도 W {R['M-04b-W']['ours']*100:.2f}%, TiN {R['M-04b-TiN']['ours']*100:.2f}%로 0.01%보다 수십~수백 배 크다. "
              "'post-metal OCD로 매립 핀을 볼 수 없다'는 결론 자체는 다른 이유(금속 상면 반사 지배, 실제 스택 기하)로 맞을 수 있다. 다만 제시된 정량 근거는 1–3 자릿수 틀렸다. 실제 감도 ∂M/∂H_fin은 RCWA로 확인해야 한다."),
    quant=[qn("W δ_I 150–1000 nm", "6–12 nm", f"{V.wI[0]:.1f}–{V.wI[1]:.1f} nm", "literature", "Weaver, Olson, Lynch PRB 12, 1293 (1975)"),
           qn("TiN δ_I 150–1000 nm", "12–20 nm", f"{V.tI[0]:.1f}–{V.tI[1]:.1f} nm", "literature", "Pflüger & Fink, Palik HOC II (1991)"),
           qn("round-trip T, doc worst case W 40 nm δ=12 (intensity)", "<0.01%", f"{R['M-03-W-40-2']['ours']*100:.3f}%"),
           qn("round-trip T, doc worst case TiN 40 nm δ=20 (intensity / amplitude)", "<0.01%", f"{R['M-03-TiN-40-2']['ours']*100:.2f}% / {R['M-03-TiN-40-4']['ours']*100:.3f}%"),
           qn("max T with literature n,k, d=40 nm, ×(1−R)² (W / TiN)", "<0.01%", f"{R['M-04b-W']['ours']*100:.2f}% / {R['M-04b-TiN']['ours']*100:.2f}%")],
    fix="δ_p가 진폭 깊이(λ/2πk)인지 세기 깊이(λ/4πk)인지 정의한다. 파장별 투과와 Jacobian을 실제 스택(TiN 라이너 수 nm + W 충전, 리세스 높이)으로 계산해 '노이즈 이하 감도'를 숫자로 보인다.",
    better="이 저장소의 W(Rakic)·TiN(ALD) 모델과 RCWA로 금속 충전 후 |∂M/∂H_fin|/σ_noise를 직접 계산한다(수 분). 결론이 같더라도 정확한 근거로 기각한다.",
    nodes=["1a", "1b", "1c"], confidence="medium"))

F.append(dict(
    id="VER-04", dim=5, target="review_data.json architecture step 6 exit_criteria; dossier Step 6",
    claim="4-gate composite OOD interlock: 'any 1 of 4 gates' triggers; false alarm < 1%",
    verdict="QUESTIONABLE", severity="medium",
    argument=(f"게이트 4개가 각자 1% 오경보로 OR 결합되면 합집합 오경보는 1−0.99⁴ = {V.u4*100:.2f}%로 기준 1%의 약 4배다(독립 가정, 상관이 있으면 이보다 작고 상한은 4%). "
              f"합집합을 1% 이하로 맞추려면 게이트마다 {(1-0.99**0.25)*100:.3f}% 이하여야 하고(Šidák), 그만큼 검출력(≥95% 요구)이 떨어진다. "
              f"게이트 ②를 4개 파라미터에 대해 각각 '>3σ' 양측 검정으로 적용하면 그 게이트 하나만으로 {R['O-02']['ours']*100:.2f}%가 된다. "
              f"판정 단위(사이트/웨이퍼/로트)도 정의되어 있지 않다. 사이트 단위 3.94%를 9개 in-die 사이트에 OR로 적용하면 웨이퍼 단위 오경보는 {R['O-03']['ours']*100:.1f}%가 되어 APC가 사실상 상시 hold된다."),
    quant=[qn("union false alarm, 4×1%", "<1%", f"{V.u4*100:.2f}%"),
           qn("per-gate rate needed for 1% union", "1%", f"{(1-0.99**0.25)*100:.3f}%"),
           qn("gate ② 4 params × two-sided 3σ", "-", f"{R['O-02']['ours']*100:.2f}%"),
           qn("per-wafer false hold, 9 sites", "-", f"{R['O-03']['ours']*100:.1f}%")],
    fix="오경보 예산을 게이트별로 배분(Šidák/Bonferroni)하고 판정 단위를 명시한다. 그 운용점에서 검출률 ≥95%를 shadow-run 데이터로 다시 확인한다.",
    better="네 게이트 점수를 하나의 결합 통계량으로 만들고(예: 보정된 p-value의 Fisher 결합, 또는 학습된 결합 점수), 그 null 분포를 정상 로트에서 경험적으로 보정한 뒤 ROC로 운용점을 정한다.",
    nodes=["1a", "1b", "1c"], confidence="high"))

F.append(dict(
    id="VER-05", dim=4, target="dossier §1 'AR_trench = D_sti / W_WL ≈ 6.5 → 9.7' vs review_data.json trench_aspect_ratio_dSti_over_wBot",
    claim="total trench AR ≈ 6.5 → 9.7",
    verdict="QUESTIONABLE", severity="low",
    argument=(f"JSON 노드 표의 D_sti/W_bot은 9.0(2x) → 13.3(1c)이고 자체 재계산(9.00, 13.26)과 일치한다. 그러나 dossier 본문의 6.5 → 9.7은 이 값보다 27–28% 작다. "
              f"9.7은 D_sti/W_top(1c) = {V.w_top[-1]:.2f}과 같다. 6.5는 어떤 정의로도 재현되지 않는다(2x D_sti/W_top = 6.84). "
              "ARDE/마이크로로딩 논증(Assumption B)은 종횡비에 비선형으로 의존하므로 두 정의를 섞으면 위험 평가가 달라진다."),
    quant=[qn("AR_trench 2x", "6.5", "9.00 (D_sti/W_bot), 6.84 (D_sti/W_top)"),
           qn("AR_trench 1c", "9.7", "13.26 (D_sti/W_bot), 9.69 (D_sti/W_top)")],
    fix="AR 정의를 하나로 정하고(W_bot 또는 W_top) 본문과 JSON을 맞춘다.",
    better="", nodes=["1a", "1b", "1c"], confidence="high"))

F.append(dict(
    id="VER-06", dim=3, target="review_data.json worked_example_cases_1a.demo_6d_map_inversion_sample_seed42 (spectrum_R2, chi2_red, rms_3d_geom_error_nm)",
    claim="R² 0.9987, χ²_red 1.62, rms_3d_geom_error 0.10 nm — 6D MAP 역산 성공 예시",
    verdict="QUESTIONABLE", severity="medium",
    argument=(f"χ²_red = 1.62는 모델과 노이즈 모델이 맞다는 가정 아래에서 일어나기 어렵다. 자유도 50에서 p = {V.chi2_dist.sf(1.62*50,50):.1e}, 200에서 {V.chi2_dist.sf(1.62*200,200):.1e}, 1000에서 {V.chi2_dist.sf(1.62*1000,1000):.1e}다. "
              f"R²는 이를 가리지 못한다. χ²_red/(1−R²) = {V.snr:.0f}, 즉 신호 표준편차가 노이즈의 {math.sqrt(V.snr):.0f}배라서 R²가 0.999에 가까운 것은 당연하다. "
              "우리 컨택홀 폐루프에서도 ml_refined는 R² 중앙값 0.9996인데 χ² 중앙값은 34.85였다(results/closure.json). "
              f"rms 0.10은 6개 오차의 RMS({V.rms6:.4f})로는 재현되지 않고, t_dmg를 뺀 5개 RMS({V.rms5:.4f})로만 재현된다. "
              f"정규화 오차 Σz² = {V.chi_e:.2f}(자유도 6, p≈0.75)는 CRLB와 맞아 보이지만 seed 하나(42)의 표본이라 보정(calibration)의 증거가 되지 못한다."),
    quant=[qn("chi2_red p-value (N_dof 50/200/1000)", "1.62 (accepted)", "3.6e-03 / 6.6e-08 / 3.8e-32"),
           qn("implied Var(M)/σ²", "R² 0.9987", f"{V.snr:.0f}"),
           qn("RMS of 6 / 5 parameter errors", "0.10", f"{V.rms6:.4f} / {V.rms5:.4f}"),
           qn("project precedent R² vs χ²", "-", "R² 0.9996 with χ² 34.85", "computed", "results/closure.json methods.ml_refined"),
           qn("noise realisations", "1 (seed 42)", "≥200 needed for coverage")],
    fix="R² 대신 χ²_red와 자유도, p-value를 보고한다. χ²_red > 1이면 CRLB를 √χ²_red만큼 늘린다. rms_3d_geom_error의 정의(파라미터 RMS인지 복셀/SDF 거리 RMS인지)를 명시한다.",
    better="≥200 seed와 ±1σ 형상 섭동을 몇 개 주고 오차/σ의 분포(평균 편향, 68/95% 포함률)를 보고한다. 데모 대리모델이 아니라 RCWA로 생성한 스펙트럼으로 폐루프를 닫는다.",
    nodes=["1a"], confidence="high"))

F.append(dict(
    id="VER-07", dim=3, target="review_data.json track_performance_projections; dossier Step 5 '|r| ~0.58–0.63 / ~0.52'; step 5 exit '|r_marg(H_fin, D_act)| < 0.75'",
    claim="Track B TMU 1a→1c 감소, corr_r 0.52 고정; |r(H_fin,W_Si)| 0.94 → 0.58–0.63(광학)",
    verdict="QUESTIONABLE", severity="medium",
    argument=("Track B의 W_Si TMU는 0.18 → 0.15 → 0.12로 33% 좋아진다. 같은 기간에 W_Si는 10.8 → 7.5 nm로 31% 줄고, 12.4 nm에서 P/λ는 2.26 → 1.77로 떨어져 수직입사 전파 차수가 |m|≤2에서 |m|≤1로 줄어든다. 개선 근거가 제시되지 않았다. "
              "corr_r은 세 노드 모두 0.52로, CRLB에서 나온 상관이라면 형상이 바뀔 때 함께 바뀌어야 한다. 두 트랙 모두 노드마다 H_fin TMU ≈ 2×W_Si TMU(1.92–2.17)여서 계산값이 아니라 비례 규칙으로 보인다. "
              "dossier의 '0.58–0.63'은 1a(0.61)만 포함하고 JSON의 1b 0.69, 1c 0.76은 범위 밖이다. "
              "통과 기준은 r(H_fin, D_act)에 걸려 있는데 보고된 값은 r(H_fin, W_Si)이라 기준 판정에 쓸 수 없다. 데모 CRLB가 Track A 1a(0.24/0.46 vs 0.24/0.44)와 사실상 같다는 점에서 '투영 TMU'는 CRLB(정밀도)로 보인다."),
    quant=[qn("Track B W_Si TMU 1a/1b/1c", "0.18/0.15/0.12", "P/λ 2.26/2.02/1.77, max|m| 2/2/1"),
           qn("Track B corr_r", "0.52/0.52/0.52", "constant (1 distinct value)"),
           qn("H/W TMU ratio (track A)", "-", "1.92/2.00/2.00"),
           qn("dossier |r| optical vs JSON A", "0.58–0.63", "0.61/0.69/0.76"),
           qn("fin cross-section W×H 1a/1b/1c [nm²]", "-", R["F-03"]["ours"])],
    fix="투영값을 FIM/Schur 계산으로 다시 만들고, 사용한 노이즈 모델·파장·차수·Σ_η를 표로 공개한다. 기준과 같은 파라미터 쌍의 상관을 보고한다.",
    better="노드마다 같은 계산기(이 저장소의 crb_configs처럼 구성별 CRB 표)로 Track A/B를 산출하면 추세가 계산값인지 바로 확인된다.",
    nodes=["1a", "1b", "1c"], confidence="medium"))

F.append(dict(
    id="VER-08", dim=1, target="dossier §2 #5; review_data.json bands[Hard X-ray].si_vs_sio2_contrast_note, red_team C6",
    claim="Si(0.70 e/Å³) vs SiO2(0.66) → Si/air 대비 ~1/200 대비 → CD-SAXS는 W_Si에 부적합",
    verdict="QUESTIONABLE", severity="medium",
    argument=(f"전자밀도 자체는 맞다(Si 2.33 g/cm³ → {V.rs:.4f}, SiO2 2.20 → {V.ro:.4f} e/Å³). 그러나 (Δρ)² 비는 1/{1/V.ratio:.0f}이고, 문서의 반올림 값 0.70/0.66으로 계산해도 1/{1/V.ratio_rounded:.0f}이어서 '~1/200'과 다르다. "
              f"이 비율은 산화막 밀도에 매우 민감하다. STI SOD가 2.0/2.1 g/cm³이면 1/{1/con(2.0):.0f}, 1/{1/con(2.1):.0f}이고, 2.27 g/cm³(열산화막)이면 1/{1/con(2.27):.0f}로 30배 넘게 흔들린다. 제안 스스로 SOD Δn(z)를 숨은 층으로 넣었으므로 밀도 구배는 오히려 X선 신호원이다. "
              f"더 근본적으로, Window A는 문서 스스로 'Pre-GOX bare open trench, n = 1'이라고 정의했다. 이 단계에서 D_act~D_sti 구간(1a 기준 27 nm)의 saddle-fin 측벽은 SiO2가 아니라 공기와 맞닿아 있어 Si/air 대비를 가지며, 이는 Si/SiO2보다 {1/V.ratio:.0f}배 크다. "
              "따라서 'W_Si 대 STI SiO2'라는 기각 전제는 핀 구간에 적용되지 않는다. 다만 처리량, 신호 부피, 26.6° 격자 같은 다른 이유로 CD-SAXS가 여전히 부적합할 수 있다. 이는 확인이 필요하다."),
    quant=[qn("ρ_e Si / SiO2 [e/Å³]", "0.70 / 0.66", f"{V.rs:.4f} / {V.ro:.4f}"),
           qn("(Δρ)² Si/SiO2 ÷ Si/air", "~1/200", f"1/{1/V.ratio:.0f} (rounded inputs 1/{1/V.ratio_rounded:.0f})"),
           qn("same, SOD 2.0 / 2.1 / thermal 2.27 g/cm³", "~1/200", f"1/{1/con(2.0):.0f} / 1/{1/con(2.1):.0f} / 1/{1/con(2.27):.0f}"),
           qn("fin sidewall medium at Window A", "SiO2 (implied)", "air (n=1 open trench), 27 nm tall at 1a")],
    fix="대비 비율을 정확한 값과 산화막 밀도 범위로 다시 적고, 측정 시점(Window A, open trench)의 실제 매질로 CD-SAXS의 W_Si 감도(∂I_q/∂W_Si)를 계산한 뒤 기각 여부를 판단한다.",
    better="1b/1c에서 W_Si·H_fin 기준(reference) 계측으로 Window A 시점 CD-SAXS(오프라인, 샘플링)를 검토한다. 공진 SXR의 HVM 성숙도 위험을 피할 수 있다.",
    nodes=["1b", "1c"], confidence="medium"))

F.append(dict(
    id="VER-09", dim=1, target="dossier §2 #4 'quasi-static EMT (P/λ < 0.07) ... at 1b/1c'; track A 1c verdict 'FAIL absolute TMU (EMT physical wall)'",
    claim="1b/1c에서 준정적 EMT(P/λ<0.07)에 걸려 순수 광학 절대 TMU가 물리적 벽에 부딪힌다",
    verdict="QUESTIONABLE", severity="medium",
    argument=(f"P/λ<0.07이 되는 파장은 1a(P=28) {R['F-01-1a']['ours']:.0f} nm, 1b(P=25) {R['F-01-1b']['ours']:.0f} nm, 1c(P=22) {R['F-01-1c']['ours']:.0f} nm 이상이다. 150–1700 nm 대역 중 이 영역의 비율은 83.9/86.6/89.4%로 노드 간 차이가 작다. "
              "150 nm에서 P/λ는 0.187/0.167/0.147로 세 노드 모두 0차만 전파한다. 1a→1c의 P/λ 변화는 1.27배뿐이므로 EMT 영역 진입이 1a PASS와 1c FAIL을 가르는 질적 경계일 수 없다. "
              f"성능 저하는 신호 부피 감소로 설명하는 편이 정량적으로 맞다. 핀 단면 W×H는 291.6 → 216.0 → 157.5 nm²로 1c에서 1a의 54%가 된다."),
    quant=[qn("λ threshold for P/λ<0.07 (1a/1b/1c)", "EMT wall at 1b/1c", "400/357/314 nm"),
           qn("P/λ at 150 nm", "-", "0.187/0.167/0.147 (zero-order only)"),
           qn("fin cross-section ratio to 1a", "-", "1/0.741/0.540")],
    fix="'EMT 벽' 표현을 노드별 Jacobian·CRLB 계산 결과로 바꾼다(어떤 파장대의 감도가 몇 % 떨어지는지).",
    better="노드별 |∂M/∂W_Si|/σ를 RCWA로 계산해 그림 하나로 제시한다. 이 저장소의 sensitivity.json 생성 경로를 쓸 수 있다.",
    nodes=["1a", "1b", "1c"], confidence="medium"))

F.append(dict(
    id="VER-10", dim=4, target="architecture step 3/6/7 exit criteria (STEM RMS < 0.15, bias < 0.15, TTTM 3σ < 0.25) vs tmu_target_nm; dossier §5 Q2 'R2R 3σ < 0.25'",
    claim="TTTM 3σ<0.25 nm, model-to-reference bias <0.15 nm, ≥20-cell STEM RMS <0.15 nm로 1a–1c TMU 달성",
    verdict="QUESTIONABLE", severity="medium",
    argument=("TMU 예산이 노드 사양과 맞지 않는다. TTTM 3σ 0.25 nm만으로 1b W_Si TMU 0.20의 1.25배, 1c 0.15의 1.67배다. 1a에서도 0.83배를 차지해 나머지 몫은 √(0.30²−0.25²) = 0.166 nm뿐이다. "
              "허용 편향 0.15 nm는 1c W_Si TMU의 100%, 1b의 75%다. 기준 계측(3D STEM)의 RMS 0.15 nm는 1c TMU와 같아서 TUR 1:1이 되며, 보통 쓰는 3–4:1과 거리가 멀다. "
              "§5 Q2의 1b R2R 정밀도 목표 3σ<0.25 nm는 1b 사양 0.20보다 느슨하고, Track A 1b 투영 0.28은 그 목표마저 넘는다. TMU의 σ 수준(1σ/3σ)이 어디에도 명시되어 있지 않다."),
    quant=[qn("TTTM / W_Si TMU (1a/1b/1c)", "TTTM 3σ<0.25", "0.83/1.25/1.67"),
           qn("bias limit / W_Si TMU 1c", "<0.15", "1.00"),
           qn("reference RMS / TMU 1c (TUR)", "<0.15", "1.00 (1:1)", "estimate", "common practice TUR ≥ 3–4:1"),
           qn("1b R2R target vs projection", "3σ<0.25", "track A 0.28, spec 0.20")],
    fix="노드별 TMU 예산표(정밀도, TTTM, 편향, 기준 불확도의 제곱합)를 만들고 각 항목 한계를 사양에서 거꾸로 배분한다. TMU의 σ 정의를 명시한다.",
    better="1c에서 W_Si 절대 TMU 0.15 nm를 인증할 기준 계측이 없다면, 절대값 대신 R2R 상대 변화(드리프트)와 전기적 지표(WAT V_th 상관)로 관리 목표를 바꾸는 편이 현실적이다(추정).",
    nodes=["1a", "1b", "1c"], confidence="medium"))

F.append(dict(
    id="VER-11", dim=2, target="review_data.json bands[VUV].cSi/tin_skin_depth, bands[DUV].cSi_skin_depth & cSi_permittivity_note",
    claim="c-Si δ VUV 4.0–5.5, DUV 4.7–15 nm; TiN VUV 12–14 nm; Re(ε_Si)<0 in ~200–290 nm, ε≈−20+24i near 260 nm",
    verdict="QUESTIONABLE", severity="low",
    argument=(f"c-Si(Franta 2017) 세기 침투깊이 λ/4πk는 VUV 150–190 nm에서 {V.sv[0]:.2f}–{V.sv[1]:.2f} nm로 문서의 4.0–5.5보다 크다. "
              f"DUV에서는 {V.sd[0]:.1f}–{V.sd[1]:.1f} nm이고, 380 nm에서 E1 흡수가 끝나 15 nm의 두 배가 넘는다. "
              f"TiN(Pflüger) VUV는 {V.tv[0]:.1f}–{V.tv[1]:.1f} nm로 12–14와 맞지 않는다. 진폭 깊이로 보면 {2*V.tv[0]:.1f}–{2*V.tv[1]:.1f}여서 문서 값은 두 정의 사이에 있다. "
              f"Re(ε_Si)<0은 200–290 nm만이 아니라 VUV 150 nm부터 ~{V.x0:.0f} nm까지 이어지므로, 금속성 수렴 위험 구간에 VUV 전체가 들어간다. "
              f"260 nm의 ε는 {R['M-10']['ours']}(Green 2008: −13.6+14.4i)이고, −20+24i는 ~275 nm 값(−19.7+24.7i)이다. W VUV 5.5–6.5는 문헌({R['M-07']['ours']})과 맞는다."),
    quant=[qn("c-Si δ_I VUV", "4.0–5.5", f"{V.sv[0]:.2f}–{V.sv[1]:.2f}", "literature", "Franta et al., Appl. Surf. Sci. 421, 405 (2017)"),
           qn("c-Si δ_I DUV", "4.7–15", f"{V.sd[0]:.1f}–{V.sd[1]:.1f}", "literature", "Franta 2017 / Green 2008"),
           qn("TiN δ_I VUV", "12–14", f"{V.tv[0]:.1f}–{V.tv[1]:.1f}", "literature", "Pflüger & Fink 1991"),
           qn("Re(ε_Si)<0 region", "~200–290 nm", f"≤150 to ~{V.x0:.0f} nm", "literature", "Franta 2017"),
           qn("ε_Si(260 nm)", "−20+24i", R["M-10"]["ours"], "literature", "Franta 2017; repo ocdvox.materials (Green 2008)")],
    fix="침투깊이 정의와 데이터 출처를 명시하고 값을 고친다. FEM/DGTD 골든 벤치마크의 'Re(ε)<0' 파장 범위를 150–295 nm로 넓힌다.",
    better="", nodes=["1a", "1b", "1c"], confidence="high"))

F.append(dict(
    id="VER-12", dim=1, target="review_data.json bands[Resonant SXR].diffraction_regime vs dossier §2 #5",
    claim="JSON: 'Propagating m = ±1, ±2' (1c, 12.4 nm); dossier: 'propagating m = ±1'",
    verdict="QUESTIONABLE", severity="low",
    argument=("1c(P=22 nm, λ=12.4 nm)에서 P/λ = 1.774이므로 수직입사로는 |m|=1까지만 전파한다. 면내 경사 입사에서 m=+2와 m=−2가 동시에 전파하려면 P/λ≥2가 필요하다. 따라서 1c에서 '±2'는 한쪽 부호만 가능하다. "
              "1a(2.26)와 1b(2.02, sin θ_2 = 0.992로 경계)에서는 ±2가 가능하다. JSON과 dossier가 서로 다르고, JSON 쪽은 1c에서 틀렸다."),
    quant=[qn("P/λ 1a/1b/1c @12.4 nm", "-", "2.258/2.016/1.774"), qn("max |m| at normal incidence", "±1, ±2 (1c)", "2/2/1")],
    fix="노드와 입사각별로 전파 차수를 표로 정리한다.", better="", nodes=["1c"], confidence="high"))

F.append(dict(
    id="VER-13", dim=1, target="dossier §2 #3 & Step 1 Window B; review_data.json si_sio2_ipe_barrier_eV",
    claim="λ > 320 nm (E < 3.87 eV < 4.25 eV)이면 IPE 안전",
    verdict="QUESTIONABLE", severity="low",
    argument=("환산 자체는 맞다. 4.25 eV ↔ 291.7 nm, 320 nm ↔ 3.875 eV이고 여유는 0.375 eV다. 그러나 4.25 eV는 Si 가전자대 전자의 SiO2 전도대 장벽이다. "
              "Si 전도대 전자가 보는 장벽은 ~3.1–3.2 eV(388–400 nm)로, Window B의 상한 3.875 eV와 'safe'로 표시된 VIS 하단 380 nm(3.26 eV)가 이 장벽보다 높다. "
              "전도대 전자 밀도(n+ 영역, 측정광이 만든 광캐리어)와 광량이 작으면 실제 위험은 작을 수 있다. 수치 근거로서 '안전'은 과장이며 확인이 필요하다."),
    quant=[qn("Si CB → SiO2 CB barrier", "4.25 eV (VB) used", "~3.15 eV ↔ 393.6 nm", "literature", "R. Williams, Phys. Rev. 140, A569 (1965)"),
           qn("Window B max photon energy", "3.87 eV", "3.8745 eV (exceeds CB barrier by 0.72 eV)")],
    fix="IPE 안전 논증에 전도대 장벽(3.1–3.2 eV)과 광량(광자 플럭스 × 노출시간)을 함께 넣는다. 정말 안전 마진이 필요하면 λ ≥ 400 nm로 제한한다.",
    better="Window B split-lot의 TDDB/Q_ox 비교 계획(제안의 exit criterion)에 λ 차단 400 nm 조건을 추가해 한 번에 판정한다.",
    nodes=["1a", "1b", "1c"], confidence="medium"))

F.append(dict(
    id="VER-14", dim=3, target="dossier §1 R_top table vs review_data.json demo R_top true; node table R_top vs W_Si",
    claim="R_top 4.8 → 4.5 → 3.7 nm (1a/1b/1c); demo nominal 1a R_top 4.20",
    verdict="QUESTIONABLE", severity="low",
    argument=("데모가 '1a 공칭'이라고 쓴 R_top 참값 4.20 nm는 노드 표·dossier의 4.8 nm보다 12.5% 작다. "
              f"R_top/(W_Si/2)는 1b {R['N-1b-7']['ours']}, 1c {R['N-1c-7']['ours']}로 반원 꼭대기 한계(1.0)에 닿는다. 이 경우 R_top과 W_Si는 거의 같은 자유도가 되어 분리할 수 없다. "
              "R_top이 산화 전 폭(W_Si+3.8) 기준이라면 비율은 0.70/0.65지만, 문서에 정의가 없다. 노드 간 R_top은 3.0→3.8→4.5→4.8→4.5→3.7로 단조 추세도 없다."),
    quant=[qn("demo R_top vs node 1a", "4.20", "4.8 (−12.5 %)"),
           qn("R_top/(W_Si/2) 1a/1b/1c", "-", f"{R['N-1a-7']['ours']}/{R['N-1b-7']['ours']}/{R['N-1c-7']['ours']}")],
    fix="R_top이 어느 공정 단계의 값인지 정의하고 데모 참값을 노드 표와 맞춘다. 파라미터화에 R_top ≤ W/2 제약을 넣거나 R_top/(W/2) 비율로 재파라미터화한다.",
    better="", nodes=["1a", "1b", "1c"], confidence="high"))

F.append(dict(
    id="VER-15", dim=3, target="review_data.json worked_example_cases_1a.cases (A_shallow/B/C_deep)",
    claim="H_fin 18/27/36 nm 전파 예시 (ΔM13, fringe, ΔV_th, ΔI_on, PGE, CRLB)",
    verdict="QUESTIONABLE", severity="low",
    argument=("ΔM13, fringe shift, ΔV_th, ΔI_on, PGE, etcher 보정 6개 출력이 18/27/36 nm에서 정확히 반대칭이다(2차 차분 0). GIDL 배수도 로그 대칭이다(ln 0.26 + ln 3.8 = −0.012). 즉 데모는 ±9 nm 범위에서 선형(또는 지수선형) 대리모델이다. "
              "그런데 3σ CRLB는 0.44/0.44/0.47로, Jacobian이 일정한 선형 모델이라면 세 값이 같아야 하고 비선형이라면 18 nm에서도 달라야 한다. "
              f"D_sti는 D_act + H_fin과 0.01 nm 이내로 같아('6D'의 독립 자유도는 5개), CRLB에서 r(H_fin, D_act) = {V.rHA:.2f}가 유도된다. 이 값은 기준 0.75 이내라 문제가 없다. "
              "GIDL +16%/nm와 PGE 4.8 mV/nm는 dossier 범위(+10–25%/nm, 3–8 mV/nm)와 맞는다."),
    quant=[qn("max second difference of 6 outputs", "-", "0.0"), qn("CRLB 18/27/36", "0.44/0.44/0.47", "should be equal (linear) or all differ"),
           qn("implied r(H_fin,D_act)", "-", f"{V.rHA:.3f}")],
    fix="데모가 선형 대리모델임을 명시하거나, ±9 nm 범위의 비선형 응답을 RCWA로 보인다.", better="", nodes=["1a"], confidence="high"))

F.append(dict(
    id="VER-16", dim=3, target="dossier §2 #2; red_team C2 key_metric",
    claim="10⁵ voxel DOF vs 10–25 optical DOF → ~6,600× underdetermined; 1–1.5 nm voxel에서 0.1–0.4 nm 이동은 ∂M/∂W = 0",
    verdict="QUESTIONABLE", severity="low",
    argument=("6,600은 분모를 15로 둔 값이다(1e5/15 = 6,667). 문서에 적힌 10–25로는 4,000–10,000배이고, 이 분모는 명시되지 않았다. "
              "10⁵ 복셀 수는 1a 셀(1176 nm² × D_sti 142 nm)을 1.0/1.5 nm로 나눈 1.7e5/4.9e4 사이라 타당하다. "
              "'∂M/∂W = 0'은 이진(0/1) 점유 복셀에서만 성립한다. 부분 점유(분율) 복셀은 0.07–0.40 복셀 이동에도 기울기가 0이 아니다(이 저장소 voxel.py도 분율 복셀을 쓴다). "
              "직접 역산 DL을 기각하는 결론은 맞을 수 있지만, 근거로는 DOF 비율보다 Jacobian의 특이값 스펙트럼(유효 랭크)이 적절하다."),
    quant=[qn("1e5 / DOF", "~6,600×", "4,000–10,000× (denominator 15 → 6,667)"),
           qn("1a voxel count per cell (1.0/1.5 nm)", "1e5", "1.67e5 / 4.95e4")],
    fix="분모와 '유효 광학 DOF'의 정의(어느 특이값 임계)를 명시한다. 기울기 0 주장은 이진 복셀로 범위를 한정한다.",
    better="Jacobian SVD에서 σ_i/σ_noise > 1인 특이값 개수로 유효 DOF를 보고한다.", nodes=["1a", "1b", "1c"], confidence="high"))

F.append(dict(
    id="VER-17", dim=1, target="dossier §0/§2 #4 'M13–M24', 'skin depth δ_p'; review_data.json 2x node, SXR wavelength_nm_range, demo spec_1a",
    claim="표기·정의",
    verdict="QUESTIONABLE", severity="low",
    argument=("'M13–M24'를 행 우선 범위로 읽으면 M13, M14, M21, M22, M23, M24가 되어 대각 블록 원소 M21·M22가 들어간다. 비대각 블록은 {M13, M14, M23, M24}와 {M31, M32, M41, M42}로 적어야 한다. "
              "'δ_p'가 진폭(λ/2πk)인지 세기(λ/4πk) 깊이인지 정의가 없고, 2배 차이가 투과 한계에 그대로 들어간다(VER-03). "
              "dossier는 'full 2x→1c table'이 JSON에 있다고 했으나 2x 노드에는 tmu_target_nm이 없다. TMU의 σ 수준도 명시되지 않았다. "
              "SXR wavelength_nm_range [2.3, 12.4]는 연속 대역이 아니라 두 흡수단(O K ~539–543 eV, Si L 99–106 eV)이다. 데모의 D_sti/R_top/t_dmg 사양(0.90/0.50/0.45)은 다른 곳에 출처가 없다."),
    quant=[qn("M13..M24 row-major", "off-diagonal", "includes M21, M22"), qn("2x tmu_target", "full 2x→1c", "missing"),
           qn("δ convention factor", "unstated", "2×")],
    fix="표기를 바로잡고 정의를 추가한다.", better="", nodes=["1a", "1b", "1c"], confidence="high"))

out = dict(
    agent="ocd-physics-verifier",
    dimension_verdicts=[
        dict(dim=1, verdict="QUESTIONABLE", one_line="광자 에너지↔파장 환산 16개는 모두 맞다. 그러나 금속 투과(<0.01%), X선 대비(1/200), Si·TiN 침투깊이, EMT '벽' 같은 물리 근거 수치는 1.5배에서 3자릿수까지 틀렸다.",
             key_numbers=["T_rt(W,40nm,lit) 3.3 %", "(Δρ)² 1/340 (SOD 1/51–1/106)", "λ_EMT 400/357/314 nm", "Si CB barrier ~3.15 eV ↔ 394 nm"]),
        dict(dim=2, verdict="QUESTIONABLE", one_line="Re(ε_Si)<0 구간은 VUV 150 nm부터 ~295 nm까지라 벤치마크 범위가 좁다. 모델 오차 예산(3e-4⊕2e-4 = 노이즈의 0.72)과 슬라이스 수는 내부적으로 맞는다.",
             key_numbers=["Re ε<0: ≤150–295 nm", "ε(260)=−13+14i (doc −20+24i)", "model/noise 0.72"]),
        dict(dim=3, verdict="FLAWED", one_line="제안의 PASS 판정 5개와 데모 파라미터 3개가 자체 Step 5 기준(3σ_CRLB ≤ 0.7·TMU)을 어긴다. χ²_red 1.62를 seed 1개로 보고했고, Track B의 r은 0.52로 고정되어 있다.",
             key_numbers=["A 1a W 0.80, H 0.77", "B 1c W 0.80", "χ²_red 1.62 p=6.6e-8 (N=200)", "W_Si 3σ×√1.62 = 0.305"]),
        dict(dim=4, verdict="QUESTIONABLE", one_line="ΔW_Si 사전정보가 출처마다 2.0–5.1 nm로 엇갈린다. TTTM(0.25)과 기준 불확도(0.15)가 1b/1c TMU와 같거나 더 크다.",
             key_numbers=["ΔW_Si 2.2 vs 5.10 vs 3.8 (1a)", "TTTM/TMU 1.25 (1b), 1.67 (1c)", "TUR 1:1 at 1c"]),
        dict(dim=5, verdict="QUESTIONABLE", one_line="1% 게이트 4개를 OR로 묶으면 오경보는 3.94%다. 9개 사이트 웨이퍼 단위로는 30%여서 기준 <1%를 산술적으로 못 맞춘다.",
             key_numbers=["union 3.94 %", "per-gate needed 0.251 %", "per-wafer 30.4 %"]),
    ],
    findings=F,
    top_blind_spots=[
        dict(title="자체 통과 기준과 모순되는 GO 판정", why_fatal="1a 순수 광학 GO와 1b/1c SXR PASS가 제안 자신의 0.7·TMU 기준을 넘는다(0.75–0.80). 의사결정 근거가 수치로 뒷받침되지 않는다.", fix="기준이나 판정 중 하나를 고친다. 투영은 CRLB가 아니라 TMU 예산으로 낸다(VER-01, VER-07)."),
        dict(title="Window B 차분의 ΔW_Si 사전정보 불일치", why_fatal="1a에서 출처 간 2.9 nm 차이(TMU의 9.7배)가 σ 0.067 nm짜리 사전분포로 들어가면 W_Si에 편향이 그대로 주입된다.", fix="노드별 t_ox 기반으로 다시 계산하고 블랭킷 모니터로 feed-forward한다(VER-02)."),
        dict(title="1b/1c TMU 예산의 인증 불가능성", why_fatal="TTTM 3σ 0.25, 편향 0.15, 기준 RMS 0.15가 각각 1c W_Si TMU 0.15 이상이라, 측정 시스템이 사양을 만족하는지 증명할 수 없다.", fix="제곱합 예산표를 만들고 기준 계측의 TUR을 확보하거나, 관리 목표를 상대(R2R) 지표로 바꾼다(VER-10)."),
        dict(title="OOD 인터록 오경보 산술", why_fatal="OR 결합으로 3.94%(웨이퍼 단위 30%)가 되면 APC가 상시 hold되거나, 운영자가 임계를 풀어 검출력이 사라진다.", fix="오경보를 Šidák으로 배분(0.25%/게이트)하고 그 운용점의 검출률을 확인한다(VER-04)."),
        dict(title="대안 기각 근거 수치의 오류", why_fatal="CD-SAXS 기각(1/200, Si/SiO2 전제)과 post-metal 기각(<0.01%)의 수치가 틀렸다. Window A에서 핀 측벽은 Si/air라서 더 싼 대안을 잘못 배제했을 수 있다.", fix="실제 매질·스택에서 감도를 계산해 다시 판정한다(VER-03, VER-08)."),
    ],
    node_recommendations={
        "1a": "Track A 1a는 자체 기준을 넘는다(W 0.80·H 0.77 > 0.7). PASS 대신 CONDITIONAL로 두고, χ²_red 보정 CRLB(W 0.305 nm)로 다시 평가한다. ΔW_Si 사전정보는 t_ox(5.8 nm) 기반 5.1 nm와 노드 표 2.2 nm 사이의 불일치부터 해소한다.",
        "1b": "Track B 1b W_Si 0.75 > 0.7이므로 MARGINAL이다. TTTM 0.25가 TMU 0.20보다 커서 절대 TMU 인증이 불가능하다. R2R 드리프트 관리로 목표를 좁히고, Window A(open trench, Si/air) CD-SAXS를 기준 계측 후보로 정량 평가한다.",
        "1c": "Track B 1c(W 0.80, H 0.74)도 기준 미달이다. P/λ 1.77에서 ±1차만 전파하는데 TMU가 좋아진다는 추세는 근거가 없다. 편향 한계·기준 RMS가 TMU와 같으므로(TUR 1:1) 절대 0.15 nm 목표는 인증 수단부터 다시 정해야 한다.",
    },
    computations=[
        dict(name="numeric audit table", script=S,
             summary=f"{len(V.ROWS)} checks: PASS {cnt['PASS']}, WARN {cnt['WARN']}, FAIL {cnt['FAIL']}, N/A {cnt['N/A']}; full table {T}"),
        dict(name="photon energy / band edges / X-ray edges", script=S, summary="E-01..E-18: 16 PASS, 1 N/A, 1 WARN (Si CB barrier 3.15 eV)"),
        dict(name="node table identities (pitch, AR, D_sti, 6F² area, R_top/W)", script=S, summary=f"{sum(1 for r in V.ROWS if r['id'].startswith('N-'))} node-identity checks + {sum(1 for r in V.ROWS if r['id'].startswith('G-'))} geometry/dossier↔JSON checks; FAIL only AR_trench 6.5→9.7"),
        dict(name="ΔW_Si consistency", script=S, summary="arch−W 2.2/2.0/2.0, 2·0.44·t_ox 5.10/4.40/3.70, W_Si+3.8 > arch width at 1a/1b/1c"),
        dict(name="X-ray electron density contrast", script=S, summary="ρe 0.6994/0.6615 e/Å³; (Δρ)² ratio 1/340; SOD 2.0/2.1 → 1/51, 1/106; 2.27 → 1/1715"),
        dict(name="metal & Si penetration depths, transmission", script=S, summary="Weaver W δ_I 4.7–23.4 nm; Pflüger TiN 7.9–30.5 nm; max T(40 nm) 3.3 % / 7.2 %"),
        dict(name="demo inversion statistics & exit gates", script=S, summary="errors reproduce; RMS6 0.094; χ²_red 1.62 p 6.6e-8 (N=200); 3/6 params fail 0.7·spec"),
        dict(name="track projection vs exit gate", script=S, summary="5 PASS-verdict entries violate 0.7 gate; B corr_r constant; H≈2W"),
        dict(name="OOD union false alarm / throughput / footprint", script=S, summary="3.94 %; 0.251 % per gate; 1.48 s/acquisition at 30 WPH; 30 µm beam >100 µm footprint below 17.5°"),
    ],
)
with open(V.OUT_FIND, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(f"wrote {V.OUT_FIND}: {len(F)} findings; table counts {cnt}")
