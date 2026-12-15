#!/usr/bin/env python3
"""GAA 게이트 대시보드 데이터셋 생성: results/gaa/*.json -> dashboard/gaa/datasets/<id>.json (행 객체 배열).

  .venv/bin/python dashboard/gaa/build_datasets.py          (프로젝트 루트에서; python3 + numpy도 가능)

규칙
  * 모든 수치는 results/gaa/*.json 또는 ocdvox/gaa_geometry.py(상수·한계·지표 그룹의 유일한 출처)에서 온다.
  * 예외 한 가지: 예제 사례의 A(고전→15)·B(ML→15) 지표·profile은 refine.json에 저장된 맞춤 파라미터를
    SPEC G1 주 기준 경로(gaa_voxel.voxelize -> extract_profile -> gaa_geometry.logic_metrics)로 다시 계산한다.
    ocdvox.gaa_voxel을 import할 수 없으면 해당 열은 null로 둔다.
  * NaN/inf -> null. 파일당 1 MB 이하를 확인한다.
  * verification_round2.json이 생기면 다음 실행에서 자동으로 포함된다.
  * 지표 오차의 주 기준은 voxel 정답(metrics). 학습 로그(train_log.json) 수치는 gaa_train_stages에만, 라벨과 함께.
"""
import json
import math
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results", "gaa")
REP = os.path.join(ROOT, "reports")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")
sys.path.insert(0, ROOT)

from ocdvox import gaa_geometry as G  # noqa: E402  (numpy만 필요)

try:  # 선택: 예제 사례 A/B 재계산
    import numpy as np
    from ocdvox import gaa_voxel as GV
except Exception:  # pragma: no cover
    GV = None

MANIFEST = []


def J(name, required=True):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        if required:
            raise SystemExit(f"missing {p}")
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def num(x, sig=4):
    """유한 float -> 유효숫자 sig 반올림, 그 외 None."""
    if x is None or isinstance(x, bool):
        return x
    try:
        v = float(x)
    except (TypeError, ValueError):
        return x
    if not math.isfinite(v):
        return None
    if v == 0:
        return 0.0
    return float(f"{v:.{sig}g}")


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float):
        return num(o, 6)
    return o


def write(ds_id, rows, title, description):
    rows = clean(rows)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, ds_id + ".json")
    txt = json.dumps(rows, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    size = len(txt.encode("utf-8"))
    assert size <= 1_000_000, f"{ds_id}: {size} bytes > 1 MB"
    MANIFEST.append({"id": ds_id, "title": title, "description": description, "file": f"datasets/{ds_id}.json"})
    print(f"  {ds_id:24s} {len(rows):5d} rows {size / 1024:7.1f} KB")


# ----------------------------------------------------------------------------- 공통 정의
GROUP_OF = {}
for m in G.PRIOR_METRICS:
    GROUP_OF[m] = "A2"
for m in G.OBSERVABLE_METRICS:
    GROUP_OF[m] = "A1"
for m in G.WEAK_METRICS:
    GROUP_OF[m] = "B"
L0, L1 = G.CONTROL_LIMITS_L0, G.CONTROL_LIMITS_L1
LIMITED = [m for m in G.METRIC_NAMES if m in L0]
GROUP_ORDER = {"A2": 0, "A1": 1, "B": 2, "기타": 3}
KEY21 = list(G.PRIOR_METRICS) + list(G.OBSERVABLE_METRICS) + list(G.WEAK_METRICS)

METRIC_KO = {  # reports/logic_expert.md 6절·11.4절 정의 요약
    "Lg_gap1": "gap 1(하단) 캐비티 x 길이 = 시트 사이 게이트 길이",
    "Lg_gap2": "gap 2(중간) 시트 사이 게이트 길이",
    "Lg_gap3": "gap 3(상단) 시트 사이 게이트 길이",
    "Lg_top5": "최상단 시트 위 5 nm 트렌치 평균 CD (상부 Lg)",
    "Lg_spread": "Lg 4개(gap 3 + 상부)의 최대 − 최소",
    "dLg_gap1": "Lg_gap1 − Lg_top5", "dLg_gap2": "Lg_gap2 − Lg_top5", "dLg_gap3": "Lg_gap3 − Lg_top5",
    "tisp_gap1": "gap 1 내부 스페이서 두께(한쪽)", "tisp_gap2": "gap 2 내부 스페이서 두께(한쪽)",
    "tisp_gap3": "gap 3 내부 스페이서 두께(한쪽)",
    "t_spc": "트렌치 구간 게이트 스페이서 두께", "cd_mid": "트렌치 30–70 % 높이 평균 CD",
    "cd_top5": "트렌치 입구 5 nm 평균 CD", "swa": "트렌치 측벽각 (직선 맞춤)",
    "foot5": "Lg_top5 − 직선 외삽 (푸팅 +, 노칭 −)", "h_tr": "트렌치 깊이 (최상단 시트 → ILD 상면)",
    "t_sh1": "시트 1 두께", "t_sh2": "시트 2 두께", "t_sh3": "시트 3 두께",
    "t_gap1": "gap 1 높이", "t_gap2": "gap 2 높이", "t_gap3": "gap 3 높이",
    "W_sh1": "시트 1 폭 (y)", "W_sh2": "시트 2 폭 (y)", "W_sh3": "시트 3 폭 (y)",
    "res_w": "gap 평균 잔류 SiGe 폭 (y)", "cd_side": "스택 옆 트렌치 CD (= Lb)",
    "Lg_gap_mean": "gap 3개 Lg 평균", "tisp_mean": "내부 스페이서 두께 평균", "dLg_tb": "Lg_gap1 − Lg_gap3 (하단 − 상단)",
}
PARAM_KO = {  # reports/logic_expert.md 3절
    "t_sh": "시트 두께 (모든 시트 공통)", "t_gap": "시트 간격 = SiGe 희생층 두께", "w_sh": "최상단 시트 폭 (y)",
    "w_tap": "스택 폭 테이퍼 W(0) − W(z_ts)", "h_tr": "게이트 트렌치 깊이 (최상단 시트 → ILD 상면)",
    "cd_bot": "트렌치 직선부 CD를 시트 상면까지 외삽 (푸팅 제외)", "swa": "게이트 측벽각 (< 90°: 아래가 넓음)",
    "foot": "푸팅(+)/노칭(−) 진폭, 시트 상면 CD 증감", "foot_h": "푸팅 높이 척도",
    "t_spc": "게이트 스페이서 두께 (x, 한쪽)", "isp_off": "내부 스페이서 평균 두께 − t_spc",
    "isp_tilt": "내부 스페이서 깊이 기울기 (하단 − 상단)/2", "isp_crv": "내부 스페이서 곡률 (중간 gap 편차)",
    "h_sf": "노출 서브핀 높이 (STI 리세스)", "res_w": "SiGe 잔류 코어 폭 (y, 0 = 완전 릴리스)",
}
CASE_KO = {
    "typical (median ML error)": "대표 사례 (ML 오차 중앙값)",
    "large sheet-to-sheet Lg spread": "시트 간 Lg 차이 큼",
    "strong footing / notching": "강한 푸팅/노칭",
    "residual SiGe (incomplete release)": "잔류 SiGe (릴리스 미완)",
    "worst ML case": "ML 최악 사례",
    "near-classic (no footing, equal Lg)": "고전 모델에 가까움 (푸팅 없음, Lg 동일)",
}
METHOD_KO = {
    "classic11": ("고전 OCD (11 파라미터)", "사다리꼴 트렌치 + 모든 gap Lg 동일 + 푸팅 없음, 라이브러리 + RCWA LM"),
    "classic_to_15": ("A: 고전 → 15 회귀", "고전 결과에서 출발, 15 파라미터 RCWA LM (범위 prior)"),
    "ml_voxel": ("ML voxel 단독", "스펙트럼 → 물질별 voxel 직접 예측 (RCWA 없음)"),
    "ml_start": ("ML 투영 (회귀 전)", "ML voxel을 15 파라미터로 투영한 B의 출발점"),
    "ml_to_15": ("B: ML → 15 회귀", "ML 투영에서 출발, 15 파라미터 RCWA LM (범위 prior)"),
}
TEST_KO = {"ml": "ML voxel (직접)", "ml_refined": "ML voxel + 잠재 보정", "ml_params": "ML 파라미터 회귀 (기준선)",
           "classic": "고전 OCD (11)", "classic_oracle": "고전 OCD, 정답 근처 출발 (oracle)"}


def mrow(m):
    return {"metric": m, "group": GROUP_OF.get(m, "기타"), "meaning": METRIC_KO.get(m, ""),
            "unit": "°" if m == "swa" else "nm", "limit_L0": L0.get(m), "limit_L1": L1.get(m)}


def frac_str(s):
    a, b = (int(x) for x in str(s).split("/"))
    return a, b


# ----------------------------------------------------------------------------- 1. 파라미터·지표 정의
def build_defs(sens):
    f15, c11 = sens["full15"], sens["classic11"]
    rows = []
    for i, n in enumerate(G.PARAM_NAMES):
        if i in G.CLASSIC_FREE:
            cl = "자유"
        elif i in G.CLASSIC_IRRELEVANT:
            cl = "무의미 (NOMINAL 고정)"
        else:
            cl = "0으로 고정"
        ci = c11["free_idx"].index(i) if i in c11["free_idx"] else None
        rows.append({"idx": i, "name": n, "meaning": PARAM_KO.get(n, ""), "unit": "°" if n == "swa" else "nm",
                     "lo": float(G.PARAM_LO[i]), "hi": float(G.PARAM_HI[i]), "nominal": float(G.NOMINAL[i]),
                     "classic": cl, "crb3_noprior": f15["crb_3sigma"][i], "crb3_prior": f15["crb_3sigma_prior"][i],
                     "crb3_classic11": None if ci is None else c11["crb_3sigma"][ci]})
    write("gaa_params", rows, "GAA 생성 파라미터 15개",
          "생성 파라미터의 이름·의미·범위·NOMINAL, 고전 모델에서의 자유/고정 여부, NOMINAL 구조의 파라미터 CRB 3σ (sensitivity.json).")

    rows = []
    for m in sorted(LIMITED, key=lambda m: (GROUP_ORDER[GROUP_OF.get(m, "기타")], LIMITED.index(m))):
        r = mrow(m)
        r["l1_changed"] = L0[m] != L1[m]
        rows.append(r)
    write("gaa_metric_defs", rows, "GAA 지표와 관리 한계",
          "관리 한계가 있는 로직 지표 31개의 그룹(A1 관측, A2 범위 prior 필요, B 약관측, 기타), 정의, L0·L1 3σ 한계 (gaa_geometry.py).")


# ----------------------------------------------------------------------------- 2. 방법 비교 (24행 부분집합)
def build_methods(refine, cvm, clo):
    pcs = refine["pass_counts"]
    chi = {"classic11": cvm["classic_fit"]["chi2_median"], "classic_to_15": refine["fits"]["classic"]["chi2_median"],
           "ml_voxel": None, "ml_start": refine["fits"]["ml"]["chi2_init_median"],
           "ml_to_15": refine["fits"]["ml"]["chi2_median"]}
    chi_src = {"classic11": "classic_vs_ml.json classic_fit", "classic_to_15": "refine.json fits.classic",
               "ml_voxel": "", "ml_start": "refine.json fits.ml chi2_init", "ml_to_15": "refine.json fits.ml"}
    rows = []
    for order, k in enumerate(["classic11", "classic_to_15", "ml_voxel", "ml_start", "ml_to_15"]):
        pc = pcs[k]
        r = {"method": k, "order": order, "label": METHOD_KO[k][0], "desc": METHOD_KO[k][1], "n": refine["n"],
             "n_pass_L0": pc["_n_pass_L0"], "n_pass_L1": pc["_n_pass_L1"], "n_limited": pc["_n_limited_L0"],
             "chi2_median": chi[k], "chi2_source": chi_src[k], "in_bar": k != "ml_start"}
        for g in ("A1", "A2", "B"):
            a, b = frac_str(pc[f"_pass_L0_{g}"])
            r[f"pass_L0_{g}"], r[f"n_{g}"] = a, b
            r[f"pass_L1_{g}"] = frac_str(pc[f"_pass_L1_{g}"])[0]
        r["pass_L0_other"] = r["n_pass_L0"] - r["pass_L0_A1"] - r["pass_L0_A2"] - r["pass_L0_B"]
        r["n_other"] = r["n_limited"] - r["n_A1"] - r["n_A2"] - r["n_B"]
        rows.append(r)
    write("gaa_methods", rows, "방법별 L0 통과 수 (24 구조)",
          "고전 부분집합 24 구조에서 방법별 L0·L1 통과 지표 수(31개 중, 그룹별)와 회귀·폐루프 χ² 중앙값 (refine.json).")
    return rows


# ----------------------------------------------------------------------------- 3. 테스트셋·부분집합 지표 표
def build_metric_tables(mt, cvm, sens):
    M = mt["methods"]
    f15 = sens["full15"]
    rows = []
    for m in [r for r in LIMITED]:
        r = mrow(m)
        for key, pre in (("ml", "ml"), ("ml_refined", "mlr"), ("ml_params", "mlp")):
            d = M[key]["metrics"][m]
            r[f"{pre}_3s"], r[f"{pre}_bias"] = d["three_sigma"], d["bias"]
            r[f"{pre}_pass_L0"], r[f"{pre}_pass_L1"] = d["pass_L0"], d["pass_L1"]
            r[f"{pre}_ratio_L0"] = d["ratio_L0"]
        r["crb_noprior"] = f15["metrics"][m]["crb_3sigma"]
        r["crb_prior"] = f15["metrics_prior"][m]["crb_3sigma"]
        r["n"] = M["ml"]["metrics"][m]["n"]
        rows.append(r)
    rows.sort(key=lambda r: (GROUP_ORDER[r["group"]], LIMITED.index(r["metric"])))
    write("gaa_test_metrics", rows, "테스트셋 ML 지표 3σ (주 기준)",
          "테스트 400 구조에서 ML 방법별 지표 3σ(=3·RMSE, 편향 포함)·편향·L0/L1 판정, voxel 정답 extract_profile 기준 (metrics_test.json), NOMINAL CRB 참고.")

    B = cvm["bootstrap"]["metrics"]
    rows = []
    for m in KEY21:
        r = mrow(m)
        b = B[m]
        for k in ("classic", "classic_oracle", "ml", "ml_refined", "ml_params"):
            d = b["methods"][k]
            r[f"{k}_3s"], r[f"{k}_lo"], r[f"{k}_hi"] = d["three_sigma"], d["ci95"][0], d["ci95"][1]
        for k in ("ml", "ml_refined"):
            v = b["vs_ref"][k]
            r[f"{k}_diff"], r[f"{k}_diff_lo"], r[f"{k}_diff_hi"] = v["diff"], v["ci95"][0], v["ci95"][1]
        r["n"] = b["n"]
        rows.append(r)
    write("gaa_subset_metrics", rows, "고전 vs ML 지표 3σ (24 구조)",
          "고전 OCD 부분집합 24 구조에서 고전·oracle·ML 방법의 지표 3σ와 짝 bootstrap 95 % CI, ML − 고전 차이 (classic_vs_ml.json).")


# ----------------------------------------------------------------------------- 4. A/B 회귀 비교
def r2_item(item_id):
    v = J("verification_round2.json", required=False)
    for it in (v or {}).get("items") or []:
        if it.get("id") == item_id:
            return it
    return None


def build_ab(ab, refine):
    rb = refine["bootstrap"]["metrics"]
    bw = r2_item("G2E3w")  # 물리 검증 Round 2: 시드에 따라 판정이 바뀌는 경계 지표
    border = ((bw or {}).get("value") or {}).get("borderline") or {}
    seedfrac = ((bw or {}).get("value") or {}).get("frac_seeds_significant_200") or {}
    rows = []
    for m in KEY21:
        d = ab["metrics"][m]
        r = mrow(m)
        r["limit_L0"], r["limit_L1"] = d["limit_L0"], d["limit_L1"]
        for k, pre in (("classic_to_15", "A"), ("ml_to_15", "B"), ("classic11", "C"), ("ml_start", "S")):
            v = d["methods"][k]
            r[f"{pre}_3s"], r[f"{pre}_lo"], r[f"{pre}_hi"] = v["three_sigma"], v["ci95"][0], v["ci95"][1]
        r["V_3s"] = rb[m]["methods"]["ml_voxel"]["three_sigma"]
        v = d["vs_ref"]["ml_to_15"]
        r["diff"], r["diff_lo"], r["diff_hi"], r["p_better"] = v["diff"], v["ci95"][0], v["ci95"][1], v["p_better"]
        r["sig"] = "B 우세" if v["ci95"][1] < 0 else ("A 우세" if v["ci95"][0] > 0 else "유의하지 않음")
        r["sig_code"] = "b" if v["ci95"][1] < 0 else ("a" if v["ci95"][0] > 0 else "ns")
        r["borderline"] = m in border
        r["seed_sig_frac"] = seedfrac.get(m, (border.get(m) or {}).get("frac_runs_significant")) if m in border else None
        if r["borderline"]:
            r["sig"] += " (경계, 시드 의존)"
        lim = d["limit_L0"]
        r["A_pass_L0"], r["B_pass_L0"] = r["A_3s"] <= lim, r["B_3s"] <= lim
        r["A_pass_ci"], r["B_pass_ci"] = r["A_hi"] <= lim, r["B_hi"] <= lim
        r["A_pass_L1"], r["B_pass_L1"] = r["A_3s"] <= d["limit_L1"], r["B_3s"] <= d["limit_L1"]
        r["A_ratio"], r["B_ratio"] = r["A_3s"] / lim, r["B_3s"] / lim
        r["n"] = d["n"]
        rows.append(r)
    write("gaa_ab", rows, "회귀 출발점 A/B 비교",
          f"지표 21개의 A(고전→15)·B(ML→15) 3σ와 95 % CI, B − A 차이의 짝 bootstrap CI(B={ab['B']}, 기준 {ab['ref']}), 유의 여부(경계 = 물리 검증 Round 2 G2E3w에서 bootstrap 시드에 따라 판정이 바뀐 지표)·L0 판정 (refine_compare_AB.json).")
    return rows


# ----------------------------------------------------------------------------- 5. χ² 분포
def build_chi2(clo, refine):
    rows = []
    for k in ("ml", "ml_refined", "ml_params"):
        for row, c in zip(clo["rows"], clo["methods"][k]["chi2"]):
            rows.append({"set": "closure", "method": k, "label": TEST_KO[k] + " 폐루프", "row": row, "chi2": c})
    for k in ("classic", "classic_oracle"):
        d = clo["methods"][k]
        for row, c in zip(d["rows"], d["chi2"]):
            rows.append({"set": "closure", "method": k, "label": TEST_KO[k], "row": row, "chi2": c})
    for ini, a, b in (("classic", "A_init", "A"), ("ml", "B_init", "B")):
        for ps in refine["fits"][ini]["per_sample"]:
            rows.append({"set": "refine", "method": a, "label": ("고전 출발점" if ini == "classic" else "ML 투영 출발점"),
                         "row": ps["row"], "chi2": ps["chi2_init"]})
            rows.append({"set": "refine", "method": b, "label": METHOD_KO["classic_to_15" if ini == "classic" else "ml_to_15"][0],
                         "row": ps["row"], "chi2": ps["chi2"]})
    for ps in refine["fits"]["ml"]["per_sample"]:
        rows.append({"set": "refine", "method": "truth", "label": "정답 구조 (노이즈 바닥)", "row": ps["row"], "chi2": ps["truth_chi2"]})
    write("gaa_chi2", rows, "χ² 분포 (폐루프·회귀)",
          "구조별 백색화 χ²: 예측 구조의 RCWA 폐루프(closure.json)와 A/B 회귀 출발·최종·정답(refine.json per_sample); 노이즈 바닥 ≈ 1.")


# ----------------------------------------------------------------------------- 6. 깊이별 오차
def build_depth(mt, cvm, refine):
    rows = []
    z = mt["z"]
    srcs = [("test", k, mt["methods"][k]["profile"], mt["methods"][k]["n"]) for k in ("ml", "ml_refined", "ml_params")]
    srcs += [("refine", k, refine["methods"][k]["profile"], refine["methods"][k]["n"])
             for k in ("classic11", "classic_to_15", "ml_voxel", "ml_to_15")]
    for scope, k, prof, n in srcs:
        for i, zz in enumerate(z):
            r = {"scope": scope, "method": k, "label": (METHOD_KO.get(k) or (TEST_KO.get(k, k),))[0], "z": zz, "n": n}
            for key in ("lg_c", "isp_c", "w_c"):
                v = prof[key]["rmse_z"][i]
                r[key] = v
            if all(r[key] is None for key in ("lg_c", "isp_c", "w_c")):
                continue
            rows.append(r)
    write("gaa_depth", rows, "깊이별 profile RMSE",
          "슬라이스 z별 게이트 길이 lg_c·내부 스페이서 isp_c·시트 폭 w_c RMSE: 테스트 400(ML 3종)과 24 구조(고전·A·ML voxel·B) (metrics_test.json, refine.json).")


# ----------------------------------------------------------------------------- 7. 노이즈·판정
def build_noise_detection(noise, mt, cvm, refine):
    rows = []
    for k, lst in noise["methods"].items():
        for e in lst:
            r = {"method": k, "label": TEST_KO.get(k, k), "level": e["level"], "n": noise["n"], "n_pass": e["n_pass"],
                 "n_limited": e["n_limited"], "lg_c_rmse": e.get("lg_c_rmse"), "w_c_rmse": e.get("w_c_rmse")}
            for m, d in e["key"].items():
                r[m] = d["three_sigma"]
            rows.append(r)
    write("gaa_noise", rows, "노이즈 강건성 (ML)",
          f"노이즈 배율 {', '.join(str(x) for x in noise['levels'])}에서 ML 방법별 L0 통과 수와 KEY 지표 3σ, 테스트 {noise['n']} 구조 (noise_robustness.json).")

    rows = []
    for scope, src in (("test", mt["methods"]), ("subset", cvm["methods"]), ("refine", refine["methods"])):
        for k, d in src.items():
            fd, rd = d.get("foot_detection") or {}, d.get("res_w_detection") or {}
            rows.append({"scope": scope, "method": k, "label": (METHOD_KO.get(k) or (TEST_KO.get(k, k),))[0],
                         "id": f"{scope}:{k}", "n": fd.get("n"), "foot_accuracy": fd.get("accuracy"),
                         "foot_miss": fd.get("miss_rate"), "foot_false_alarm": fd.get("false_alarm_rate"),
                         "foot_sign_flip": fd.get("sign_flip"), "foot_thr": fd.get("thr"),
                         "res_fp": rd.get("false_pos_rate"), "res_fn": rd.get("false_neg_rate"), "res_thr": rd.get("threshold_nm"),
                         "iou_SiGe": (d.get("iou") or {}).get("SiGe"), "iou_mean_solid": (d.get("iou") or {}).get("mean_solid")})
    write("gaa_detection", rows, "푸팅·잔류 SiGe 판정률",
          "방법별 푸팅/노칭 판정(임계 0.75 nm) 정확도·미검출·오검출, 잔류 SiGe 판정(임계 2 nm) 오검출·미검출, voxel IoU (metrics_test·classic_vs_ml·refine).")


# ----------------------------------------------------------------------------- 8. 예제 사례
def ab_for_case(refine, row):
    out = {}
    for ini, key in (("classic", "A"), ("ml", "B")):
        for ps in refine["fits"][ini]["per_sample"]:
            if ps["row"] == row:
                out[key] = ps
    return out


def recompute(params):
    if GV is None:
        return None, None
    p = np.asarray(params, float)
    prof = GV.extract_profile(GV.voxelize(p))
    return G.logic_metrics(prof), prof


def build_cases(ex, refine):
    cases, xs, sp, pr, mt = [], [], [], [], []
    chans, wl, z = ex["channels"], ex["wavelengths"], ex["z"]
    recomputed = 0
    for order, c in enumerate(ex["cases"]):
        row = c["row"]
        ab = ab_for_case(refine, row)
        r = {"case": row, "order": order, "label": CASE_KO.get(c["label"], c["label"]), "label_en": c["label"],
             "db_index": c["db_index"]}
        for k, v in c["chi2"].items():
            r[f"chi2_{k}"] = v
        r["chi2_A"] = ab["A"]["chi2"] if "A" in ab else None
        r["chi2_B"] = ab["B"]["chi2"] if "B" in ab else None
        cases.append(r)
        # 단면: 라벨 맵을 숫자 문자열로 (행 = z 위→아래, 열 = x 또는 y)
        for src, sec in c["sections"].items():
            for plane in ("xz", "yz"):
                if plane in sec:
                    xs.append({"case": row, "src": src, "plane": plane, "nz": len(sec[plane]), "nx": len(sec[plane][0]),
                               "labels": "".join("".join(str(int(v)) for v in line) for line in sec[plane])})
        # 스펙트럼
        S = c["spectra"]
        for ci, ch in enumerate(chans):
            for wi, w in enumerate(wl):
                e = {"case": row, "ch": ch, "wl": w}
                for k in ("measured", "true", "sigma", "ml_rcwa", "ml_params_rcwa", "classic_rcwa"):
                    e[k] = S[k][ci][wi] if k in S else None
                sp.append(e)
        # A/B 재계산
        mA = mB = pA = pB = None
        if "A" in ab and "B" in ab:
            mA, pA = recompute(ab["A"]["params"])
            mB, pB = recompute(ab["B"]["params"])
            if mA is not None:
                recomputed += 1
        P = c["profiles"]
        for i, zz in enumerate(z):
            e = {"case": row, "z": zz}
            for src in ("true", "ml", "ml_params", "classic"):
                for key in ("lg_c", "w_c", "isp_c"):
                    e[f"{src}_{key}"] = P[src][key][i] if src in P else None
            for src, prof in (("A", pA), ("B", pB)):
                for key in ("lg_c", "w_c", "isp_c"):
                    e[f"{src}_{key}"] = None if prof is None else float(prof[key][i])
            pr.append(e)
        Mx = c["metrics"]
        for m in KEY21:
            t = Mx["true"][m]
            e = mrow(m)
            e.update({"case": row, "true": t})
            for src in ("ml", "ml_refined", "ml_params", "classic"):
                v = Mx[src][m]
                e[f"{src}_err"] = None if (v is None or t is None) else v - t
            for src, mm in (("A", mA), ("B", mB)):
                e[f"{src}_err"] = None if mm is None else float(mm[m]) - t
            mt.append(e)
    write("gaa_cases", cases, "예제 사례 6개",
          "examples.json 예제 6 구조의 이름과 구조별 χ²(정답·ML·고전, A/B 회귀는 refine.json per_sample).")
    write("gaa_case_xsec", xs, "예제 단면 (물질 라벨)",
          "예제 구조의 x–z(시트 스택 중심)·y–z(게이트 중심) 단면 argmax 물질 라벨(0 air, 1 Si, 2 SiO2, 3 Si3N4, 4 SiGe), 정답·ML·고전, 행 = z 위→아래.")
    write("gaa_case_spectra", sp, "예제 스펙트럼 (측정·폐루프)",
          "예제 구조의 5채널 × 49 파장 측정 스펙트럼, 노이즈 σ, 정답·ML voxel·ML 파라미터·고전 결과의 RCWA 재계산 (examples.json).")
    write("gaa_case_profile", pr, "예제 profile (z별)",
          "예제 구조의 z별 게이트 길이 lg_c·시트 폭 w_c·스페이서 isp_c (정답·ML·고전: examples.json; A/B: refine.json 파라미터를 voxelize → extract_profile로 재계산).")
    write("gaa_case_metrics", mt, "예제 지표 오차",
          "예제 구조의 지표 21개 정답값과 방법별 오차(예측 − 정답), voxel 정답 기준; A/B는 refine.json 파라미터에서 같은 경로로 재계산.")
    return recomputed


# ----------------------------------------------------------------------------- 9. CRB
def build_crb(sens, crbc):
    f15, c11 = sens["full15"], sens["classic11"]
    me = c11["model_error"]["metrics"]
    rows = []
    for m in KEY21:
        r = mrow(m)
        r.update({"crb_noprior": f15["metrics"][m]["crb_3sigma"], "crb_prior": f15["metrics_prior"][m]["crb_3sigma"],
                  "crb_classic11": c11["metrics"][m]["crb_3sigma"],
                  "classic11_bias_rms": me[m]["bias_rms"] if m in me else None,
                  "classic11_total": me[m]["total_3sigma"] if m in me else None})
        r["pass_noprior_L0"] = r["crb_noprior"] <= r["limit_L0"]
        r["pass_prior_L0"] = r["crb_prior"] <= r["limit_L0"]
        rows.append(r)
    write("gaa_crb", rows, "지표 CRB 3σ (NOMINAL)",
          "NOMINAL 구조에서 15 파라미터 CRB 3σ(prior 없음/범위 prior)와 고전 11 모델의 CRB·모델 오차 포함 총 3σ, L0/L1 한계 (sensitivity.json).")

    S = crbc["summary_median_over_structures"]
    F = crbc["focus_metrics"]
    info = {}
    for s in crbc["structures"][:1]:
        for k, v in s["configs"].items():
            info[k] = v
    LAB = {"base": "현행 5채널", "a_phi90": "a: + 65° φ=90°"}
    rows, counts = [], []
    for order, (cfg, d) in enumerate(S.items()):
        ph = info.get(cfg, {}).get("sigma_phase_rad")
        phi90 = info.get(cfg, {}).get("ncs_phi90")
        if cfg in LAB:
            lab = LAB[cfg]
        else:
            mr = re.match(r"([bc])_", cfg)
            lab = ("c: a + 위상 " if mr and mr.group(1) == "c" else "b: + 위상 ") + (f"σφ {ph * 1000:g} mrad" if ph else "")
        mr2 = re.match(r"([bc])_.*?(\d+)mrad", cfg)
        short = "현행" if cfg == "base" else ("a" if cfg == "a_phi90" else (mr2.group(1) + mr2.group(2) if mr2 else cfg))
        for m in F:
            v = d[m]
            rows.append({"config": cfg, "short": short, "order": order, "metric": m, "group": GROUP_OF.get(m, "기타"), "limit_L0": v["limit_L0"],
                         "limit_L1": v["limit_L1"], "noprior_median": v["noprior_median"], "noprior_max": v["noprior_max"],
                         "prior_median": v["prior_median"], "prior_max": v["prior_max"],
                         "ratio_noprior": v["noprior_median"] / v["limit_L1"], "ratio_prior": v["prior_median"] / v["limit_L1"]})
        cnt = lambda key: sum(1 for m in F if d[m][key] <= d[m]["limit_L1"])  # noqa: E731
        counts.append({"config": cfg, "order": order, "label": lab, "short": short, "phi90": bool(phi90),
                       "sigma_phase_mrad": None if ph is None else ph * 1000, "n_focus": len(F),
                       "n_noprior": cnt("noprior_median"), "n_prior": cnt("prior_median"),
                       "n_noprior_worst": cnt("noprior_max"), "n_prior_worst": cnt("prior_max"),
                       "n_structures": len(crbc["structures"])})
    write("gaa_crb_configs", rows, "측정 구성별 CRB (초점 12지표)",
          f"측정 구성 8개 × 초점 지표 12개의 CRB 3σ, 구조 {len(crbc['structures'])}개 중앙값·최댓값, prior 없음/범위 prior, L1 한계 대비 비 (crb_configs.json).")
    write("gaa_crb_config_counts", counts, "측정 구성별 한계 이하 개수",
          "측정 구성별 초점 12지표 중 CRB 3σ(구조 중앙값·최악)가 L1 한계 이하인 개수, prior 없음/범위 prior (crb_configs.json에서 집계).")


# ----------------------------------------------------------------------------- 10. 물리 검증
REPORT_OF = {"logic": "logic_expert.md", "voxel": "gaa_voxel_expert.md", "optics": "gaa_optics_expert.md",
             "metrology": "gaa_metrology_expert.md", "ml": "gaa_ml_expert.md"}


def _mention(item_id, owners):
    """담당 보고서(+ 매니저 결정은 SPEC.md)에서 항목 ID가 처음 나오는 줄."""
    paths = [os.path.join(REP, REPORT_OF[o]) for o in owners if o in REPORT_OF]
    paths.append(os.path.join(ROOT, "SPEC.md"))
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as fh:
            for ln, line in enumerate(fh, 1):
                if re.search(r"(?<![\w-])" + re.escape(item_id) + r"(?![\w-])", line):
                    txt = re.sub(r"\s+", " ", re.sub(r"[*`#|]+", " ", line)).strip()
                    return os.path.relpath(p, ROOT) + f":{ln}", (txt[:217] + "…") if len(txt) > 220 else txt
    return None, None


def _edited_after_r2(owners):
    """Round 2 결과 생성 이후 수정된 담당 보고서 (파일 시각 기준)."""
    v2 = J("verification_round2.json", required=False)
    if not v2 or not v2.get("generated"):
        return None
    import datetime
    try:
        t2 = datetime.datetime.strptime(v2["generated"], "%Y-%m-%d %H:%M:%S").timestamp()
    except ValueError:
        return None
    for o in owners:
        p = os.path.join(REP, REPORT_OF.get(o, "-"))
        if o in REPORT_OF and os.path.exists(p) and os.path.getmtime(p) > t2:
            return f"reports/{REPORT_OF[o]}"
    return None


def handling(item, rnd=1):
    """WARN/FAIL 항목의 처리 상태. Round 1 항목은 Round 2의 'G2W-<id>' 확인 결과를 우선 쓰고,
    그 밖에는 담당 보고서·SPEC.md에 항목 ID가 언급된 위치(파일:줄)와 그 줄의 요지."""
    if item.get("status") in ("PASS", "SKIP"):
        return "", "", ""
    iid = str(item.get("id", "")).replace(" 재검", "")
    owners = re.split(r"[/,\s]+", str(item.get("owner", "")))
    if not iid.startswith("G2"):
        conf = r2_item("G2W-" + iid)
        if conf is not None:
            if conf.get("status") == "PASS":
                return "Round 2 확인: 처리됨", f"verification_round2.json {conf['id']}", conf.get("note") or ""
            cown = re.split(r"[/,\s]+", str(conf.get("owner", "")))
            ref, txt = _mention(conf["id"], cown)
            if ref:
                return f"Round 2 확인: {conf.get('status')} → 보고서 반영", ref, txt
            ed = _edited_after_r2(cown)
            if ed:
                return f"Round 2 확인: {conf.get('status')} → 보고서 수정됨, Round 3 확인 대기", ed, conf.get("note") or ""
            return f"Round 2 확인: {conf.get('status')}", f"verification_round2.json {conf['id']}", conf.get("note") or ""
    if item.get("status") == "NOT_CHECKED":
        return "다음 라운드에서 확인", "", item.get("note") or ""
    ref, txt = _mention(iid, owners)
    if ref:
        return "반영됨 (" + ("SPEC 결정" if ref.startswith("SPEC") else "담당 보고서") + ")", ref, txt
    ed = _edited_after_r2(owners) if rnd >= 2 else None
    if ed:
        return "보고서 수정됨, Round 3 확인 대기", ed, "Round 2 결과 생성 이후 담당 보고서가 수정됨"
    if iid == "GM4":
        return "평가 중", "reports/gaa_optics_expert.md", "영향 평가가 담당 보고서에 아직 없다"
    return (f"조치 대기 (Round {rnd} 신규)" if rnd >= 2 else "후속 기록 없음"), "", ""


def build_verification():
    rows, summ = [], []
    sets = []
    v1, v2 = J("verification_round1.json", required=False), J("verification_round2.json", required=False)
    if v1 is not None:
        sets.append(("r1", "1", 1, v1.get("items") or [], v1))
    if v2 is not None:
        sets.append(("r2", "2", 2, v2.get("items") or [], v2))
        reg = (v2.get("round1_regression") or {}).get("items") or []
        if reg:
            sets.append(("r1re", "1 재검", 2, reg, v2))
    for name in ("r1", "r2", "r1re"):
        if not any(sv[0] == name for sv in sets):
            summ.append({"set": name, "present": False, "PASS": None, "FAIL": None, "WARN": None, "SKIP": None,
                         "NOT_CHECKED": None, "total": None, "generated": None, "report": None})
    for name, label, rnd, items, v in sets:
        cnt = {st: sum(1 for it in items if it.get("status") == st) for st in ("PASS", "FAIL", "WARN", "SKIP", "NOT_CHECKED")}
        summ.append({"set": name, "present": True, **cnt, "total": len(items), "generated": v.get("generated"),
                     "report": v.get("report")})
        for it in items:
            h, ref, hnote = handling(it, rnd)
            val = it.get("value")
            rows.append({"key": f"{name}:{it.get('id')}", "round": label, "id": it.get("id"), "status": it.get("status"),
                         "owner": it.get("owner"), "name": it.get("name"), "threshold": it.get("threshold"),
                         "note": it.get("note") or "", "handling": h, "handling_ref": ref, "handling_note": hnote,
                         "value": val if isinstance(val, (int, float, str)) or val is None else json.dumps(clean(val), ensure_ascii=False)[:160]})
    write("gaa_verification", rows, "물리 검증 항목",
          "GAA 물리 검증 항목별 판정(PASS/FAIL/WARN/NOT_CHECKED)·기준·메모와 WARN 처리 상태(Round 2 확인 또는 담당 보고서·SPEC 언급 위치); Round 1, Round 2, Round 2에서 다시 돌린 Round 1 항목 (verification_round*.json).")
    write("gaa_verification_summary", summ, "물리 검증 요약",
          "검증 집합(r1 = Round 1, r2 = Round 2, r1re = Round 2에서 다시 돌린 Round 1 항목)별 판정 개수와 생성 시각; 파일이 없으면 present = false.")
    return summ


# ----------------------------------------------------------------------------- 11. 헤드라인
def build_headline(summary, ex, refine, ab, clo, mt, crbc, ver, methods, ab_rows, recomputed, train):
    H = []

    def add(key, value, label, unit="", n=None, source=""):
        H.append({"key": key, "value": value, "label": label, "unit": unit, "n": n, "source": source})

    add("n_test", mt["n"], "테스트 구조 수", "개", source="metrics_test.json")
    add("n_subset", refine["n"], "고전·회귀 비교 구조 수", "개", source="refine.json")
    add("n_params", len(G.PARAM_NAMES), "생성 파라미터 수", "개", source="gaa_geometry.PARAM_NAMES")
    add("n_classic_free", len(G.CLASSIC_FREE), "고전 모델 자유 파라미터 수", "개", source="gaa_geometry.CLASSIC_FREE")
    for k, v in (("nz", G.NZ), ("ny", G.NY), ("nx", G.NX), ("n_mat", G.N_MAT), ("n_sheets", G.N_SHEETS)):
        add(k, v, k, source="gaa_geometry")
    for k, v in (("dz", G.DZ), ("dxv", G.DXV), ("dyv", G.DYV), ("px", G.PX), ("py", G.PY), ("z_top", G.Z_TOP), ("z_bot", G.Z_BOT)):
        add(k, v, k, "nm", source="gaa_geometry")
    add("n_limited", methods[0]["n_limited"], "관리 한계가 있는 지표 수", "개", source="refine.json pass_counts")
    add("n_key21", len(KEY21), "A1+A2+B 지표 수", "개", source="gaa_geometry")
    for g, tup in (("A1", G.OBSERVABLE_METRICS), ("A2", G.PRIOR_METRICS), ("B", G.WEAK_METRICS)):
        add(f"n_{g}", len(tup), f"{g} 지표 수", "개", source="gaa_geometry")
    add("n_wl", len(ex["wavelengths"]), "파장 수", "개", source="examples.json wavelengths")
    add("n_ch", len(ex["channels"]), "스펙트럼 채널 수", "개", source="examples.json channels")
    add("wl_min", min(ex["wavelengths"]), "최단 파장", "nm", source="examples.json wavelengths")
    add("wl_max", max(ex["wavelengths"]), "최장 파장", "nm", source="examples.json wavelengths")
    add("chi2_truth", refine["truth_chi2_median"], "정답 구조 χ² 중앙값 (24)", n=refine["n"], source="refine.json")
    add("chi2_A", refine["fits"]["classic"]["chi2_median"], "A 최종 χ² 중앙값", n=refine["n"], source="refine.json")
    add("chi2_B", refine["fits"]["ml"]["chi2_median"], "B 최종 χ² 중앙값", n=refine["n"], source="refine.json")
    add("chi2_A_init", refine["fits"]["classic"]["chi2_init_median"], "A 출발 χ² 중앙값", n=refine["n"], source="refine.json")
    add("chi2_B_init", refine["fits"]["ml"]["chi2_init_median"], "B 출발 χ² 중앙값", n=refine["n"], source="refine.json")
    add("max_nfev", refine["recipe"]["max_nfev"], "LM 반복 제한", "회", source="refine.json")
    add("nsim_A", refine["fits"]["classic"]["nsim_mean"], "A RCWA 호출 평균", "회", source="refine.json")
    add("n_boot_ab", ab["B"], "A/B bootstrap 반복", "회", source="refine_compare_AB.json")
    add("closure_truth", clo["truth_reference"]["chi2_median"], "정답 χ² 중앙값 (폐루프 집합)", n=clo["n"], source="closure.json")
    for k in ("ml", "ml_refined", "ml_params", "classic", "classic_oracle"):
        d = clo["methods"][k]
        add(f"closure_{k}", d["chi2_median"], f"{TEST_KO[k]} 폐루프 χ² 중앙값", n=len(d["chi2"]), source="closure.json")
    n_sig = sum(1 for r in ab_rows if r["sig_code"] == "b")
    add("ab_n_sig", n_sig, "B가 유의하게 나은 지표 수", "개", n=len(ab_rows), source="refine_compare_AB.json")
    add("ab_n_ns", sum(1 for r in ab_rows if r["sig_code"] == "ns"), "유의하지 않은 지표 수", "개", n=len(ab_rows), source="refine_compare_AB.json")
    add("ab_n_a", sum(1 for r in ab_rows if r["sig_code"] == "a"), "A가 유의하게 나은 지표 수", "개", n=len(ab_rows), source="refine_compare_AB.json")
    bm = {r["method"]: r for r in methods}
    for k in ("classic11", "classic_to_15", "ml_voxel", "ml_to_15"):
        add(f"pass_{k}", bm[k]["n_pass_L0"], f"{bm[k]['label']} L0 통과", "개", n=bm[k]["n_limited"], source="refine.json")
    ts = mt["methods"]["ml"]["metrics"]
    add("test_ml_pass_L0", ts["_n_pass_L0"], "테스트셋 ML voxel L0 통과", "개", n=ts["_n_limited_L0"], source="metrics_test.json")
    add("test_mlr_pass_L0", mt["methods"]["ml_refined"]["metrics"]["_n_pass_L0"], "테스트셋 ML+보정 L0 통과", "개",
        n=ts["_n_limited_L0"], source="metrics_test.json")
    add("test_iou_mean", mt["methods"]["ml"]["iou"]["mean_solid"], "고체 물질 평균 voxel IoU (ML)", n=mt["n"], source="metrics_test.json")
    add("test_iou_sige", mt["methods"]["ml"]["iou"]["SiGe"], "SiGe voxel IoU (ML)", n=mt["n"], source="metrics_test.json")
    cc = {r["config"]: r for r in crbc}
    for k, r in cc.items():
        add(f"crbc_{k}_noprior", r["n_noprior"], f"{r['label']} prior 없음 통과", "개", n=r["n_focus"], source="crb_configs.json")
        add(f"crbc_{k}_prior", r["n_prior"], f"{r['label']} 범위 prior 통과", "개", n=r["n_focus"], source="crb_configs.json")
    add("crbc_n_structures", crbc[0]["n_structures"] if crbc else None, "CRB 구성 비교 구조 수", "개", source="crb_configs.json")
    add("crbc_worst_c1", cc.get("c_phi90+phase_1mrad", {}).get("n_noprior_worst"), "구성 c(1 mrad) 구조 최악 통과", "개",
        n=crbc[0]["n_focus"] if crbc else None, source="crb_configs.json")
    add("ex_recomputed", recomputed, "A/B 재계산된 예제 수", "개", source="build_datasets.py")
    add("harm_x", summary["harmonics"][0], "RCWA harmonics x", source="summary.json")
    add("harm_y", summary["harmonics"][1], "RCWA harmonics y", source="summary.json")
    add("ab_n_border", sum(1 for r in ab_rows if r["borderline"]), "경계(시드 의존) 지표 수", "개", source="verification_round2.json G2E3w")
    add("ab_n_sig_firm", sum(1 for r in ab_rows if r["sig_code"] == "b" and not r["borderline"]), "B 우세 중 시드와 무관한 지표 수", "개",
        n=len(ab_rows), source="refine_compare_AB.json + G2E3w")
    if train:
        add("train_n", train.get("n_train"), "학습 구조 수 (학습 로그)", "개", source="train_log.json")
        add("train_min", (train.get("t_total_s") or 0) / 60, "학습 총 시간 (학습 로그)", "분", source="train_log.json")
    write("gaa_headline", H, "GAA 요약 수치",
          "대시보드 문장에 쓰는 개별 수치(구조 수, 격자, χ² 중앙값, 통과 개수, 검증 개수)와 출처 파일; key로 찾는다.")


def build_train(train):
    if not train:
        return
    rows = []
    KO = {"ae": "1단계: voxel 오토인코더", "enc": "2단계: 스펙트럼 인코더", "e2e": "3단계: 종단 미세조정"}
    for k, d in train["stages"].items():
        rows.append({"stage": k, "label": KO.get(k, k), "epochs_run": d.get("epochs_run"), "best_epoch": d.get("best_epoch"),
                     "best_score": d.get("best_score"), "minutes": (d.get("t_s") or 0) / 60, "budget_cut": d.get("budget_cut"),
                     "basis": "학습 로그 (val 점수, 주 기준 아님)"})
    write("gaa_train_stages", rows, "ML 학습 단계 (학습 로그, 보조)",
          "train_log.json의 학습 단계별 실행 epoch·최적 epoch·val 점수·시간; 학습 로그 수치이며 지표 판정(주 기준)과 섞지 않는다.")


def main():
    print("results:", RES)
    summary, mt, cvm = J("summary.json"), J("metrics_test.json"), J("classic_vs_ml.json")
    ex, clo, sens = J("examples.json"), J("closure.json"), J("sensitivity.json")
    noise, refine, ab, crbc = J("noise_robustness.json"), J("refine.json"), J("refine_compare_AB.json"), J("crb_configs.json")
    train = J("train_log.json", required=False)
    build_defs(sens)
    methods = build_methods(refine, cvm, clo)
    build_metric_tables(mt, cvm, sens)
    ab_rows = build_ab(ab, refine)
    build_chi2(clo, refine)
    build_depth(mt, cvm, refine)
    build_noise_detection(noise, mt, cvm, refine)
    recomputed = build_cases(ex, refine)
    build_crb(sens, crbc)
    with open(os.path.join(OUT, "gaa_crb_config_counts.json"), encoding="utf-8") as f:
        crb_counts = json.load(f)
    ver = build_verification()
    build_train(train)
    build_headline(summary, ex, refine, ab, clo, mt, crb_counts, ver, methods, ab_rows, recomputed, train)
    order = [m["id"] for m in MANIFEST]
    MANIFEST.sort(key=lambda m: order.index(m["id"]))
    with open(os.path.join(os.path.dirname(OUT), "datasets_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(MANIFEST, f, ensure_ascii=False, indent=1)
    print(f"manifest: {len(MANIFEST)} datasets; A/B recomputed for {recomputed} example(s); "
          f"verification sets present: {[v['set'] for v in ver if v['present']]}")


if __name__ == "__main__":
    main()
