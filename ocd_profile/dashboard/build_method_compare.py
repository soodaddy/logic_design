#!/usr/bin/env python3
"""Build dashboard/datasets/method_compare.json: one row per method, all on the SAME classic-OCD test subset
(same structures, same noisy measured spectra), for the single method-comparison chart at the top of the dashboard.

  deq_rmse    : oxide CD profile error, D_eq RMSE over z > 0 [nm]  (extract_profile(pred) vs extract_profile(true))
  chi2_median : RCWA closure chi2 median of the predicted/fitted structure vs the measured spectrum
                (whitened with the full instrument-noise covariance; noise floor ~1)
Inputs: results/summary.json, closure.json, hybrid.json, classic_vs_ml.json, ablation_classic13.json,
ablation_ml_rangeprior.json.  Also writes dashboard/datasets/ablation.json (paired comparisons).  Standard library only.

Usage (project root):  python3 dashboard/build_method_compare.py results/ --out dashboard/datasets
"""
import argparse
import json
import os
import statistics
from datetime import datetime, timezone

METHODS = [
    # key, Korean label, plain-words label (for the kid-friendly intro), short description
    ("ml_params", "ML 파라미터 회귀", "숫자 13개 바로 맞히기",
     "스펙트럼에서 형상 파라미터 13개를 직접 회귀한 뒤 voxel로 만든 기준선"),
    ("ml_refined", "voxel-ML 단독", "블록 그림 바로 맞히기",
     "스펙트럼에서 물질별 voxel 배치를 직접 예측 (잠재공간 보정 포함)"),
    ("classic", "기존 OCD (사다리꼴)", "사다리꼴이라고 가정하기",
     "사다리꼴 7-파라미터 모델 라이브러리 검색 + RCWA LM 회귀"),
    ("classic13", "기존 OCD + 13-파라미터 회귀 (ML 없음)", "기존 결과에서 모양을 자세히 고치기",
     "고전 OCD 적합 결과에서 출발해 자유형 13-파라미터 RCWA LM (넓은 범위 prior) — 비교 실험 A"),
    ("hybrid", "ML 시작 + ML prior → 13-파라미터 회귀", "블록 그림에서 출발해 고치기 (ML 기준 고정)",
     "voxel-ML 예측을 13-파라미터로 투영, ML로 보정한 prior와 함께 RCWA LM"),
    ("ml13", "ML 시작 + 넓은 prior → 13-파라미터 회귀", "블록 그림에서 출발해 자세히 고치기",
     "voxel-ML 예측을 13-파라미터로 투영, 넓은 범위 prior와 함께 RCWA LM — 비교 실험 B"),
]
FILES = {"classic13": "ablation_classic13.json", "ml13": "ablation_ml_rangeprior.json", "hybrid": "hybrid.json"}


def r4(x):
    return None if x is None else float(f"{x:.4g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="results/")
    ap.add_argument("--out", default="dashboard/datasets")
    a = ap.parse_args()
    J = lambda f: json.load(open(os.path.join(a.results, f), encoding="utf-8"))
    summ, clo, hyb = J("summary.json"), J("closure.json"), J("hybrid.json")
    runs = {k: J(f) for k, f in FILES.items()}
    cvm = J("classic_vs_ml.json")

    sub_rows = clo["methods"]["classic"]["rows"]           # the classic-OCD subset (same rows as hybrid.json)
    assert sorted(sub_rows) == sorted(hyb["rows"]), "hybrid and classic subsets differ"
    n = len(sub_rows)

    def chi2_on_subset(m):
        if m == "classic":
            return statistics.median(clo["methods"]["classic"]["chi2"])
        if m in FILES:
            return runs[m]["closure"]["hybrid"]["chi2_median"]
        per = dict(zip(clo["rows"], clo["methods"][m]["chi2"]))   # closure rows are in chi2 order (F4 fix)
        return statistics.median(per[r] for r in sub_rows)

    def deq(m):
        if m in FILES:
            return runs[m]["methods"]["hybrid"]["D_eq"]["rmse_zpos"]
        return summ["classic_subset"][m]["D_eq_rmse_zpos"]

    # RCWA solves needed per measurement (online) and what has to be prepared offline
    cl_nsim = statistics.mean(p["nsim"] for p in cvm["classic_fit"]["per_sample"])
    lib = cvm["classic_fit"]["lib_size"]
    cost = {
        "ml_params": (0, "학습 DB(RCWA 4000회) + 모델 학습 1회"),
        "ml_refined": (0, "학습 DB(RCWA 4000회) + 모델 학습 1회"),
        "classic": (cl_nsim, f"사다리꼴 라이브러리(RCWA {lib}회), 모델마다 새로"),
        "classic13": (cl_nsim + runs["classic13"]["timing"]["nsim_mean"], f"사다리꼴 라이브러리(RCWA {lib}회), 모델마다 새로"),
        "hybrid": (runs["hybrid"]["timing"]["nsim_mean"], "학습 DB(RCWA 4000회) + 모델 학습 1회"),
        "ml13": (runs["ml13"]["timing"]["nsim_mean"], "학습 DB(RCWA 4000회) + 모델 학습 1회"),
    }
    model = {"ml_params": "자유형 13 (회귀)", "ml_refined": "voxel (모델 없음)", "classic": "사다리꼴 7",
             "classic13": "자유형 13", "hybrid": "자유형 13", "ml13": "자유형 13"}
    uses_ml = {"ml_params": True, "ml_refined": True, "classic": False, "classic13": False, "hybrid": True, "ml13": True}

    rows = []
    for i, (m, ko, kid, desc) in enumerate(METHODS):
        rows.append(dict(method=m, order=i + 1, label_ko=ko, kid_ko=kid, deq_rmse=r4(deq(m)),
                         chi2_median=r4(chi2_on_subset(m)), n=n, model=model[m], uses_ml=uses_ml[m],
                         rcwa_per_meas=r4(cost[m][0]), offline=cost[m][1], description=desc))
    rows.append(dict(method="truth", order=len(METHODS) + 1, label_ko="정답 구조 (노이즈 바닥)", kid_ko="정답",
                     deq_rmse=0.0, chi2_median=r4(hyb["closure"]["truth"]["chi2_median"]), n=n,
                     description="정답 구조의 스펙트럼을 같은 측정값과 비교한 χ² (측정 노이즈만 남은 값)"))

    src = open(os.path.abspath(__file__), encoding="utf-8").read()
    meta = [
        {"label": "설명", "value": "방법 비교 그래프용: 고전 OCD를 적합한 같은 테스트 구조·같은 측정 노이즈에서, "
                                    "방법별 산화막 CD 프로파일 오차(D_eq RMSE, z>0)와 RCWA 폐루프 χ² 중앙값."},
        {"label": "입력 파일", "value": "results/summary.json, results/closure.json, results/hybrid.json, "
                                       "results/classic_vs_ml.json, results/ablation_classic13.json, results/ablation_ml_rangeprior.json"},
        {"label": "부분집합", "value": f"{n}개 테스트 구조 (classic_vs_ml 부분집합)"},
        {"label": "생성 시각", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        {"label": "생성 명령", "value": "python3 dashboard/build_method_compare.py results/ --out dashboard/datasets"},
        {"label": "생성 스크립트 (dashboard/build_method_compare.py)", "value": src, "type": "code", "lang": "python"},
    ]
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "method_compare.json")
    json.dump({"rows": rows, "meta": meta}, open(out, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    for r in rows:
        print(f"{r['method']:<11} D_eq {r['deq_rmse']:>6} nm   chi2 {r['chi2_median']:>8}")
    print("->", out, os.path.getsize(out), "bytes")

    # ---- paired comparisons (same 24 structures): difference of RMS profile error, bootstrap 95% CI
    import random
    per = {"classic": {p["row"]: p["D_eq_rmse_zpos"] for p in cvm["classic_fit"]["per_sample"]}}
    for k in FILES:
        per[k] = {p["row"]: p["D_eq_rmse_zpos"] for p in runs[k]["hybrid_fit"]["per_sample"]}
    rws = list(sub_rows)

    def rms(d, idx):
        return (sum(d[rws[i]] ** 2 for i in idx) / len(idx)) ** 0.5

    rnd = random.Random(0)
    boots = [[rnd.randrange(len(rws)) for _ in rws] for _ in range(5000)]
    full = list(range(len(rws)))
    pairs = [("A_vs_classic", "classic13", "classic", "형상 모델 확장 효과", "기존 OCD + 13-파라미터 (A) − 기존 OCD"),
             ("B_vs_A", "ml13", "classic13", "ML 출발점 효과", "ML 시작 (B) − 기존 결과 시작 (A)"),
             ("hyb_vs_B", "hybrid", "ml13", "ML prior 효과", "ML prior − 넓은 범위 prior (둘 다 ML 시작)")]
    prow = []
    for key, x, y, what, label in pairs:
        d = rms(per[x], full) - rms(per[y], full)
        bs = sorted(rms(per[x], b) - rms(per[y], b) for b in boots)
        lo, hi = bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]
        better = sum(per[x][r] < per[y][r] for r in rws)
        prow.append(dict(pair=key, what=what, label=label, diff=r4(d), ci_lo=r4(lo), ci_hi=r4(hi),
                         significant=bool(lo > 0 or hi < 0), better=better, n=len(rws),
                         verdict=("개선이 통계적으로 확실함" if hi < 0 else "오히려 나빠짐이 통계적으로 확실함" if lo > 0
                                  else "24개 구조로는 차이를 단정할 수 없음")))
    meta2 = [
        {"label": "설명", "value": "같은 24개 테스트 구조에서 두 방법의 샘플별 D_eq RMSE(z>0)를 짝지어 비교: "
                                    "diff = RMS(앞 방법) − RMS(뒤 방법), 음수면 앞 방법이 정확. 95% 신뢰구간은 구조 단위 "
                                    "부트스트랩(5000회, seed 0). better = 앞 방법이 더 정확했던 구조 수."},
        {"label": "입력 파일", "value": "results/classic_vs_ml.json, results/hybrid.json, results/ablation_classic13.json, "
                                       "results/ablation_ml_rangeprior.json"},
        {"label": "비교 실험 실행", "value": "scripts/04_hybrid.py --init classic --prior range (A), "
                                         "--init ml --prior range (B), 기본값 (ML prior)"},
        {"label": "생성 시각", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        {"label": "생성 스크립트 (dashboard/build_method_compare.py)", "value": src, "type": "code", "lang": "python"},
    ]
    out2 = os.path.join(a.out, "ablation.json")
    json.dump({"rows": prow, "meta": meta2}, open(out2, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    for r in prow:
        print(f"{r['pair']:<13} diff {r['diff']:+.3f}  CI [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]  better {r['better']}/{r['n']}  {r['verdict']}")
    print("->", out2, os.path.getsize(out2), "bytes")


if __name__ == "__main__":
    main()
