"""H_fin 레서피 v2 (AOI 방해모수) 제3자 검증 - 빠른 테스트(RCWA 없음, < 30 s). ocd-physics-verifier, 2026-12-19.

    .venv/bin/python -m pytest tests/test_hfin_aoi_verify.py -q

results/dram/hfin/aoi.json · aoi_cases/*.json · v1 JSON에서 수치를 독립 재계산한다.
- 반례 A1(E2 @ 65.04°): M3 = 23.830 인증·오답, M4 = 인증·정답 포함
- M4 요약(10건, 1차 9 → 최종 10, RMSE 0.085, 최대 0.103), AOI 회수(≤ 7 m° / ≤ 12.5 m°)
- χ² 게이트 자유도 N−14, 데이터 χ²(자체 백색화) vs 목적함수(prior 항 분리)
- 선형 위험: 자체 구현 공식으로 aoi.json 블록에서 P(인증 ∧ 오답) 재계산, 검증자 자체 Jacobian 기준값과 대조
- 결함 문서화: full13a2가 레서피 pipeline에서 실행 불가(xfail strict), 독립 노이즈 실현 5개뿐, E4 공칭 차이의 원인

검증자 자체 Jacobian(E3 정답점, 자체 백색화·자체 FD 스텝, AOI 스텝 0.01°, RCWA 28회)과 Monte Carlo(결합분포, 20만 회)
기준값은 reports/verification_hfin.md "v2 (AOI 방해모수) 검증" 절에 있다(REF_* 상수).
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "results", "dram", "hfin")
N_EXT, N_BASE = 392, 245

# 검증자 자체 Jacobian + 결합 Monte Carlo 기준값 (scratch: hv2/jac_aoi.py, hv2/lin.py)
REF_CRB3_EXT_FIXED = 0.1595
REF_CRB3_EXT_FREE = 0.1680
REF_DH_DAOI_EXT_FIXED = -2.856
REF_LAM_EXT = 26621.0
REF_MC_M4_EPS004 = 0.0025          # P(인증 ∧ 오답), M4, ε = 0.04°
REF_MC_M3_EPS004 = 0.1625
REF_SPLIT_MAX = {"phi0_only": 0.079, "phi90_only": 0.093}   # 공유 AOI 모델, 방위 한쪽만 오차, 0.01° 격자 최대(ε = 0.07°)


def _load(p):
    with open(p) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def aoi():
    return _load(os.path.join(D, "aoi.json"))


@pytest.fixture(scope="module")
def cases():
    """v2 M4 대상(A*, E*)만. B*(v2.1, 방위별 AOI, M5)는 bcases fixture."""
    out = {}
    for p in sorted(glob.glob(os.path.join(D, "aoi_cases", "*.json"))):
        if os.path.basename(p)[0] not in "AE":
            continue
        r = _load(p)
        out[r["id"]] = r
    return out


@pytest.fixture(scope="module")
def bcases():
    out = {}
    for p in sorted(glob.glob(os.path.join(D, "aoi_cases", "B*.json"))):
        r = _load(p)
        out[r["id"]] = r
    return out


# ------------------------------------------------------------------------------------------------ 1. 반례 양방향
def test_A1_M3_reproduces_wrong_certificate(cases):
    r = cases["A1"]
    assert r["aoi_meas"] == 65.04 and r["base_case"] == "E2" and r["seed"] == [20261219, 2]
    ce = r["methods"]["M3"]["cert"]
    t = r["truth"]["hfin"]
    assert abs(ce["hfin"] - 23.830) < 0.001                      # 검증자 반례 23.830
    assert abs(ce["ci997"][0] - 23.681) < 0.002 and abs(ce["ci997"][1] - 23.978) < 0.002
    assert ce["certified"] and ce["interval_valid"] and not (ce["ci997"][0] <= t <= ce["ci997"][1])
    assert ce["chi2_red"] < ce["gate"] and ce["n_free"] == 13


def test_A1_M4_certified_and_covers_truth(cases):
    r = cases["A1"]
    e = r["methods"]["M4"]
    ce = e["cert"]
    assert ce["certified"] and ce["interval_valid"] and ce["n_free"] == 14
    assert ce["ci997"][0] <= 24.0 <= ce["ci997"][1]
    assert ce["ci997"][1] - 24.0 > 0.05                             # 경계 여유 0.058 nm (≈1σ)
    assert abs(ce["aoi"]["hat"] - 65.04) < 0.01 and ce["checks"]["aoi_in_spec"]
    # M4 값은 같은 노이즈의 공칭 E2 M4 값과 같다(AOI 오차를 흡수)
    assert abs(ce["hfin"] - cases["E2"]["methods"]["M4"]["cert"]["hfin"]) < 0.005


# ------------------------------------------------------------------------------------------------ 3. 통계
def test_M4_summary_recomputed(cases, aoi):
    err, cert, fp, cov, wrong = [], 0, 0, 0, 0
    for r in cases.values():
        e = r["methods"]["M4"]
        ce = e["cert"]
        t = r["truth"]["hfin"]
        err.append(ce["hfin"] - t)
        c = ce["ci997"][0] <= t <= ce["ci997"][1]
        cert += ce["certified"]
        fp += bool((e.get("first_pass") or {}).get("certified"))
        cov += c
        wrong += bool(ce["certified"] and not c)
    err = np.array(err)
    assert len(err) == 10 and cert == 10 and fp == 9 and cov == 10 and wrong == 0
    rmse, mx = float(np.sqrt(np.mean(err ** 2))), float(np.max(np.abs(err)))
    assert abs(rmse - 0.085) < 0.0005 and abs(mx - 0.103) < 0.0005
    t = aoi["runs"]["table"]["M4"]
    assert abs(t["rmse"] - rmse) < 1e-9 and abs(t["max_abs"] - mx) < 1e-9
    assert (t["n_cert"], t["n_cert_first_pass"], t["n_cert_wrong"], t["n_covered997"]) == (10, 9, 0, 10)


def test_A2_first_pass_refusal_reason(cases):
    e = cases["A2"]["methods"]["M4"]
    assert e["polished"] and e["first_pass"]["certified"] is False
    assert any("starts disagree" in s for s in e["first_pass"]["reasons"])
    assert e["cert"]["certified"] and e["cert"]["checks"]["n_starts_gate"] == 2


def test_aoi_recovery(cases):
    sh, al = [], []
    for r in cases.values():
        a = r["methods"]["M4"]["cert"]["aoi"]
        d = a["hat"] - r["aoi_meas"]
        al.append(abs(d))
        if r["aoi_offset"] != 0:
            sh.append(abs(d))
        assert abs(d) < 2.5 * a["post_sd"], r["id"]                 # 모든 사례 ≤ 2σ_post 수준
    assert len(sh) == 5 and max(sh) < 0.0070                        # 6.9 m°
    assert max(al) < 0.0125                                         # 12.4 m° (E5) — "≤ 12 m°"는 반올림


def test_m4_cases_share_noise_realisations(cases):
    """10건은 독립 시행이 아니다: A1 = E2 노이즈, A2–A5 = E3 노이즈 → 독립 노이즈 실현 5개 (WARN W-V2-2)."""
    seeds = {tuple(r["seed"]) for r in cases.values()}
    assert len(cases) == 10 and len(seeds) == 5


# ------------------------------------------------------------------------------------------------ 4. 게이트 자유도
def test_gate_dof_and_chi2_from_spectra(cases):
    import sys
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    from scipy.stats import chi2
    from test_hfin_slow import _own_whitening          # 문서화된 노이즈 상수로 만든 자체 백색화
    from ocdvox import hfin_recipe as HR
    g14 = chi2.ppf(0.99, N_EXT - 14) / (N_EXT - 14)
    for r in cases.values():
        m = r["spectra"]["measured"]
        mb, mn = np.array(m["base"]), np.array(m["ncs90"])
        Lb, Ln = _own_whitening(mb)
        e = r["methods"]["M4"]
        ce = e["cert"]
        assert ce["n_free"] == 14 and abs(ce["gate"] - g14) < 1e-9
        assert abs(ce["chi2_red"] - ce["chi2"] * N_EXT / (N_EXT - 14)) < 1e-9
        f = r["spectra"]["fit_M4"]
        rb = np.linalg.solve(Lb, (mb - np.array(f["base"])).ravel())
        rn = np.linalg.solve(Ln, (mn - np.array(f["ncs90"])).ravel())
        fits = r["pipelines"]["full13a/ext"]["fits"]
        bf = min(fits, key=lambda x: x["obj"])
        # fit_M4 = LM 최적 끝점의 스펙트럼(재중심화되면 인증점이 아니다: A4, I-V2-1)
        assert abs(float(rb @ rb + rn @ rn) - bf["chi2"] * N_EXT) < 0.05, r["id"]   # 게이트 χ²는 데이터만
        if not ce["recentred"]:
            assert abs(bf["chi2"] - ce["chi2"]) < 1e-9, r["id"]
        for ft in r["pipelines"]["full13a/ext"]["fits"]:                             # 목적함수 = 데이터 + prior(AOI 포함)
            pr = HR.prior_term(np.array(ft["params"]), "full13a")
            assert abs(ft["obj"] - N_EXT * ft["chi2"] - pr) < 1e-4, r["id"]


# ------------------------------------------------------------------------------------------------ 2. 선형 분석
def _p_cert_wrong(blk, eps, N, n_free, aoi_free, spec=0.15):
    """검증자 구현: P(χ² 통과) × P(|ĥ−h| > 3σ_post) × P(|â−65| ≤ spec), 선형-가우스."""
    from scipy.stats import chi2, ncx2, norm
    dof = N - n_free
    g = chi2.ppf(0.99, dof)
    lam = blk["lam_per_deg2"] * eps ** 2
    pp = chi2.cdf(g, dof) if lam < 1e-12 else ncx2.cdf(g, dof, lam)
    b, s, t = blk["dh_daoi"] * eps, blk["samp_sd_h"], 3 * blk["post_sd_h"]
    pw = norm.cdf((-t - b) / s) + norm.sf((t - b) / s)
    ps = 1.0
    if aoi_free:
        m, sa = eps * blk["aoi_resp"], blk["samp_sd_aoi"]
        ps = norm.cdf((spec - m) / sa) - norm.cdf((-spec - m) / sa)
    return pp * pw * ps


def test_linear_table_recomputed_and_matches_own_jacobian(aoi):
    ext = aoi["linear"]["configs"]["ext"]
    b = ext["blocks"]
    for e in (0.03, 0.04, 0.05, 0.07, 0.10):
        row = ext["table"][f"{e:+.2f}"]
        assert abs(_p_cert_wrong(b["post_fixed"], e, N_EXT, 13, False) - row["fixed"]["p_cert_wrong"]) < 1e-6
        assert abs(_p_cert_wrong(b["post_free_sa0.05"], e, N_EXT, 14, True) - row["free"]["p_cert_wrong"]) < 1e-6
    # 검증자 자체 Jacobian 기준값과 대조
    c = ext["crb3_h"]
    assert abs(c["aoi_fixed"] - REF_CRB3_EXT_FIXED) < 0.002 and abs(c["aoi_free_data_only"] - REF_CRB3_EXT_FREE) < 0.002
    assert abs(b["post_fixed"]["dh_daoi"] - REF_DH_DAOI_EXT_FIXED) / 2.86 < 0.02
    assert abs(b["post_fixed"]["lam_per_deg2"] - REF_LAM_EXT) / REF_LAM_EXT < 0.01
    assert abs(ext["table"]["+0.04"]["free"]["p_cert_wrong"] - REF_MC_M4_EPS004) < 0.0007
    assert abs(ext["table"]["+0.04"]["fixed"]["p_cert_wrong"] - REF_MC_M3_EPS004) < 0.01


def test_split_blind_spot_matches_own_mc(aoi):
    sp = aoi["linear"]["configs"]["ext"]["split_aoi"]
    for k, ref in REF_SPLIT_MAX.items():
        v = sp[f"shared/{k}"]["max_p_cert_wrong"]
        assert 0.075 <= v <= 0.095 and abs(v - ref) < 0.007, k        # "0.08–0.09 @ 0.07°"
    # 7.7 (c) "방위 차 ≲ 0.02°"에서도 P는 모델 내 0.0026의 약 3배다
    assert sp["shared/phi90_only"]["table"]["+0.02"]["p_cert_wrong"] > 2.5 * 0.0026


# ------------------------------------------------------------------------------------------------ 결함 문서화
def test_full13a2_runs_through_recipe_helpers():
    """D-V2-1 수정 확인(geom_ops): full13a2의 FD 점·출발점 보정이 동작한다."""
    from ocdvox import dram_recipe as R
    from ocdvox import hfin_recipe as HR
    p = HR.model_params(R.NOMINAL, "full13a2")
    idx = HR.model_free("full13a2")
    pts, den = HR.fd_points(p, idx, "full13a2")
    assert len(pts) == 30 and abs(den[-1] - 2 * HR.AOI_STEP) < 1e-9
    q = HR._feasible_start(p, p, "full13a2")
    assert q.size == 15


def test_nominal_m4_minus_m3_is_aoi_response_except_E4(cases):
    """같은 데이터에서 AOI 자유/고정 추정치 차이는 ρ·σ_h/σ_a·(â−65)로 결정된다(노이즈 재실현 아님).
    E1/E2/E3/E5는 ≤ 0.002 nm로 맞고, E4만 −0.058 nm 벗어난다: 저장된 v1 E4/M3가 LM 끝점 33.910에서
    Δobj < 0.005인 profile 점 33.969로 재중심화된 값이다(W-V2-3)."""
    pol = _load(os.path.join(D, "polish.json"))["results"]
    res = {}
    for e in ("E1", "E2", "E3", "E4", "E5"):
        ce = cases[e]["methods"]["M4"]["cert"]
        c = _load(os.path.join(D, "cases", f"{e}.json"))
        m3 = pol[f"{e}/M3"]["after"] if f"{e}/M3" in pol else c["methods"]["M3"]["cert"]
        a = ce["aoi"]
        pred = a["corr_h"] * (ce["post3"] / 3) / a["post_sd"] * (a["hat"] - 65.0)
        res[e] = (ce["hfin"] - m3["hfin"]) - pred
    for e in ("E1", "E2", "E3", "E5"):
        assert abs(res[e]) < 0.003, (e, res[e])
    assert -0.065 < res["E4"] < -0.05
    m3e4 = _load(os.path.join(D, "cases", "E4.json"))["methods"]["M3"]["cert"]
    assert m3e4["recentred"] and m3e4["best_src"] == "local"


# ------------------------------------------------------------------------------------------------ 5. 회귀
def test_v1_interval_validity_annotation():
    import re
    n, nf = 0, 0
    files = [os.path.join(D, f) for f in ("solve.json", "polish.json", "final_cases.json")]
    files += sorted(glob.glob(os.path.join(D, "cases", "*.json")))
    for p in files:
        s = open(p).read()
        n += len(re.findall(r'"interval_valid": ?(?:true|false)', s))
        nf += len(re.findall(r'"interval_valid": ?false', s))
    assert (n, nf) == (123, 29)


# ------------------------------------------------------------------------------------------------ v2.1: M5 (full13a2)
# 검증자 자체 Jacobian(E3, h 28) 결합 MC: 공유 AOI 모델(M4)의 방위 한쪽 0.07° 오차 편향과 게이트 통과 확률.
# h 28에서만 유효하다(B6, h 40에서는 M4 편향이 −0.04 nm로 E3 선형화 −0.11과 다르다).
REF_M4_BIAS_007 = {"phi0_only": +0.1048, "phi90_only": -0.1101}
REF_M4_PASS_007 = 0.61


@pytest.fixture(scope="module")
def aoi2():
    return _load(os.path.join(D, "aoi2.json"))


@pytest.fixture(scope="module")
def m5cases():
    """methods.M5가 있는 모든 기록(B*, E*): JSON에서 직접 모은다."""
    out = {}
    for p in sorted(glob.glob(os.path.join(D, "aoi_cases", "*.json"))):
        r = _load(p)
        if "M5" in r["methods"]:
            out[r["id"]] = r
    return out


def _aoi_pair(r):
    a = r["aoi_meas"]
    return (float(a[0]), float(a[1])) if isinstance(a, (list, tuple)) else (float(a), float(a))


def test_M5_cases_recomputed(m5cases, aoi2):
    """M5 전 사례: 값·인증·포함·게이트 dof(N−15)·AOI 회수를 기록에서 재계산하고 aoi2.json 요약과 대조."""
    from scipy.stats import chi2
    g15 = chi2.ppf(0.99, N_EXT - 15) / (N_EXT - 15)
    err, fp, cov, cert, wrong = [], 0, 0, 0, 0
    for cid, r in m5cases.items():
        t = r["truth"]["hfin"]
        e = r["methods"]["M5"]
        ce = e["cert"]
        assert ce["n_free"] == 15 and abs(ce["gate"] - g15) < 1e-9, cid                 # dof N − 15 = 377
        assert abs(ce["chi2_red"] - ce["chi2"] * N_EXT / (N_EXT - 15)) < 1e-9, cid
        c = ce["ci997"][0] <= t <= ce["ci997"][1]
        cert += ce["certified"]
        cov += c
        wrong += bool(ce["certified"] and not c)
        fp += bool((e.get("first_pass") or {}).get("certified"))
        if ce["certified"]:
            assert ce["interval_valid"], cid
        a0, a90 = _aoi_pair(r)
        for d, sd in ((ce["aoi"]["hat"] - a0, ce["aoi"]["post_sd"]),
                      (ce["aoi"]["phi90"]["hat"] - a90, ce["aoi"]["phi90"]["post_sd"])):
            assert abs(d) < 2.5 * sd, (cid, d, sd)                                         # AOI 회수 ≤ 2.5 σ_post
        err.append(ce["hfin"] - t)
    err = np.array(err)
    t5 = aoi2["runs"]["table"]["M5"]
    assert sorted(t5["ids"]) == sorted(m5cases)
    assert t5["n"] == len(err)
    assert abs(t5["rmse"] - float(np.sqrt(np.mean(err ** 2)))) < 1e-9
    assert abs(t5["max_abs"] - float(np.max(np.abs(err)))) < 1e-9
    assert (t5["n_cert"], t5["n_cert_first_pass"], t5["n_cert_wrong"], t5["n_covered997"]) == (cert, fp, wrong, cov)
    rows = {r["id"]: r for r in aoi2["runs"]["rows"]}
    for cid, r in m5cases.items():
        assert abs(rows[cid]["M5"]["hfin"] - r["methods"]["M5"]["cert"]["hfin"]) < 1e-9, cid


def test_M5_shifted_equals_same_noise_nominal(m5cases):
    """방위별 AOI 오차 사례(B*)의 M5 값은 같은 노이즈·같은 h의 공칭 M5 값과 0.5 σ68 이내(편향 흡수)."""
    nominal = {}
    for cid, r in m5cases.items():
        a0, a90 = _aoi_pair(r)
        if a0 == a90 == 65.0:
            nominal[(tuple(r["seed"]), r["truth"]["hfin"])] = r["methods"]["M5"]["cert"]
    n = 0
    for cid, r in m5cases.items():
        a0, a90 = _aoi_pair(r)
        if a0 == a90 == 65.0:
            continue
        ref = nominal.get((tuple(r["seed"]), r["truth"]["hfin"]))
        if ref is None:
            continue
        ce = r["methods"]["M5"]["cert"]
        assert abs(ce["hfin"] - ref["hfin"]) < 0.5 * ref["sigma68"], (cid, ce["hfin"], ref["hfin"])
        n += 1
    assert n >= 1


def test_M5_chi2_from_spectra(m5cases):
    import sys
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    from test_hfin_slow import _own_whitening
    from ocdvox import hfin_recipe as HR
    for cid, r in m5cases.items():
        m = r["spectra"]["measured"]
        mb, mn = np.array(m["base"]), np.array(m["ncs90"])
        Lb, Ln = _own_whitening(mb)
        f = r["spectra"]["fit_M5"]
        rb = np.linalg.solve(Lb, (mb - np.array(f["base"])).ravel())
        rn = np.linalg.solve(Ln, (mn - np.array(f["ncs90"])).ravel())
        fits = r["pipelines"]["full13a2/ext"]["fits"]
        bf = min(fits, key=lambda x: x["obj"])
        assert abs(float(rb @ rb + rn @ rn) - bf["chi2"] * N_EXT) < 0.05, cid
        for ft in fits:
            assert abs(ft["obj"] - N_EXT * ft["chi2"] - HR.prior_term(np.array(ft["params"]), "full13a2")) < 1e-4


def _phi_only_kind(r):
    a0, a90 = _aoi_pair(r)
    if a0 == 65.0 and a90 != 65.0:
        return "phi90_only", a90 - 65.0
    if a90 == 65.0 and a0 != 65.0:
        return "phi0_only", a0 - 65.0
    return None, 0.0


def test_M4_B_bias_matches_own_linear(bcases, cases):
    """M4(공유 AOI)의 E3 노이즈(h 28) B 사례 값 = 같은 노이즈 공칭 E3/M4 값 + 검증자 MC 편향 × (ε / 0.07).
    선형화점(h 28)에서만 검사한다."""
    n = 0
    for cid, r in bcases.items():
        if r["base_case"] != "E3" or "M4" not in r["methods"]:
            continue
        kind, eps = _phi_only_kind(r)
        if kind is None:
            continue
        nom = cases[r["base_case"]]["methods"]["M4"]["cert"]["hfin"]
        ce = r["methods"]["M4"]["cert"]
        assert abs(ce["hfin"] - (nom + REF_M4_BIAS_007[kind] * eps / 0.07)) < 0.01, cid
        n += 1
    assert n >= 3


def test_B_cases_noise_bookkeeping(bcases, m5cases):
    """각 B 사례의 seed = 기반 E 사례의 seed. M5 사례의 독립 노이즈 실현 수는 seed 종류 수다(JSON에서 계산).
    E3 노이즈의 B 사례에서 M4가 모두 χ²로 거부된 것은 '전형'이 아니다: 0.07° 방위 오차의 통과 확률 ≈ 0.61."""
    for cid, r in bcases.items():
        base = _load(os.path.join(D, "cases", f"{r['base_case']}.json"))
        assert r["seed"] == base["seed"], cid
    seeds = {tuple(r["seed"]) for r in m5cases.values()}
    hs = {r["truth"]["hfin"] for r in m5cases.values()}
    assert len(seeds) == len({tuple(_load(os.path.join(D, "cases", f"{r.get('base_case', cid)}.json"))["seed"])
                               for cid, r in m5cases.items()})
    assert len(seeds) < len(m5cases)              # 사례 수 > 독립 노이즈 수 (보고 시 병기 필요)
    assert min(hs) <= 18.0 and max(hs) >= 40.0
    e3m4 = [r["methods"]["M4"]["cert"] for r in bcases.values() if r["base_case"] == "E3" and "M4" in r["methods"]]
    assert e3m4 and all(not c["certified"] for c in e3m4)
    assert REF_M4_PASS_007 > 0.5
