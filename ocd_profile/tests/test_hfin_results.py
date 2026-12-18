"""H_fin certified recipe (SPEC v3.2 D4) - verifier tests (ocd-physics-verifier).

Fast (< 60 s, no RCWA): every headline number is recomputed from the per-case data in results/dram/hfin/, the
chi2 gate quantile is recomputed from scipy, the certificate is replayed on the stored profile points, and the
measurement noise is regenerated from the documented instrument model + seed rule.

    .venv/bin/python -m pytest tests/test_hfin_results.py -q
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest
from scipy.stats import chi2 as C2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "results", "dram", "hfin")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(D, "solve.json")), reason="no hfin results")

IN_MODEL = ("E1", "E2", "E3", "E4", "E5", "T1", "T2", "T3", "T4", "S3")
SEED0 = 20261219


# ------------------------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def solve():
    with open(os.path.join(D, "solve.json")) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def polish():
    with open(os.path.join(D, "polish.json")) as f:
        return json.load(f)["results"]


@pytest.fixture(scope="module")
def final_cases():
    with open(os.path.join(D, "final_cases.json")) as f:
        return json.load(f)["entries"]


@pytest.fixture(scope="module")
def cases():
    out = {}
    for fn in os.listdir(os.path.join(D, "cases")):
        with open(os.path.join(D, "cases", fn)) as f:
            out[fn[:-5]] = json.load(f)
    return out


def _cases_by_id(solve):
    return {c["id"]: c for c in solve["cases"]}


def _final_cert(cid, m, solve, polish):
    """Final (post-polish) certificate of method m (M2 / M3) for case cid."""
    k = f"{cid}/{m}"
    if k in polish:
        return polish[k]["after"]
    return _cases_by_id(solve)[cid]["methods"][m]["cert"]


def _final_err(cid, m, solve, polish):
    k = f"{cid}/{m}"
    if m in ("M2", "M3") and k in polish:
        return polish[k]["err_after"]
    return _cases_by_id(solve)[cid]["methods"][m]["err"]


def _rmse(e):
    e = np.asarray(e, float)
    return float(np.sqrt(np.mean(e ** 2)))


# ------------------------------------------------------------------------------------------------ 1. statistics
def test_in_model_set_is_E_T_S3(solve):
    ids = [c["id"] for c in solve["cases"] if c["kind"] in ("E", "T", "S3")]
    assert tuple(ids) == IN_MODEL


@pytest.mark.parametrize("m, rmse, max_abs, tol", [("M0", 0.83, None, 0.005), ("M1", 2.14, None, 0.005),
                                                   ("M2", 0.142, 0.374, 0.001), ("M3", 0.050, 0.099, 0.001)])
def test_headline_rmse_max_recomputed(solve, polish, m, rmse, max_abs, tol):
    e = [_final_err(c, m, solve, polish) for c in IN_MODEL]
    assert abs(_rmse(e) - rmse) < tol
    if max_abs is not None:
        assert abs(np.max(np.abs(e)) - max_abs) < tol
    if m in ("M2", "M3"):
        s = solve["final_after_polish"]["summary"]["in_model"][m]
        assert abs(s["rmse"] - _rmse(e)) < 1e-9
        assert abs(s["three_sigma"] - 3 * _rmse(e)) < 1e-9
        assert abs(s["max_abs"] - np.max(np.abs(e))) < 1e-9


def test_err_is_value_minus_truth_parameter(solve, polish):
    """err = h_fin(reported parameter) - h_fin(true parameter) for every method / case."""
    for c in solve["cases"]:
        t = c["truth"]["hfin"]
        assert abs(t - c["truth"]["params"][9]) < 1e-6
        for m, v in c["methods"].items():
            assert abs(v["err"] - (v["hfin"] - t)) < 1e-9, (c["id"], m)
    for k, r in polish.items():
        assert abs(r["err_after"] - (r["after"]["hfin"] - r["truth"])) < 1e-9, k


def test_certification_rate_and_coverage(solve, polish):
    """M3 10/10, M2 9/10 (T1 refused); every certified interval covers the truth (in-model)."""
    n_cert = {}
    for m in ("M2", "M3"):
        cert, cov = [], []
        for cid in IN_MODEL:
            ce = _final_cert(cid, m, solve, polish)
            t = _cases_by_id(solve)[cid]["truth"]["hfin"]
            cert.append(bool(ce["certified"]))
            cov.append(ce["ci997"][0] <= t <= ce["ci997"][1])
            assert (ce.get("hfin_reported") is None) == (not ce["certified"]) or "hfin_reported" not in ce
        n_cert[m] = sum(cert)
        assert all(cov), m
        s = solve["final_after_polish"]["summary"]["in_model"][m]
        assert s["n_cert"] == sum(cert) and abs(s["coverage997"] - np.mean(cov)) < 1e-12
    assert n_cert == {"M2": 9, "M3": 10}
    assert not _final_cert("T1", "M2", solve, polish)["certified"]


def test_pre_polish_certification_was_lower(solve):
    """Headline 10/10 is a POST-polish number; the stage-4 recipe certified M3 5/10, M2 8/10."""
    c = _cases_by_id(solve)
    pre = {m: sum(c[i]["methods"][m]["cert"]["certified"] for i in IN_MODEL) for m in ("M2", "M3")}
    assert pre == {"M2": 8, "M3": 5}


def test_final_rows_match_sources(solve, polish):
    rows = solve["final_after_polish"]["rows"]
    c = _cases_by_id(solve)
    for r in rows:
        k = f"{r['id']}/{r['method']}"
        src = polish[k]["after"] if r["source"] == "polish" else c[r["id"]]["methods"][r["method"]]["cert"]
        assert (r["source"] == "polish") == (k in polish), k
        assert abs(r["hfin"] - src["hfin"]) < 1e-9 and r["certified"] == src["certified"], k
        assert np.allclose(r["ci997"], src["ci997"], atol=1e-9), k
        assert (r["hfin_reported"] is None) == (not r["certified"]), k


def test_final_cases_match_polish(polish, final_cases):
    assert set(final_cases) == set(polish)
    for k, e in final_cases.items():
        r = polish[k]
        # params are stored with 6 decimals -> err agrees to ~1e-6
        assert abs(e["err"] - r["err_after"]) < 2e-6, k
        assert np.allclose(e["params"], r["params_after"], atol=1e-12), k
        assert e["certified"] == r["after"]["certified"], k
        assert e["covered997"] == r["covered997_after"], k


def _boot(ea, eb, B=5000, seed=0):
    ea, eb = np.asarray(ea, float), np.asarray(eb, float)
    rng = np.random.default_rng(seed)
    n = ea.size
    ds = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        ds.append(np.sqrt(np.mean(ea[i] ** 2)) - np.sqrt(np.mean(eb[i] ** 2)))
    return float(np.sqrt(np.mean(ea ** 2)) - np.sqrt(np.mean(eb ** 2))), np.percentile(ds, [2.5, 97.5])


def test_paired_bootstrap_M3_minus_M1(solve, polish):
    e3 = [_final_err(c, "M3", solve, polish) for c in IN_MODEL]
    e1 = [_final_err(c, "M1", solve, polish) for c in IN_MODEL]
    d, ci = _boot(e3, e1)
    assert abs(d - (-2.09)) < 0.005
    assert abs(ci[0] - (-2.84)) < 0.005 and abs(ci[1] - (-1.12)) < 0.005
    b = solve["final_after_polish"]["bootstrap_in_model"]["M3_vs_M1"]
    assert abs(b["diff_rmse"] - d) < 1e-9 and np.allclose(b["ci95"], ci, atol=1e-9)


# ------------------------------------------------------------------------------------------------ 2. chi2 gate
def test_gate_quantile_and_dof():
    from ocdvox import hfin_recipe as HR
    assert HR.n_points("base") == 5 * 49 == 245 and HR.n_points("ext") == 8 * 49 == 392
    for cfg, dof, val in (("base", 232, 1.22858), ("ext", 379, 1.17671)):
        g = HR.chi2_gate(cfg, 13)
        assert abs(g - C2.ppf(0.99, dof) / dof) < 1e-12
        assert abs(g - val) < 1e-5
    assert abs(HR.chi2_gate("base", 9) - C2.ppf(0.99, 236) / 236) < 1e-12      # classic9 (S2)


def test_chi2_red_and_gate_consistent(solve, polish):
    """chi2_red = chi2_mean * N / (N - n_free); gate = ppf(0.99, N - n_free) / (N - n_free); criterion 1 agrees."""
    certs = []
    for c in solve["cases"]:
        for m, v in c["methods"].items():
            if "cert" in v:
                certs.append((c["id"], m, v["cert"]))
    certs += [(k, "polish", r["after"]) for k, r in polish.items()]
    for cid, m, ce in certs:
        cfg = "ext" if ce["gate"] < 1.2 else "base"
        n_free = 9 if m in ("M2c", "M3c") else 13
        N = 392 if cfg == "ext" else 245
        assert abs(ce["gate"] - C2.ppf(0.99, N - n_free) / (N - n_free)) < 1e-9, (cid, m)
        assert abs(ce["chi2_red"] - ce["chi2"] * N / (N - n_free)) < 1e-9, (cid, m)
        assert ce["checks"]["chi2_gate"] == (ce["chi2_red"] <= ce["gate"]), (cid, m)
        assert ce["certified"] == (len(ce["reasons"]) == 0), (cid, m)


# ------------------------------------------------------------------------------------------------ 3. noise / truth
def _base_cov(s):
    """Independent instrument covariance (5W x 5W) from the documented constants (spectra module docstring)."""
    from ocdvox import dram_spectra as gs
    from ocdvox import spectra as sp
    W = s.shape[1]
    x = sp._xnorm(np.linspace(gs.WAVELENGTHS[0], gs.WAVELENGTHS[-1], W))
    w = np.empty_like(s)
    w[:2] = sp.REL_R * np.abs(s[:2]) + sp.ABS_R
    w[2:] = sp.ABS_NCS
    G = np.zeros((5, W, 8))
    G[:2, :, 0] = s[:2] * sp.GAIN0
    G[:2, :, 1] = s[:2] * sp.GAIN1 * x
    for j, c in enumerate((2, 3, 4)):
        G[c, :, 2 + 2 * j] = sp.CORR0
        G[c, :, 3 + 2 * j] = sp.CORR1 * x
    G = G.reshape(-1, 8)
    return np.diag(w.ravel() ** 2) + G @ G.T


def _ncs_cov(W):
    from ocdvox import dram_spectra as gs
    from ocdvox import spectra as sp
    x = sp._xnorm(np.linspace(gs.WAVELENGTHS[0], gs.WAVELENGTHS[-1], W))
    G = np.zeros((3 * W, 6))
    for j in range(3):
        G[j * W:(j + 1) * W, 2 * j] = sp.CORR0
        G[j * W:(j + 1) * W, 2 * j + 1] = sp.CORR1 * x
    return np.eye(3 * W) * sp.ABS_NCS ** 2 + G @ G.T


def _chi2_sum(meas, model, cfg):
    mb, sb = np.asarray(meas["base"]), np.asarray(model["base"])
    r = (mb - sb).ravel()
    q = float(r @ np.linalg.solve(_base_cov(mb), r))
    if cfg == "ext":
        r = (np.asarray(meas["ncs90"]) - np.asarray(model["ncs90"])).ravel()
        q += float(r @ np.linalg.solve(_ncs_cov(mb.shape[1]), r))
    return q


def test_noise_regenerated_from_instrument_model_and_seed(cases):
    """meas = spectra.add_noise(true) with rng = default_rng([20261219, case_seed]); base first, then phi=90 NCS."""
    from ocdvox import spectra as sp
    seeds = dict(E1=1, E2=2, E3=3, E4=4, E5=5, T1=101, T2=102, T3=103, T4=104, S1=3, S3=300)
    for cid, sd in seeds.items():
        c = cases[cid]
        assert c["seed"] == [SEED0, sd], cid
        t, m = c["spectra"]["true"], c["spectra"]["measured"]
        tb, tn = np.asarray(t["base"]), np.asarray(t["ncs90"])
        rng = np.random.default_rng([SEED0, sd])
        nb = sp.add_noise(tb, rng)
        nn = sp.add_noise(np.concatenate([tb[:2], tn]), rng)[2:]
        assert np.max(np.abs(nb - np.asarray(m["base"]))) < 2e-6, cid      # JSON stores 6 decimals
        assert np.max(np.abs(nn - np.asarray(m["ncs90"]))) < 2e-6, cid


def test_t90_whitening_equals_direct_ncs_covariance(cases):
    """pack(): phi=90 rows transformed so that the engine's ABS_NCS weighting equals the full NCS covariance."""
    from ocdvox import hfin_recipe as HR
    from ocdvox.recipe import Whitener
    c = cases["E3"]
    m, t = c["spectra"]["measured"], c["spectra"]["true"]
    ym, yt = HR.pack(m, "ext"), HR.pack(t, "ext")
    rw = Whitener(ym)(ym - yt)
    assert abs(float(rw @ rw) - _chi2_sum(m, t, "ext")) < 1e-6 * float(rw @ rw)
    u = HR.unpack(ym, "ext")
    assert np.allclose(u["ncs90"], m["ncs90"], atol=1e-12)


def test_T_cases_from_db_test_split(cases):
    path = os.path.join(ROOT, "data", "dram", "db.npz")
    if not os.path.exists(path):
        pytest.skip("no DRAM DB")
    d = np.load(path)
    for cid in ("T1", "T2", "T3", "T4"):
        i = cases[cid]["db_index"]
        assert int(d["split"][i]) == 2, cid
        assert np.max(np.abs(d["params"][i] - np.asarray(cases[cid]["truth"]["params"]))) < 1e-5, cid


def test_T1_base_refusal_is_noise_false_alarm(cases, polish):
    """T1 base: the TRUE structure itself has chi2_sum 307.8 on 245 points (P = 0.004) -> the refusal is the 1 %
    type-I error of the gate, not an optimisation failure (fit chi2_sum 289.6 < truth 307.8)."""
    c = cases["T1"]
    q_true = _chi2_sum(c["spectra"]["measured"], c["spectra"]["true"], "base")
    assert 300 < q_true < 315
    assert C2.sf(q_true, 245) < 0.01
    q_fit = polish["T1/M2"]["after"]["chi2"] * 245
    assert q_fit < q_true
    assert q_fit > C2.ppf(0.99, 232)                       # refused


def test_S1_refusal_is_aoi_signal_not_noise(cases):
    """S1 has E3's noise draw: the truth at the MEASURED AOI fits as well as E3 (pure noise), the 65 deg model at the
    true parameters misfits by +248 (base) / +1173 (ext) -> the S1 chi2 excess is the AOI error.  Independent of T1."""
    e3, s1 = cases["E3"], cases["S1"]
    for cfg in ("base", "ext"):
        q_e3 = _chi2_sum(e3["spectra"]["measured"], e3["spectra"]["true"], cfg)
        q_s1_own = _chi2_sum(s1["spectra"]["measured"], s1["spectra"]["true"], cfg)
        q_s1_model = _chi2_sum(s1["spectra"]["measured"], e3["spectra"]["true"], cfg)
        assert abs(q_s1_own - q_e3) < 1.0
        assert q_s1_model - q_e3 > (200 if cfg == "base" else 1000)


def test_S1_base_refusal_is_marginal(solve, polish):
    """S1 base passes / fails the gate by 0.014 in chi2_red: with lambda ~ 59 the pass probability over noise draws is
    ~0.43 (scipy ncx2) - the base refusal is not robust (WARN in reports/verification_hfin.md)."""
    from scipy.stats import ncx2
    ce = polish["S1/M2"]["after"]
    assert 0 < ce["chi2_red"] - ce["gate"] < 0.02
    lam = (polish["S1/M2"]["after"]["chi2"] - polish["E3/M2"]["after"]["chi2"]) * 245
    p_pass = ncx2.cdf(C2.ppf(0.99, 232), 232, lam)
    assert 0.3 < p_pass < 0.55


# ------------------------------------------------------------------------------------------------ 4. certificate replay
def _obj(params, chi2_mean, cfg, model):
    from ocdvox import hfin_recipe as HR
    return HR.objective(chi2_mean, np.asarray(params, float), cfg, model)


def _replay(pl, q=0.99, crb_sd=None, post_sd=None):
    """certify() on the stored stage-4 points of one pipeline (fits, local profile, wide grid).  F / Fp are diagonal
    surrogates reproducing the stored CRB and posterior sd of h_fin (only those enter certify)."""
    from ocdvox import hfin_recipe as HR
    cfg, model = pl["config"], pl["model"]
    idx = HR.model_free(model)
    kh = idx.index(HR.H)
    crb = pl["crb_sd"] if crb_sd is None else crb_sd
    post = pl["cert"]["post3"] / 3 if post_sd is None else post_sd
    F = np.eye(len(idx))
    F[kh, kh] = 1 / crb ** 2
    Fp = np.eye(len(idx))
    Fp[kh, kh] = 1 / post ** 2
    starts = [dict(name=f["name"], params=np.asarray(f["params"]), obj=f["obj"], chi2=f["chi2"]) for f in pl["fits"]]

    def pts(lst):
        return [dict(h=p["h"], params=np.asarray(p["params"]), chi2=p["chi2"],
                     obj=_obj(p["params"], p["chi2"], cfg, model)) for p in lst]
    prof = pts(pl["profile"]) if pl["cert"]["profile_kind"] != "linear" else None
    wide = pts(pl["wide"]) if pl["wide"] else None
    return HR.certify(starts, prof, cfg, model, F, Fp, idx, wide=wide, q=q)


def test_certify_replay_reproduces_stored_certificates(cases):
    n = 0
    for cid, c in cases.items():
        for key, pl in c["pipelines"].items():
            r = _replay(pl)
            ce = pl["cert"]
            assert r["certified"] == ce["certified"], (cid, key)
            assert np.allclose(r["ci997"], ce["ci997"], atol=2e-4), (cid, key, r["ci997"], ce["ci997"])
            assert abs(r["hfin"] - ce["hfin"]) < 1e-5, (cid, key)
            n += 1
    assert n == 2 * 11 + 2 + 2          # 11 cases x full13 base/ext + classic9 base/ext in E3.json and S2.json


def test_crossings_exact_for_quadratic_profile():
    from ocdvox import hfin_recipe as HR
    h0, s = 28.0, 0.05
    hs = h0 + s * np.array([-3.5, -2, -1, 0, 1, 2, 3.5])
    d = ((hs - h0) / s) ** 2
    cr = HR._crossings(hs, np.sign(hs - h0) * np.sqrt(d), h0)
    assert np.allclose(cr[1.0][:2], [h0 - s, h0 + s], atol=1e-12)
    assert np.allclose(cr[3.0][:2], [h0 - 3 * s, h0 + 3 * s], atol=1e-12)
    assert all(cr[3.0][2:])


def test_S2_refusal_rests_on_chi2_gate(cases, monkeypatch):
    """Drop criterion 1 (gate -> ~infinite): S2 classic9/base is refused ONLY because Delta chi2 at the last local grid
    point (+2.5 sigma_crb) is 6.99 < 9 (grid too narrow for sigma_profile/sigma_crb = 1.43).  The other criteria pass
    a value 0.90 nm (~6 sigma) off with a 3 sigma interval that excludes the truth."""
    from ocdvox import hfin_recipe as HR
    pl = cases["S2"]["pipelines"]["classic9/base"]
    assert not _replay(pl)["certified"]
    monkeypatch.setattr(HR, "chi2_gate", lambda config, n_free, q=0.99: np.inf)
    r = _replay(pl)
    assert r["checks"]["chi2_gate"]
    assert r["checks"]["starts_agree"] and r["checks"]["ratio"] and r["checks"]["wide_unimodal"]
    assert r["checks"]["profile_monotone"] and not r["checks"]["profile_closed"]
    assert len(r["reasons"]) == 1 and "not closed" in r["reasons"][0]
    assert r["hfin"] - 28.0 < -0.85 and r["ci997"][1] < 28.0


def test_single_start_makes_criterion4_vacuous(cases):
    """With one gate-passing start equal to the minimum, |h_start - h_hat| = 0 -> criterion 4 passes trivially."""
    singles = [(cid, k) for cid, c in cases.items() for k, pl in c["pipelines"].items()
               if pl["cert"]["checks"].get("n_starts_gate") == 1 and pl["cert"]["certified"]]
    assert ("S3", "full13/ext") in singles and ("S3", "full13/base") in singles
    for cid, k in singles:
        assert cases[cid]["pipelines"][k]["cert"]["start_spread"] == 0.0


def test_T_base_certified_without_profile_likelihood(solve):
    """T2-T4 / M2 were certified with criterion 2 replaced by the linear CRB interval and no wide grid."""
    c = _cases_by_id(solve)
    for cid in ("T2", "T3", "T4"):
        ce = c[cid]["methods"]["M2"]["cert"]
        assert ce["certified"] and ce["profile_kind"] == "linear"
        assert ce["checks"]["profile_closed"] is None and ce["checks"]["wide_unimodal"] is None


# ------------------------------------------------------------------------------------------------ 5. H_fin definitions
def test_levelset_crosscheck(solve, final_cases):
    """|H_fin(level set of voxelize(p)) - p[h_fin]| over all reported M1/M2/M3 values: <= 2.52e-4 nm."""
    vals = []
    c = _cases_by_id(solve)
    for cid, rec in c.items():
        for m, v in rec["methods"].items():
            if m in ("M1", "M2", "M3", "M2c", "M3c"):
                k = f"{cid}/{m}"
                vals.append(abs(final_cases[k]["sdf_check"] if k in final_cases else v["sdf_check"]))
    assert max(vals) < 2.6e-4


def test_truth_hfin_three_definitions_agree(solve):
    for rec in solve["cases"]:
        t = rec["truth"]
        assert abs(t["hfin_sdf"] - t["hfin"]) < 2e-4, rec["id"]
        assert abs(t["hfin_voxel"] - t["hfin"]) < 2e-3, rec["id"]              # max 1.61e-3 (S3)
        assert abs(t["hfin_true_metrics"] - t["hfin"]) < 2.5e-3, rec["id"]     # max 2.06e-3 (T4)
