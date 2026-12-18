"""H_fin recipe v2 (AOI nuisance, interval validity, single-start flag, stage 5) - fast tests, no RCWA.

    .venv/bin/python -m pytest tests/test_hfin_aoi.py -q
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "results", "dram", "hfin")


def _cert(chi2_mean, n_starts=2, model="full13a", aoi=65.0, min_starts=1, spread=0.0):
    from ocdvox import dram_recipe as R
    from ocdvox import hfin_recipe as HR
    idx = HR.model_free(model)
    p = HR.model_params(R.NOMINAL, model, aoi)
    starts = []
    for k in range(n_starts):
        q = p.copy()
        q[HR.H] += k * spread
        starts.append(dict(name=f"s{k}", params=q, obj=100.0 + k * 1e-3, chi2=chi2_mean))
    n = len(idx)
    F = np.eye(n) * 1e4
    Fp = F + np.eye(n)
    return HR.certify(starts, None, "ext", model, F, Fp, idx, min_starts=min_starts)


def test_aoi_model_vectors():
    from ocdvox import dram_recipe as R
    from ocdvox import hfin_recipe as HR
    assert HR.IA == 13 and HR.n_model("full13a") == 14 and HR.n_model("full13") == 13
    p = HR.model_params(R.NOMINAL, "full13a")
    assert p.size == 14 and p[13] == HR.AOI_NOMINAL
    assert np.array_equal(HR.geom(p), R.NOMINAL)
    mu, sd = HR.model_prior("full13a")
    assert mu[13] == 65.0 and sd[13] == HR.AOI_PRIOR_SIGMA
    pts, den = HR.fd_points(p, HR.model_free("full13a"), "full13a")
    assert len(pts) == 28 and abs(den[-1] - 2 * HR.AOI_STEP) < 1e-9
    assert HR.chi2_gate("ext", 14) > HR.chi2_gate("ext", 13)          # dof 378 vs 379


def test_interval_invalid_when_chi2_gate_fails():
    ok = _cert(1.0)
    bad = _cert(1.5)
    assert ok["interval_valid"] and ok["certified"]
    assert not bad["interval_valid"] and not bad["certified"]
    assert any("INTERVAL INVALID" in n for n in bad["notes"])


def test_single_start_flag_and_refusal():
    one = _cert(1.0, n_starts=1, min_starts=1)
    assert one["certified"] and one["checks"]["single_start"] and one["checks"]["starts_agree"] is None
    assert any("SINGLE START" in n for n in one["notes"])
    two = _cert(1.0, n_starts=1, min_starts=2)
    assert not two["certified"] and "single start" in two["reasons"][0]


def test_aoi_out_of_spec_is_refused():
    from ocdvox import hfin_recipe as HR
    inside = _cert(1.0, aoi=65.0 + 0.9 * HR.AOI_SPEC)
    outside = _cert(1.0, aoi=65.0 + 1.1 * HR.AOI_SPEC)
    assert inside["certified"] and inside["checks"]["aoi_in_spec"]
    assert not outside["certified"] and not outside["checks"]["aoi_in_spec"]
    assert abs(outside["aoi"]["offset"] - 1.1 * HR.AOI_SPEC) < 1e-9


def test_polish_rule():
    from ocdvox import hfin_recipe as HR
    assert HR.polish_eligible(dict(certified=False, chi2_red=1.2, gate=1.18))
    assert not HR.polish_eligible(dict(certified=False, chi2_red=1.8, gate=1.18))
    assert not HR.polish_eligible(dict(certified=True, chi2_red=1.0, gate=1.18))


# ------------------------------------------------------------------------------------------------ results
@pytest.fixture(scope="module")
def aoi():
    p = os.path.join(D, "aoi.json")
    if not os.path.exists(p):
        pytest.skip("no aoi.json")
    with open(p) as f:
        return json.load(f)


def test_linear_reproduces_verifier_blind_spot(aoi):
    ext = aoi["linear"]["configs"]["ext"]
    fixed = ext["blocks"]["post_fixed"]
    assert abs(fixed["dh_daoi"] - (-2.87)) < 0.05                      # verifier: -2.87 nm/deg
    assert abs(fixed["lam_per_deg2"] - 26537) / 26537 < 0.01          # verifier: 26 537 eps^2
    t = ext["table"]
    assert abs(t["+0.04"]["fixed"]["p_cert_wrong"] - 0.16) < 0.01      # verifier: 0.16 / 0.20
    assert abs(t["+0.05"]["fixed"]["p_cert_wrong"] - 0.20) < 0.01


def test_linear_aoi_free_removes_blind_spot(aoi):
    for cfg in ("base", "ext"):
        r = aoi["linear"]["configs"][cfg]
        free = r["curve"]["free"]
        eps = np.asarray(r["curve"]["eps"])
        pcw = np.array([x["p_cert_wrong"] for x in free])
        assert np.all(pcw <= 0.0035), cfg                          # in-model level 0.0026 (= 0.99 x 0.0027)
        assert np.all(np.abs([x["bias_h"] for x in free])[np.abs(eps) <= 0.15] < 0.01), cfg
    ext = aoi["linear"]["configs"]["ext"]["crb3_h"]
    assert ext["aoi_free_prior"] < 0.60 and ext["aoi_free_data_only"] < 0.60     # 1a TMU target
    assert ext["increase_pct"] < 10


def test_direct_runs_no_certified_wrong_with_aoi(aoi):
    if "runs" not in aoi:
        pytest.skip("runs not summarised")
    rows = aoi["runs"]["rows"]
    for r in rows:
        for m in ("M4", "M2a"):
            if m in r:
                assert not r[m]["certified_wrong"], (r["id"], m)
                if r[m]["certified"]:
                    assert abs(r[m]["aoi_hat"] - r["aoi_meas"]) < 0.03, (r["id"], m)


def test_two_aoi_model_vectors_and_split_linear(aoi):
    """full13a2 (AOI at phi = 0 and at phi = 90): 15-vector; the linear split analysis shows the shared-AOI blind
    spot for an azimuth-dependent AOI error and its removal by the split model."""
    from ocdvox import dram_recipe as R
    from ocdvox import hfin_recipe as HR
    p = HR.model_params(R.NOMINAL, "full13a2")
    assert p.size == 15 and HR.model_free("full13a2") == list(range(15))
    assert HR.aoi_angles(np.append(R.NOMINAL, [65.1, 64.9]), "ext") == ((0.0, 0.0), (65.1, 0.0), (64.9, 90.0))
    with pytest.raises(ValueError):
        HR.ops_for("base", "full13a2")
    sp = aoi["linear"]["configs"]["ext"]["split_aoi"]
    assert sp["shared/phi90_only"]["max_p_cert_wrong"] > 0.05              # residual blind spot of full13a
    for k in ("split/common", "split/phi0_only", "split/phi90_only"):
        assert sp[k]["max_p_cert_wrong"] < 0.0035, k
    assert sp["split/common"]["post3_h"] < 0.60


def test_full13a2_direct_runs():
    """B1-B4 (E3 noise, azimuth-dependent AOI errors): M5 certified + covered in all; M4 biased as predicted."""
    p = os.path.join(D, "aoi2.json")
    if not os.path.exists(p):
        pytest.skip("no aoi2.json")
    rows = {r["id"]: r for r in json.load(open(p))["runs"]["rows"]}
    for cid in ("B1", "B2", "B3", "B4"):
        m5 = rows[cid]["M5"]
        assert m5["certified"] and m5["covered997"] and not m5["certified_wrong"], cid
        assert abs(m5["hfin"] - 28.09) < 0.02, cid
        assert abs(m5["aoi_err"]) < 0.015 and abs(m5["aoi_err_phi90"]) < 0.015, cid
    for cid, pred in (("B1", 27.98), ("B2", 28.20), ("B3", 28.20)):
        m4 = rows[cid]["M4"]
        assert abs(m4["hfin"] - pred) < 0.02 and not m4["certified_wrong"], cid
        assert m4["interval_valid"] is (m4["chi2_red"] <= m4["gate"]), cid


def test_full13a2_over_hfin_range():
    """M5 (full13a2) over h 18-40 nm: E1/E2/E4/E5 nominal (own noise) + B5 (h 18) / B6 (h 40) with a phi=90 AOI error:
    all certified on the first pass, covered, AOIs recovered within 2 sigma_post; E*.json keep their M4 entries."""
    p = os.path.join(D, "aoi2.json")
    if not os.path.exists(p):
        pytest.skip("no aoi2.json")
    a = json.load(open(p))
    rows = {r["id"]: r for r in a["runs"]["rows"]}
    if "B5" not in rows:
        pytest.skip("h-range M5 runs not present")
    for cid in ("E1", "E2", "E4", "E5", "B5", "B6"):
        m5 = rows[cid]["M5"]
        assert m5["certified"] and m5["first_pass_certified"] and m5["covered997"], cid
        assert abs(m5["aoi_err"]) < 2 * 0.0095 and abs(m5["aoi_err_phi90"]) < 2 * 0.0068, cid
        assert "M4" in rows[cid], cid
    t = a["runs"]["table"]["M5"]
    assert t["n"] == 10 and t["n_cert_first_pass"] == 10 and t["n_cert_wrong"] == 0
    assert "saved" in a["linear_prediction_B5B6"]
