"""H_fin certified recipe (SPEC v3.2 D4) - slow RCWA verification (ocd-physics-verifier).  Skipped unless HFIN_SLOW=1.

    HFIN_SLOW=1 .venv/bin/python -m pytest tests/test_hfin_slow.py -q -s        # ~8 min, 4 worker processes

1. test_independent_profile_E3_ext: verifier's own profile likelihood of h_fin for E3 / M3 (ext).  Only the forward
   model (hfin_recipe.run_task "jones" -> channels_from_jones) is shared with the recipe: own measurement regeneration,
   own whitening from the documented noise constants (no pack / T90), own central-difference Jacobian with own steps,
   own LM over the other 12 parameters.  Reference result (2026-12-19): own minimum h 28.0992 (stored 28.0986), Delta
   chi2 at the stored polish ci997 / ci68 bounds = 8.893 / 0.993 / 1.005 / 9.009 (expected 9 / 1 / 1 / 9).
2. test_aoi_blind_zone_E2: E2 (truth 24.000, E2 noise draw) measured at AOI 65.04 deg, solved by the recipe's own
   ext pipeline (model AOI 65.0) from E2's stored ext end points.  Reference result: CERTIFIED h 23.830,
   ci997 [23.681, 23.978] (truth excluded), chi2_red 1.100 < gate 1.177 - a certified wrong value (defect H1 in
   reports/verification_hfin.md).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "results", "dram", "hfin")
pytestmark = [pytest.mark.rcwa,
              pytest.mark.skipif(os.environ.get("HFIN_SLOW") != "1", reason="slow RCWA check: set HFIN_SLOW=1")]
STEP = np.array([0.1, 0.05, 0.05, 0.05, 0.01, 0.03, 0.005, 0.01, 0.15, 0.15, 0.03, 0.05, 0.03])
NW = 4


@pytest.fixture(scope="module")
def pool():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    import multiprocessing as mp
    from ocdvox import hfin_recipe as HR
    p = mp.get_context("spawn").Pool(NW, initializer=HR.worker_init)
    yield p
    p.close()
    p.join()


def _own_whitening(mb):
    from ocdvox import dram_spectra as gs
    from ocdvox import spectra as sp
    W = gs.WAVELENGTHS.size
    x = sp._xnorm(np.linspace(gs.WAVELENGTHS[0], gs.WAVELENGTHS[-1], W))
    w = np.empty_like(mb)
    w[:2] = sp.REL_R * np.abs(mb[:2]) + sp.ABS_R
    w[2:] = sp.ABS_NCS
    G = np.zeros((5, W, 8))
    G[:2, :, 0] = mb[:2] * sp.GAIN0
    G[:2, :, 1] = mb[:2] * sp.GAIN1 * x
    for j, c in enumerate((2, 3, 4)):
        G[c, :, 2 + 2 * j] = sp.CORR0
        G[c, :, 3 + 2 * j] = sp.CORR1 * x
    G = G.reshape(-1, 8)
    Lb = np.linalg.cholesky(np.diag(w.ravel() ** 2) + G @ G.T)
    Gn = np.zeros((3 * W, 6))
    for j in range(3):
        Gn[j * W:(j + 1) * W, 2 * j] = sp.CORR0
        Gn[j * W:(j + 1) * W, 2 * j + 1] = sp.CORR1 * x
    Ln = np.linalg.cholesky(np.eye(3 * W) * sp.ABS_NCS ** 2 + Gn @ Gn.T)
    return Lb, Ln


def test_independent_profile_E3_ext(pool):
    from ocdvox import dram_recipe as R
    from ocdvox import hfin_recipe as HR
    from ocdvox import spectra as sp
    case = json.load(open(os.path.join(D, "cases", "E3.json")))
    pol = json.load(open(os.path.join(D, "polish.json")))["results"]["E3/M3"]
    pt, pstar = np.array(case["truth"]["params"]), np.array(pol["params_after"])

    def sims(ps, aoi=65.0):
        Js = pool.map(HR.run_task, [HR.Task("jones", dict(p=p, aoi=aoi, config="ext")) for p in ps])
        out = []
        for J in Js:
            ch = HR.channels_from_jones(J)
            out.append(np.concatenate([ch["base"].ravel(), ch["ncs90"].ravel()]))
        return out
    W = 49
    t = sims([pt])[0]
    tb, tn = t[:5 * W].reshape(5, W), t[5 * W:].reshape(3, W)
    rng = np.random.default_rng([20261219, 3])
    mb = sp.add_noise(tb, rng)
    mn = sp.add_noise(np.concatenate([tb[:2], tn]), rng)[2:]
    assert np.max(np.abs(mb - np.array(case["spectra"]["measured"]["base"]))) < 2e-6
    Lb, Ln = _own_whitening(mb)
    y = np.concatenate([mb.ravel(), mn.ravel()])
    mu, sd = R.range_prior()

    def wres(s):
        r = y - s
        return np.concatenate([np.linalg.solve(Lb, r[:5 * W]), np.linalg.solve(Ln, r[5 * W:])])

    def obj(p, s):
        rw = wres(s)
        return float(rw @ rw + np.sum(((p - mu) / sd) ** 2))

    def jac(p, free):                       # +L^-1 ds/dp
        pts = []
        for j in free:
            a, b = p.copy(), p.copy()
            a[j] += STEP[j]
            b[j] -= STEP[j]
            pts += [a, b]
        S = sims(pts)
        return np.stack([(wres(S[2 * k + 1]) - wres(S[2 * k])) / (2 * STEP[j]) for k, j in enumerate(free)], 1)

    def lm(p, free, n_it):
        p = p.copy()
        s = sims([p])[0]
        o = obj(p, s)
        Jd = None
        for _ in range(n_it):
            Jd = jac(p, free)
            A = Jd.T @ Jd + np.diag(1 / sd[free] ** 2)
            g = -(Jd.T @ wres(s)) + (p[free] - mu[free]) / sd[free] ** 2
            cands = []
            for lam in (0.0, 1e-3, 1e-2, 1e-1):
                q = p.copy()
                q[free] -= np.linalg.solve(A + lam * np.diag(np.diag(A)), g)
                q = np.clip(q, R.FIT_LO, R.FIT_HI)
                if R.feasible(q):
                    cands.append(q)
            S = sims(cands)
            os_ = [obj(q, ss) for q, ss in zip(cands, S)]
            k = int(np.argmin(os_))
            if os_[k] >= o:
                break
            dlt = o - os_[k]
            p, s, o = cands[k], S[k], os_[k]
            if dlt < 0.02:
                break
        return p, o, Jd

    o_star = obj(pstar, sims([pstar])[0])
    assert abs(o_star - pol["fits"][0]["obj"]) < 0.01          # independent whitening == pack / T90 whitening
    allf = list(range(13))
    ph, oh, J = lm(pstar, allf, 2)
    assert abs(ph[9] - pstar[9]) < 0.005 and oh <= o_star + 1e-9 and o_star - oh < 0.5
    Fp = J.T @ J + np.diag(1 / sd ** 2)
    o_idx = [j for j in allf if j != 9]
    v = np.zeros(13)
    v[9] = 1
    v[o_idx] = -np.linalg.solve(Fp[np.ix_(o_idx, o_idx)], Fp[o_idx, 9])
    ci = pol["after"]
    for h, expect in ((ci["ci997"][0], 9.0), (ci["ci68"][0], 1.0), (ci["ci68"][1], 1.0), (ci["ci997"][1], 9.0)):
        q = ph + v * (h - ph[9])
        _, oq, _ = lm(q, o_idx, 2)
        d = oq - oh
        print(f"profile h {h:.4f}: Delta chi2 {d:.3f} (expected {expect})")
        assert abs(d - expect) < 0.1 * expect + 0.1


def test_aoi_blind_zone_E2(pool):
    """Documents defect H1: a 0.04 deg AOI calibration error yields a CERTIFIED value whose 3 sigma interval excludes
    the truth (ext configuration).  If this test starts failing because the value is refused, H1 is fixed."""
    from ocdvox import hfin_recipe as HR
    c = json.load(open(os.path.join(D, "cases", "E2.json")))
    pt = np.array(c["truth"]["params"])
    J = pool.apply(HR.run_task, (HR.Task("jones", dict(p=pt, aoi=65.04, config="ext")),))
    m = HR.measure(pt, c["seed"], aoi=65.04, jones=J)
    starts = {f["name"]: np.asarray(f["params"], float) for f in c["pipelines"]["full13/ext"]["fits"]}
    o = dict(max_nfev=3, profile="gn", profile_nfev=1, wide="gn", gn_steps=2)
    r = HR.run_pipelines({"x": HR.pipeline(m["meas"], "ext", "full13", starts, o)}, pool)["x"]
    ce = r["cert"]
    print(f"E2 @ 65.04: certified {ce['certified']} h {ce['hfin']:.3f} ci997 {np.round(ce['ci997'], 3)} "
          f"chi2_red {ce['chi2_red']:.3f} gate {ce['gate']:.3f}")
    assert ce["chi2_red"] < ce["gate"]
    assert ce["certified"]
    assert not (ce["ci997"][0] <= pt[9] <= ce["ci997"][1])
