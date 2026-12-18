"""H_fin recipe with the AOI as a nuisance parameter (defect H1 of reports/verification_hfin.md; owner: OCD metrology).

Two parts
---------
linear : whitened Jacobian (13 generator parameters + AOI) at the E3 truth, E3 measurement whitening, base and ext.
         - CRB / posterior sigma of h_fin with the AOI fixed vs free (data only, and with the AOI prior)
         - fixed-AOI bias dh/dAOI and chi2 non-centrality lambda(eps) of an AOI calibration error eps
         - P(certified AND 3 sigma interval misses the truth) vs eps for M3 (ext, AOI fixed) and M4 (ext, AOI free,
           prior N(65.0, AOI_PRIOR_SIGMA)), base likewise (M2 / M2a), and averaged over a tool AOI distribution.
           Linear-Gaussian model: h error ~ N(b(eps), s^2), chi2_sum ~ ncx2(N - p, lambda(eps)) independent of it,
           certificate = gate passed AND |AOI_hat - 65| <= AOI_SPEC (M4) ; criteria 2-4 assumed passed (they do in-model).
runs   : the recipe pipeline (hfin_recipe.pipeline, stages 1-5) on
           A1 = E2 measured at AOI 65.04 (verifier counterexample)   A2 = E3 at 65.10 (= S1)
           A3 = E3 at 64.95   A4 = E3 at 64.90   A5 = E3 at 65.05   E1-E5 at 65.00
         methods  M4  = full13a / ext  (certified ext + AOI nuisance)     M2a = full13a / base
                  M3  = full13 / ext (AOI fixed at 65.0; only for the AOI-shifted cases, recipe v2 stages)
         Same noise rule as hfin_01: rng = default_rng([20261219, k]) with k = the E case's seed (A1 -> 2, A2-A5 -> 3).
         Starts: the stored hfin_01 LM end points (ml / classic) of the same-seed E case for that configuration, AOI
         appended at the tool value 65.0 (never the truth).

    .venv/bin/python scripts/hfin_04_aoi.py linear --workers 6
    .venv/bin/python scripts/hfin_04_aoi.py runs --workers 6 --methods M4,M3 [--cases A1,A2]
    .venv/bin/python scripts/hfin_04_aoi.py runs --workers 6 --methods M2a
    .venv/bin/python scripts/hfin_04_aoi.py summary
Output: results/dram/hfin/aoi.json (linear / runs / summary), results/dram/hfin/aoi_cases/<ID>.json, aoi.log
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ocdvox import dram_recipe as R  # noqa: E402
from ocdvox import hfin_recipe as HR  # noqa: E402
from ocdvox.hfin_recipe import H, IA, Task  # noqa: E402

_spec = importlib.util.spec_from_file_location("hfin01", os.path.join(ROOT, "scripts", "hfin_01_solve.py"))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

D = os.path.join(ROOT, "results", "dram", "hfin")
OUT = os.path.join(D, "aoi.json")
SEED0 = 20261219
E_SEED = dict(E1=1, E2=2, E3=3, E4=4, E5=5)
CASES = [  # id, base E case, measured AOI, note
    ("A1", "E2", 65.04, "E2 measured at AOI 65.04 deg (verifier counterexample of H1: M3 certified a wrong value)"),
    ("A2", "E3", 65.10, "E3 measured at AOI 65.10 deg (= S1)"),
    ("A3", "E3", 64.95, "E3 measured at AOI 64.95 deg"),
    ("A4", "E3", 64.90, "E3 measured at AOI 64.90 deg"),
    ("A5", "E3", 65.05, "E3 measured at AOI 65.05 deg"),
] + [(e, e, 65.0, f"{e} at the nominal AOI (no-loss check)") for e in ("E1", "E2", "E3", "E4", "E5")]
METHODS = {"M4": ("ext", "full13a"), "M2a": ("base", "full13a"), "M3": ("ext", "full13"), "M5": ("ext", "full13a2")}
# azimuth-dependent AOI errors (aoi = (AOI at phi = 0, AOI at phi = 90)), E3 noise; part runs2 -> aoi2.json
CASES2 = [
    ("B1", "E3", (65.0, 65.07), "E3, AOI phi=0 65.00 / phi=90 65.07 (phi=90-only error +0.07 deg)"),
    ("B2", "E3", (65.07, 65.0), "E3, AOI phi=0 65.07 / phi=90 65.00 (phi=0-only error +0.07 deg)"),
    ("B3", "E3", (65.0, 64.93), "E3, AOI phi=0 65.00 / phi=90 64.93 (phi=90-only error -0.07 deg)"),
    ("B4", "E3", (65.0, 65.0), "E3 at the nominal AOI (M5 no-loss check)"),
    ("B5", "E1", (65.0, 65.07), "E1 (h 18), AOI phi=0 65.00 / phi=90 65.07 (phi=90-only error +0.07 deg)"),
    ("B6", "E5", (65.0, 65.07), "E5 (h 40), AOI phi=0 65.00 / phi=90 65.07 (phi=90-only error +0.07 deg)"),
] + [(e, e, 65.0, f"{e} at the nominal AOI, own noise draw (M5 calibration over h 18-40)") for e in
     ("E1", "E2", "E3", "E4", "E5")]
OUT2 = os.path.join(D, "aoi2.json")
PRED2 = dict(note=("linear prediction (split_aoi dh/dAOI + E3 noise offset: M4 on E3 nominal = 28.090); it was in the "
                   "script before the B1-B4 run but saved here only after it - not provable from the artifacts; "
                   "independently reproduced by the verifier.  B5/B6: see linear_prediction_B5B6 (saved before that run)"),
             B1="M4 ~ 28.09 - 1.564*0.07 = 27.98 (inside 3 sigma); M5 ~ 28.09",
             B2="M4 ~ 28.09 + 1.522*0.07 = 28.20 (outside +-0.168 -> certified-wrong if chi2 passes, lambda ~ 58 < 67)",
             B3="M4 ~ 28.09 + 1.564*0.07 = 28.20 (same); M5 ~ 28.09",
             B4="M5 ~ 28.09 (no loss)")
RUN_OPTS = dict(max_nfev=3, profile="gn", profile_nfev=1, wide="gn", gn_steps=2, harmonics=None, min_starts=2,
                polish=True)


def log(msg):
    S.LOGF[0] = os.path.join(D, "aoi.log")
    S.log(msg)


def load_out():
    if os.path.exists(OUT):
        with open(OUT) as f:
            return json.load(f)
    return {}


def save_out(key, val):
    out = load_out()
    out[key] = val
    out["description"] = ("H_fin recipe with the AOI as a nuisance parameter (scripts/hfin_04_aoi.py): linear "
                          "certificate-risk analysis + direct runs M4 (ext + AOI) / M2a (base + AOI) / M3 (ext, AOI fixed)")
    tmp = OUT + ".tmp"
    S.dump(out, tmp)
    os.replace(tmp, OUT)


def pool_of(n):
    import multiprocessing as mp
    return mp.get_context("spawn").Pool(n, initializer=HR.worker_init)


# =============================================================================== linear analysis
def _phi(x):
    from scipy.stats import norm
    return norm.cdf(x)


def lin_block(J, free, Pd, ja):
    """Linear-Gaussian estimator over `free` columns of J (N, 14) with diagonal prior precision Pd (14,), response
    to the AOI signature ja (N,) per degree.  Returns per-degree h bias, residual lambda per deg^2, sigmas."""
    Jf = J[:, free]
    A = Jf.T @ Jf + np.diag(Pd[free])
    Ai = np.linalg.inv(A)
    d = Ai @ (Jf.T @ ja)
    kh = free.index(H)
    r = ja - Jf @ d
    lam = float(r @ r)                                          # data chi2 non-centrality per deg^2
    samp = Ai @ (Jf.T @ Jf) @ Ai
    out = dict(n_free=len(free), dh_daoi=float(d[kh]), lam_per_deg2=lam, post_sd_h=float(np.sqrt(Ai[kh, kh])),
               samp_sd_h=float(np.sqrt(samp[kh, kh])))
    if IA in free:
        ka = free.index(IA)
        out.update(aoi_resp=float(d[ka]), post_sd_aoi=float(np.sqrt(Ai[ka, ka])),
                   samp_sd_aoi=float(np.sqrt(samp[ka, ka])),
                   corr_h_aoi=float(Ai[kh, ka] / np.sqrt(Ai[kh, kh] * Ai[ka, ka])))
    return out


def p_cert_wrong(blk, eps, N, aoi_free, spec=HR.AOI_SPEC, q=HR.GATE_Q):
    """P(certified AND |h_hat - h_true| > 3 sigma_post) at AOI error eps (deg), linear-Gaussian."""
    from scipy.stats import chi2, ncx2
    dof = N - blk["n_free"]
    g = HR.chi2_gate("ext" if N == HR.n_points("ext") else "base", blk["n_free"], q) * dof
    lam = blk["lam_per_deg2"] * eps ** 2
    p_pass = float(chi2.cdf(g, dof) if lam < 1e-9 else ncx2.cdf(g, dof, lam))
    b, s, sig = blk["dh_daoi"] * eps, blk["samp_sd_h"], blk["post_sd_h"]
    p_wrong = float(_phi((-3 * sig - b) / s) + 1 - _phi((3 * sig - b) / s))
    p_spec = 1.0
    if aoi_free:
        m, sa = eps * blk["aoi_resp"], blk["samp_sd_aoi"]
        p_spec = float(_phi((spec - m) / sa) - _phi((-spec - m) / sa))
    return dict(eps=eps, lam=lam, p_pass_gate=p_pass, bias_h=b, p_wrong=p_wrong, p_aoi_in_spec=p_spec,
                p_cert=p_pass * p_spec, p_cert_wrong=p_pass * p_wrong * p_spec)


def split_aoi(J, ja, P_rng, N, sa=HR.AOI_PRIOR_SIGMA):
    """ext only: the AOI column splits exactly into the phi = 0 rows (base channels) and the phi = 90 rows
    (whitening is block diagonal).  A local wafer tilt changes the two incidence planes differently, so test
    (a) the shared-AOI model (recipe v2) against an AOI error at phi = 90 only / phi = 0 only, and
    (b) a split model with two AOI nuisances (cost in sigma_h)."""
    nb = 5 * HR.W
    ja0, ja90 = ja.copy(), ja.copy()
    ja0[nb:] = 0.0
    ja90[:nb] = 0.0
    sig = {"common": ja, "phi0_only": ja0, "phi90_only": ja90}
    out = {}
    for mname, cols in (("fixed", []), ("shared", [ja]), ("split", [ja0, ja90])):
        Jx = np.column_stack([J[:, :13]] + cols) if cols else J[:, :13]
        free = list(range(Jx.shape[1]))
        Pd = np.append(P_rng[:13], [1 / sa ** 2] * len(cols))
        Jpad = np.column_stack([Jx, np.zeros((Jx.shape[0], 14 - Jx.shape[1]))]) if Jx.shape[1] < 14 else Jx
        Pdp = np.append(Pd, np.zeros(Jpad.shape[1] - Pd.size))
        for sname, sgn in sig.items():
            blk = lin_block(Jpad, free, Pdp, sgn)
            tab = {f"{e:+.2f}": p_cert_wrong(blk, e, N, False) for e in (0.02, 0.03, 0.05, 0.07, 0.1, 0.15)}
            out[f"{mname}/{sname}"] = dict(n_free=len(free), dh_daoi=blk["dh_daoi"], lam_per_deg2=blk["lam_per_deg2"],
                                           post3_h=3 * blk["post_sd_h"],
                                           max_p_cert_wrong=max(v["p_cert_wrong"] for v in tab.values()), table=tab)
            log(f"split-AOI {mname:6s} vs {sname:10s}: dh/dAOI {blk['dh_daoi']:+.3f} lambda/deg2 "
                f"{blk['lam_per_deg2']:.0f} 3s_h {3 * blk['post_sd_h']:.3f} max P(cert&wrong) "
                f"{out[f'{mname}/{sname}']['max_p_cert_wrong']:.4f}")
    return out


def linear(a):
    t0 = time.time()
    c = json.load(open(os.path.join(D, "cases", "E3.json")))
    pt = np.asarray(c["truth"]["params"], np.float64)
    meas = {k: np.asarray(v, np.float64) for k, v in c["spectra"]["measured"].items()}
    p14 = np.append(pt, HR.AOI_NOMINAL)
    idx = HR.model_free("full13a")
    pts, den = HR.fd_points(p14, idx, "full13a")
    pool = pool_of(a.workers)
    Js = pool.map(HR.run_task, [Task("jones", dict(p=q, aoi=HR.AOI_NOMINAL, config="ext")) for q in pts], chunksize=1)
    pool.close()
    pool.join()
    log(f"linear: {len(pts)} Jones solves in {time.time() - t0:.0f} s")
    mu, sd = HR.model_prior("full13a")
    res = dict(point="E3 truth (h_fin 28), whitening of the E3 measurement", aoi_step=HR.AOI_STEP,
               aoi_prior_sigma=HR.AOI_PRIOR_SIGMA, aoi_spec=HR.AOI_SPEC, configs={})
    eps_grid = np.round(np.arange(-0.5, 0.5001, 0.005), 4)
    for cfg in ("base", "ext"):
        J = HR.whitened_jacobian(meas, cfg, Js, den)
        N = J.shape[0]
        ja = J[:, IA]
        P_none = np.zeros(14)
        P_rng = np.append(1 / sd[:13] ** 2, 0.0)
        r = dict(N=N)
        f13, f14 = list(range(13)), list(range(14))
        # sigma of h_fin: CRB (no prior) and posterior (range prior), AOI fixed / free
        blk = {}
        blk["crb_fixed"] = lin_block(J, f13, P_none, ja)
        blk["crb_free_dataonly"] = lin_block(J, f14, P_none, ja)
        blk["post_fixed"] = lin_block(J, f13, P_rng, ja)                    # = M3 / M2
        for sa in (0.01, 0.02, 0.05, 0.1, 0.2, 1.0):
            Pa = P_rng.copy()
            Pa[IA] = 1 / sa ** 2
            blk[f"post_free_sa{sa:g}"] = lin_block(J, f14, Pa, ja)
        r["blocks"] = blk
        s_fix, s_free = blk["crb_fixed"]["post_sd_h"], blk["crb_free_dataonly"]["post_sd_h"]
        r["crb3_h"] = dict(aoi_fixed=3 * s_fix, aoi_free_data_only=3 * s_free,
                           aoi_free_prior=3 * blk[f"post_free_sa{HR.AOI_PRIOR_SIGMA:g}"]["post_sd_h"],
                           posterior_aoi_fixed=3 * blk["post_fixed"]["post_sd_h"],
                           increase_pct=100 * (s_free / s_fix - 1), tmu_target_1a=0.60, l0_limit=1.5)
        r["aoi_data_sd"] = blk["crb_free_dataonly"]["post_sd_aoi"]
        r["corr_h_aoi"] = blk["crb_free_dataonly"]["corr_h_aoi"]
        r["aoi_signature_total_per_deg2"] = float(ja @ ja)
        r["fraction_absorbed_fixed"] = 1 - blk["post_fixed"]["lam_per_deg2"] / float(ja @ ja)
        # certificate risk curves
        fixed, free = blk["post_fixed"], blk[f"post_free_sa{HR.AOI_PRIOR_SIGMA:g}"]
        r["curve"] = dict(eps=eps_grid,
                          fixed=[p_cert_wrong(fixed, e, N, False) for e in eps_grid],
                          free=[p_cert_wrong(free, e, N, True) for e in eps_grid])
        # sensitivity of M4 to the prior sigma (true eps up to 0.5)
        r["free_by_prior"] = {f"{sa:g}": dict(dh_daoi=blk[f"post_free_sa{sa:g}"]["dh_daoi"],
                                             post3_h=3 * blk[f"post_free_sa{sa:g}"]["post_sd_h"],
                                             max_p_cert_wrong=max(p_cert_wrong(blk[f"post_free_sa{sa:g}"], e, N,
                                                                               True)["p_cert_wrong"]
                                                                  for e in eps_grid))
                              for sa in (0.01, 0.02, 0.05, 0.1, 0.2, 1.0)}
        # averaged over a tool AOI distribution eps ~ N(0, s_tool)
        avg = {}
        for st in (0.01, 0.02, 0.03, 0.05, 0.1):
            w = np.exp(-0.5 * (eps_grid / st) ** 2)
            w /= w.sum()
            avg[f"{st:g}"] = dict(
                fixed=float(np.sum(w * [x["p_cert_wrong"] for x in r["curve"]["fixed"]])),
                free=float(np.sum(w * [x["p_cert_wrong"] for x in r["curve"]["free"]])))
        r["avg_over_tool_sigma"] = avg
        pts_show = (-0.1, -0.05, 0.0, 0.03, 0.04, 0.05, 0.07, 0.1, 0.2, 0.3, 0.5)
        r["table"] = {f"{e:+.2f}": dict(fixed=p_cert_wrong(fixed, e, N, False), free=p_cert_wrong(free, e, N, True))
                      for e in pts_show}
        if cfg == "ext":
            r["split_aoi"] = split_aoi(J, ja, P_rng, N)
        res["configs"][cfg] = r
        log(f"linear {cfg}: 3sigma_h AOI fixed {3 * s_fix:.3f} free {3 * s_free:.3f} (+{r['crb3_h']['increase_pct']:.1f} %), "
            f"sigma_aoi(data) {r['aoi_data_sd']:.4f} deg, corr {r['corr_h_aoi']:+.2f}; dh/dAOI fixed "
            f"{fixed['dh_daoi']:+.3f} free {free['dh_daoi']:+.4f}; lambda/deg2 fixed {fixed['lam_per_deg2']:.0f}")
        for e, v in r["table"].items():
            log(f"   eps {e}: P(cert & wrong) fixed {v['fixed']['p_cert_wrong']:.4f} (bias {v['fixed']['bias_h']:+.3f}, "
                f"pass {v['fixed']['p_pass_gate']:.3f}) | free {v['free']['p_cert_wrong']:.4f} "
                f"(bias {v['free']['bias_h']:+.4f}, pass {v['free']['p_pass_gate']:.3f}, in spec {v['free']['p_aoi_in_spec']:.3f})")
    res["wall_s"] = time.time() - t0
    save_out("linear", res)


# =============================================================================== direct runs
CASE_DIR = [os.path.join(D, "aoi_cases")]


def case_record_path(cid):
    return os.path.join(CASE_DIR[0], f"{cid}.json")


def build(cid, base, aoi, note, Jm):
    c0 = json.load(open(os.path.join(D, "cases", f"{base}.json")))
    pt = np.asarray(c0["truth"]["params"], np.float64)
    seed = [SEED0, E_SEED[base]]
    m = HR.measure(pt, seed, aoi=float(np.atleast_1d(aoi)[0]), jones=Jm)
    if np.ndim(aoi):
        m["aoi"] = [float(x) for x in aoi]
    starts = {cfg: {f["name"]: np.asarray(f["params"], np.float64) for f in c0["pipelines"][f"full13/{cfg}"]["fits"]}
              for cfg in ("base", "ext")}
    return dict(id=cid, base=base, aoi=aoi if np.ndim(aoi) else float(aoi), note=note, params=pt, seed=seed, meas=m, starts=starts,
                c0=c0)


def case_gen(c, methods):
    subs = []
    for mname in methods:
        cfg, model = METHODS[mname]
        subs.append(HR.pipeline(c["meas"]["meas"], cfg, model, c["starts"][cfg], RUN_OPTS, log=log,
                                tag=f"{c['id']}/{mname}"))
    out = yield subs
    return dict(zip(methods, out))


def mentry(pr, pt, prof_t, mname):
    s = S.pipe_summary(pr)
    cert = s["cert"]
    p = np.asarray(cert["params"], np.float64)
    cfg, model = METHODS[mname]
    e = S.method_entry(HR.geom(p), cert["chi2"], cert,
                       extra=dict(config=cfg, model=model, time_s=s["timing"]["total_s"]
                                  + s["timing"].get("first_pass", {}).get("total_s", 0.0),
                                  nsim=s["timing"]["nsim_fit"] + s["timing"]["nsim_jac"] + s["timing"]["nsim_profile"]
                                  + sum(s["timing"].get("first_pass", {}).get(k, 0)
                                        for k in ("nsim_fit", "nsim_jac", "nsim_profile")),
                                  polished=bool(pr.get("polished")), first_pass=pr.get("first_pass")))
    if HR.has_aoi(model):
        e["aoi_hat"] = float(p[IA])
        if p.size > IA + 1:
            e["aoi_hat_phi90"] = float(p[IA + 1])
        e["params_aoi"] = p
    e["err"] = e["hfin"] - float(pt[H])
    pp = HR.profiles(p)
    e["profile_rmse"] = HR.profile_rmse(prof_t, pp)
    e["cd_profile"] = dict(cd_aa=pp["cd_aa"], cd_sti=pp["cd_sti"], cd_aa_vox=pp["cd_aa_vox"], cd_sti_vox=pp["cd_sti_vox"])
    ce = e["cert"]
    t = float(pt[H])
    e["covered997"] = bool(ce["ci997"][0] <= t <= ce["ci997"][1])
    e["covered68"] = bool(ce["ci68"][0] <= t <= ce["ci68"][1])
    e["covered_interval"] = bool(ce["interval"][0] <= t <= ce["interval"][1])
    e["certified_wrong"] = bool(ce["certified"] and not e["covered997"])
    fp = pr.get("first_pass") or {}
    e["first_pass_certified"] = fp.get("certified")
    e["first_pass_certified_wrong"] = (bool(fp["certified"] and not (fp["ci997"][0] <= t <= fp["ci997"][1]))
                                       if fp else None)
    return e, s


def assemble(c, res):
    pt = c["params"]
    path = case_record_path(c["id"])
    rec = json.load(open(path)) if os.path.exists(path) else None
    prof_t = HR.profiles(pt)
    if rec is None:
        sd_t = S.sdf_hfin(R._gv().voxelize(pt))
        meas = c["meas"]
        rec = dict(id=c["id"], kind=("AOI2" if c["id"].startswith("B") else "AOI") if c["id"][0] in "AB" else "E", base_case=c["base"],
                   aoi_meas=c["aoi"], aoi_model_nominal=HR.AOI_NOMINAL, aoi_offset=np.asarray(c["aoi"], float) - HR.AOI_NOMINAL,
                   seed=c["seed"], note=c["note"],
                   truth=dict(params=pt, hfin=float(pt[H]), hfin_voxel=HR.hfin_metric(pt),
                              hfin_sdf=None if sd_t is None else sd_t["h_fin"], aoi=c["aoi"]),
                   methods={}, xsec=dict(truth=S.xsec_params(pt)),
                   cd_truth=dict(z=prof_t["z"], cd_aa=prof_t["cd_aa"], cd_sti=prof_t["cd_sti"], z_vox=prof_t["z_vox"],
                                 cd_aa_vox=prof_t["cd_aa_vox"], cd_sti_vox=prof_t["cd_sti_vox"]),
                   spectra=dict(wavelengths=HR.gs.WAVELENGTHS, measured=meas["meas"], true=meas["true"]),
                   pipelines={},
                   starts_note="starts = stored hfin_01 LM end points (ml / classic) of the same-seed E case, "
                               "AOI appended at the tool value 65.0")
    for mname, pr in res.items():
        if pr is None or pr.get("cert") is None:
            log(f"{c['id']}/{mname}: no result ({pr.get('error') if pr else None})")
            continue
        e, s = mentry(pr, pt, prof_t, mname)
        rec["methods"][mname] = e
        cfg, model = METHODS[mname]
        rec["spectra"][f"fit_{mname}"] = s["fit_sim"]
        if e["cert"].get("recentred"):
            rec["spectra"][f"fit_{mname}_note"] = (
                "LM end-point spectrum of the best start; the certificate was re-centred to the profile point "
                f"{e['cert']['best_src']} (h {e['hfin']:.3f}) whose spectrum is not stored")
        rec["pipelines"][f"{model}/{cfg}"] = {k: v for k, v in s.items() if k != "fit_sim"}
        if mname == "M4":
            rec["xsec"]["M4"] = S.xsec_params(HR.geom(e["params"]))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    S.dump(rec, path + ".tmp")
    os.replace(path + ".tmp", path)
    for mname in res:
        e = rec["methods"].get(mname)
        if e:
            ce = e["cert"]
            log(f"DONE {c['id']}/{mname}: truth {pt[H]:.3f} h {e['hfin']:.3f} ({e['err']:+.3f}) "
                f"{'CERT' if ce['certified'] else 'no-cert'} ci997 [{ce['ci997'][0]:.3f}, {ce['ci997'][1]:.3f}] "
                f"cov {e['covered997']} chi2r {ce['chi2_red']:.3f}/{ce['gate']:.3f}"
                + (f" aoi {e['aoi_hat']:.4f}" + (f"/{e['aoi_hat_phi90']:.4f}" if 'aoi_hat_phi90' in e else "")
                   + f" (truth {np.round(c['aoi'], 2)})" if 'aoi_hat' in e else "")
                + (f" polished (first pass {e['first_pass_certified']})" if e.get("polished") else "")
                + ("; " + " ; ".join(ce["reasons"]) if ce["reasons"] else ""))


def runs(a):
    t0 = time.time()
    want = [x for x in a.cases.split(",") if x] or [x[0] for x in CASES]
    if a.plan:                                   # the plan selects the cases too
        want = [x for x in want if x in {it.split(":")[0] for it in a.plan.split(";") if it}]
    methods = [m for m in a.methods.split(",") if m]
    sel = [x for x in CASES if x[0] in want]
    log(f"runs: cases {[x[0] for x in sel]} methods {methods} workers {a.workers} opts {RUN_OPTS} "
        f"AOI prior sigma {HR.AOI_PRIOR_SIGMA} spec {HR.AOI_SPEC}")
    pool = pool_of(a.workers)
    Js = pool.map(HR.run_task, [Task("jones", dict(p=np.asarray(json.load(open(os.path.join(D, "cases", f"{b}.json")))
                                                                ["truth"]["params"]), aoi=ao, config="ext")) if not np.ndim(ao) else
                                Task("jones", dict(p=np.append(json.load(open(os.path.join(D, "cases", f"{b}.json")))
                                                                ["truth"]["params"], ao), aoi=65.0, config="ext"))
                                for _, b, ao, _ in sel], chunksize=1)
    cases = [build(cid, b, ao, note, J) for (cid, b, ao, note), J in zip(sel, Js)]
    for c in cases:            # E cases at 65.0 reproduce the stored measurement exactly
        if c["aoi"] == 65.0:
            dev = float(np.max(np.abs(c["meas"]["meas"]["base"] - np.asarray(c["c0"]["spectra"]["measured"]["base"]))))
            if dev > 2e-6:
                log(f"WARNING {c['id']}: measurement differs from cases/{c['base']}.json by {dev:.2e}")
    log(f"measurements {time.time() - t0:.0f} s")
    plan = {}
    for item in [x for x in a.plan.split(";") if x]:
        k, v = item.split(":")
        plan[k] = v.split(",")
    gens = {}
    for c in cases:
        ms = plan.get(c["id"], methods) if plan else methods
        ms = [m for m in ms if not (m == "M3" and c["aoi"] == 65.0)]     # M3 at 65.0 = stored hfin_01 results
        if ms:
            gens[c["id"]] = case_gen(c, ms)
    byid = {c["id"]: c for c in cases}

    def on_done(key, res):
        try:
            assemble(byid[key], res)
        except Exception:
            import pickle
            import traceback
            log(f"ASSEMBLY FAILED {key}:\n{traceback.format_exc()}")
            with open(os.path.join(CASE_DIR[0], f"{key}.raw.pkl"), "wb") as fh:
                pickle.dump(res, fh)
        log(f"progress: {key} done ({(time.time() - t0) / 60:.1f} min)")

    HR.run_pipelines(gens, pool, log=log, on_done=on_done)
    pool.close()
    pool.join()
    log(f"runs done in {(time.time() - t0) / 60:.1f} min")
    if CASE_DIR[0] != os.path.join(D, "aoi_cases"):
        return
    out = load_out()
    rl = out.get("runs_log", [])
    rl.append(dict(cases=[c["id"] for c in cases], methods=methods, plan=plan, wall_s=time.time() - t0, workers=a.workers,
                   opts=RUN_OPTS, finished=time.strftime("%Y-%m-%d %H:%M:%S")))
    save_out("runs_log", rl)


# =============================================================================== summary
def stored_m3(cid_base, aoi):
    """M3 (AOI fixed) final result of hfin_01/02 for the nominal-AOI E cases and S1 (= A2)."""
    pol = json.load(open(os.path.join(D, "polish.json")))["results"]
    sid = "S1" if abs(aoi - 65.1) < 1e-9 else cid_base
    k = f"{sid}/M3"
    c = json.load(open(os.path.join(D, "cases", f"{sid}.json")))
    t = c["truth"]["hfin"]
    if k in pol:
        ce, first = pol[k]["after"], c["methods"]["M3"]["cert"]
    else:
        ce, first = c["methods"]["M3"]["cert"], c["methods"]["M3"]["cert"]
    return dict(source=f"hfin_01/02 {sid}/M3", hfin=ce["hfin"], err=ce["hfin"] - t, certified=ce["certified"],
                ci997=ce["ci997"], covered997=bool(ce["ci997"][0] <= t <= ce["ci997"][1]), chi2_red=ce["chi2_red"],
                gate=ce["gate"], first_pass_certified=first["certified"],
                certified_wrong=bool(ce["certified"] and not (ce["ci997"][0] <= t <= ce["ci997"][1])))


def summary(a):
    rows = []
    for cid, base, aoi, note in CASES:
        p = case_record_path(cid)
        if not os.path.exists(p):
            continue
        rec = json.load(open(p))
        a2 = np.broadcast_to(np.asarray(aoi, float), (2,))
        row = dict(id=cid, base=base, aoi_meas=aoi, aoi_offset=float(np.round(np.max(np.abs(a2 - 65.0)), 4)),
                   aoi_offset_phi0_phi90=np.round(a2 - 65.0, 4), truth=rec["truth"]["hfin"])
        for m in ("M4", "M2a", "M3", "M5"):
            e = rec["methods"].get(m)
            if e is None:
                if m == "M3" and not np.ndim(aoi) and (aoi == 65.0 or abs(aoi - 65.1) < 1e-9):
                    row[m] = stored_m3(base, aoi)
                continue
            ce = e["cert"]
            row[m] = dict(hfin=e["hfin"], err=e["err"], certified=ce["certified"], ci997=ce["ci997"],
                          covered997=e["covered997"], certified_wrong=e["certified_wrong"], chi2_red=ce["chi2_red"],
                          gate=ce["gate"], interval_valid=ce.get("interval_valid"), reasons=ce["reasons"],
                          aoi_hat=e.get("aoi_hat"), aoi_hat_phi90=e.get("aoi_hat_phi90"),
                          aoi_err=(e["aoi_hat"] - a2[0]) if e.get("aoi_hat") else None,
                          aoi_err_phi90=(e["aoi_hat_phi90"] - a2[1]) if e.get("aoi_hat_phi90") else None,
                          recentred=ce.get("recentred"), first_pass_reasons=(e.get("first_pass") or {}).get("reasons"),
                          aoi_post_sd=(ce.get("aoi") or {}).get("post_sd"), crb3=ce["crb3"], post3=ce["post3"],
                          polished=e.get("polished"), first_pass_certified=e.get("first_pass_certified"),
                          first_pass_certified_wrong=e.get("first_pass_certified_wrong"), time_s=e.get("time_s"),
                          nsim=e.get("nsim"))
        if "M3" not in row and cid == "A1":
            row["M3_note"] = "see tests/test_hfin_slow.py::test_aoi_blind_zone_E2 (certified 23.830, ci997 excludes 24)"
        rows.append(row)
    tab = {}
    for m in ("M4", "M2a", "M3", "M5"):
        rs = [r[m] for r in rows if m in r]
        if not rs:
            continue
        e = np.array([x["err"] for x in rs])
        tab[m] = dict(n=len(rs), rmse=float(np.sqrt(np.mean(e ** 2))), max_abs=float(np.max(np.abs(e))),
                      n_cert=int(sum(x["certified"] for x in rs)),
                      n_cert_first_pass=int(sum(bool(x.get("first_pass_certified")) for x in rs)),
                      n_cert_wrong=int(sum(x["certified_wrong"] for x in rs)),
                      n_covered997=int(sum(x["covered997"] for x in rs)),
                      ids=[r["id"] for r in rows if m in r])
        for sub, keep in (("nominal", lambda r: r["aoi_offset"] == 0), ("shifted", lambda r: r["aoi_offset"] != 0)):
            rr = [r[m] for r in rows if m in r and keep(r)]
            if rr:
                ee = np.array([x["err"] for x in rr])
                tab[m][sub] = dict(n=len(rr), rmse=float(np.sqrt(np.mean(ee ** 2))), n_cert=int(sum(x["certified"] for x in rr)),
                                   n_cert_wrong=int(sum(x["certified_wrong"] for x in rr)),
                                   n_covered997=int(sum(x["covered997"] for x in rr)))
    save_out("runs", dict(rows=rows, table=tab))
    if OUT == OUT2:
        save_out("linear_prediction", PRED2)
    for r in rows:
        log(f"{r['id']} aoi {np.round(r['aoi_meas'], 2)}: " + " | ".join(
            f"{m} {r[m]['hfin']:.3f} ({r[m]['err']:+.3f}) {'C' if r[m]['certified'] else '-'}"
            f"{'!WRONG' if r[m]['certified_wrong'] else ''} chi2r {r[m]['chi2_red']:.3f}"
            + (f" aoi {r[m]['aoi_hat']:.4f}" if r[m].get("aoi_hat") else "")
            + (f"/{r[m]['aoi_hat_phi90']:.4f}" if r[m].get("aoi_hat_phi90") else "")
            for m in ("M4", "M2a", "M3", "M5") if m in r))
    for m, t in tab.items():
        log(f"{m}: n {t['n']} rmse {t['rmse']:.3f} max {t['max_abs']:.3f} cert {t['n_cert']} (first pass "
            f"{t['n_cert_first_pass']}) cert&wrong {t['n_cert_wrong']} cov {t['n_covered997']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=("linear", "runs", "summary", "runs2", "summary2"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cases", default="")
    ap.add_argument("--methods", default="M4,M3")
    ap.add_argument("--plan", default="", help="per-case methods 'A1:M4,M3;E1:M4' (overrides --methods)")
    ap.add_argument("--smoke", default="", help="scratch dir: tiny LM / no profile, records written there")
    a = ap.parse_args()
    if a.smoke:
        CASE_DIR[0] = a.smoke
        os.makedirs(a.smoke, exist_ok=True)
        RUN_OPTS.update(max_nfev=1, profile=None, wide=None, polish=False, min_starts=1)
    os.chdir(ROOT)
    os.makedirs(CASE_DIR[0], exist_ok=True)
    if a.part.endswith("2"):                      # azimuth-dependent AOI cases (B*) -> aoi2.json
        global CASES, OUT
        CASES, OUT = CASES2, OUT2
    {"linear": linear, "runs": runs, "summary": summary, "runs2": runs, "summary2": summary}[a.part](a)


if __name__ == "__main__":
    main()
