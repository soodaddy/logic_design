"""H_fin certified recipe on example / test / stress cases (SPEC v3.2 D4, owner: OCD metrology expert).

Cases (noise seed rule: rng = default_rng([SEED, case_seed]); S1 / S2 reuse E3's seed -> same noise draws)
    E1-E5  NOMINAL with h_fin = 18, 24, 28, 34, 40 nm
    T1-T8  DB test split rows with h_fin spread over the range (quantiles (k + 0.5) / n of the sorted h_fin)
    S1     E3 measured at AOI 65.1 deg (model 65 deg)                         - systematic error
    S2     E3 solved with the classic 9-parameter model (bow = rnd = dcd_sti = 0) + the certificate - model error
    S3     range edge: h_fin = 44, d_si = 133.5
Methods
    M0 ML alone (voxel metric of the ML voxels; projection parameters stored too)
    M1 classic 9-parameter library + LM (dram_recipe.ClassicLibrary.fit, settings of dram_03)
    M2 certified recipe, base (5 channels)      M3 certified recipe, ext (base + 65 deg phi = 90 N/C/S)
Truth (SPEC D1): dram_metrics(extract_profile(voxelize(p_true)))['h_fin'] (aux: true_metrics, parameter).

    .venv/bin/python scripts/hfin_01_solve.py --workers 8                 # all cases
    .venv/bin/python scripts/hfin_01_solve.py --cases E3 --out-dir <scratch>   # timing run
Output: results/dram/hfin/solve.json (+ cases/<ID>.json with spectra, CD(z) curves, profile likelihood), solve.log
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ocdvox import dram_geometry as G  # noqa: E402
from ocdvox import dram_recipe as R  # noqa: E402
from ocdvox import hfin_recipe as HR  # noqa: E402
from ocdvox.hfin_recipe import H, Task  # noqa: E402

E_HFIN = (18.0, 24.0, 28.0, 34.0, 40.0)
LOGF = [None]
T0 = time.time()


def log(msg):
    line = f"[hfin {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f}m] {msg}"
    print(line, flush=True)
    if LOGF[0]:
        with open(LOGF[0], "a") as f:
            f.write(line + "\n")


def jdefault(x):
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return np.round(x.astype(np.float64), 6).tolist() if x.dtype.kind == "f" else x.tolist()
    raise TypeError(type(x))


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, default=jdefault, separators=(",", ":"), ensure_ascii=False, allow_nan=True)


# =============================================================================== cases
def build_cases(a):
    cases = []
    for k, h in enumerate(E_HFIN):
        p = R.NOMINAL.copy()
        p[H] = h
        note = None
        if not R.feasible(p):
            q = R.make_feasible(p)
            note = f"infeasible at h_fin {h}: nearest valid {q[H]:.2f}"
            p = q
        cases.append(dict(id=f"E{k + 1}", kind="E", params=p, aoi=65.0, seed=k + 1, note=note))
    d = np.load(a.db)
    te = np.flatnonzero(d["split"] == 2)
    Pt = d["params"][te].astype(np.float64)
    order = np.argsort(Pt[:, H])
    sel = [order[int((k + 0.5) / a.n_t * len(order))] for k in range(a.n_t)]
    for k, j in enumerate(sel):
        cases.append(dict(id=f"T{k + 1}", kind="T", params=Pt[j], aoi=65.0, seed=100 + k + 1, db_index=int(te[j]),
                          db_spectrum=d["spectra"][te[j]].astype(np.float64)))
    e3 = cases[2]
    cases.append(dict(id="S1", kind="S1", params=e3["params"].copy(), aoi=65.0 + a.s1_daoi, seed=e3["seed"],
                      note=f"measured at AOI {65.0 + a.s1_daoi:.2f} deg, model 65 deg; same noise draws as E3"))
    p = R.NOMINAL.copy()
    p[H], p[8] = 44.0, 133.5
    cases.append(dict(id="S3", kind="S3", params=R.make_feasible(p), aoi=65.0, seed=300,
                      note="range edge: h_fin 44, d_si 133.5 (generator h_fin 15-45, d_si 105-135)"))
    if a.cases:
        want = set(a.cases.split(","))
        cases = [c for c in cases if c["id"] in want or (c["id"] == "E3" and "S2" in want)]
    for c in cases:
        if not R.feasible(c["params"]):
            raise RuntimeError(f"{c['id']} infeasible")
    return cases


# =============================================================================== per-case pipeline
def case_gen(c, a):
    harm = None
    meas = c["meas"]["meas"]
    cf = list(R.CLASSIC_FREE)
    proj, m1 = yield [Task("project", dict(frac=c["ml_frac"], starts=c["proj_starts"])),
                      Task("classic", dict(meas_base=meas["base"], max_nfev=a.classic_nfev, n_starts=1,
                                           max_retries=a.classic_retries, harmonics=harm))]
    for nm, r in (("projection", proj), ("classic", m1)):
        if "_error" in r:
            raise RuntimeError(f"{c['id']} {nm} failed:\n{r['_error']}")
    log(f"{c['id']}: projection h {proj['params'][H]:.2f} ({proj['time_s']:.0f}s), classic h {m1['params'][H]:.2f} "
        f"chi2 {m1['chi2']:.2f} nsim {m1['nsim']} ({m1['time_s']:.0f}s)")
    starts = dict(ml=proj["params"], classic=m1["params"])
    # local profile: warm-start LM for E / S1 (/ S2), frozen-Jacobian GN for S3; T: base linear, ext a.t_profile
    prof_mode = {"E": a.profile, "S1": a.profile, "S3": "gn"}.get(c["kind"])
    if c["id"] in a.lm_cases.split(","):
        prof_mode = "lm"
    opts = {}
    for cfg in HR.CONFIGS:
        pm = prof_mode
        if c["kind"] == "T" and cfg == "ext":
            pm = a.t_profile if a.t_profile != "none" else None
        opts[cfg] = dict(max_nfev=a.max_nfev if cfg == "base" else a.ext_nfev, profile=pm,
                         profile_nfev=a.profile_nfev, wide=(a.wide if pm else None), gn_steps=2, harmonics=harm)
    models = [("full13", starts, opts)]
    if c["id"] == "E3" and a.s2:
        o2 = {cfg: dict(opts[cfg], profile=a.profile, wide=a.wide) for cfg in HR.CONFIGS}
        models.append(("classic9", dict(classic=m1["params"], ml=R.classic_projection(proj["params"])), o2))
    # stage 1: base LM from the starts (all models in parallel)
    fbs = yield [HR.fit_stage(meas, "base", mdl, st, op["base"], log=log, tag=f"{c['id']}/{mdl}/base")
                 for mdl, st, op in models]

    def ext_chain(mdl, fb, st, op):
        # ext LM starts from the base LM end point of each start (coarse-to-fine; start names kept)
        st_e = {f["name"]: f["params"] for f in fb["fits"]} or st
        fe = yield from HR.fit_stage(meas, "ext", mdl, st_e, op["ext"], log=log, tag=f"{c['id']}/{mdl}/ext")
        for f in fe["fits"]:
            f["start_orig"] = np.asarray(st[f["name"]])
        out = yield from HR.certify_stage(meas, "ext", mdl, fe["fits"], op["ext"], log=log,
                                          tag=f"{c['id']}/{mdl}/ext", t_fit=fe["t_fit"])
        return out

    subs, keys = [], []
    for (mdl, st, op), fb in zip(models, fbs):
        subs.append(HR.certify_stage(meas, "base", mdl, fb["fits"], op["base"], log=log, tag=f"{c['id']}/{mdl}/base",
                                     t_fit=fb["t_fit"]))
        keys.append((mdl, "base"))
        subs.append(ext_chain(mdl, fb, st, op))
        keys.append((mdl, "ext"))
    out = yield subs
    return dict(proj=proj, m1=m1, pipes=dict(zip(keys, out)))


# =============================================================================== records
def sdf_hfin(frac):
    """Level-set H_fin (ocdvox.dram_sdf.hfin_from_frac) and its window variant; None if the module is missing."""
    m = HR._sdf()
    if m is None:
        return None
    r = m.hfin_from_frac(np.asarray(frac))
    return dict(h_fin=float(r["h_fin"]), h_fin_win=float(r["h_fin_win"]), d_act=float(r["d_act"]),
                d_sti=float(r["d_sti"]))


def _round_contours(cs, step=2):
    out = {}
    for name in ("xz", "yz"):
        sec = cs[name]
        out[name] = dict(axis=sec["axis"], at=sec.get("at"),
                         contours={m: [np.round(np.asarray(c)[::step], 2) for c in v] for m, v in sec["contours"].items()})
        if "mat" in sec and np.asarray(sec["mat"]).size <= 4096:
            out[name]["mat"] = np.asarray(sec["mat"], np.int8)
            out[name]["h"], out[name]["z"] = np.round(np.asarray(sec["h"]), 3), np.round(np.asarray(sec["z"]), 3)
    out["markers"] = cs.get("markers")
    return out


def xsec_params(p):
    m = HR._sdf()
    return None if m is None else _round_contours(m.cross_sections(np.asarray(p, np.float64), res=0.5))


def xsec_frac(frac):
    m = HR._sdf()
    return None if m is None else _round_contours(m.cross_sections_frac(np.asarray(frac)), step=1)


def method_entry(p, chi2=None, cert=None, extra=None):
    """Reported H_fin = regression parameter h_fin (manager rule 1); cross-checks: SPEC D1 window metric of
    voxelize(p) and the level set hfin_from_frac(voxelize(p))."""
    vox = R._gv().voxelize(np.asarray(p, np.float64))
    sd = sdf_hfin(vox)
    e = dict(params=np.asarray(p), hfin=float(p[H]), hfin_voxel=HR.hfin_metric(p), chi2=chi2,
             hfin_sdf=None if sd is None else sd["h_fin"],
             sdf_check=None if sd is None else sd["h_fin"] - float(p[H]))
    if cert is not None:
        e["cert"] = {k: v for k, v in cert.items() if k != "params"}
    if extra:
        e.update(extra)
    return e


def pipe_summary(pr):
    if pr is None or pr.get("cert") is None:
        return None
    cert = pr["cert"]
    fits = [dict(name=f["name"], hfin=f["hfin"], chi2=f["chi2"], chi2_init=f["chi2_init"], obj=f["obj"],
                 nsim=f["nsim"], time_s=f["time_s"], params=f["params"]) for f in pr["fits"]]
    bf = next(f for f in pr["fits"] if f["name"] == pr["best"])
    best_fit_sim = HR.unpack(bf["sim"], pr["config"])
    o_min = min([f["obj"] for f in pr["fits"]] + [q["obj"] for q in (pr["profile"] or []) + (pr["wide"] or [])])

    def curve(lst):
        return [dict(h=q["h"], dchi2=q["obj"] - o_min, chi2=q["chi2"], hfin_metric=HR.hfin_metric(q["params"]),
                     nsim=q["nsim"], cand_obj=q["cand_obj"], params=q["params"]) for q in sorted(lst or [], key=lambda d: d["h"])]
    return dict(config=pr["config"], model=pr["model"], fits=fits, best=pr["best"], cert=cert,
                profile=curve(pr["profile"]), wide=curve(pr["wide"]), timing=pr["timing"],
                crb_sd=pr["jac"]["crb_sd"], step=pr["jac"]["step"], fit_sim=best_fit_sim)


def assemble(c, res, a):
    pt = c["params"]
    sd_t = sdf_hfin(R._gv().voxelize(pt))
    truth = dict(params=pt, hfin=float(pt[H]), hfin_voxel=HR.hfin_metric(pt),
                 hfin_sdf=None if sd_t is None else sd_t["h_fin"],
                 hfin_true_metrics=float(G.true_metrics(pt)["h_fin"]), shape=HR.shape_hfin(R._gv().voxelize(pt)))
    prof_t = HR.profiles(pt)
    meth = {}
    sd0 = sdf_hfin(c["ml_frac"])
    h_win = float(R.metrics_of_frac(c["ml_frac"])["h_fin"])
    meth["M0"] = dict(hfin=sd0["h_fin"] if sd0 else h_win, hfin_win=h_win, hfin_sdf=None if sd0 is None else sd0,
                      definition="level set hfin_from_frac(frac_ml)" if sd0 else "window dram_metrics",
                      shape=HR.shape_hfin(c["ml_frac"]),
                      params=res["proj"]["params"], hfin_param=float(res["proj"]["params"][H]),
                      hfin_proj_metric=HR.hfin_metric(res["proj"]["params"]), ml_params_hat=c["ml_params_hat"])
    meth["M1"] = method_entry(res["m1"]["params"], res["m1"]["chi2"],
                              extra=dict(nsim=res["m1"]["nsim"], time_s=res["m1"]["time_s"]))
    pipes = {}
    for (model, cfg), pr in res["pipes"].items():
        s = pipe_summary(pr)
        pipes[f"{model}/{cfg}"] = s
    for mname, key in (("M2", "full13/base"), ("M3", "full13/ext")):
        s = pipes.get(key)
        if s is None:
            continue
        cert = s["cert"]
        meth[mname] = method_entry(cert["params"], cert["chi2"], cert,
                                   extra=dict(time_s=s["timing"]["total_s"], nsim=s["timing"]["nsim_fit"]
                                              + s["timing"]["nsim_jac"] + s["timing"]["nsim_profile"]))
    for m in meth.values():
        m["err"] = m["hfin"] - truth["hfin"]
        if "hfin_win" in m:
            m["err_win"] = m["hfin_win"] - truth["hfin"]
        if "params" in m:
            pp = HR.profiles(m["params"])
            m["profile_rmse"] = HR.profile_rmse(prof_t, pp)
            m["cd_profile"] = dict(cd_aa=pp["cd_aa"], cd_sti=pp["cd_sti"], cd_aa_vox=pp["cd_aa_vox"],
                                   cd_sti_vox=pp["cd_sti_vox"])
        if "cert" in m:
            ce = m["cert"]
            m["covered997"] = bool(ce["ci997"][0] <= truth["hfin"] <= ce["ci997"][1])
            m["covered68"] = bool(ce["ci68"][0] <= truth["hfin"] <= ce["ci68"][1])
            m["covered_interval"] = bool(ce["interval"][0] <= truth["hfin"] <= ce["interval"][1])
    meas = c["meas"]
    rec = dict(id=c["id"], kind=c["kind"], aoi_meas=c["aoi"], seed=[a.seed, c["seed"]], note=c.get("note"),
               db_index=c.get("db_index"), truth=truth, methods=meth,
               xsec=dict(truth=xsec_params(pt), M3=xsec_params(meth["M3"]["params"]) if "M3" in meth else None,
                         M0=xsec_frac(c["ml_frac"])),
               cd_truth=dict(z=prof_t["z"], cd_aa=prof_t["cd_aa"], cd_sti=prof_t["cd_sti"], z_vox=prof_t["z_vox"],
                             cd_aa_vox=prof_t["cd_aa_vox"], cd_sti_vox=prof_t["cd_sti_vox"]),
               spectra=dict(wavelengths=HR.gs.WAVELENGTHS, measured=meas["meas"], true=meas["true"],
                            fit_M2=pipes.get("full13/base", {}).get("fit_sim") if pipes.get("full13/base") else None,
                            fit_M3=pipes.get("full13/ext", {}).get("fit_sim") if pipes.get("full13/ext") else None,
                            fit_M1=res["m1"]["sim"]),
               pipelines={k: (None if v is None else {kk: vv for kk, vv in v.items() if kk != "fit_sim"})
                          for k, v in pipes.items()})
    out = [rec]
    if ("classic9", "base") in res["pipes"]:      # S2 record (same measurement as E3)
        m2 = {}
        m2["M1"] = meth["M1"]
        for mname, key in (("M2c", "classic9/base"), ("M3c", "classic9/ext")):
            s = pipes.get(key)
            if s is None:
                continue
            cert = s["cert"]
            e = method_entry(cert["params"], cert["chi2"], cert,
                             extra=dict(time_s=s["timing"]["total_s"], nsim=s["timing"]["nsim_fit"]
                                        + s["timing"]["nsim_jac"] + s["timing"]["nsim_profile"]))
            e["err"] = e["hfin"] - truth["hfin"]
            pp = HR.profiles(e["params"])
            e["profile_rmse"] = HR.profile_rmse(prof_t, pp)
            e["cd_profile"] = dict(cd_aa=pp["cd_aa"], cd_sti=pp["cd_sti"], cd_aa_vox=pp["cd_aa_vox"],
                                   cd_sti_vox=pp["cd_sti_vox"])
            ce = e["cert"]
            e["covered997"] = bool(ce["ci997"][0] <= truth["hfin"] <= ce["ci997"][1])
            e["covered68"] = bool(ce["ci68"][0] <= truth["hfin"] <= ce["ci68"][1])
            e["covered_interval"] = bool(ce["interval"][0] <= truth["hfin"] <= ce["interval"][1])
            m2[mname] = e
        out.append(dict(id="S2", kind="S2", aoi_meas=c["aoi"], seed=[a.seed, c["seed"]],
                        note="E3 measurement solved with the classic 9-parameter model (bow = rnd = dcd_sti = 0) "
                             f"+ certificate; truth bow {pt[5]:.2f}, rnd {pt[7]:.2f}, dcd_sti {pt[10]:.2f}",
                        truth=truth, methods=m2, cd_truth=rec["cd_truth"],
                        spectra=dict(wavelengths=HR.gs.WAVELENGTHS, measured=meas["meas"],
                                     fit_M2c=pipes["classic9/base"]["fit_sim"] if pipes.get("classic9/base") else None,
                                     fit_M3c=pipes["classic9/ext"]["fit_sim"] if pipes.get("classic9/ext") else None),
                        pipelines={k: {kk: vv for kk, vv in pipes[k].items() if kk != "fit_sim"}
                                   for k in ("classic9/base", "classic9/ext") if pipes.get(k)}))
    return out


def compact(rec):
    """solve.json per-case entry (no spectra / curves / params arrays except the 13 parameters)."""
    m = {}
    for k, v in rec["methods"].items():
        e = {kk: v.get(kk) for kk in ("hfin", "hfin_voxel", "hfin_sdf", "sdf_check", "hfin_win", "err", "err_win",
                                      "chi2", "covered997", "covered68", "definition",
                                      "covered_interval", "time_s", "nsim", "profile_rmse", "hfin_proj_metric",
                                      "shape") if kk in v}
        if "params" in v:
            e["params"] = v["params"]
        if "cert" in v:
            ce = v["cert"]
            e["cert"] = {kk: ce.get(kk) for kk in ("certified", "reasons", "notes", "hfin", "hfin_reported",
                                                   "hfin_metric", "ci68", "ci997", "interval", "ci68_metric", "ci997_metric",
                                                   "interval_metric",
                                                   "crb3", "post3", "sigma68", "profile_sigma", "ratio", "chi2",
                                                   "chi2_red", "gate", "start_spread", "recentred", "profile_kind",
                                                   "checks")}
        m[k] = e
    return dict(id=rec["id"], kind=rec["kind"], aoi_meas=rec["aoi_meas"], note=rec.get("note"),
                db_index=rec.get("db_index"), truth={k: rec["truth"][k] for k in ("params", "hfin", "hfin_voxel",
                                                                                 "hfin_sdf", "hfin_true_metrics",
                                                                                 "shape")},
                methods=m)


# =============================================================================== summary
def stats(errs):
    e = np.asarray([x for x in errs if x is not None and np.isfinite(x)], np.float64)
    if e.size == 0:
        return dict(n=0)
    rmse = float(np.sqrt(np.mean(e ** 2)))
    return dict(n=int(e.size), rmse=rmse, three_sigma=3 * rmse, bias=float(np.mean(e)), max_abs=float(np.max(np.abs(e))))


def paired_bootstrap(e_a, e_b, B=5000, seed=0):
    """RMSE(a) - RMSE(b) over cases (paired resampling), 95 % CI."""
    e_a, e_b = np.asarray(e_a, float), np.asarray(e_b, float)
    rng = np.random.default_rng(seed)
    n = e_a.size
    d0 = np.sqrt(np.mean(e_a ** 2)) - np.sqrt(np.mean(e_b ** 2))
    ds = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        ds.append(np.sqrt(np.mean(e_a[i] ** 2)) - np.sqrt(np.mean(e_b[i] ** 2)))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return dict(n=int(n), diff_rmse=float(d0), ci95=[float(lo), float(hi)], significant=bool(hi < 0 or lo > 0))


def summarize(recs):
    sets = {"in_model": [r for r in recs if r["kind"] in ("E", "T", "S3")],
            "E": [r for r in recs if r["kind"] == "E"], "T": [r for r in recs if r["kind"] == "T"],
            "all_but_S2": [r for r in recs if r["kind"] != "S2"]}
    out = {}
    for sname, rs in sets.items():
        tab = {}
        for mname in ("M0", "M0win", "M1", "M2", "M3"):
            if mname == "M0win":
                t = stats([r["methods"]["M0"].get("err_win") for r in rs if "M0" in r["methods"]])
                tab[mname] = t
                continue
            es = [r["methods"][mname]["err"] for r in rs if mname in r["methods"]]
            t = stats(es)
            if mname in ("M2", "M3"):
                ms = [r["methods"][mname] for r in rs if mname in r["methods"]]
                if ms:
                    cert = [m["cert"]["certified"] for m in ms]
                    t["cert_rate"] = float(np.mean(cert))
                    t["n_cert"] = int(np.sum(cert))
                    t["coverage997"] = float(np.mean([m["covered997"] for m in ms]))
                    t["coverage68"] = float(np.mean([m["covered68"] for m in ms]))
                    t["coverage_interval"] = float(np.mean([m["covered_interval"] for m in ms]))
                    t["certified_only"] = stats([m["err"] for m in ms if m["cert"]["certified"]])
                    t["certified_coverage997"] = (float(np.mean([m["covered997"] for m in ms if m["cert"]["certified"]]))
                                                  if any(cert) else None)
                    t["mean_ci997_halfwidth"] = float(np.mean([0.5 * (m["cert"]["ci997"][1]
                                                                      - m["cert"]["ci997"][0]) for m in ms]))
                    t["crb3_median"] = float(np.median([m["cert"]["crb3"] for m in ms]))
                    t["chi2_red_median"] = float(np.median([m["cert"]["chi2_red"] for m in ms]))
            ts = [r["methods"][mname].get("time_s") for r in rs if mname in r["methods"]]
            ts = [x for x in ts if x is not None]
            if ts:
                t["time_s_mean"] = float(np.mean(ts))
            pr = [r["methods"][mname].get("profile_rmse") for r in rs if mname in r["methods"]]
            pr = [x for x in pr if x]
            if pr:
                t["profile_rmse_mean"] = {k: float(np.nanmean([x[k] for x in pr])) for k in pr[0]}
            tab[mname] = t
        bs = {}
        full = [r for r in rs if all(m in r["methods"] for m in ("M1", "M2", "M3"))]
        if len(full) >= 3:
            e = {m: [r["methods"][m]["err"] for r in full] for m in ("M0", "M1", "M2", "M3")}
            bs["M3_vs_M1"] = paired_bootstrap(e["M3"], e["M1"])
            bs["M2_vs_M1"] = paired_bootstrap(e["M2"], e["M1"])
            bs["M3_vs_M2"] = paired_bootstrap(e["M3"], e["M2"])
            bs["M2_vs_M0"] = paired_bootstrap(e["M2"], e["M0"])
        out[sname] = dict(n=len(rs), ids=[r["id"] for r in rs], methods=tab, bootstrap=bs)
    return out


# =============================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--db", default="data/dram/db.npz")
    ap.add_argument("--models", default="models/dram/")
    ap.add_argument("--out-dir", default="results/dram/hfin")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--cases", default="", help="comma list of case ids (default all; 'S2' runs with E3)")
    ap.add_argument("--n-t", type=int, default=4)
    ap.add_argument("--s1-daoi", type=float, default=0.1)
    ap.add_argument("--max-nfev", type=int, default=6, help="base LM max_nfev (from the ML / classic starts)")
    ap.add_argument("--ext-nfev", type=int, default=2, help="ext LM max_nfev (from the base LM end points)")
    ap.add_argument("--profile", default="gn", choices=("lm", "gn"))
    ap.add_argument("--lm-cases", default="E3", help="cases whose local profile uses warm-start LM (check of GN)")
    ap.add_argument("--profile-nfev", type=int, default=1)
    ap.add_argument("--wide", default="gn", choices=("lm", "gn"))
    ap.add_argument("--t-profile", default="gn", choices=("lm", "gn", "none"))
    ap.add_argument("--classic-nfev", type=int, default=8)
    ap.add_argument("--classic-retries", type=int, default=0)
    ap.add_argument("--no-s2", dest="s2", action="store_false")
    ap.add_argument("--torch-threads", type=int, default=4)
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    os.makedirs(os.path.join(a.out_dir, "cases"), exist_ok=True)
    LOGF[0] = os.path.join(a.out_dir, "solve.log")
    log(f"start: workers {a.workers}, max_nfev {a.max_nfev}, profile {a.profile}/{a.profile_nfev}, wide {a.wide}, "
        f"T profile {a.t_profile}, classic nfev {a.classic_nfev} retries {a.classic_retries}, seed {a.seed}")
    cases = build_cases(a)
    log("cases: " + ", ".join(f"{c['id']}(h {c['params'][H]:.2f})" for c in cases))

    import multiprocessing as mp
    pool = mp.get_context("spawn").Pool(a.workers, initializer=HR.worker_init)
    t0 = time.time()
    # ---- measurements (Jones at 3 angles per case; S1 at 65.1 deg)
    Js = pool.map(HR.run_task, [Task("jones", dict(p=c["params"], aoi=c["aoi"], config="ext")) for c in cases])
    for c, J in zip(cases, Js):
        if isinstance(J, dict):
            raise RuntimeError(J["_error"])
        c["meas"] = HR.measure(c["params"], [a.seed, c["seed"]], aoi=c["aoi"], jones=J)
        if "db_spectrum" in c:
            dev = float(np.max(np.abs(c["meas"]["true"]["base"] - c["db_spectrum"])))
            c["db_dev"] = dev
            if dev > 1e-6:
                log(f"WARNING {c['id']}: base spectrum differs from the DB by {dev:.2e}")
    log(f"measurements {time.time() - t0:.0f}s")
    # ---- ML
    t0 = time.time()
    import torch
    from ocdvox import dram_ml
    torch.set_num_threads(max(1, a.torch_threads))
    model = dram_ml.DRAMModel.load(a.models, device="cpu")
    S = np.stack([c["meas"]["meas"]["base"] for c in cases])
    r_ml = model.predict(S)
    gv = R._gv()
    for j, c in enumerate(cases):
        fr = np.asarray(r_ml["frac"][j], np.float32)
        c["ml_frac"] = fr
        c["ml_params_hat"] = np.asarray(r_ml["params_hat"][j], np.float64)
        c["proj_starts"] = [R.init_from_profile(gv.extract_profile(fr)), R.make_feasible(c["ml_params_hat"])]
    log(f"ML predict {time.time() - t0:.1f}s")
    del model

    recs, t_case = [], {}

    def on_done(key, res):
        c = next(x for x in cases if x["id"] == key)
        try:
            for rec in assemble(c, res, a):
                rec["wall_s_since_start"] = time.time() - T0
                dump(rec, os.path.join(a.out_dir, "cases", f"{rec['id']}.json"))
                recs.append(compact(rec))
                ms = rec["methods"]
                log(f"DONE {rec['id']}: truth {rec['truth']['hfin']:.2f} | " + " | ".join(
                    f"{k} {v['hfin']:.2f} ({v['err']:+.2f})"
                    + (f" {'CERT' if v['cert']['certified'] else 'no-cert'} [{v['cert']['ci997'][0]:.2f},"
                       f"{v['cert']['ci997'][1]:.2f}] chi2r {v['cert']['chi2_red']:.2f}" if 'cert' in v else "")
                    for k, v in ms.items()))
                for k, v in ms.items():
                    if "cert" in v and v["cert"]["reasons"]:
                        log(f"     {rec['id']}/{k} reasons: " + " ; ".join(v["cert"]["reasons"]))
        except Exception:
            import traceback
            log(f"ASSEMBLY FAILED {key}:\n{traceback.format_exc()}")
        log(f"progress {len({r['id'] for r in recs})}/{len(cases) + (1 if any(x['id'] == 'E3' for x in cases) and a.s2 else 0)}")

    pipes = {c["id"]: case_gen(c, a) for c in cases}
    # long-running cases first (more expensive T ext profile last is fine)
    run_pipelines_t0 = time.time()
    HR.run_pipelines(pipes, pool, log=log, on_done=on_done)
    pool.close()
    pool.join()
    wall = time.time() - run_pipelines_t0
    order = {c["id"]: k for k, c in enumerate(cases)}
    order["S2"] = order.get("E3", 0) + 0.5
    recs.sort(key=lambda r: order.get(r["id"], 99))
    summ = summarize(recs)
    res = dict(
        description="H_fin certified recipe (SPEC D4): M0 ML, M1 classic 9, M2 certified base, M3 certified ext",
        truth_definition="dram_metrics(extract_profile(voxelize(p_true)))['h_fin'] (SPEC D1); aux true_metrics",
        settings=dict(vars(a), local_grid=HR.LOCAL_GRID, wide_grid=HR.WIDE_GRID, gate_q=HR.GATE_Q,
                      ratio_max=HR.RATIO_MAX, min_local_step=HR.MIN_LOCAL_STEP, harmonics=list(HR.gs.HARMONICS),
                      factorization=HR.gs.FACTORIZATION, layering=HR.gs.layering(),
                      noise="spectra.add_noise; phi=90 N/C/S same NCS model, independent draw",
                      seed_rule="default_rng([seed, case_seed]); E k -> k, T k -> 100 + k, S1 = E3, S3 -> 300",
                      sdf_module=HR._sdf() is not None),
        cases=recs, summary=summ, wall_s=time.time() - T0, pipeline_wall_s=wall)
    dump(res, os.path.join(a.out_dir, "solve.json"))
    for sname in ("in_model",):
        s = summ[sname]
        log(f"summary [{sname}, n={s['n']}]")
        for m, t in s["methods"].items():
            if t.get("n"):
                log(f"  {m}: RMSE {t['rmse']:.3f}  3s {t['three_sigma']:.3f}  max {t['max_abs']:.3f}"
                    + (f"  cert {t['cert_rate']:.2f}  cov997 {t['coverage997']:.2f}" if "cert_rate" in t else ""))
        for k, b in s["bootstrap"].items():
            log(f"  bootstrap {k}: dRMSE {b['diff_rmse']:+.3f} CI [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]")
    log(f"done in {(time.time() - T0) / 60:.1f} min -> {a.out_dir}/solve.json")


if __name__ == "__main__":
    main()
