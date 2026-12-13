"""Hybrid recipe "ML voxel -> physics refinement" on the classic OCD subset (run after 03_evaluate).

Steps per measured spectrum (the same 24 rows and the same noisy measurement as
results/classic_vs_ml.json -- 03's seed and noise draw are reproduced and checked against
results/examples.json):
  1. voxel-ML prediction (latent-refined)                                            [ms]
  2. projection of the predicted voxels onto the 13-parameter free-form generator, no RCWA:
     argmin_p ||voxelize(p) - frac_ML||^2 (corner quadrant, volume-fraction L2), starts = analytic
     init from extract_profile_pred(frac_ML) and the ML parameter head  -> physically valid init
  3. RCWA-in-the-loop LM (TRF) over all 13 parameters, residual whitened with the full instrument-
     noise covariance, plus a Gaussian prior N(p_proj, sigma_cal^2): sigma_cal = RMS error of step 2
     vs truth measured on the VALIDATION split (n_cal samples, independent noise) -- a calibrated
     estimate of the ML+projection error, i.e. the prior is the ML posterior.  It pins the 3
     spectrally unobservable directions (cd_top/mask_dcd/bow/Legendre combinations) to the ML
     geometry while the observable directions are dominated by the spectrum.  (--prior range:
     generator range as prior, sigma = range/sqrt(12), centred mid-range, for comparison.)
Outputs results/hybrid.json (schema parallel to classic_vs_ml.json) and adds a "hybrid" block to
results/summary.json.

    .venv/bin/python scripts/04_hybrid.py --workers 6 --max-nfev 8
    .venv/bin/python scripts/04_hybrid.py --limit 2 --out <scratch>/hybrid_test.json --no-summary  # quick test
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

from ocdvox import recipe, spectra, voxel  # noqa: E402

_spec = importlib.util.spec_from_file_location("ev03", os.path.join(ROOT, "scripts", "03_evaluate.py"))
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)
log = ev.log


# ------------------------------------------------------------------------------- worker tasks
_LIB = {}


def _winit():
    from ocdvox.database import _worker_init
    _worker_init()


def _task(t):
    kind, key, payload, opts = t
    t0 = time.time()
    if kind == "proj":
        frac, starts = payload
        res = recipe.project_to_params(frac, starts=starts)
    elif kind == "classic":
        # ablation start: the production classic recipe (trapezoid library search + 7-param LM, same settings as 03)
        meas, lib_path = payload
        lib = _LIB.get(lib_path)
        if lib is None:
            lib = _LIB[lib_path] = recipe.ClassicLibrary(lib_path).load()
        r = lib.fit(meas, level=1.0, max_nfev=opts["max_nfev"], n_starts=1, max_retries=2,
                    harmonics=tuple(opts["harmonics"]))
        res = dict(params=r["params"], cost=float(r["chi2"]), classic_chi2=float(r["chi2"]), nsim=r.get("nsim_total"))
    elif kind == "hybrid":
        meas, p0, mu, sd = payload
        r = recipe.refine(meas, p0, list(range(13)), level=1.0, max_nfev=opts["max_nfev"],
                          harmonics=tuple(opts["harmonics"]), prior_mu=mu, prior_sigma=sd)
        res = {k: r[k] for k in ("params", "chi2", "gof_r2", "chi2_diag", "chi2_init", "prior_chi2", "nsim",
                                 "nfev", "sim", "sim_init", "success", "status")}
    else:
        raise ValueError(kind)
    return kind, key, res, time.time() - t0


def proj_starts(frac, params_hat):
    from ocdvox import ml
    pr = ml.extract_profile_pred(frac)
    return [recipe.init_from_profile(pr), np.clip(params_hat, recipe.LO, recipe.HI)]


# ------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/db.npz")
    ap.add_argument("--models", default="models/")
    ap.add_argument("--results", default="results/")
    ap.add_argument("--out", default=None, help="default <results>/hybrid.json")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-nfev", type=int, default=8, help="LM iterations cap (each = 14 RCWA solves)")
    ap.add_argument("--n-cal", type=int, default=96, help="validation samples for the prior calibration")
    ap.add_argument("--prior", default="ml", choices=("ml", "range"))
    ap.add_argument("--init", default="ml", choices=("ml", "classic"),
                    help="ml: ML voxel projection (the recipe); classic: ABLATION without ML -- start the 13-param "
                         "LM from the classic trapezoid fit (library + 7-param LM), i.e. 'classic OCD with an "
                         "extended model'. Use with --prior range and --out/--no-summary.")
    ap.add_argument("--lib", default="data/classic_lib.npz")
    ap.add_argument("--limit", type=int, default=0, help="only the first N classic rows (quick test)")
    ap.add_argument("--seed", type=int, default=None, help="03's seed (default: from summary.json)")
    ap.add_argument("--harmonics", type=int, nargs=2, default=(2, 2))
    ap.add_argument("--no-summary", action="store_true", help="do not add the hybrid block to summary.json")
    ap.add_argument("--torch-threads", type=int, default=2)
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    T0 = time.time()
    timing = {}
    out = a.out or os.path.join(a.results, "hybrid.json")
    summ_path = os.path.join(a.results, "summary.json")
    summ = json.load(open(summ_path))
    cvm = json.load(open(os.path.join(a.results, "classic_vs_ml.json")))
    seed = summ["seed"] if a.seed is None else a.seed

    import torch
    from ocdvox import ml
    torch.set_num_threads(max(1, a.torch_threads))

    # ---------------------------------------------------------------- reproduce 03's measurement
    d = np.load(a.db)
    split = d["split"]
    S_all, P_all = d["spectra"].astype(np.float64), d["params"].astype(np.float64)
    idx = np.flatnonzero(split == {"test": 2, "val": 1}.get(summ.get("split", "test"), 2))
    if summ.get("n_eval") and summ["n_eval"] < idx.size:
        idx = idx[:summ["n_eval"]]
    n = idx.size
    P, S_true = P_all[idx], S_all[idx]
    S_meas = spectra.add_noise(S_true, np.random.default_rng(seed), 1.0)
    ex_path = os.path.join(a.results, "examples.json")
    if os.path.exists(ex_path):
        exj = json.load(open(ex_path))
        dev = max(float(np.max(np.abs(np.array(c["spectra"]["measured"], float) - S_meas[c["row"]])
                               / np.maximum(np.abs(S_meas[c["row"]]), 1e-3))) for c in exj["cases"])
        log(f"measurement reproduction vs examples.json: max rel. diff {dev:.1e} (4-digit rounding)")
        if dev > 2e-3:
            raise RuntimeError("could not reproduce 03's measured spectra (seed / DB mismatch)")
    rows = [int(r) for r in cvm["rows"]]
    if a.limit:
        rows = rows[:a.limit]
    rows_a = np.array(rows)
    log(f"{len(rows)} classic-subset rows, seed {seed}, prior '{a.prior}', max_nfev {a.max_nfev}, workers {a.workers}")

    model = ml.VoxelOCDModel.load(a.models, device="cpu")
    import multiprocessing as mp
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_winit)

    # ---------------------------------------------------------------- prior calibration on val
    t0 = time.time()
    lo_sd = 0.02 * recipe.RANGE
    if a.prior == "ml":
        iv = np.flatnonzero(split == 1)[:a.n_cal]
        Sv = spectra.add_noise(S_all[iv], np.random.default_rng(seed + 555), 1.0)
        rv = model.predict(Sv, refine=True)
        tasks = [("proj", k, (rv["frac"][k], proj_starts(rv["frac"][k], rv["params_hat"][k])), {})
                 for k in range(len(iv))]
        pv = np.zeros((len(iv), 13))
        for _, k, res, _ in pool.imap_unordered(_task, tasks, chunksize=2):
            pv[k] = res["params"]
        err = pv - P_all[iv]
        sig = np.maximum(np.sqrt(np.mean(err ** 2, axis=0)), lo_sd)
        cal = dict(n=int(len(iv)), split="val", rms=np.sqrt(np.mean(err ** 2, axis=0)), bias=err.mean(0),
                   sigma=sig, floor="2% of range")
    else:
        sig = recipe.RANGE / np.sqrt(12.0)
        cal = dict(sigma=sig, note="uniform generator range as Gaussian: sigma = range/sqrt(12), mean = mid-range")
    timing["prior_calibration_s"] = time.time() - t0
    log("prior sigma: " + ", ".join(f"{nm} {s:.3g}" for nm, s in zip(voxel.PARAM_NAMES, sig))
        + f"  ({timing['prior_calibration_s']:.0f}s)")

    # ---------------------------------------------------------------- ML + projection on the rows
    t0 = time.time()
    r = model.predict(S_meas[rows_a], refine=True)
    t_ml = time.time() - t0
    if a.init == "classic":
        if a.prior == "ml":
            raise SystemExit("--init classic is the no-ML ablation: use --prior range")
        copts = dict(max_nfev=8, harmonics=list(a.harmonics))      # same classic settings as 03 (classic_vs_ml.json)
        tasks = [("classic", i, (S_meas[i], a.lib), copts) for i in rows]
    else:
        tasks = [("proj", i, (r["frac"][j], proj_starts(r["frac"][j], r["params_hat"][j])), {})
                 for j, i in enumerate(rows)]
    proj = {}
    for _, i, res, dt in pool.imap_unordered(_task, tasks, chunksize=1):
        proj[i] = dict(res, time_s=dt)
    timing["ml_predict_s"] = t_ml
    timing["projection_s"] = time.time() - t0 - t_ml
    log(f"ML predict {t_ml:.1f}s, projection {timing['projection_s']:.0f}s "
        f"(mean {np.mean([p['time_s'] for p in proj.values()]):.1f}s/sample/worker)")

    # ---------------------------------------------------------------- RCWA LM with prior
    t0 = time.time()
    opts = dict(max_nfev=a.max_nfev, harmonics=list(a.harmonics))
    tasks = []
    for i in rows:
        p0 = proj[i]["params"]
        mu = p0 if a.prior == "ml" else 0.5 * (recipe.LO + recipe.HI)
        tasks.append(("hybrid", i, (S_meas[i], p0, mu, sig), opts))
    hyb, cpu = {}, []
    for _, i, res, dt in pool.imap_unordered(_task, tasks, chunksize=1):
        hyb[i] = dict(res, time_s=dt)
        cpu.append(dt)
        log(f"  hybrid #{i}: chi2 {res['chi2_init']:.1f} -> {res['chi2']:.2f}  prior {res['prior_chi2']:.2f}  "
            f"nsim {res['nsim']}  {dt:.0f}s  ({len(hyb)}/{len(rows)}, {time.time() - t0:.0f}s)")
    pool.close()
    pool.join()
    timing["rcwa_lm_s"] = time.time() - t0
    timing["rcwa_lm_cpu_s_mean"] = float(np.mean(cpu))
    timing["nsim_mean"] = float(np.mean([h["nsim"] for h in hyb.values()]))

    # ---------------------------------------------------------------- metrics
    truth, st = ev.Store(n), {k: ev.Store(n) for k in ("hybrid", "hybrid_init", "ml_refined")}
    ft = voxel.voxelize_batch(P[rows_a])
    truth.put(rows_a, ev.profiles_of(ft, pred=False), params=P[rows_a])
    st["ml_refined"].put(rows_a, ev.profiles_of(r["frac"], pred=True), ev.iou_rows(r["frac"], ft), params=r["params_hat"])
    for name, src in (("hybrid", hyb), ("hybrid_init", proj)):
        Pp = np.stack([src[i]["params"] for i in rows])
        fp = voxel.voxelize_batch(Pp)
        st[name].put(rows_a, ev.profiles_of(fp, pred=False), ev.iou_rows(fp, ft), params=Pp)
    methods = {k: ev.summarize(v, truth, rows_a, P) for k, v in st.items()}
    strat = ev.stratified(st, truth, P, rows_a)
    ch_h = np.array([hyb[i]["chi2"] for i in rows])
    ch_0 = np.array([hyb[i]["chi2_init"] for i in rows])
    ch_t = np.array([recipe.gof(S_meas[i], S_true[i])["chi2"] for i in rows])
    ps_h = ev.per_sample_rmse(st["hybrid"], truth)
    ps_0 = ev.per_sample_rmse(st["hybrid_init"], truth)
    ps_m = ev.per_sample_rmse(st["ml_refined"], truth)
    ref = cvm["methods"]
    res = dict(
        n=len(rows), rows=rows, z=ev.ZC, seed=seed, full_subset=not a.limit,
        recipe=dict(init=a.init,
                    steps=(["classic OCD fit (trapezoid library + 7-param LM) -- no ML",
                            "RCWA LM over 13 params from the classic fit, full noise covariance + Gaussian prior"]
                           if a.init == "classic" else
                           ["voxel-ML (latent-refined)", "projection voxel->13 params (no RCWA)",
                            "RCWA LM over 13 params, full noise covariance + Gaussian prior"]),
                    prior=a.prior, prior_sigma=dict(zip(voxel.PARAM_NAMES, sig)), calibration=cal,
                    max_nfev=a.max_nfev, harmonics=list(a.harmonics), factorization=spectra.FACTORIZATION,
                    layering=spectra.LAYERING,
                    justification=("prior = ML posterior approximated by N(p_proj, sigma_cal^2), sigma_cal from the "
                                   "validation split; it only matters along spectrally unobservable directions "
                                   "(Fisher eigenvalues << 1 per range) and leaves observable ones to the data")),
        methods=methods,
        stratified=strat,
        reference_methods_from_classic_vs_ml={k: ref[k] for k in ref} if not a.limit else None,
        reference_stratified_from_classic_vs_ml=cvm["stratified"] if not a.limit else None,
        hybrid_fit=dict(
            chi2=dict(median=float(np.median(ch_h)), mean=float(np.mean(ch_h)), p90=float(np.percentile(ch_h, 90)),
                      frac_lt_2=float(np.mean(ch_h < 2))),
            chi2_init_median=float(np.median(ch_0)), truth_chi2_median=float(np.median(ch_t)),
            corr_chi2_vs_bow=float(np.corrcoef(ch_h, P[rows_a, 5])[0, 1]) if len(rows) > 2 else None,
            per_sample=[dict(row=i, bow_amp=P[i, 5], freeform_abs=float(np.abs(P[i, 8:11]).sum()),
                             chi2_init=hyb[i]["chi2_init"], chi2=hyb[i]["chi2"], gof_r2=hyb[i]["gof_r2"],
                             prior_chi2=hyb[i]["prior_chi2"], nsim=hyb[i]["nsim"], time_s=hyb[i]["time_s"],
                             proj_cost=proj[i]["cost"], D_eq_rmse_zpos=ps_h[i], init_D_eq_rmse_zpos=ps_0[i],
                             ml_D_eq_rmse_zpos=ps_m[i]) for i in rows]),
        closure=dict(hybrid=dict(chi2_median=float(np.median(ch_h)), chi2=ch_h),
                     hybrid_init=dict(chi2_median=float(np.median(ch_0)), chi2=ch_0),
                     truth=dict(chi2_median=float(np.median(ch_t))),
                     reference_chi2_median_from_closure_json=summ.get("closure_chi2_median")),
        timing=timing)
    timing["total_s"] = time.time() - T0
    timing["per_sample_wall_s"] = timing["total_s"] / max(len(rows), 1)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ev.dump(res, out)
    h, m0 = methods["hybrid"], methods["hybrid_init"]
    log(f"hybrid: D_eq z>0 RMSE {h['D_eq']['rmse_zpos']:.2f} nm (init {m0['D_eq']['rmse_zpos']:.2f}, ML "
        f"{methods['ml_refined']['D_eq']['rmse_zpos']:.2f}); closure chi2 median {np.median(ch_h):.2f} "
        f"(init {np.median(ch_0):.1f}, truth {np.median(ch_t):.2f}); total {timing['total_s'] / 60:.1f} min -> {out}")
    for sname, row in strat.items():
        log(f"   {sname:32s} n={row['n']:2d}  " + "  ".join(
            f"{k} {v['D_eq_rmse_zpos']:.2f}" for k, v in row.items() if isinstance(v, dict)))

    if not a.no_summary and not a.limit:
        def head(v):
            return dict(n=v["n"], iou_mean=v.get("iou", {}).get("mean"), D_eq_rmse_zpos=v["D_eq"]["rmse_zpos"],
                        D_eq_bias_zpos=v["D_eq"]["bias_zpos"], Dx_rmse=v["Dx"]["rmse"], Dy_rmse=v["Dy"]["rmse"],
                        t_mask_rmse=v["films"]["t_mask"]["rmse"], t_ox_rmse=v["films"]["t_ox"]["rmse"],
                        d_rec_rmse=v["films"]["d_rec"]["rmse"])
        summ["hybrid"] = ev.rnd(dict(
            description="ML voxel -> 13-param projection -> RCWA LM with ML-calibrated Gaussian prior (scripts/04_hybrid.py)",
            classic_subset=head(h), init_projection=head(m0),
            by_bow={k: v.get("hybrid", {}).get("D_eq_rmse_zpos") for k, v in strat.items()},
            closure_chi2_median=float(np.median(ch_h)), init_chi2_median=float(np.median(ch_0)),
            prior=a.prior, max_nfev=a.max_nfev, nsim_mean=timing["nsim_mean"],
            wall_s=timing["total_s"], workers=a.workers, file=os.path.basename(out)))
        with open(summ_path, "w") as f:
            json.dump(summ, f, separators=(",", ":"))
        log("added 'hybrid' block to summary.json")


if __name__ == "__main__":
    main()
