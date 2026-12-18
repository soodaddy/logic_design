"""DRAM BCAT: 13-parameter RCWA regression from different starting points (run after dram_03_evaluate.py).
Same design as scripts/gaa_04_refine.py (GAA) and 04_hybrid.py (contact hole).

On the classic-OCD subset of results/dram/classic_vs_ml.json (same rows, same noisy measurement: 03's seed is
reproduced and checked against results/dram/examples.json):
  A   "classic -> 13" : start = classic OCD result (CLASSIC_FREE 9 fit, bow = rnd = dcd_sti = 0), RCWA LM over all
                        13 parameters (no ML anywhere) = classic OCD with the extended shape model
  B   "ML -> 13"      : start = ML voxel prediction projected onto the 13 parameters (no RCWA:
                        dram_recipe.project_to_params, starts init_from_profile + ML params_hat), then the same LM
  A and B use the same wide Gaussian prior = generator range (mean mid-range, sigma = range/sqrt 12), i.e. only the
  spectrally unobservable directions are regularised (--prior none: plain LS).
  P   "ML prior" (optional, --init all or mlprior): start = B's projection AND Gaussian prior centred on it with
      sigma = --ml-prior-frac x range (hybrid 5: ML as an informative prior; optimistic - the ML carries the
      generator distribution).
Scored like 03: DRAM metrics of extract_profile(voxelize(p)) vs truth, per-metric RMSE / bias / 3 sigma / pass vs
control limits, RCWA closure chi2, paired bootstrap vs the classic 9-parameter result.

    .venv/bin/python scripts/dram_04_refine.py --workers 8 --max-nfev 8
    .venv/bin/python scripts/dram_04_refine.py --limit 2 --out <scratch>/refine_test.json   # quick test
Output: results/dram/refine.json (+ 'refine' block in results/dram/summary.json unless --no-summary / --limit).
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

from ocdvox import dram_geometry as G  # noqa: E402
from ocdvox import dram_recipe as R  # noqa: E402
from ocdvox import dram_spectra as gs  # noqa: E402

_spec = importlib.util.spec_from_file_location("dram_ev03", os.path.join(ROOT, "scripts", "dram_03_evaluate.py"))
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)
log = ev.log
INIT_LABEL = {"classic": "classic_to_13", "ml": "ml_to_13", "mlprior": "ml_prior_13"}
START_LABEL = {"classic": "classic9", "ml": "ml_start", "mlprior": None}


def _winit():
    from ocdvox.database import _worker_init
    _worker_init()


def _task(t):
    kind, key, payload, opts = t
    t0 = time.time()
    if kind == "proj":
        frac, starts = payload
        res = R.project_to_params(frac, starts=starts)
    elif kind == "refine":
        meas, p0, mu, sd = payload
        r = R.refine(meas, p0, list(range(G.N_PARAMS)), prior_mu=mu, prior_sigma=sd, level=1.0,
                     max_nfev=opts["max_nfev"], harmonics=tuple(opts["harmonics"]))
        res = {k: r[k] for k in ("params", "chi2", "gof_r2", "chi2_diag", "chi2_init", "prior_chi2", "nsim", "nfev",
                                 "sim", "sim_init", "success", "status", "infeasible_evals")}
    else:
        raise ValueError(kind)
    return kind, key, res, time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=None, help="default: summary.json 'db'")
    ap.add_argument("--models", default="models/dram/")
    ap.add_argument("--results", default="results/dram/")
    ap.add_argument("--out", default=None, help="default <results>/refine.json")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--max-nfev", type=int, default=8, help="LM iterations cap (each = 14 RCWA solves)")
    ap.add_argument("--init", default="both", choices=("both", "classic", "ml", "mlprior", "all"))
    ap.add_argument("--prior", default="range", choices=("range", "none"))
    ap.add_argument("--ml-prior-frac", type=float, default=0.1, help="ML-prior sigma = frac x range (--init mlprior/all)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None, help="03's seed (default: from summary.json)")
    ap.add_argument("--harmonics", type=int, nargs=2, default=None)
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--ml-stub", default=None, choices=(None, "params"),
                    help="pipeline test without a model (default: as recorded in summary.json)")
    ap.add_argument("--progress-stage", default="eval", help="scripts/progress.py stage ('' = off)")
    ap.add_argument("--progress-range", type=float, nargs=2, default=(0.55, 1.0))
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    ev.PROGRESS_RANGE[:] = list(a.progress_range)
    a.progress_stage = a.progress_stage or None
    os.chdir(ROOT)
    T0 = time.time()
    timing = {}
    harm = tuple(gs.HARMONICS if a.harmonics is None else a.harmonics)
    out = a.out or os.path.join(a.results, "refine.json")
    summ_path = os.path.join(a.results, "summary.json")
    summ = json.load(open(summ_path))
    cvm = json.load(open(os.path.join(a.results, "classic_vs_ml.json")))
    seed = summ["seed"] if a.seed is None else a.seed
    stub = (a.ml_stub == "params") if a.ml_stub is not None else bool(summ.get("stub"))
    gv = R._gv()
    ev.progress(a.progress_stage, "run", 0.02, "회귀 비교 시작")

    # ---------------------------------------------------------------- reproduce 03's measurement
    db = a.db or summ.get("db", "data/dram/db.npz")
    idx, P, S_true, S_meas, _ = ev.load_measurement(db, summ.get("split", "test"), summ.get("max_test", 0), seed)
    n = idx.size
    ex_path = os.path.join(a.results, "examples.json")
    if os.path.exists(ex_path):
        exj = json.load(open(ex_path))
        if exj["cases"]:
            dev = max(float(np.max(np.abs(np.array(c["spectra"]["measured"], float) - S_meas[c["row"]])
                                   / np.maximum(np.abs(S_meas[c["row"]]), 1e-3))) for c in exj["cases"])
            log(f"measurement reproduction vs examples.json: max rel. diff {dev:.1e}")
            if dev > 2e-3:
                raise RuntimeError("could not reproduce 03's measured spectra (seed / DB mismatch)")
    per = {int(r["row"]): r for r in cvm.get("classic_fit", {}).get("per_sample", [])}
    rows = [int(r) for r in cvm["rows"]]
    if a.limit:
        rows = rows[:a.limit]
    rows_a = np.array(rows, int)
    inits = {"both": ("classic", "ml"), "all": ("classic", "ml", "mlprior")}.get(a.init, (a.init,))
    log(f"{len(rows)} rows, seed {seed}, inits {inits}, prior {a.prior}, max_nfev {a.max_nfev}, harmonics {harm}")
    mu, sd = R.range_prior() if a.prior == "range" else (None, None)

    # ---------------------------------------------------------------- ML prediction + projection
    import multiprocessing as mp
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_winit)
    starts, proj = {}, {}
    r_ml = None
    need_ml = any(i in ("ml", "mlprior") for i in inits)
    if need_ml:
        t0 = time.time()
        if stub:
            r_ml = ev.StubModel(P, seed=seed).predict_rows(rows)   # same stub draws as dram_03
            log("ML STUB (noisy truth parameters) -- pipeline test only")
        else:
            import torch
            from ocdvox import dram_ml
            torch.set_num_threads(max(1, a.torch_threads))
            model = dram_ml.DRAMModel.load(a.models, device="cpu")
            r_ml = model.predict(S_meas[rows_a])
        timing["ml_predict_s"] = time.time() - t0
        tasks = []
        for j, i in enumerate(rows):
            fr = np.asarray(r_ml["frac"][j], np.float32)
            st0 = [R.init_from_profile(gv.extract_profile(fr)), R.make_feasible(r_ml["params_hat"][j])]
            tasks.append(("proj", i, (fr, st0), {}))
        t0 = time.time()
        for _, i, res, dt in pool.imap_unordered(_task, tasks, chunksize=1):
            proj[i] = dict(res, time_s=dt)
            starts[("ml", i)] = starts[("mlprior", i)] = res["params"]
        timing["projection_s"] = time.time() - t0
        log(f"ML predict {timing['ml_predict_s']:.1f}s, projection {timing['projection_s']:.0f}s")
    if "classic" in inits:
        for i in rows:
            if i not in per:
                raise RuntimeError(f"row {i} has no classic fit in classic_vs_ml.json")
            starts[("classic", i)] = np.asarray(per[i]["params"], np.float64)

    # ---------------------------------------------------------------- RCWA LM
    t0 = time.time()
    opts = dict(max_nfev=a.max_nfev, harmonics=list(harm))
    tasks = []
    for ini in inits:
        for i in rows:
            if ini == "mlprior":
                pmu, psd = starts[(ini, i)], a.ml_prior_frac * R.RANGE
            else:
                pmu, psd = mu, sd
            tasks.append(("refine", (ini, i), (S_meas[i], starts[(ini, i)], pmu, psd), opts))
    fits, cpu = {}, {ini: [] for ini in inits}
    for _, key, res, dt in pool.imap_unordered(_task, tasks, chunksize=1):
        fits[key] = dict(res, time_s=dt)
        cpu[key[0]].append(dt)
        log(f"  {key[0]:7s} #{key[1]}: chi2 {res['chi2_init']:.2f} -> {res['chi2']:.2f}  prior {res['prior_chi2']:.2f}"
            f"  nsim {res['nsim']}  {dt:.0f}s  ({len(fits)}/{len(tasks)}, {time.time() - t0:.0f}s)")
        ev.progress(a.progress_stage, "run", 0.1 + 0.85 * len(fits) / len(tasks), f"회귀 {len(fits)}/{len(tasks)}")
    pool.close()
    pool.join()
    timing["rcwa_lm_s"] = time.time() - t0
    timing["rcwa_lm_cpu_s_mean"] = {ini: float(np.mean(v)) for ini, v in cpu.items() if v}

    # ---------------------------------------------------------------- metrics
    truth = ev.Store(n)
    fine = np.full((n, len(ev.EVAL_METRICS)), np.nan)
    for i in rows:
        truth.put_frac(i, gv.voxelize(P[i]), params=P[i])
        fine[i] = R.metric_vector(G.true_metrics(P[i]), ev.EVAL_METRICS)
    st = {}
    for ini in inits:
        s_fit = ev.Store(n)
        for i in rows:
            s_fit.put_frac(i, gv.voxelize(fits[(ini, i)]["params"]), gv.voxelize(P[i]), params=fits[(ini, i)]["params"])
        st[INIT_LABEL[ini]] = s_fit
        if START_LABEL[ini] and START_LABEL[ini] not in st:
            s_ini = ev.Store(n)
            for i in rows:
                s_ini.put_frac(i, gv.voxelize(starts[(ini, i)]), gv.voxelize(P[i]), params=starts[(ini, i)])
            st[START_LABEL[ini]] = s_ini
    if r_ml is not None:
        s_ml = ev.Store(n)
        for j, i in enumerate(rows):
            s_ml.put_frac(i, np.asarray(r_ml["frac"][j], np.float32), gv.voxelize(P[i]), params=r_ml["params_hat"][j])
        st["ml_voxel"] = s_ml
    methods = {k: ev.summarize(v, truth, fine, rows_a) for k, v in st.items()}
    ch_t = {i: R.gof(S_meas[i], S_true[i])["chi2"] for i in rows}
    ref = "classic9" if "classic9" in st else list(st)[0]
    res = dict(
        n=len(rows), rows=rows, seed=seed, stub=stub, full_subset=not a.limit, z=ev.ZC, db=db,
        recipe=dict(inits=inits, prior=a.prior, prior_mu=None if mu is None else dict(zip(G.PARAM_NAMES, mu)),
                    prior_sigma=None if sd is None else dict(zip(G.PARAM_NAMES, sd)), max_nfev=a.max_nfev,
                    ml_prior_frac=a.ml_prior_frac if "mlprior" in inits else None,
                    harmonics=list(harm), layering=gs.layering(),
                    A="classic OCD result (9 params, bow = rnd = dcd_sti = 0) -> RCWA LM over 13 params, range prior",
                    B="ML voxels -> projection to 13 params (no RCWA) -> RCWA LM over 13 params, range prior",
                    P="ML projection -> RCWA LM over 13 params with Gaussian prior centred on the projection "
                      "(sigma = ml_prior_frac x range)"),
        scoring=ev.SCORING,
        methods=methods, key_tables={k: ev.key_table(v) for k, v in methods.items()},
        pass_counts={k: ev.pass_counts(v) for k, v in methods.items() if v.get("n")},
        bootstrap=ev.paired_bootstrap(st, truth, rows_a, B=a.n_boot, seed=seed, ref=ref) if len(rows) >= 3 else None,
        reference_key_tables_from_classic_vs_ml=None if a.limit else cvm.get("key_tables"),
        fits={ini: dict(chi2_median=float(np.median([fits[(ini, i)]["chi2"] for i in rows])),
                        chi2_init_median=float(np.median([fits[(ini, i)]["chi2_init"] for i in rows])),
                        frac_chi2_lt_2=float(np.mean([fits[(ini, i)]["chi2"] < 2 for i in rows])),
                        nsim_mean=float(np.mean([fits[(ini, i)]["nsim"] for i in rows])),
                        time_s_mean=float(np.mean([fits[(ini, i)]["time_s"] for i in rows])),
                        per_sample=[dict(row=i, chi2_init=fits[(ini, i)]["chi2_init"], chi2=fits[(ini, i)]["chi2"],
                                         prior_chi2=fits[(ini, i)]["prior_chi2"], nsim=fits[(ini, i)]["nsim"],
                                         time_s=fits[(ini, i)]["time_s"], params=fits[(ini, i)]["params"],
                                         start=starts[(ini, i)],
                                         proj_cost=proj.get(i, {}).get("cost") if ini != "classic" else None,
                                         truth_chi2=ch_t[i])
                                    for i in rows])
              for ini in inits},
        truth_chi2_median=float(np.median(list(ch_t.values()))),
        timing=timing)
    timing["total_s"] = time.time() - T0
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ev.dump(res, out)
    for k, v in methods.items():
        if v.get("n"):
            me = v["metrics"]
            log(f"{k:14s} pass L0 {me['_n_pass_L0']}/{me['_n_limited_L0']}  " + "  ".join(
                f"{m} {me[m].get('three_sigma', np.nan):.2f}" for m in ev.FOCUS))
    log(f"done in {timing['total_s'] / 60:.1f} min -> {out}")
    if not a.no_summary and not a.limit:
        summ["refine"] = ev.rnd(dict(
            description="13-param RCWA LM from the classic result (A) and from the ML projection (B), range prior"
                        + (" + ML-prior variant (P)" if "mlprior" in inits else ""),
            key={k: ev.key_table(v) for k, v in methods.items()},
            pass_counts={k: ev.pass_counts(v) for k, v in methods.items() if v.get("n")},
            bootstrap_vs_classic9={m: {k: d["vs_ref"].get(m) for k, d in (res["bootstrap"] or {}).get("metrics", {}).items()
                                       if d.get("vs_ref")} for m in methods if m != ref},
            chi2_median={ini: res["fits"][ini]["chi2_median"] for ini in inits}, prior=a.prior,
            max_nfev=a.max_nfev, file=os.path.basename(out), wall_s=timing["total_s"]))
        with open(summ_path, "w") as f:
            json.dump(summ, f, separators=(",", ":"), ensure_ascii=False)
        log("added 'refine' block to summary.json")
    ev.progress(a.progress_stage, "done", 1.0, f"회귀 비교 완료 ({timing['total_s'] / 60:.0f}분)")


if __name__ == "__main__":
    main()
