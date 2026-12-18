"""DRAM BCAT WL trench: evaluate voxel-ML vs classic OCD (library + LM) and write small dashboard JSON
(SPEC v3.0 D1/D2, owner: OCD expert).  Same design as scripts/gaa_03_evaluate.py.

Run after dram_01_generate_db.py and dram_02_train.py, from the project root:
    .venv/bin/python scripts/dram_03_evaluate.py --workers 8
    # pipeline test without a trained model (ML replaced by noisy truth parameters):
    .venv/bin/python scripts/dram_03_evaluate.py --db data/dram/db_smoke.npz --ml-stub params --split all \
        --out <scratch>/dram_eval --lib <scratch>/lib.npz --lib-size 40 --n-classic 2 --n-closure 3 --n-cases 2
    # measurement-configuration CRB only (no DB, no model): base / + phi=90 N,C,S / + normal-incidence phase
    .venv/bin/python scripts/dram_03_evaluate.py --crb-configs --workers 8

Scoring (SPEC D1): every structure (truth, ML voxels, parameter results) goes through
dram_voxel.extract_profile -> dram_geometry.dram_metrics.  Primary truth = metrics of voxelize(p_true)
("metrics"); also against the 0.05 nm analytic truth true_metrics(p_true) ("metrics_vs_fine").  Per metric:
RMSE, bias, 3 sigma = 3 x RMSE (total error incl. bias), 3 sigma precision, pass_L0/L1 = 3 sigma <= limits.
ML voxels are re-simulated with dram_spectra.simulate_spectrum(frac, predicted=True) (optical_layers ref_eps 0.04).

Outputs (results/dram/*.json, 4 significant digits, NaN -> null)
  metrics_test.json      ML on the full test set: per-metric errors / pass, profile RMSE per depth, per-material
                         soft IoU, ok-rate
  classic_vs_ml.json     classic OCD (CLASSIC_FREE 9, library + LM) and the oracle classic fit (LM from truth's
                         classic projection: pure model error) vs ML on the same subset; per-sample classic params
                         (read by dram_04_refine.py); paired bootstrap vs classic
  closure.json           RCWA closure chi2 of ML voxels / ML params / classic vs the measurement
  noise_robustness.json  ML metric errors vs noise level
  sensitivity.json       noise-normalised sensitivity, correlations, CRB (13 and classic 9), CRB of the DRAM
                         metrics vs control limits, linearised classic model error
  examples.json          example cases: sections, profiles, spectra, metrics
  summary.json           headline table (KEY_METRICS 3 sigma / pass per method) + run info + timing
  crb_configs.json       (--crb-configs) CRB per measurement configuration (NOMINAL + random structures)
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
import warnings  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ocdvox import dram_geometry as G  # noqa: E402
from ocdvox import dram_recipe as R  # noqa: E402
from ocdvox import dram_spectra as gs  # noqa: E402

MAT = G.MATERIALS
PROF_KEYS = ("a_u",) + tuple(G.PROFILE_KEYS)
ZC = G.z_centers()
EVAL_METRICS = tuple(G.METRIC_NAMES)
FOCUS = ("d_si", "h_fin", "w_fin", "cd_m", "cd_b", "cd_b10", "swa", "cd_max")
SCORING = dict(
    primary="metrics: vs dram_metrics(dram_voxel.extract_profile(voxelize(p_true))) -- SPEC D1 voxel truth (main criterion)",
    secondary="metrics_vs_fine: vs dram_geometry.true_metrics(p_true) -- 0.05 nm analytic truth (no voxel-resolution floor)",
    error="error = pred - truth; three_sigma = 3 x RMSE (incl. bias); pass_L0 / pass_L1 = three_sigma <= "
          "CONTROL_LIMITS_L0 / _L1; group A1 observable / A2 range-prior / B weak ('-' = not yet classified)")
NOISE_MODEL = dict(R="white 0.15% rel + 5e-4 abs, correlated gain 0.1% + 0.05% tilt (common Rxx/Ryy)",
                   NCS="white 1.5e-3, correlated offset 8e-4 + tilt 5e-4 per channel")


# =============================================================================== utils
def rnd(x, sig=4):
    if isinstance(x, dict):
        return {str(k): rnd(v, sig) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, sig) for v in x]
    if isinstance(x, np.ndarray):
        if x.dtype.kind in "iub":
            return x.tolist()
        return rnd(x.tolist(), sig)
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return float(f"{v:.{sig}g}") if np.isfinite(v) else None
    return x


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(rnd(obj), f, separators=(",", ":"), ensure_ascii=False)
    return os.path.getsize(path)


def log(msg):
    print(f"[dram-eval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


PROGRESS_RANGE = [0.0, 1.0]   # this script's share of the 'eval' stage (03: 0-0.55, 04: 0.55-1)


def progress(stage, status, frac=None, note=None):
    """scripts/progress.py update (default project dram); frac in [0, 1] mapped into PROGRESS_RANGE."""
    if stage:
        from ocdvox.dram_database import report_progress
        lo, hi = PROGRESS_RANGE
        if status == "done" and hi < 1.0:
            status, frac = "run", 1.0
        report_progress(stage, status, None if frac is None else lo + (hi - lo) * frac, note)


# =============================================================================== worker side
_LIB = {}
KEEP = ("params", "chi2", "gof_r2", "chi2_diag", "chi2_init", "prior_chi2", "nsim", "nfev", "sim", "success",
        "status", "infeasible_evals")


def _winit():
    from ocdvox.database import _worker_init
    _worker_init()


def _task(t):
    kind, key, payload, opts = t
    t0 = time.time()
    if kind == "sim":           # predicted (ML) voxels
        res = gs.simulate_spectrum(payload, harmonics=opts["harmonics"], predicted=True)
    elif kind == "simp":
        res = gs.simulate_params(payload, harmonics=opts["harmonics"])
    elif kind == "classic":
        path = opts["lib"]
        if path not in _LIB:
            _LIB[path] = R.ClassicLibrary(path).load()
        r = _LIB[path].fit(payload, level=opts["level"], max_nfev=opts["max_nfev"], n_starts=opts["n_starts"],
                           harmonics=opts["harmonics"], max_retries=opts["retries"])
        res = {k: r[k] for k in KEEP + ("lib_params", "lib_chi2", "n_starts_used") if k in r}
        res["nsim"] = r["nsim_total"]
    elif kind == "oracle":
        meas, p0 = payload
        r = R.refine(meas, p0, R.CLASSIC_FREE, level=opts["level"], max_nfev=opts["max_nfev"],
                     harmonics=opts["harmonics"], fixed=p0)
        res = {k: r[k] for k in KEEP if k in r}
    elif kind == "proj":
        res = R.project_to_params(payload)
    else:
        raise ValueError(kind)
    return kind, key, res, time.time() - t0


# =============================================================================== evaluation helpers
class Store:
    """Per-method per-sample results: profiles (n, NZ) per key, metrics (n, M), IoU (n, M+1), params."""

    def __init__(self, n):
        self.n = n
        self.prof = {k: np.full((n, G.NZ), np.nan) for k in PROF_KEYS}
        self.m = np.full((n, len(EVAL_METRICS)), np.nan)
        self.ok = np.zeros(n, bool)
        self.iou = np.full((n, len(MAT) + 1), np.nan)
        self.params = np.full((n, G.N_PARAMS), np.nan)
        self.has = np.zeros(n, bool)

    def put_frac(self, row, frac, ftrue=None, params=None):
        pr = R._gv().extract_profile(frac)
        for k in PROF_KEYS:
            self.prof[k][row] = np.asarray(pr[k], np.float64)
        mm = G.dram_metrics(pr)
        self.m[row] = R.metric_vector(mm, EVAL_METRICS)
        self.ok[row] = bool(mm.get("ok", False))
        if ftrue is not None:
            self.iou[row] = soft_iou(frac, ftrue)
        if params is not None:
            self.params[row] = params
        self.has[row] = True


def soft_iou(fp, ft):
    fp, ft = np.asarray(fp, np.float64), np.asarray(ft, np.float64)
    inter = np.minimum(fp, ft).sum((0, 1, 2))
    union = np.maximum(fp, ft).sum((0, 1, 2))
    iou = np.where(union > 1e-9, inter / np.maximum(union, 1e-12), np.nan)
    return np.append(iou, np.nanmean(iou[1:]))   # mean over solid materials (air excluded)


def summarize(st: Store, truth: Store, fine: np.ndarray, rows) -> dict:
    rows = np.asarray(rows, int)
    rows = rows[st.has[rows]]
    if rows.size == 0:
        return dict(n=0)
    out = dict(n=int(rows.size), ok_rate=float(st.ok[rows].mean()),
               metrics=R.metric_errors(st.m[rows], truth.m[rows], EVAL_METRICS),
               metrics_vs_fine=R.metric_errors(st.m[rows], fine[rows], EVAL_METRICS))
    prof = {}
    for k in PROF_KEYS:
        e = st.prof[k][rows] - truth.prof[k][rows]
        okz = np.isfinite(e).sum(0) >= max(2, rows.size // 4)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rz = np.where(okz, np.sqrt(np.nanmean(e ** 2, 0)), np.nan)
            bz = np.where(okz, np.nanmean(e, 0), np.nan)
        prof[k] = dict(rmse_z=rz, bias_z=bz, rmse=float(np.sqrt(np.nanmean(e ** 2))) if np.isfinite(e).any() else None)
    out["profile"] = prof
    if np.isfinite(st.iou[rows]).any():
        iou = st.iou[rows]
        out["iou"] = {nm: float(np.nanmean(iou[:, j])) for j, nm in enumerate(list(MAT) + ["mean_solid"])}
    return out


def report_names():
    return tuple(dict.fromkeys(tuple(G.KEY_METRICS) + tuple(R.WEAK_METRICS) + tuple(EVAL_METRICS)))


def key_table(summ: dict, names=None) -> dict:
    """{metric: {three_sigma, bias, group, limit_L0, pass_L0, limit_L1, pass_L1}} (KEY first, then all), primary scoring."""
    if not summ.get("n"):
        return {}
    me = summ["metrics"]
    names = names or report_names()
    keys = ("three_sigma", "bias", "group", "limit_L0", "pass_L0", "limit_L1", "pass_L1")
    return {k: {f: me[k].get(f) for f in keys} for k in names if k in me}


def pass_counts(summ: dict) -> dict:
    me = summ.get("metrics", {})
    return {k: me[k] for k in me if k.startswith("_n_pass") or k.startswith("_n_limited") or k.startswith("_pass_")}


def paired_bootstrap(stores: dict, truth, rows, names=None, B=2000, seed=0, ref=None) -> dict:
    """Paired bootstrap over samples (same rows for all methods): 3 sigma (= 3 RMSE) per method with 95 % CI and,
    for every method vs `ref`, d = 3sig(method) - 3sig(ref) with 95 % CI and P(d < 0).  Rows where any method or
    the truth is non-finite for a metric are dropped for that metric.  '_pass_count' = L0 pass counts per
    method with bootstrap CI and P(method passes more metrics than ref)."""
    rows = np.asarray(rows, int)
    names = names or report_names()
    meth = list(stores)
    ref = ref or meth[0]
    rng = np.random.default_rng(seed)
    out = dict(B=B, ref=ref, n_rows=int(rows.size), metrics={})
    lim0 = G.CONTROL_LIMITS
    lim1 = getattr(G, "CONTROL_LIMITS_L1", G.CONTROL_LIMITS)
    ib_all = rng.integers(0, rows.size, size=(B, rows.size)) if rows.size else None
    npass = {m: np.zeros(B, int) for m in meth}
    for k in names:
        j = EVAL_METRICS.index(k)
        E = np.stack([stores[m].m[rows, j] - truth.m[rows, j] for m in meth])     # (M, n)
        ok = np.isfinite(E).all(0)
        n = int(ok.sum())
        if n < 3:
            out["metrics"][k] = dict(n=n)
            continue
        E2 = np.where(ok[None], E, 0.0) ** 2
        cnt = ok[ib_all].sum(-1)                                                  # (B,)
        s3 = 3 * np.sqrt(E2[:, ib_all].sum(-1) / np.maximum(cnt, 1))              # (M, B) same resample rows
        pt = 3 * np.sqrt(E2.sum(-1) / n)
        r = meth.index(ref)
        d = dict(n=n, group=R.metric_group(k), limit_L0=lim0.get(k), limit_L1=lim1.get(k), methods={}, vs_ref={})
        for mi_, m in enumerate(meth):
            d["methods"][m] = dict(three_sigma=pt[mi_], ci95=np.percentile(s3[mi_], [2.5, 97.5]))
            if k in lim0:
                npass[m] += (s3[mi_] <= lim0[k]).astype(int)
            if m != ref:
                dd = s3[mi_] - s3[r]
                d["vs_ref"][m] = dict(diff=pt[mi_] - pt[r], ci95=np.percentile(dd, [2.5, 97.5]),
                                      p_better=float(np.mean(dd < 0)))
        out["metrics"][k] = d
    out["_pass_count_L0"] = {m: dict(ci95=np.percentile(npass[m], [2.5, 97.5]), mean=float(npass[m].mean()),
                                     p_more_than_ref=float(np.mean(npass[m] > npass[ref])),
                                     p_fewer_than_ref=float(np.mean(npass[m] < npass[ref]))) for m in meth}
    return out


def section_json(frac, std=None):
    """x-z sections through the AA centre (rows iy 15/16) and the STI centre (rows 0/31), y-z section through the
    WL-trench centre (cols 15/16): argmax labels (NZ, N); for predictions max material std x1000."""
    f = np.asarray(frac, np.float64)
    xz = f[:, 15:17].mean(1)                              # (NZ, NX, M)
    xs = f[:, [0, -1]].mean(1)
    yz = f[:, :, 15:17].mean(2)                           # (NZ, NY, M)
    d = dict(xz=xz.argmax(-1).astype(np.int8), xz_sti=xs.argmax(-1).astype(np.int8), yz=yz.argmax(-1).astype(np.int8),
             xz_air_pct=np.rint(100 * xz[..., 0]).astype(np.int16))
    if std is not None:
        s = np.asarray(std, np.float64)
        d["xz_std_milli"] = np.rint(1000 * s[:, 15:17].mean(1).max(-1)).astype(np.int16)
        d["yz_std_milli"] = np.rint(1000 * s[:, :, 15:17].mean(2).max(-1)).astype(np.int16)
    return d


def prof_json(st: Store, i):
    out = {k: st.prof[k][i] for k in PROF_KEYS}
    out.update(G.display_profile(out))
    return out


def metrics_json(st: Store, i):
    return dict(zip(EVAL_METRICS, st.m[i]))


class StubModel:
    """--ml-stub params: pipeline test without a trained model; 'prediction' of row i = voxelize(truth
    params + 3 %-of-range Gaussian error), frac_std = 0.  NOT a result."""

    def __init__(self, P, seed=0):
        self.P = P
        self.seed = seed

    def predict_rows(self, rows):
        Ph = []
        for i in rows:
            rng = np.random.default_rng([self.seed, int(i)])
            Ph.append(R.make_feasible(self.P[i] + 0.03 * R.RANGE * rng.standard_normal(G.N_PARAMS)))
        Ph = np.stack(Ph)
        fr = np.stack([R._gv().voxelize(p) for p in Ph]).astype(np.float32)
        return dict(frac=fr, frac_std=np.zeros_like(fr), params_hat=Ph)


def load_measurement(db, split_name, max_n, seed):
    """Reproducible evaluation set: (idx, P, S_true, S_meas) - shared by 03 / 04 / 05."""
    d = np.load(db)
    S_all, P_all, split = d["spectra"].astype(np.float64), d["params"].astype(np.float64), d["split"]
    idx = np.arange(len(split)) if split_name == "all" else np.flatnonzero(split == {"test": 2, "val": 1}[split_name])
    if max_n:
        idx = idx[:max_n]
    P, S_true = P_all[idx], S_all[idx]
    S_meas = gs.add_noise(S_true, np.random.default_rng(seed), 1.0)
    harm = tuple(d["harmonics"]) if "harmonics" in d.files else None
    return idx, P, S_true, S_meas, harm


# =============================================================================== measurement-configuration CRB
def crb_configs_main(a):
    """CRB (13 free, no prior and range prior) of the DRAM metrics for measurement configurations: base (5
    channels), (a) + 65 deg phi = 90 N/C/S (plane of incidence along the WL), (b) + normal-incidence phase of
    r_xx, r_yy (sigma 1 / 3 / 10 mrad, offset and 1/lambda nuisances), (c) a + b.  Jacobian only (no DB)."""
    import multiprocessing as mp
    os.chdir(ROOT)
    os.makedirs(a.out, exist_ok=True)
    harm = tuple(gs.HARMONICS if a.harmonics is None else a.harmonics)
    P = [R.NOMINAL.copy()] + list(G.sample_params(np.random.default_rng(a.seed + 11), a.crb_n_random))
    labels = ["NOMINAL"] + [f"random{i + 1}" for i in range(a.crb_n_random)]
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_winit)
    res = dict(harmonics=list(harm), symmetry=bool(gs.SYMMETRY), angles=R.CONFIG_ANGLES, phase_sigmas_rad=R.PHASE_SIGMAS,
               noise=("base: spectra.noise_cov; phi=90 NCS: same NCS model, independent; phase: white sigma_phi "
                      "per wavelength + per-channel offset and 1/lambda nuisance (profiled, no prior)"),
               metric_jacobian="dram_metrics(extract_profile(voxelize(p))) central FD", structures=[])
    T0 = time.time()
    progress(a.progress_stage, "run", 0.0, "CRB 측정 구성 시작")
    for si, (lab, p) in enumerate(zip(labels, P)):
        t0 = time.time()
        cj = R.config_jacobians(p, harmonics=harm, pool=pool)
        Gm = R.metric_jacobian(p)["G"]
        cr = R.config_crb(cj, Gm)
        res["structures"].append(dict(label=lab, params=dict(zip(G.PARAM_NAMES, p)), configs=cr,
                                      time_s=time.time() - t0))
        log(f"crb-configs {lab}: {time.time() - t0:.0f}s")
        progress(a.progress_stage, "run", (si + 1) / len(P), f"CRB 측정 구성 {si + 1}/{len(P)}")
    pool.close()
    pool.join()
    focus = list(EVAL_METRICS)
    cfgs = list(res["structures"][0]["configs"])
    summ = {}
    for c in cfgs:
        summ[c] = {}
        for k in focus:
            v = [s_["configs"][c]["metrics"][k]["crb_3sigma"] for s_ in res["structures"]]
            vp = [s_["configs"][c]["metrics_prior"][k]["crb_3sigma"] for s_ in res["structures"]]
            summ[c][k] = dict(noprior_median=float(np.median(v)), noprior_max=float(np.max(v)),
                              prior_median=float(np.median(vp)), prior_max=float(np.max(vp)),
                              limit_L0=G.CONTROL_LIMITS[k], limit_L1=getattr(G, "CONTROL_LIMITS_L1", G.CONTROL_LIMITS)[k])
        for tag, fld in (("noprior", "noprior_median"), ("prior", "prior_median"), ("noprior_worst", "noprior_max")):
            summ[c][f"_n_pass_{tag}"] = int(sum(summ[c][k][fld] <= G.CONTROL_LIMITS[k] for k in focus))
    res["summary_median_over_structures"] = summ
    res["focus_metrics"] = focus
    res["time_s"] = time.time() - T0
    dump(res, os.path.join(a.out, "crb_configs.json"))
    for c in cfgs:
        log(f"{c:26s} pass(no prior median) {summ[c]['_n_pass_noprior']}/{len(focus)}  " + "  ".join(
            f"{k} {summ[c][k]['noprior_median']:.2f}/{summ[c][k]['prior_median']:.2f}" for k in FOCUS))
    progress(a.progress_stage, "done", 1.0, f"CRB 측정 구성 완료 ({res['time_s'] / 60:.0f}분)")


# =============================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/dram/db.npz")
    ap.add_argument("--models", default="models/dram/")
    ap.add_argument("--out", default="results/dram/")
    ap.add_argument("--split", default="test", choices=("test", "val", "all"))
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--n-classic", type=int, default=24)
    ap.add_argument("--n-closure", type=int, default=32)
    ap.add_argument("--no-oracle", action="store_true")
    ap.add_argument("--oracle-nfev", type=int, default=4, help="LM cap of the oracle classic fit")
    ap.add_argument("--n-cases", type=int, default=6)
    ap.add_argument("--lib", default="data/dram/classic_lib.npz")
    ap.add_argument("--lib-size", type=int, default=1000)
    ap.add_argument("--max-nfev", type=int, default=8)
    ap.add_argument("--n-starts", type=int, default=1)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--noise-levels", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0])
    ap.add_argument("--noise-max-n", type=int, default=0)
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--harmonics", type=int, nargs=2, default=None)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--ml-stub", default="none", choices=("none", "params"), help="pipeline test without a model")
    ap.add_argument("--progress-stage", default="eval", help="scripts/progress.py stage ('' = off)")
    ap.add_argument("--progress-range", type=float, nargs=2, default=(0.0, 0.55),
                    help="share of the stage covered by this script (04 continues to 1)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--crb-configs", action="store_true",
                    help="ONLY compute the measurement-configuration CRB study -> <out>/crb_configs.json")
    ap.add_argument("--crb-n-random", type=int, default=3)
    a = ap.parse_args(argv)
    PROGRESS_RANGE[:] = list(a.progress_range)
    a.progress_stage = a.progress_stage or None
    if a.crb_configs:
        return crb_configs_main(a)
    os.chdir(ROOT)
    os.makedirs(a.out, exist_ok=True)
    T0 = time.time()
    timing = {}
    harm = tuple(gs.HARMONICS if a.harmonics is None else a.harmonics)
    gv = R._gv()
    progress(a.progress_stage, "run", 0.02, "03 평가 시작")

    # ------------------------------------------------------------------ data
    idx, P, S_true, S_meas, db_harm = load_measurement(a.db, a.split, a.max_test, a.seed)
    if db_harm is not None and db_harm != harm:
        log(f"WARNING: DB harmonics {db_harm} != evaluation harmonics {harm}")
    n = idx.size
    log(f"evaluating {n} samples ({a.split}) from {a.db}, harmonics {harm}")

    # ------------------------------------------------------------------ truth
    t0 = time.time()
    truth = Store(n)
    fine = np.full((n, len(EVAL_METRICS)), np.nan)
    for i in range(n):
        truth.put_frac(i, gv.voxelize(P[i]), params=P[i])
        fine[i] = R.metric_vector(G.true_metrics(P[i]), EVAL_METRICS)
    timing["truth_s"] = time.time() - t0

    # ------------------------------------------------------------------ ML
    if a.ml_stub == "params":
        model = StubModel(P, seed=a.seed)
        modes = (("ml", False),)
        log("ML STUB (noisy truth parameters) -- pipeline test only")
    else:
        import torch
        from ocdvox import dram_ml
        torch.set_num_threads(max(1, a.torch_threads))
        model = dram_ml.DRAMModel.load(a.models, device=a.device)
        modes = (("ml", False), ("ml_refined", True))
    B = 32

    def run_ml(Smeas, rows_all, keep=()):
        stores = {m: Store(n) for m, _ in modes}
        stores["ml_params"] = Store(n)
        kept = {}
        keep = set(int(r) for r in keep)
        for s0 in range(0, len(rows_all), B):
            rows = np.asarray(rows_all[s0:s0 + B], int)
            ft = {int(i): gv.voxelize(P[i]) for i in rows}
            for mode, ref in modes:
                r = model.predict(Smeas[rows], refine=ref) if a.ml_stub == "none" else model.predict_rows(rows)
                for j, i in enumerate(rows):
                    stores[mode].put_frac(i, r["frac"][j], ft[int(i)], params=r["params_hat"][j])
                    if int(i) in keep:
                        kept[(mode, int(i))] = (np.asarray(r["frac"][j], np.float32), np.asarray(r["frac_std"][j], np.float32))
                if mode == "ml":
                    for j, i in enumerate(rows):
                        ph = R.make_feasible(r["params_hat"][j])
                        stores["ml_params"].put_frac(i, gv.voxelize(ph), ft[int(i)], params=ph)
        return stores, kept

    t0 = time.time()
    st, _ = run_ml(S_meas, np.arange(n))
    timing["ml_full_s"] = time.time() - t0
    all_rows = np.arange(n)
    metrics_a = dict(n=n, split=a.split, noise_level=1.0, z=ZC, stub=a.ml_stub != "none", scoring=SCORING,
                     truth_ok_rate=float(truth.ok.mean()),
                     methods={k: summarize(v, truth, fine, all_rows) for k, v in st.items()},
                     definition=("errors = pred - truth per metric; three_sigma = 3 x RMSE (incl. bias); pass = "
                                 "three_sigma <= control limit; 'metrics' vs dram_metrics(extract_profile(voxelize("
                                 "p_true))) (SPEC D1), 'metrics_vs_fine' vs true_metrics(p_true) (0.05 nm analytic)"))
    dump(metrics_a, os.path.join(a.out, "metrics_test.json"))
    for k, v in metrics_a["methods"].items():
        me = v["metrics"]
        log(f"(a) {k:11s} ok {v['ok_rate']:.3f}  pass L0 {me['_n_pass_L0']}/{me['_n_limited_L0']}  " + "  ".join(
            f"{m} {me[m].get('three_sigma', np.nan):.2f}" for m in FOCUS))
    progress(a.progress_stage, "run", 0.2, f"ML 지표 {n}개 완료")

    # ------------------------------------------------------------------ (d) noise robustness
    t0 = time.time()
    nn_ = n if not a.noise_max_n else min(n, a.noise_max_n)
    noise_out = dict(levels=a.noise_levels, n=nn_, methods={})
    for L in a.noise_levels:
        rngL = np.random.default_rng(a.seed + 1000 + int(round(100 * L)))
        SmL = gs.add_noise(S_true[:nn_], rngL, L) if L > 0 else S_true[:nn_].copy()
        stL, _ = run_ml(SmL, np.arange(nn_))
        for k, v in stL.items():
            s = summarize(v, truth, fine, np.arange(nn_))
            noise_out["methods"].setdefault(k, []).append(dict(
                level=L, ok_rate=s["ok_rate"], n_pass=s["metrics"]["_n_pass"], n_limited=s["metrics"]["_n_limited"],
                key={m: dict(three_sigma=s["metrics"][m].get("three_sigma"), bias=s["metrics"][m].get("bias"),
                             **{"pass": s["metrics"][m].get("pass")}) for m in G.KEY_METRICS},
                si_a_rmse=s["profile"]["si_a"]["rmse"], w_c_rmse=s["profile"]["w_c"]["rmse"]))
    timing["noise_sweep_s"] = time.time() - t0
    noise_out["note"] = ("ML re-predicted from independently noised spectra (seeded). Classic OCD is not swept "
                         "(RCWA cost); its noise-limited precision is the CRB in sensitivity.json (linear in level).")
    dump(noise_out, os.path.join(a.out, "noise_robustness.json"))
    log(f"(d) noise sweep {a.noise_levels} on {nn_} samples in {timing['noise_sweep_s']:.1f}s")

    # ------------------------------------------------------------------ subsets / cases
    mi = {k: j for j, k in enumerate(EVAL_METRICS)}
    lim = np.array([G.CONTROL_LIMITS[k] for k in G.KEY_METRICS])
    kidx = [mi[k] for k in G.KEY_METRICS]
    err_ml = np.sqrt(np.nanmean(((st["ml"].m[:, kidx] - truth.m[:, kidx]) / lim) ** 2, axis=1))
    err_ml_f = np.where(np.isfinite(err_ml), err_ml, 1e9)
    cand = []

    def add(i, label):
        if int(i) not in [c[0] for c in cand]:
            cand.append((int(i), label))
            return True
        return False

    med = np.nanmedian(err_ml) if np.isfinite(err_ml).any() else 0.0
    picks = [("typical (median ML error)", np.argsort(np.abs(err_ml_f - med))),
             ("strong bowing / necking", np.argsort(-np.abs(P[:, 5]))),
             ("strong bottom rounding", np.argsort(-P[:, 7])),
             ("large STI-Si trench CD difference", np.argsort(-np.abs(P[:, 10]))),
             ("worst ML case", np.argsort(-np.where(err_ml_f < 1e9, err_ml_f, -1))),
             ("near-classic (no bow, flat bottom, equal CD)",
              np.argsort(np.abs(P[:, 5]) / 3.5 + P[:, 7] / 1.2 + np.abs(P[:, 10]) / 4))]
    for label, order in picks:
        for i in order:
            if add(i, label):
                break
    cases = cand[:a.n_cases]
    rest = [int(i) for i in np.random.default_rng(a.seed + 7).permutation(n) if int(i) not in [c[0] for c in cand]]
    classic_rows = ([c[0] for c in cand] + rest)[:min(a.n_classic, n)]
    pool_rows = list(dict.fromkeys(classic_rows + rest))
    closure_rows = list(dict.fromkeys(pool_rows[:max(a.n_closure, len(classic_rows))] + [c[0] for c in cases]))
    log(f"subsets: classic {len(classic_rows)}, closure {len(closure_rows)}, cases {[c[0] for c in cases]}")
    _, kept = run_ml(S_meas, np.array(sorted(closure_rows)), keep=closure_rows)

    # ------------------------------------------------------------------ RCWA pool
    import multiprocessing as mp
    t0 = time.time()
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_winit)
    lib = R.ClassicLibrary(a.lib)
    if classic_rows:
        if not lib.is_valid(a.lib_size, harm):
            log(f"building classic library ({a.lib_size} requested) -> {a.lib}")
            progress(a.progress_stage, "run", 0.25, f"고전 라이브러리 {a.lib_size}개 생성 중")
            lib.build(a.lib_size, harmonics=harm, force=True, pool=pool, verbose=False)
            timing["classic_lib_build_s"] = time.time() - t0
            log(f"library built: {len(lib.params)} entries in {timing['classic_lib_build_s']:.0f}s")
        else:
            lib.load()
            log(f"classic library cached: {a.lib} ({len(lib.params)} entries)")
    t1 = time.time()
    opts = dict(harmonics=harm, lib=a.lib, level=1.0, max_nfev=a.max_nfev, n_starts=a.n_starts, retries=a.retries)
    tasks = [("classic", i, S_meas[i], opts) for i in classic_rows]
    if not a.no_oracle:
        tasks += [("oracle", i, (S_meas[i], R.classic_projection(P[i])), dict(opts, max_nfev=a.oracle_nfev))
                  for i in classic_rows]
    for i in closure_rows:
        for mode, _ in modes:
            tasks.append(("sim", (mode, i), kept[(mode, i)][0], opts))
        tasks.append(("simp", ("ml_params", i), st["ml_params"].params[i], opts))
    sens_pts, sens_den = [], None
    if not a.no_sensitivity:
        sens_pts, sens_den = R._fd_points(R.NOMINAL.copy(), R.DEFAULT_STEPS, list(range(G.N_PARAMS)))
        tasks += [("simp", ("J", k), q, opts) for k, q in enumerate(sens_pts)]
    results = {"classic": {}, "oracle": {}, "sim": {}}
    cpu_t = {"classic": [], "oracle": [], "sim": []}
    done_n = 0
    for kind, key, res, dt in pool.imap_unordered(_task, tasks, chunksize=1):
        k2 = "sim" if kind in ("sim", "simp") else kind
        results[k2][key] = res
        cpu_t[k2].append(dt)
        done_n += 1
        if kind in ("classic", "oracle") or done_n % 25 == 0 or done_n == len(tasks):
            msg = f"  {done_n}/{len(tasks)} tasks, {time.time() - t1:.0f}s"
            if kind in ("classic", "oracle"):
                msg += f" | {kind} #{key}: chi2 {res['chi2']:.2f} nsim {res['nsim']} {dt:.0f}s"
            log(msg)
            progress(a.progress_stage, "run", 0.3 + 0.6 * done_n / len(tasks), f"RCWA 작업 {done_n}/{len(tasks)}")
    pool.close()
    pool.join()
    timing["rcwa_tasks_s"] = time.time() - t1
    timing["rcwa_cpu_s"] = {k: float(np.sum(v)) for k, v in cpu_t.items()}
    timing["classic_fit_cpu_s_mean"] = float(np.mean(cpu_t["classic"])) if cpu_t["classic"] else None
    timing["oracle_fit_cpu_s_mean"] = float(np.mean(cpu_t["oracle"])) if cpu_t["oracle"] else None

    # ------------------------------------------------------------------ (b) classic vs ML
    cl, orc = Store(n), Store(n)
    for store, name in ((cl, "classic"), (orc, "oracle")):
        for i, r in results[name].items():
            store.put_frac(i, gv.voxelize(r["params"]), gv.voxelize(P[i]), params=r["params"])
    cr = np.array(sorted(classic_rows), int)
    methods_b = dict(classic=cl, **st)
    if orc.has.any():
        methods_b["classic_oracle"] = orc
    truth_chi2 = {i: R.gof(S_meas[i], S_true[i])["chi2"] for i in closure_rows}
    b_out = dict(n=int(len(cr)), rows=cr, z=ZC, methods={k: summarize(v, truth, fine, cr) for k, v in methods_b.items()},
                 key_tables={k: key_table(summarize(v, truth, fine, cr)) for k, v in methods_b.items()},
                 model="classic: straight trapezoid WL trench, flat bottom, no bowing, equal Si / STI trench CD; free "
                       + ",".join(G.PARAM_NAMES[j] for j in R.CLASSIC_FREE) + "; fixed bow = rnd = dcd_sti = 0, "
                       "bow_pos irrelevant",
                 settings=dict(max_nfev=a.max_nfev, lib=a.lib, lib_entries=None if lib.params is None else len(lib.params),
                               n_starts=a.n_starts, retries=a.retries, harmonics=harm))
    if len(cr):
        b_out["classic_fit"] = dict(
            chi2_median=float(np.median([results["classic"][i]["chi2"] for i in cr])),
            truth_chi2_median=float(np.median([truth_chi2[i] for i in cr])),
            per_sample=[dict(row=int(i), db_index=int(idx[i]), params=results["classic"][i]["params"],
                             chi2=results["classic"][i]["chi2"], gof_r2=results["classic"][i]["gof_r2"],
                             lib_chi2=results["classic"][i].get("lib_chi2"), nsim=results["classic"][i]["nsim"],
                             truth_bow=P[i, 5], truth_rnd=P[i, 7], truth_dcd_sti=P[i, 10],
                             oracle_chi2=results["oracle"].get(i, {}).get("chi2"),
                             err_key={m: cl.m[i, mi[m]] - truth.m[i, mi[m]] for m in G.KEY_METRICS})
                        for i in cr])
    b_out["scoring"] = SCORING
    if len(cr) >= 3:
        boot_st = {k: v for k, v in methods_b.items() if v.has[cr].all()}
        b_out["bootstrap"] = paired_bootstrap(boot_st, truth, cr, B=a.n_boot, seed=a.seed, ref="classic")
    dump(b_out, os.path.join(a.out, "classic_vs_ml.json"))
    if len(cr):
        log("(b) classic subset 3sigma: " + " | ".join(
            f"{k}: " + " ".join(f"{m}={v[m]['three_sigma']:.2f}" for m in ("d_si", "h_fin", "cd_b10")
                                if v.get(m) and v[m]["three_sigma"] is not None)
            for k, v in b_out["key_tables"].items()))

    # ------------------------------------------------------------------ (c) closure
    sims = results["sim"]
    clo = dict(n=len(closure_rows), rows=closure_rows, methods={})

    def chi_block(ch, gr=None, rows=None):
        ch = np.asarray(ch, float)
        dd = dict(chi2_median=np.median(ch), chi2_mean=np.mean(ch), chi2_p90=np.percentile(ch, 90),
                  frac_chi2_lt_2=np.mean(ch < 2), frac_chi2_lt_10=np.mean(ch < 10), chi2=ch)
        if gr is not None:
            dd["gof_r2_median"] = float(np.median(gr))
        if rows is not None:
            dd["rows"] = rows
        return dd

    for mname in [m for m, _ in modes] + ["ml_params"]:
        g_ = [R.gof(S_meas[i], sims[(mname, i)]) for i in closure_rows]
        clo["methods"][mname] = chi_block([g["chi2"] for g in g_], [g["gof_r2"] for g in g_])
    for name in ("classic", "oracle"):
        rr = [i for i in closure_rows if i in results[name]]
        if rr:
            clo["methods"]["classic" if name == "classic" else "classic_oracle"] = chi_block(
                [results[name][i]["chi2"] for i in rr], rows=rr)
    tc = np.array([truth_chi2[i] for i in closure_rows])
    clo["truth_reference"] = dict(chi2_median=np.median(tc), chi2_mean=np.mean(tc))
    clo["closure_path"] = ("predicted structures are re-simulated from FLOAT fractions: ML = model.predict frac "
                           "(float32, cleaned, mirror-exact) -> dram_spectra.simulate_spectrum(predicted=True, "
                           "optical_layers ref_eps 0.04); parameter results (ML params, classic, oracle, truth) -> "
                           "float voxelize(p) -> optical_layers -> RCWA. The uint8 voxels.npy is never used for "
                           "spectra; the measured spectrum = DB spectrum + seeded instrument noise")
    clo["definition"] = ("chi2 = mean over 5x49 points of the residual whitened with the full instrument-noise "
                         "covariance (spectra.noise_cov, level 1); truth_reference = noise floor (~1)")
    dump(clo, os.path.join(a.out, "closure.json"))
    log("(c) closure chi2 median: " + ", ".join(f"{k} {v['chi2_median']:.2f}" for k, v in clo["methods"].items())
        + f", truth {np.median(tc):.2f}")

    # ------------------------------------------------------------------ (e) sensitivity
    sens_out = None
    if sens_pts:
        S2 = np.array([sims[("J", k)] for k in range(len(sens_pts))])
        J = np.moveaxis((S2[0::2] - S2[1::2]) / sens_den[:, None, None], 0, -1)
        rep = R.sensitivity_report(R.NOMINAL, J=J, harmonics=harm)
        sens_out = sensitivity_json(rep, J)
        dump(sens_out, os.path.join(a.out, "sensitivity.json"))
        log("(e) CRB 3sigma (no prior) KEY: " + ", ".join(
            f"{k} {rep['metrics'][k]['crb_3sigma']:.2f}/{G.CONTROL_LIMITS[k]}" for k in G.KEY_METRICS))

    # ------------------------------------------------------------------ (f) examples
    ex = dict(wavelengths=gs.WAVELENGTHS, channels=gs.CHANNELS, z=ZC, x=(np.arange(G.NX) + 0.5) * G.DXV,
              y=(np.arange(G.NY) + 0.5) * G.DYV, materials=MAT, param_names=G.PARAM_NAMES, metric_names=EVAL_METRICS,
              key_metrics=G.KEY_METRICS, control_limits=G.CONTROL_LIMITS, stub=a.ml_stub != "none",
              legend=dict(sections="xz: through the AA centre (y = PY/2); xz_sti: through the STI centre (y = 0); "
                                   "yz: through the WL-trench centre (x = PX/2); argmax material index; "
                                   "*_std_milli = max material std x1000; profiles cd_a / cd_s = display trench CD "
                                   "(AA / STI row)"),
              cases=[])
    for i, label in cases:
        fr, fs = kept[("ml", i)]
        c = dict(row=int(i), db_index=int(idx[i]), label=label,
                 params_true=dict(zip(G.PARAM_NAMES, P[i])), params_ml=dict(zip(G.PARAM_NAMES, st["ml"].params[i])),
                 sections=dict(true=section_json(gv.voxelize(P[i])), ml=section_json(fr, fs)),
                 profiles=dict(true=prof_json(truth, i), ml=prof_json(st["ml"], i), ml_params=prof_json(st["ml_params"], i)),
                 metrics=dict(true=metrics_json(truth, i), true_fine=dict(zip(EVAL_METRICS, fine[i])),
                              ml=metrics_json(st["ml"], i), ml_params=metrics_json(st["ml_params"], i)),
                 spectra=dict(measured=S_meas[i], true=S_true[i], sigma=gs.noise_sigma(S_meas[i]),
                              ml_rcwa=sims[("ml", i)], ml_params_rcwa=sims[("ml_params", i)]),
                 chi2=dict(truth=truth_chi2[i], ml=R.gof(S_meas[i], sims[("ml", i)])["chi2"],
                           ml_params=R.gof(S_meas[i], sims[("ml_params", i)])["chi2"]))
        if "ml_refined" in st:
            c["metrics"]["ml_refined"] = metrics_json(st["ml_refined"], i)
            c["chi2"]["ml_refined"] = R.gof(S_meas[i], sims[("ml_refined", i)])["chi2"]
        if i in results["classic"]:
            rc = results["classic"][i]
            c["params_classic"] = dict(zip(G.PARAM_NAMES, rc["params"]))
            c["sections"]["classic"] = section_json(gv.voxelize(rc["params"]))
            c["profiles"]["classic"] = prof_json(cl, i)
            c["metrics"]["classic"] = metrics_json(cl, i)
            c["spectra"]["classic_rcwa"] = rc["sim"]
            c["chi2"]["classic"] = rc["chi2"]
        ex["cases"].append(c)
    sz = dump(ex, os.path.join(a.out, "examples.json"))
    log(f"(f) {len(cases)} cases -> examples.json ({sz / 1e3:.0f} kB)")

    # ------------------------------------------------------------------ (g) summary
    timing["total_s"] = time.time() - T0
    summ = dict(db=a.db, models=a.models, n_eval=n, split=a.split, stub=a.ml_stub != "none", max_test=a.max_test,
                scoring=SCORING,
                test_set={k: dict(ok_rate=v["ok_rate"], pass_counts=pass_counts(v), key=key_table(v), iou=v.get("iou"))
                          for k, v in metrics_a["methods"].items()},
                classic_subset=dict(n=int(len(cr)), key=b_out["key_tables"],
                                    pass_counts={k: pass_counts(v) for k, v in b_out["methods"].items() if v.get("n")},
                                    bootstrap_vs_classic={m: {k: d["vs_ref"].get(m) for k, d in b_out.get("bootstrap", {}).get(
                                        "metrics", {}).items() if d.get("vs_ref")} for m in methods_b if m != "classic"}),
                closure_chi2_median={k: v["chi2_median"] for k, v in clo["methods"].items()},
                closure_truth_chi2_median=float(np.median(tc)),
                crb=None if sens_out is None else dict(
                    full13_no_prior={k: sens_out["full13"]["metrics"][k] for k in EVAL_METRICS},
                    full13_range_prior={k: sens_out["full13"]["metrics_prior"][k] for k in EVAL_METRICS},
                    classic9={k: sens_out["classic9"]["metrics"][k] for k in EVAL_METRICS},
                    classic9_model_error={k: sens_out["classic9"]["model_error"]["metrics"][k] for k in EVAL_METRICS},
                    top_corr_classic=sens_out["classic9"]["top_corr"][:6], top_corr_full=sens_out["full13"]["top_corr"][:8]),
                noise_model=NOISE_MODEL, layering=gs.layering(), factorization=gs.FACTORIZATION, harmonics=list(harm),
                symmetry=bool(gs.SYMMETRY), workers=a.workers, seed=a.seed, timing=timing)
    dump(summ, os.path.join(a.out, "summary.json"))
    log(f"(g) summary.json; total {timing['total_s'] / 60:.1f} min")
    progress(a.progress_stage, "done", 1.0, f"03 평가 완료 ({timing['total_s'] / 60:.0f}분)")


def sensitivity_json(rep, J):
    """sensitivity.json content from a sensitivity_report (shared with the smoke test)."""
    sig = gs.noise_sigma(rep["spectrum"])
    drop = ("J", "spectrum", "metric_jacobian")
    return dict(nominal=dict(zip(G.PARAM_NAMES, R.NOMINAL)), steps=dict(zip(G.PARAM_NAMES, R.DEFAULT_STEPS)),
                param_range=dict(zip(G.PARAM_NAMES, R.RANGE)),
                full13={k: v for k, v in rep.items() if k not in drop + ("classic",)},
                classic9=rep.get("classic"),
                sens_spectra=dict(wavelengths=gs.WAVELENGTHS, channels=gs.CHANNELS,
                                  note="dS/dp x (range/10) / sigma_noise",
                                  values={G.PARAM_NAMES[j]: J[..., j] * R.RANGE[j] / 10 / sig for j in range(G.N_PARAMS)}),
                nominal_spectrum=rep["spectrum"], noise_sigma=sig)


if __name__ == "__main__":
    main()
