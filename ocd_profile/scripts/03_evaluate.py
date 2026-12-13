"""Evaluate voxel-ML vs classic OCD (library + LM) and write small dashboard JSON (SPEC 4, 6).

Run after scripts/01_generate_db.py and scripts/02_train.py (from the project root):
    .venv/bin/python scripts/03_evaluate.py --db data/db.npz --vox data/voxels.npy --models models/ \
        --out results/ --workers 8 --n-classic 16 --n-closure 48 --lib-size 600

Outputs (results/*.json, floats rounded to 4 significant digits, NaN -> null)
  metrics_test.json      (a) test-set metrics: voxel-ML direct / refined, ML parameter baseline
                             per-material IoU, CD(z) RMSE/bias per depth (Dx, Dy, D_eq), film errors,
                             stratified by bow amplitude
  classic_vs_ml.json     (b) classic trapezoid OCD (library + LM, RCWA in the loop) and all ML methods
                             on the same subset; classic chi2, parameter errors, model-error bias, plus an
                             'oracle' trapezoid fit started from the truth's trapezoid projection
                             (pure model error vs library-search failure)
  closure.json           (c) RCWA closure: predicted structures re-simulated, chi2 / GOF vs measured
  noise_robustness.json  (d) metrics vs noise level (0, 1, 2, 4 x)
  sensitivity.json       (e) noise-normalised sensitivity, correlations, CRB (13-param and classic)
  examples.json          (f) 6-8 example cases with sections, profiles, spectra for the dashboard
  summary.json           (g) headline numbers + run info

Profiles are always extract_profile(pred) vs extract_profile(true) (SPEC v1.1), predictions from
the ML voxel decoder go through ml.extract_profile_pred (symmetrise + small-air clean-up); structures
from parameters (truth, classic fit, ML parameter baseline) are voxelised exactly.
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

from ocdvox import recipe, spectra, voxel  # noqa: E402  (light imports only: workers re-import this file)

MAT = voxel.MATERIALS
FILMS = ("t_mask", "t_ox", "d_rec", "top_z")
ZC = voxel.z_centers()


# =============================================================================== utils
def rnd(x, sig=4):
    """Recursively convert to JSON-friendly python with `sig` significant digits, NaN -> None."""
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
        if not np.isfinite(v):
            return None
        return float(f"{v:.{sig}g}")
    return x


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(rnd(obj), f, separators=(",", ":"))
    return os.path.getsize(path)


def log(msg):
    print(f"[eval {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================== worker side
_LIB = {}


def _winit():
    from ocdvox.database import _worker_init
    _worker_init()


def _task(t):
    kind, key, payload, opts = t
    t0 = time.time()
    if kind == "sim":
        res = spectra.simulate_spectrum(payload, harmonics=opts["harmonics"])
    elif kind == "simp":
        res = spectra.simulate_params(payload, harmonics=opts["harmonics"])
    elif kind == "classic":
        path = opts["lib"]
        if path not in _LIB:
            _LIB[path] = recipe.ClassicLibrary(path).load()
        r = _LIB[path].fit(payload, level=opts["level"], max_nfev=opts["max_nfev"], n_starts=opts["n_starts"],
                           harmonics=opts["harmonics"], max_retries=opts["retries"])
        res = {k: r[k] for k in ("params", "chi2", "gof_r2", "chi2_diag", "nfev", "sim", "lib_params",
                                 "lib_chi2", "cov_3sigma", "success", "n_starts_used")}
        res["nsim"] = r["nsim_total"]
    elif kind == "oracle":
        meas, p0 = payload
        r = recipe.refine(meas, p0, recipe.CLASSIC_FREE, level=opts["level"], max_nfev=opts["max_nfev"],
                          harmonics=opts["harmonics"], fixed=p0)
        res = {k: r[k] for k in ("params", "chi2", "gof_r2", "chi2_diag", "nsim", "nfev", "sim", "success")}
    elif kind == "hybrid":
        meas, p0 = payload
        r = recipe.refine(meas, p0, list(range(13)), level=opts["level"], max_nfev=opts["max_nfev"],
                          harmonics=opts["harmonics"])
        res = {k: r[k] for k in ("params", "chi2", "gof_r2", "chi2_diag", "nsim", "nfev", "sim", "success")}
    else:
        raise ValueError(kind)
    return kind, key, res, time.time() - t0


# =============================================================================== metrics
def profiles_of(frac, pred: bool):
    """frac (B,NZ,NY,NX,4) -> dict Dx, Dy, D_eq (B,NZ), films (B,4)."""
    if pred:
        from ocdvox import ml
        p = ml.extract_profile_pred(frac)
    else:
        p = voxel.extract_profile(frac)
    return dict(Dx=np.asarray(p["Dx"], np.float64), Dy=np.asarray(p["Dy"], np.float64),
                D_eq=np.asarray(p["D_eq"], np.float64),
                films=np.stack([np.asarray(p[k], np.float64) for k in FILMS], axis=-1))


def iou_rows(fp, ft):
    rows = []
    for a, b in zip(fp, ft):
        d = voxel.iou(a, b)
        rows.append([d[m] for m in MAT] + [d["mean"]])
    return np.array(rows)


class Store:
    """Per-sample results of one method over the evaluated index set (NaN where not run)."""

    def __init__(self, n):
        self.Dx = np.full((n, voxel.NZ), np.nan)
        self.Dy = np.full((n, voxel.NZ), np.nan)
        self.D_eq = np.full((n, voxel.NZ), np.nan)
        self.films = np.full((n, 4), np.nan)
        self.iou = np.full((n, len(MAT) + 1), np.nan)
        self.params = np.full((n, 13), np.nan)
        self.has = np.zeros(n, bool)

    def put(self, rows, prof, iou=None, params=None):
        for k in ("Dx", "Dy", "D_eq", "films"):
            getattr(self, k)[rows] = prof[k]
        if iou is not None:
            self.iou[rows] = iou
        if params is not None:
            self.params[rows] = params
        self.has[rows] = True


def per_sample_rmse(m: Store, t: Store, key="D_eq", zpos=True):
    e = m.__dict__[key] - t.__dict__[key]
    if zpos:
        e = e[:, ZC > 0]
    ok = np.isfinite(e)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(np.where(ok, e, 0.0).__pow__(2).sum(1) / ok.sum(1))


def summarize(m: Store, t: Store, sel, true_params=None, with_depth=True) -> dict:
    sel = np.asarray(sel, int)
    sel = sel[m.has[sel]]
    out = dict(n=int(sel.size))
    if sel.size == 0:
        return out
    for k in ("Dx", "Dy", "D_eq"):
        e = getattr(m, k)[sel] - getattr(t, k)[sel]
        ok = np.isfinite(e)
        cnt = ok.sum(0)
        e0 = np.where(ok, e, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            rmse_z = np.sqrt((e0 ** 2).sum(0) / cnt)
            bias_z = e0.sum(0) / cnt
        d = dict(rmse=float(np.sqrt(np.mean(e[ok] ** 2))) if ok.any() else np.nan)
        okp = ok[:, ZC > 0]
        ep = e[:, ZC > 0][okp]
        d["rmse_zpos"] = float(np.sqrt(np.mean(ep ** 2))) if ep.size else np.nan
        d["bias_zpos"] = float(np.mean(ep)) if ep.size else np.nan
        if with_depth:
            d.update(rmse_z=rmse_z, bias_z=bias_z, count_z=cnt)
        out[k] = d
    vm = np.isfinite(m.D_eq[sel]) != np.isfinite(t.D_eq[sel])
    out["valid_mismatch"] = float(vm.mean())
    ef = m.films[sel] - t.films[sel]
    out["films"] = {n: dict(bias=float(np.mean(ef[:, j])), rmse=float(np.sqrt(np.mean(ef[:, j] ** 2))),
                            p95_abs=float(np.percentile(np.abs(ef[:, j]), 95)))
                    for j, n in enumerate(FILMS)}
    if np.isfinite(m.iou[sel]).all():
        out["iou"] = {n: float(np.mean(m.iou[sel, j])) for j, n in enumerate(list(MAT) + ["mean"])}
    ps = per_sample_rmse(m, t)[sel]
    ps = ps[np.isfinite(ps)]
    if ps.size:
        out["per_sample_D_eq_zpos_rmse"] = dict(median=float(np.median(ps)), p90=float(np.percentile(ps, 90)),
                                                max=float(ps.max()))
    if true_params is not None and np.isfinite(m.params[sel]).all():
        ep = m.params[sel] - true_params[sel]
        out["param_rmse"] = {voxel.PARAM_NAMES[j]: float(np.sqrt(np.mean(ep[:, j] ** 2))) for j in range(13)}
        out["param_bias"] = {voxel.PARAM_NAMES[j]: float(np.mean(ep[:, j])) for j in range(13)}
    return out


def strata(params, sel):
    """Bow-amplitude strata (low < 4 nm <= mid < 8 nm <= high) and free-form residual magnitude."""
    sel = np.asarray(sel, int)
    b = params[sel, 5]
    ff = np.abs(params[sel, 8:11]).sum(1)
    return {"bow<4": sel[b < 4], "bow4-8": sel[(b >= 4) & (b < 8)], "bow>=8": sel[b >= 8],
            "near_trapezoid(bow<3,|a|sum<2)": sel[(b < 3) & (ff < 2)]}


def stratified(methods: dict, truth: Store, params, sel):
    out = {}
    for sname, ss in strata(params, sel).items():
        row = dict(n=int(len(ss)))
        for mname, m in methods.items():
            s = summarize(m, truth, ss, with_depth=False)
            if s.get("n", 0):
                row[mname] = dict(D_eq_rmse_zpos=s["D_eq"]["rmse_zpos"], D_eq_bias_zpos=s["D_eq"]["bias_zpos"],
                                  Dx_rmse_zpos=s["Dx"]["rmse_zpos"], n=s["n"])
        out[sname] = row
    return out


# =============================================================================== JSON helpers
def section_json(frac, std=None):
    out = {}
    for ax in ("x", "y"):
        cs = voxel.cross_section(frac, axis=ax)
        d = dict(labels=cs["labels"].astype(int),
                 frac=np.rint(100 * np.moveaxis(cs["frac"], -1, 0)).astype(int))     # (4, NZ, N) percent
        if std is not None:
            cs2 = voxel.cross_section(std, axis=ax)
            d["std_milli"] = np.rint(1000 * np.moveaxis(cs2["frac"], -1, 0)).astype(int)  # (4, NZ, N)
        out[ax] = d
    return out


def per_head_fracs(model, S_raw, refine=True):
    """Per-ensemble-head decoded fractions (K, B, NZ, NY, NX, 4), reproducing the steps of
    ml.VoxelOCDModel.predict (standardize -> heads -> latent refinement -> decode -> mirror)
    without modifying ml.py."""
    import torch
    from ocdvox import ml
    model.eval()
    s_raw = torch.as_tensor(np.asarray(S_raw, np.float32), device=model.device)
    with torch.no_grad():
        s_std = model.standardize(s_raw)
        z0 = model.encode_spectra(s_std)                       # (K, B, d)
    zr = model.refine_latent(s_std.flatten(1), z0)[0] if refine else z0
    K, B = zr.shape[:2]
    with torch.no_grad():
        q = model.decode(zr.reshape(K * B, -1))                # (K*B, NZ, QY, QX, 4)
    q = q.reshape(K, B, *q.shape[1:]).float().cpu().numpy()
    return np.ascontiguousarray(ml.quadrant_to_full(q))


def head_profile_std(frac_heads, prof_mean=None):
    """frac_heads (K, NZ, NY, NX, 4) of one sample -> dict Dx_std, Dy_std, D_eq_std (NZ,):
    std across heads of ml.extract_profile_pred(head frac); NaN where any head (or the mean
    profile) is invalid."""
    from ocdvox import ml
    pr = ml.extract_profile_pred(frac_heads)
    out = {}
    for k in ("Dx", "Dy", "D_eq"):
        a = np.asarray(pr[k], np.float64)                      # (K, NZ)
        sd = np.std(a, axis=0)
        bad = ~np.isfinite(a).all(axis=0)
        if prof_mean is not None:
            bad |= ~np.isfinite(np.asarray(prof_mean[k], np.float64))
        sd[bad] = np.nan
        out[k + "_std"] = sd
    return out


def prof_json(st: Store, i):
    return dict(Dx=st.Dx[i], Dy=st.Dy[i], D_eq=st.D_eq[i], films=dict(zip(FILMS, st.films[i])))


# =============================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/db.npz")
    ap.add_argument("--vox", default="data/voxels.npy", help="(not needed: truth is re-voxelised exactly; kept "
                                                             "for interface symmetry)")
    ap.add_argument("--models", default="models/")
    ap.add_argument("--out", default="results/")
    ap.add_argument("--split", default="test", choices=("test", "val", "all"))
    ap.add_argument("--max-test", type=int, default=0, help="limit the evaluated set (0 = all)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--n-classic", type=int, default=16, help="classic OCD fits (library + LM)")
    ap.add_argument("--n-closure", type=int, default=48, help="RCWA closure samples (superset of classic)")
    ap.add_argument("--no-oracle", action="store_true",
                    help="skip the oracle-start trapezoid fit (model-error-only reference) on the classic subset")
    ap.add_argument("--n-hybrid", type=int, default=0,
                    help="optional: ML params_hat -> 13-parameter RCWA LM refinement on this many samples")
    ap.add_argument("--n-cases", type=int, default=8)
    ap.add_argument("--lib", default="data/classic_lib.npz")
    ap.add_argument("--lib-size", type=int, default=600)
    ap.add_argument("--max-nfev", type=int, default=8, help="LM iterations cap for the classic fit")
    ap.add_argument("--n-starts", type=int, default=1, help="library starts per classic fit")
    ap.add_argument("--retries", type=int, default=2,
                    help="extra diverse library starts (5 LM iterations each) when the fit chi2 stays > 3")
    ap.add_argument("--noise-levels", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0])
    ap.add_argument("--noise-max-n", type=int, default=0, help="limit samples for the noise sweep (0 = all)")
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--harmonics", type=int, nargs=2, default=(2, 2))
    ap.add_argument("--seed", type=int, default=2024)
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    os.makedirs(a.out, exist_ok=True)
    T0 = time.time()
    timing = {}
    harm = tuple(a.harmonics)

    import torch
    from ocdvox import ml
    torch.set_num_threads(max(1, a.torch_threads))

    # ------------------------------------------------------------------ data
    d = np.load(a.db)
    S_all, P_all, split = d["spectra"].astype(np.float64), d["params"].astype(np.float64), d["split"]
    if a.split == "all":
        idx = np.arange(len(split))
    else:
        idx = np.flatnonzero(split == {"test": 2, "val": 1}[a.split])
    if a.max_test:
        idx = idx[:a.max_test]
    n = idx.size
    P = P_all[idx]
    S_true = S_all[idx]
    rng = np.random.default_rng(a.seed)
    S_meas = spectra.add_noise(S_true, rng, 1.0)          # the "measured" set (noise level 1)
    log(f"evaluating {n} samples ({a.split}) from {a.db}")

    # ------------------------------------------------------------------ truth
    t0 = time.time()
    truth = Store(n)
    B = 64
    for s0 in range(0, n, B):
        rows = np.arange(s0, min(n, s0 + B))
        ft = voxel.voxelize_batch(P[rows])
        truth.put(rows, profiles_of(ft, pred=False), params=P[rows])
    timing["truth_s"] = time.time() - t0

    # ------------------------------------------------------------------ (a) ML on the full set
    model = ml.VoxelOCDModel.load(a.models, device=a.device)

    def run_ml(Smeas, stores, rows_all, keep_rows=()):
        """Predict (direct + refined) and fill Stores; returns kept fracs for rows in keep_rows."""
        kept = {}
        keep_rows = set(int(r) for r in keep_rows)
        for s0 in range(0, len(rows_all), B):
            rows = rows_all[s0:s0 + B]
            ft = voxel.voxelize_batch(P[rows])
            for mode, refine in (("ml_direct", False), ("ml_refined", True)):
                r = model.predict(Smeas[rows], refine=refine)
                stores[mode].put(rows, profiles_of(r["frac"], pred=True), iou_rows(r["frac"], ft),
                                 params=r["params_hat"])
                for j, row in enumerate(rows):
                    if int(row) in keep_rows:
                        kept[(mode, int(row))] = (r["frac"][j], r["frac_std"][j])
                if mode == "ml_direct":
                    fp = voxel.voxelize_batch(np.clip(r["params_hat"], recipe.LO, recipe.HI))
                    stores["ml_params"].put(rows, profiles_of(fp, pred=False), iou_rows(fp, ft),
                                            params=r["params_hat"])
        return kept

    t0 = time.time()
    st = {k: Store(n) for k in ("ml_direct", "ml_refined", "ml_params")}
    run_ml(S_meas, st, np.arange(n))
    timing["ml_full_s"] = time.time() - t0
    metrics_a = dict(n=n, split=a.split, noise_level=1.0, z=ZC,
                     methods={k: summarize(v, truth, np.arange(n), P) for k, v in st.items()},
                     stratified=stratified(st, truth, P, np.arange(n)))
    sz = dump(metrics_a, os.path.join(a.out, "metrics_test.json"))
    log(f"(a) ML metrics on {n} samples in {timing['ml_full_s']:.1f}s -> metrics_test.json ({sz / 1e3:.0f} kB)")
    for k, v in metrics_a["methods"].items():
        log(f"    {k:10s} IoU {v.get('iou', {}).get('mean', np.nan):.4f}  D_eq z>0 RMSE {v['D_eq']['rmse_zpos']:.2f} nm"
            f"  Dx {v['Dx']['rmse']:.2f}  t_ox {v['films']['t_ox']['rmse']:.2f}  d_rec {v['films']['d_rec']['rmse']:.2f}")

    # ------------------------------------------------------------------ (d) noise robustness (ML only)
    t0 = time.time()
    nn_ = n if not a.noise_max_n else min(n, a.noise_max_n)
    rows_n = np.arange(nn_)
    noise_out = dict(levels=a.noise_levels, n=nn_, methods={})
    for L in a.noise_levels:
        rngL = np.random.default_rng(a.seed + 1000 + int(round(100 * L)))
        SmL = spectra.add_noise(S_true[:nn_], rngL, L) if L > 0 else S_true[:nn_].copy()
        stL = {k: Store(n) for k in ("ml_direct", "ml_refined", "ml_params")}
        run_ml(SmL, stL, rows_n)
        for k, v in stL.items():
            s = summarize(v, truth, rows_n, P, with_depth=False)
            noise_out["methods"].setdefault(k, []).append(dict(
                level=L, iou_mean=s["iou"]["mean"], D_eq_rmse_zpos=s["D_eq"]["rmse_zpos"], Dx_rmse=s["Dx"]["rmse"],
                Dy_rmse=s["Dy"]["rmse"], films_rmse={f: s["films"][f]["rmse"] for f in FILMS},
                per_sample_median=s.get("per_sample_D_eq_zpos_rmse", {}).get("median")))
    timing["noise_sweep_s"] = time.time() - t0
    noise_out["note"] = ("ML methods re-predicted from independently noised spectra (seeded). Classic OCD is "
                         "not swept (RCWA-in-the-loop cost); its noise-limited precision is the CRB in "
                         "sensitivity.json, which scales linearly with the noise level.")
    dump(noise_out, os.path.join(a.out, "noise_robustness.json"))
    log(f"(d) noise sweep {a.noise_levels} on {nn_} samples in {timing['noise_sweep_s']:.1f}s")

    # ------------------------------------------------------------------ choose cases / subsets
    err_ml = per_sample_rmse(st["ml_refined"], truth)
    err_ml_f = np.where(np.isfinite(err_ml), err_ml, -1)
    ff = np.abs(P[:, 8:11]).sum(1)
    cand = []

    def add(i, label):
        i = int(i)
        if i not in [c[0] for c in cand]:
            cand.append((i, label))
            return True
        return False

    med = np.nanmedian(err_ml) if np.isfinite(err_ml).any() else 0.0
    order_typ = np.argsort(np.abs(np.where(np.isfinite(err_ml), err_ml, 1e9) - med))
    picks = [("typical (median ML error)", order_typ),
             ("strongly bowed", np.argsort(-P[:, 5])),
             ("strongly elliptical", np.argsort(-np.abs(P[:, 12] - 1))),
             ("worst ML case", np.argsort(-err_ml_f)),
             ("large free-form residual", np.argsort(-ff)),
             ("near-trapezoid (classic model valid)", np.argsort(P[:, 5] / 12 + ff / 7.5)),
             ("strong taper", np.argsort(P[:, 4])),
             ("large mask/oxide CD step", np.argsort(-np.abs(P[:, 11])))]
    for label, order in picks:
        for i in order:
            if add(i, label):
                break
    cases = cand[:a.n_cases]
    rng_s = np.random.default_rng(a.seed + 7)
    rest = [int(i) for i in rng_s.permutation(n) if int(i) not in [c[0] for c in cand]]
    n_cl = min(a.n_classic, n)
    classic_rows = ([c[0] for c in cand] + rest)[:n_cl]
    closure_rows = (classic_rows + [i for i in rest if i not in classic_rows])[:max(a.n_closure, len(cases))]
    closure_rows = list(dict.fromkeys(closure_rows + [c[0] for c in cases]))
    hybrid_rows = classic_rows[:min(a.n_hybrid, len(classic_rows))]
    log(f"subsets: classic {len(classic_rows)}, closure {len(closure_rows)}, hybrid {len(hybrid_rows)}, "
        f"cases {[c[0] for c in cases]}")

    # predicted fracs for closure rows (refined + direct) and std for the cases
    kept = run_ml(S_meas, {k: Store(n) for k in ("ml_direct", "ml_refined", "ml_params")},
                  np.array(sorted(closure_rows)), keep_rows=closure_rows)

    # ------------------------------------------------------------------ RCWA pool: lib, classic, closure, J
    import multiprocessing as mp
    t0 = time.time()
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_winit)
    lib = recipe.ClassicLibrary(a.lib)
    if len(classic_rows):
        if not lib.is_valid(a.lib_size, harm):
            log(f"building classic library ({a.lib_size} entries) -> {a.lib}")
            lib.build(a.lib_size, harmonics=harm, force=True, pool=pool, verbose=False)
            timing["classic_lib_build_s"] = time.time() - t0
            log(f"library built in {timing['classic_lib_build_s']:.0f}s")
        else:
            log(f"classic library cached: {a.lib}")
    t1 = time.time()
    opts = dict(harmonics=harm, lib=a.lib, level=1.0, max_nfev=a.max_nfev, n_starts=a.n_starts, retries=a.retries)
    tasks = [("classic", i, S_meas[i], opts) for i in classic_rows]
    if not a.no_oracle:
        tasks += [("oracle", i, (S_meas[i], recipe.classic_params(P[i, list(recipe.CLASSIC_FREE)])),
                   dict(opts, max_nfev=min(a.max_nfev, 6)))
                  for i in classic_rows]
    tasks += [("hybrid", i, (S_meas[i], np.clip(st["ml_direct"].params[i], recipe.FIT_LO, recipe.FIT_HI)),
               dict(opts, max_nfev=a.max_nfev)) for i in hybrid_rows]
    for i in closure_rows:
        tasks.append(("sim", ("ml_refined", i), kept[("ml_refined", i)][0], opts))
        tasks.append(("sim", ("ml_direct", i), kept[("ml_direct", i)][0], opts))
        tasks.append(("simp", ("ml_params", i), np.clip(st["ml_direct"].params[i], recipe.LO, recipe.HI), opts))
    sens_pts = []
    if not a.no_sensitivity:
        pts, den = recipe._fd_points(recipe.NOMINAL.copy(), recipe.DEFAULT_STEPS, list(range(13)))
        sens_pts = pts
        tasks += [("simp", ("J", k), q, opts) for k, q in enumerate(pts)]
    results = {"classic": {}, "oracle": {}, "hybrid": {}, "sim": {}}
    cpu_t = {"classic": [], "oracle": [], "hybrid": [], "sim": []}
    done_n = 0
    for kind, key, res, dt in pool.imap_unordered(_task, tasks, chunksize=1):
        k2 = "sim" if kind in ("sim", "simp") else kind
        results[k2][key] = res
        cpu_t[k2].append(dt)
        done_n += 1
        if kind in ("classic", "oracle", "hybrid") or done_n % 25 == 0 or done_n == len(tasks):
            msg = f"  {done_n}/{len(tasks)} tasks, {time.time() - t1:.0f}s"
            if kind in ("classic", "oracle", "hybrid"):
                msg += f" | {kind} #{key}: chi2 {res['chi2']:.2f} gof {res['gof_r2']:.5f} nsim {res['nsim']} {dt:.0f}s"
            log(msg)
    pool.close()
    pool.join()
    timing["rcwa_tasks_s"] = time.time() - t1
    timing["rcwa_cpu_s"] = {k: float(np.sum(v)) for k, v in cpu_t.items()}
    timing["classic_fit_s_mean"] = float(np.mean(cpu_t["classic"])) if cpu_t["classic"] else None
    log(f"RCWA tasks done in {timing['rcwa_tasks_s']:.0f}s")

    # ------------------------------------------------------------------ (b) classic vs ML on the same subset
    classic = Store(n)
    hybrid = Store(n)
    oracle = Store(n)
    for store, name in ((classic, "classic"), (oracle, "oracle"), (hybrid, "hybrid")):
        rows = sorted(results[name])
        if rows:
            Pp = np.stack([results[name][i]["params"] for i in rows])
            fp = voxel.voxelize_batch(Pp)
            ft = voxel.voxelize_batch(P[rows])
            store.put(np.array(rows), profiles_of(fp, pred=False), iou_rows(fp, ft), params=Pp)
    methods_b = dict(classic=classic, **st)
    if oracle.has.any():
        methods_b["classic_oracle"] = oracle
    if hybrid.has.any():
        methods_b["hybrid_ml+lm13"] = hybrid
    cr = np.array(sorted(classic_rows), int)
    truth_chi2 = {i: recipe.gof(S_meas[i], S_true[i])["chi2"] for i in closure_rows}
    cl_chi2 = np.array([results["classic"][i]["chi2"] for i in cr]) if len(cr) else np.zeros(0)
    b_out = dict(n=int(len(cr)), rows=cr, z=ZC,
                 methods={k: summarize(v, truth, cr, P) for k, v in methods_b.items()},
                 stratified=stratified(methods_b, truth, P, cr),
                 classic_fit=dict(
                     chi2=dict(median=float(np.median(cl_chi2)) if cl_chi2.size else None,
                               mean=float(np.mean(cl_chi2)) if cl_chi2.size else None),
                     truth_chi2_median=float(np.median([truth_chi2[i] for i in cr])) if len(cr) else None,
                     per_sample=[dict(row=int(i), bow_amp=P[i, 5], freeform_abs=ff[i], chi2=results["classic"][i]["chi2"],
                                      gof_r2=results["classic"][i]["gof_r2"], lib_chi2=results["classic"][i]["lib_chi2"],
                                      nsim=results["classic"][i]["nsim"], n_starts_used=results["classic"][i]["n_starts_used"],
                                      D_eq_rmse_zpos=per_sample_rmse(classic, truth)[i],
                                      ml_D_eq_rmse_zpos=err_ml[i]) for i in cr],
                     corr_chi2_vs_bow=float(np.corrcoef(cl_chi2, P[cr, 5])[0, 1]) if len(cr) > 2 else None,
                     max_nfev=a.max_nfev, lib_size=a.lib_size, n_starts=a.n_starts, retries=a.retries,
                     model="trapezoid: bow_amp=a2=a3=a4=0, free " + ",".join(voxel.PARAM_NAMES[j] for j in recipe.CLASSIC_FREE)))
    if oracle.has.any():
        och = np.array([results["oracle"][i]["chi2"] for i in cr])
        b_out["classic_oracle_fit"] = dict(
            note=("trapezoid LM started from the trapezoid projection of the TRUE parameters: separates the "
                  "pure model error (oracle) from library-search failures (classic - oracle)"),
            chi2_median=float(np.median(och)), corr_chi2_vs_bow=float(np.corrcoef(och, P[cr, 5])[0, 1]) if len(cr) > 2 else None,
            per_sample=[dict(row=int(i), chi2=results["oracle"][i]["chi2"], nsim=results["oracle"][i]["nsim"],
                             D_eq_rmse_zpos=per_sample_rmse(oracle, truth)[i],
                             search_failure=bool(results["classic"][i]["chi2"] > 2 * results["oracle"][i]["chi2"] + 1))
                        for i in cr])
    if hybrid.has.any():
        b_out["hybrid_fit"] = [dict(row=int(i), chi2=results["hybrid"][i]["chi2"], nsim=results["hybrid"][i]["nsim"])
                               for i in sorted(results["hybrid"])]
    dump(b_out, os.path.join(a.out, "classic_vs_ml.json"))
    if len(cr):
        log(f"(b) classic on {len(cr)}: D_eq z>0 RMSE {b_out['methods']['classic']['D_eq']['rmse_zpos']:.2f} nm "
            f"(ML refined {b_out['methods']['ml_refined']['D_eq']['rmse_zpos']:.2f}, ML params "
            f"{b_out['methods']['ml_params']['D_eq']['rmse_zpos']:.2f}); classic chi2 median {b_out['classic_fit']['chi2']['median']:.2f}")

    # ------------------------------------------------------------------ (c) closure
    clo = dict(n=len(closure_rows), rows=[int(i) for i in closure_rows], methods={})  # F4 fix: same order as chi2 lists
    sims = results["sim"]
    for mname in ("ml_refined", "ml_direct", "ml_params"):
        ch, gr = [], []
        for i in closure_rows:
            g = recipe.gof(S_meas[i], sims[(mname, i)])
            ch.append(g["chi2"])
            gr.append(g["gof_r2"])
        ch, gr = np.array(ch), np.array(gr)
        clo["methods"][mname] = dict(chi2_median=np.median(ch), chi2_mean=np.mean(ch), chi2_p90=np.percentile(ch, 90),
                                     frac_chi2_lt_2=np.mean(ch < 2), frac_chi2_lt_10=np.mean(ch < 10),
                                     gof_r2_median=np.median(gr), chi2=ch, gof_r2=gr)
    cl_rows = [i for i in closure_rows if i in results["classic"]]
    if cl_rows:
        ch = np.array([results["classic"][i]["chi2"] for i in cl_rows])
        clo["methods"]["classic"] = dict(chi2_median=np.median(ch), chi2_mean=np.mean(ch), chi2_p90=np.percentile(ch, 90),
                                         frac_chi2_lt_2=np.mean(ch < 2), frac_chi2_lt_10=np.mean(ch < 10),
                                         gof_r2_median=np.median([results["classic"][i]["gof_r2"] for i in cl_rows]),
                                         rows=cl_rows, chi2=ch)
    or_rows = [i for i in closure_rows if i in results["oracle"]]
    if or_rows:
        ch = np.array([results["oracle"][i]["chi2"] for i in or_rows])
        clo["methods"]["classic_oracle"] = dict(chi2_median=np.median(ch), chi2_mean=np.mean(ch),
                                                chi2_p90=np.percentile(ch, 90), frac_chi2_lt_2=np.mean(ch < 2),
                                                frac_chi2_lt_10=np.mean(ch < 10), rows=or_rows, chi2=ch)
    tc = np.array([truth_chi2[i] for i in closure_rows])
    clo["truth_reference"] = dict(chi2_median=np.median(tc), chi2_mean=np.mean(tc),
                                  note="chi2 of the noise-free true spectrum vs the measured one (noise floor ~1)")
    clo["definition"] = ("chi2 = mean over 5x49 points of the residual whitened with the full instrument-noise "
                         "covariance (spectra.noise_cov at level 1); gof_r2 = 1 - sum(r/sigma)^2 / "
                         "sum((m - channel mean)/sigma)^2")
    dump(clo, os.path.join(a.out, "closure.json"))
    log("(c) closure chi2 median: " + ", ".join(f"{k} {v['chi2_median']:.2f}" for k, v in clo["methods"].items())
        + f", truth {np.median(tc):.2f}")

    # ------------------------------------------------------------------ (e) sensitivity
    sens_out = None
    if sens_pts:
        S2 = np.array([sims[("J", k)] for k in range(len(sens_pts))])
        _, den = recipe._fd_points(recipe.NOMINAL.copy(), recipe.DEFAULT_STEPS, list(range(13)))
        J = np.moveaxis((S2[0::2] - S2[1::2]) / den[:, None, None], 0, -1)
        rep = recipe.sensitivity_report(recipe.NOMINAL, J=J)
        repc = recipe.sensitivity_report(recipe.NOMINAL, J=J[..., list(recipe.CLASSIC_FREE)],
                                         free_idx=recipe.CLASSIC_FREE)
        sig = spectra.noise_sigma(rep["spectrum"])
        sens_out = dict(
            nominal=dict(zip(voxel.PARAM_NAMES, recipe.NOMINAL)), steps=dict(zip(voxel.PARAM_NAMES, recipe.DEFAULT_STEPS)),
            param_range=dict(zip(voxel.PARAM_NAMES, recipe.RANGE)),
            full13={k: rep[k] for k in rep if k not in ("J", "spectrum", "eig_vec")},
            classic7={k: repc[k] for k in repc if k not in ("J", "spectrum", "eig_vec")},
            eig_vec_weakest3=np.array(rep["eig_vec"][:3]),
            sens_spectra=dict(wavelengths=spectra.WAVELENGTHS, channels=spectra.CHANNELS,
                              note="dS/dp * (param range/10) / sigma_noise: noise sigmas produced by a 10%-of-range change",
                              values={voxel.PARAM_NAMES[j]: J[..., j] * recipe.RANGE[j] / 10 / sig for j in range(13)}),
            nominal_spectrum=rep["spectrum"], noise_sigma=sig)
        dump(sens_out, os.path.join(a.out, "sensitivity.json"))
        log("(e) sensitivity: weak (no prior) = " + ", ".join(w["name"] for w in rep["weak"])
            + " | weak with range prior = " + ", ".join(w["name"] for w in rep["weak_prior"]))

    # ------------------------------------------------------------------ (f) example cases
    ex = dict(wavelengths=spectra.WAVELENGTHS, channels=spectra.CHANNELS, z=ZC, coord=voxel.x_centers(),
              materials=MAT, param_names=voxel.PARAM_NAMES,
              legend=dict(frac="percent (4, NZ, N) material-major", std_milli="frac_std x1000 (4, NZ, N)",
                          labels="argmax material index (NZ, N)", sections="through the hole centre (x-z, y-z)",
                          profile_std=("profiles.ml.{Dx,Dy,D_eq}_std: std across the K ensemble heads of "
                                       "extract_profile_pred(head frac) (refined latents) = epistemic only; "
                                       "null where any head or the mean profile is invalid")),
              cases=[])
    case_rows = [c[0] for c in cases]
    heads = per_head_fracs(model, S_meas[case_rows], refine=True) if case_rows else None   # (K, nc, ...)
    for ci, (i, label) in enumerate(cases):
        fr, fs = kept[("ml_refined", i)]
        case = dict(row=int(i), db_index=int(idx[i]), label=label,
                    params_true=dict(zip(voxel.PARAM_NAMES, P[i])),
                    params_ml=dict(zip(voxel.PARAM_NAMES, st["ml_direct"].params[i])),
                    sections=dict(true=section_json(voxel.voxelize(P[i])), ml=section_json(fr, fs)),
                    profiles=dict(true=prof_json(truth, i), ml=prof_json(st["ml_refined"], i),
                                  ml_direct=prof_json(st["ml_direct"], i), ml_params=prof_json(st["ml_params"], i)),
                    spectra=dict(measured=S_meas[i], true=S_true[i], sigma=spectra.noise_sigma(S_meas[i]),
                                 ml_rcwa=sims[("ml_refined", i)], ml_params_rcwa=sims[("ml_params", i)]),
                    gof=dict(truth=recipe.gof(S_meas[i], S_true[i]),
                             ml=recipe.gof(S_meas[i], sims[("ml_refined", i)]),
                             ml_params=recipe.gof(S_meas[i], sims[("ml_params", i)])),
                    metrics=dict(ml_D_eq_rmse_zpos=err_ml[i], ml_iou=dict(zip(list(MAT) + ["mean"], st["ml_refined"].iou[i])),
                                 ml_params_D_eq_rmse_zpos=per_sample_rmse(st["ml_params"], truth)[i]))
        case["profiles"]["ml"].update(head_profile_std(
            heads[:, ci], dict(Dx=st["ml_refined"].Dx[i], Dy=st["ml_refined"].Dy[i], D_eq=st["ml_refined"].D_eq[i])))
        case["metrics"]["head_mean_vs_predict_maxdiff"] = float(np.abs(heads[:, ci].mean(0) - fr).max())
        if i in results["classic"]:
            rc = results["classic"][i]
            case["params_classic"] = dict(zip(voxel.PARAM_NAMES, rc["params"]))
            case["sections"]["classic"] = section_json(voxel.voxelize(rc["params"]))
            case["profiles"]["classic"] = prof_json(classic, i)
            case["spectra"]["classic_rcwa"] = rc["sim"]
            case["gof"]["classic"] = recipe.gof(S_meas[i], rc["sim"])
            case["metrics"]["classic_D_eq_rmse_zpos"] = per_sample_rmse(classic, truth)[i]
            case["metrics"]["classic_iou_mean"] = classic.iou[i, -1]
        if i in results["oracle"]:
            ro = results["oracle"][i]
            case["params_classic_oracle"] = dict(zip(voxel.PARAM_NAMES, ro["params"]))
            case["profiles"]["classic_oracle"] = prof_json(oracle, i)
            case["spectra"]["classic_oracle_rcwa"] = ro["sim"]
            case["gof"]["classic_oracle"] = recipe.gof(S_meas[i], ro["sim"])
            case["metrics"]["classic_oracle_D_eq_rmse_zpos"] = per_sample_rmse(oracle, truth)[i]
        ex["cases"].append(case)
    for c in ex["cases"]:
        for g in c["gof"].values():
            g.pop("rms_by_channel", None)
    sz = dump(ex, os.path.join(a.out, "examples.json"))
    log(f"(f) {len(cases)} example cases -> examples.json ({sz / 1e3:.0f} kB)")

    # ------------------------------------------------------------------ (g) summary
    timing["total_s"] = time.time() - T0

    def head(mm, name):
        v = mm.get(name)
        if not v or not v.get("n"):
            return None
        return dict(n=v["n"], iou_mean=v.get("iou", {}).get("mean"), D_eq_rmse_zpos=v["D_eq"]["rmse_zpos"],
                    D_eq_bias_zpos=v["D_eq"]["bias_zpos"], Dx_rmse=v["Dx"]["rmse"], Dy_rmse=v["Dy"]["rmse"],
                    t_mask_rmse=v["films"]["t_mask"]["rmse"], t_ox_rmse=v["films"]["t_ox"]["rmse"],
                    d_rec_rmse=v["films"]["d_rec"]["rmse"])

    summ = dict(
        db=a.db, models=a.models, n_eval=n, split=a.split,
        test_set={k: head(metrics_a["methods"], k) for k in st},
        classic_subset={k: head(b_out["methods"], k) for k in b_out["methods"]},
        classic_subset_by_bow={k: {m: (v.get(m) or {}).get("D_eq_rmse_zpos") for m in methods_b}
                               for k, v in b_out["stratified"].items()},
        closure_chi2_median={k: v["chi2_median"] for k, v in clo["methods"].items()},
        closure_truth_chi2_median=clo["truth_reference"]["chi2_median"],
        noise_D_eq_rmse_zpos={k: {str(r["level"]): r["D_eq_rmse_zpos"] for r in v} for k, v in noise_out["methods"].items()},
        sensitivity=None if sens_out is None else dict(
            weak13=[w["name"] for w in sens_out["full13"]["weak"]],
            weak13_with_prior=[w["name"] for w in sens_out["full13"]["weak_prior"]],
            weak_classic7=[w["name"] for w in sens_out["classic7"]["weak"]],
            profile_crb3_prior_D_eq_zpos_median=float(np.nanmedian(np.array(
                sens_out["full13"]["profile_crb_3sigma_prior"]["D_eq"], float)[ZC > 0])),
            profile_crb3_classic7_D_eq_zpos_median=float(np.nanmedian(np.array(
                sens_out["classic7"]["profile_crb_3sigma"]["D_eq"], float)[ZC > 0])),
            crb3_prior13=dict(zip(voxel.PARAM_NAMES, sens_out["full13"]["crb_3sigma_prior"])),
            crb3_classic7=dict(zip(sens_out["classic7"]["param_names"], sens_out["classic7"]["crb_3sigma"])),
            n_unobservable_dirs13=sens_out["full13"]["n_unobservable_dirs"]),
        noise_model=dict(R="white 0.15% rel + 5e-4 abs, correlated gain 0.1% + 0.05% tilt (common Rxx/Ryy)",
                         NCS="white 1.5e-3, correlated offset 8e-4 + tilt 5e-4 per channel"),
        layering=spectra.LAYERING, factorization=spectra.FACTORIZATION,
        timing=timing, harmonics=list(harm), workers=a.workers, seed=a.seed)
    dump(summ, os.path.join(a.out, "summary.json"))
    tot = sum(os.path.getsize(os.path.join(a.out, f)) for f in
              ("metrics_test.json", "classic_vs_ml.json", "closure.json", "noise_robustness.json", "examples.json",
               "summary.json") + (("sensitivity.json",) if sens_out else ()))
    log(f"(g) summary.json; total JSON {tot / 1e6:.2f} MB; total time {timing['total_s'] / 60:.1f} min")


if __name__ == "__main__":
    main()
