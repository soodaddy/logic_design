"""Distribution-shift (OOD) test of the recipe algorithms: does B's (ML -> full LM) advantage over A
(classic -> full LM) survive when the process is NOT centred on the training (generator) distribution?
Owner: OCD metrology expert (SPEC G7 / D3 follow-up; reports/dram_metrology_expert.md 11).

Why: in GAA (results/gaa/refine.json) A and B both reach chi2 ~ 1, but in weakly observed directions the LM leaves
the final value near its start.  B's start (ML trained on the generator distribution) then carries generator prior
information -> on a test set drawn from the same generator its gain is an optimistic upper bound.  Here the truth
is drawn away from the generator mean in exactly those directions, everything else as in 04 (same noise model,
same classic / LM settings, same range prior, same harmonics).

OOD designs (fixed seed, physical constraints enforced by rejection = uniform inside the feasible design region)
  tail    (default)  the structure's weakly observed / strongly correlated parameters (OOD_PARAMS) are drawn in the
                     outer `--band` (0.2) of their generator range, low or high end at random per parameter and
                     sample; the other parameters as the generator (uniform, GAA res_w = 0 with p = 0.5).  Every
                     sample sits >= 0.3 range (>= 1.04 sigma of the range prior) from the prior mean in every listed
                     direction (in-distribution: 40 % of samples per direction, 0.4^k jointly).
  corner             "process corner": all OOD_PARAMS shifted by `--shift` (0.35) x range from mid-range in one
                     direction (random signs, fixed seed), +- `--jitter` (0.1) x range uniform scatter in all
                     parameters.  Implemented but secondary: one direction = one realisation of the bias, and the
                     row bootstrap of a narrow cluster does not cover the direction choice.

Algorithms (as 03 / 04): classic (reduced model library + LM, the 03 settings), A = classic -> full LM, B = ML
voxels -> projection -> full LM (both range prior, 04's max_nfev), plus the free by-products ML-alone voxels and the
B start.  Scoring as 04 (metrics of extract_profile(voxelize(p)) vs truth voxels), per-metric paired bootstrap
(ref A) and the aggregate paired bootstrap of scripts/select_algorithm.py (L0 pass count, median 3sigma / L0).

Stages (resumable; each stage caches to data/<s>/ood/<design>_<stage>.pkl, so stages can run in separate
invocations with different worker counts, e.g. DRAM B after the DRAM model exists):
    gen      OOD parameters + RCWA spectra (DB harmonics) + seeded instrument noise
    classic  classic OCD fit                      (needs the classic library of 03)
    A        full LM from the classic result      (needs classic)
    ml       ML prediction + voxel projection     (needs models/<s>/)
    B        full LM from the projection          (needs ml)
    score    -> results/<s>/refine_ood.json + results/<s>/refine_compare_ood.json (partial if stages missing)

    .venv/bin/python scripts/ood_refine.py --structure gaa --steps gen classic A ml B score --workers 6
    .venv/bin/python scripts/ood_refine.py --structure dram --steps gen --workers 1
    .venv/bin/python scripts/ood_refine.py --structure gaa --n 2 --tag smoke --steps gen classic A ml B score \
        --workers 1 --max-nfev 1 --classic-max-nfev 1 --out-dir <scratch>     # smoke test
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ocdvox import voxel_ocd_recipe as V  # noqa: E402

# weakly observed / strongly correlated generator parameters (CRB: reports/gaa_metrology_expert.md 5.1,
# reports/dram_metrology_expert.md 6.1) - the directions where the start (= prior information) decides
OOD_PARAMS = {
    # cd_bot-swa-foot(-foot_h) ~ 1 dof (|r| > 0.99), foot_h unobservable, isp_crv weak, isp_off-isp_tilt 0.80,
    # h_sf-isp_tilt 0.88; foot / isp_tilt / isp_crv are the classic-fixed shape terms (A starts them at 0)
    "gaa": ("cd_bot", "swa", "foot", "foot_h", "isp_off", "isp_tilt", "isp_crv", "h_sf"),
    # rnd weakest (rnd-d_si 0.94), w_aa-aa_tap -0.975, swa-bow_pos -0.93, hm_dcd-bow 0.93; bow / rnd / dcd_sti are
    # the classic-fixed shape terms (A starts them at 0)
    "dram": ("bow", "bow_pos", "rnd", "dcd_sti", "d_si", "swa", "w_aa", "aa_tap"),
}
DEFAULT_SEED = {"gaa": 7101, "dram": 7201}
EV_SCRIPT = {"gaa": "gaa_03_evaluate.py", "dram": "dram_03_evaluate.py"}

_LIB: dict = {}


def log(m):
    print(f"[ood {time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_script(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# =============================================================================== worker
def _winit():
    from ocdvox.database import _worker_init
    _worker_init()


def _task(t):
    kind, key, payload, opts = t
    ad = V.get_adapter(opts["structure"])
    R = ad.R
    harm = tuple(opts["harmonics"])
    t0 = time.time()
    if kind == "simp":
        res = ad.gs.simulate_params(np.asarray(payload, np.float64), harmonics=harm)
    elif kind == "classic":
        path = opts["lib"]
        if path not in _LIB:
            _LIB[path] = R.ClassicLibrary(path).load()
        r = _LIB[path].fit(payload, level=1.0, max_nfev=opts["max_nfev"], n_starts=opts["n_starts"],
                           harmonics=harm, max_retries=opts["retries"])
        res = {k: r[k] for k in ("params", "chi2", "chi2_init", "nfev", "lib_params", "lib_chi2", "n_starts_used",
                                 "success", "status") if k in r}
        res["nsim"] = r.get("nsim_total", r.get("nsim"))
    elif kind == "proj":
        frac, starts = payload
        res = R.project_to_params(frac, starts=starts)
    elif kind == "refine":
        meas, p0, mu, sd = payload
        r = R.refine(meas, p0, list(range(R.NP)), prior_mu=mu, prior_sigma=sd, level=1.0,
                     max_nfev=opts["max_nfev"], harmonics=harm)
        res = {k: r[k] for k in ("params", "chi2", "chi2_init", "prior_chi2", "nsim", "nfev", "success", "status",
                                 "infeasible_evals") if k in r}
    else:
        raise ValueError(kind)
    return kind, key, res, time.time() - t0


# =============================================================================== OOD design
def sample_ood(ad, design, n, seed, band=0.2, shift=0.35, jitter=0.1, max_draws=200000):
    """(n, NP) OOD truth parameters (float32-rounded like the DB) + design record."""
    G = ad.G
    lo, hi = np.asarray(G.PARAM_LO, float), np.asarray(G.PARAM_HI, float)
    rg = hi - lo
    names = list(G.PARAM_NAMES)
    sel = np.array([names.index(k) for k in OOD_PARAMS[ad.name]])
    rng = np.random.default_rng(seed)
    p_res0 = getattr(G, "P_RES_ZERO", None) if ad.name == "gaa" else None
    out, draws = [], 0
    corner_sign = None
    if design == "corner":
        corner_sign = np.where(rng.random(sel.size) < 0.5, -1.0, 1.0)
    while len(out) < n:
        draws += 1
        if draws > max_draws:
            raise RuntimeError(f"OOD sampling: only {len(out)}/{n} feasible after {max_draws} draws")
        u = rng.random(lo.size)
        if design == "tail":
            v = rng.random(sel.size) * band
            u[sel] = np.where(rng.random(sel.size) < 0.5, v, 1.0 - v)
            if p_res0 is not None and "res_w" in names and names.index("res_w") not in sel and rng.random() < p_res0:
                u[names.index("res_w")] = 0.0
        elif design == "corner":
            c = np.full(lo.size, 0.5)
            c[sel] += shift * corner_sign
            u = np.clip(c + jitter * (2 * u - 1), 0.0, 1.0)
        else:
            raise ValueError(design)
        p = (lo + rg * u).astype(np.float32).astype(np.float64)
        if G.constraint_ok(p[None])[0]:
            out.append(p)
    P = np.stack(out)
    U = (P - lo) / rg
    dist = np.abs(U[:, sel] - 0.5)
    rec = dict(design=design, seed=seed, n=n, params=[names[i] for i in sel], band=band if design == "tail" else None,
               shift=shift if design == "corner" else None, jitter=jitter if design == "corner" else None,
               corner_sign=None if corner_sign is None else dict(zip([names[i] for i in sel], corner_sign.tolist())),
               draws=draws, acceptance=n / draws,
               mean_abs_offset_from_mid_range=float(dist.mean()),
               mean_abs_offset_in_prior_sigma=float(dist.mean() * np.sqrt(12.0)),
               in_distribution_reference=dict(mean_abs_offset_from_mid_range=0.25,
                                              mean_abs_offset_in_prior_sigma=0.25 * np.sqrt(12.0)),
               frac_low_end={names[i]: float(np.mean(U[:, i] < 0.5)) for i in sel})
    return P, rec


# =============================================================================== state
class State:
    def __init__(self, d, design, tag):
        self.d = d
        self.pre = f"{design}{('_' + tag) if tag else ''}"
        os.makedirs(d, exist_ok=True)

    def path(self, stage):
        return os.path.join(self.d, f"{self.pre}_{stage}.pkl")

    def load(self, stage, default=None):
        p = self.path(stage)
        if os.path.exists(p):
            with open(p, "rb") as f:
                return pickle.load(f)
        return default

    def save(self, stage, obj):
        p = self.path(stage)
        with open(p + ".tmp", "wb") as f:
            pickle.dump(obj, f)
        os.replace(p + ".tmp", p)


def run_pool(tasks, workers, label, sink, save):
    """imap_unordered over tasks; sink(key, res, dt) per result; save() after each."""
    if not tasks:
        return 0.0
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("spawn").Pool(max(1, min(workers, len(tasks))), initializer=_winit) as pool:
        for k, (kind, key, res, dt) in enumerate(pool.imap_unordered(_task, tasks, chunksize=1), 1):
            sink(key, res, dt)
            save()
            if not isinstance(res, dict):
                log(f"  {label} #{key}: {dt:.0f}s  ({k}/{len(tasks)}, {time.time() - t0:.0f}s)")
                continue
            extra =f"chi2 {res['chi2_init']:.2f} -> {res['chi2']:.2f}" if "chi2" in res and "chi2_init" in res and \
                res.get("chi2_init") is not None else (f"chi2 {res['chi2']:.2f}" if "chi2" in res else "")
            log(f"  {label} #{key}: {extra} nsim {res.get('nsim', '-')} {dt:.0f}s  ({k}/{len(tasks)}, "
                f"{time.time() - t0:.0f}s)")
    return time.time() - t0


# =============================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structure", required=True, choices=("gaa", "dram"))
    ap.add_argument("--design", default="tail", choices=("tail", "corner"))
    ap.add_argument("--steps", nargs="+", default=["gen", "classic", "A", "ml", "B", "score"],
                    choices=("gen", "classic", "A", "ml", "B", "score"))
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=None, help="OOD design seed (noise seed = seed + 1)")
    ap.add_argument("--band", type=float, default=0.2)
    ap.add_argument("--shift", type=float, default=0.35)
    ap.add_argument("--jitter", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-nfev", type=int, default=None, help="full LM cap (default: adapter = 04 setting)")
    ap.add_argument("--classic-max-nfev", type=int, default=None, help="default: 03 settings (classic_vs_ml.json)")
    ap.add_argument("--lib", default=None, help="classic library (default: 03's)")
    ap.add_argument("--models", default=None)
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--tag", default="", help="state / output name suffix (e.g. smoke)")
    ap.add_argument("--state-dir", default=None, help="default data/<s>/ood/")
    ap.add_argument("--out-dir", default=None, help="default results/<s>/")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    ad = V.get_adapter(a.structure)
    R, G, gs = ad.R, ad.G, ad.gs
    seed = DEFAULT_SEED[ad.name] if a.seed is None else a.seed
    st = State(a.state_dir or os.path.join("data", ad.name, "ood"), a.design, a.tag)
    out_dir = a.out_dir or ad.results_dir
    rd = ad.results_dir
    cvm = json.load(open(os.path.join(rd, "classic_vs_ml.json"))) if os.path.exists(os.path.join(rd, "classic_vs_ml.json")) else {}
    cset = cvm.get("settings", {})
    copt = dict(ad.classic_opts)
    copt.update({k: cset[k] for k in ("max_nfev", "n_starts") if k in cset})
    if "retries" in cset:
        copt["max_retries"] = cset["retries"]
    if a.classic_max_nfev is not None:
        copt["max_nfev"] = a.classic_max_nfev
    lib = a.lib or cset.get("lib") or ad.classic_lib
    max_nfev = ad.refine_max_nfev if a.max_nfev is None else a.max_nfev
    db_harm = None
    if os.path.exists(ad.db):
        with np.load(ad.db) as d:
            db_harm = tuple(int(h) for h in d["harmonics"]) if "harmonics" in d.files else None
    harm = tuple(cset.get("harmonics") or db_harm or gs.HARMONICS)
    base = dict(structure=ad.name, harmonics=list(harm))
    mu, sd = ad.range_prior()
    timing = st.load("timing", {})
    log(f"{ad.name} OOD '{a.design}' n={a.n} seed={seed} harmonics={harm} LM max_nfev={max_nfev} classic={copt} "
        f"lib={lib} steps={a.steps} workers={a.workers} state={st.d}/{st.pre}_*")

    # ------------------------------------------------------------------ gen
    gen = st.load("gen")
    if "gen" in a.steps and gen is None:
        P, rec = sample_ood(ad, a.design, a.n, seed, a.band, a.shift, a.jitter)
        log(f"design: acceptance {rec['acceptance']:.3f}, mean |u-0.5| over OOD params {rec['mean_abs_offset_from_mid_range']:.3f} "
            f"(in-distribution 0.25)")
        S = {}
        t = run_pool([("simp", i, P[i], base) for i in range(a.n)], a.workers, "sim", lambda k, r, dt: S.__setitem__(k, r),
                     lambda: None)
        S_true = np.stack([S[i] for i in range(a.n)]).astype(np.float32).astype(np.float64)   # as the DB
        S_meas = gs.add_noise(S_true, np.random.default_rng(seed + 1), 1.0)
        gen = dict(P=P, S_true=S_true, S_meas=S_meas, design=rec, harmonics=harm, noise_seed=seed + 1)
        st.save("gen", gen)
        timing["gen_s"] = t
        st.save("timing", timing)
    if gen is None:
        raise SystemExit("no OOD set: run --steps gen first")
    P, S_true, S_meas = gen["P"], gen["S_true"], gen["S_meas"]
    n = len(P)
    if tuple(gen["harmonics"]) != harm:
        raise RuntimeError(f"OOD set harmonics {gen['harmonics']} != {harm}")

    # ------------------------------------------------------------------ classic
    cl = st.load("classic", {})
    if "classic" in a.steps and len(cl) < n:
        if not os.path.exists(lib):
            raise SystemExit(f"classic library {lib} not found (run the 03 evaluation first)")
        o = dict(base, lib=lib, max_nfev=copt["max_nfev"], n_starts=copt["n_starts"], retries=copt["max_retries"])
        t = run_pool([("classic", i, S_meas[i], o) for i in range(n) if i not in cl], a.workers, "classic",
                     lambda k, r, dt: cl.__setitem__(k, dict(r, time_s=dt)), lambda: st.save("classic", cl))
        timing["classic_s"] = timing.get("classic_s", 0) + t
        st.save("timing", timing)

    # ------------------------------------------------------------------ A
    fa = st.load("A", {})
    if "A" in a.steps and len(fa) < n:
        if len(cl) < n:
            raise SystemExit("A needs all classic fits")
        o = dict(base, max_nfev=max_nfev)
        t = run_pool([("refine", i, (S_meas[i], np.asarray(cl[i]["params"], float), mu, sd), o) for i in range(n)
                      if i not in fa], a.workers, "A", lambda k, r, dt: fa.__setitem__(k, dict(r, time_s=dt)),
                     lambda: st.save("A", fa))
        timing["A_s"] = timing.get("A_s", 0) + t
        st.save("timing", timing)

    # ------------------------------------------------------------------ ml (+ projection)
    mlp = st.load("ml")
    frac_path = os.path.join(st.d, f"{st.pre}_ml_frac.npy")
    if "ml" in a.steps and (mlp is None or len(mlp["proj"]) < n):
        models = a.models or ad.model_dir
        if not os.path.isdir(models):
            raise SystemExit(f"ML model {models} not found")
        if mlp is None:
            t0 = time.time()
            model = ad.load_model(models, torch_threads=a.torch_threads)
            r = model.predict(S_meas)                    # one batch of n rows, as 04
            frac = np.asarray(r["frac"], np.float32)
            np.save(frac_path, frac)
            mlp = dict(params_hat=np.asarray(r["params_hat"], float), proj={}, predict_s=time.time() - t0,
                       models=models)
            st.save("ml", mlp)
            log(f"ML predict {mlp['predict_s']:.1f}s")
        frac = np.load(frac_path)
        tasks = []
        for i in range(n):
            if i in mlp["proj"]:
                continue
            s0 = [R.init_from_profile(ad.extract_profile(frac[i])), R.make_feasible(mlp["params_hat"][i])]
            tasks.append(("proj", i, (frac[i], s0), base))
        t = run_pool(tasks, a.workers, "proj", lambda k, r, dt: mlp["proj"].__setitem__(k, dict(r, time_s=dt)),
                     lambda: st.save("ml", mlp))
        timing["projection_s"] = timing.get("projection_s", 0) + t
        st.save("timing", timing)

    # ------------------------------------------------------------------ B
    fb = st.load("B", {})
    if "B" in a.steps and len(fb) < n:
        if mlp is None or len(mlp["proj"]) < n:
            raise SystemExit("B needs the ML projection (--steps ml)")
        o = dict(base, max_nfev=max_nfev)
        t = run_pool([("refine", i, (S_meas[i], np.asarray(mlp["proj"][i]["params"], float), mu, sd), o)
                      for i in range(n) if i not in fb], a.workers, "B",
                     lambda k, r, dt: fb.__setitem__(k, dict(r, time_s=dt)), lambda: st.save("B", fb))
        timing["B_s"] = timing.get("B_s", 0) + t
        st.save("timing", timing)

    if "score" in a.steps:
        score(a, ad, gen, cl, fa, mlp, fb, frac_path, out_dir, timing, dict(classic=copt, lib=lib, max_nfev=max_nfev,
                                                                            harmonics=list(harm), seed=seed))


# =============================================================================== scoring
def score(a, ad, gen, cl, fa, mlp, fb, frac_path, out_dir, timing, settings):
    ev = _load_script(f"{ad.name}_ev03_ood", EV_SCRIPT[ad.name])
    sel = _load_script("select_algorithm_ood", "select_algorithm.py")
    R, G = ad.R, ad.G
    gv = ad.gv
    P, S_true, S_meas = gen["P"], gen["S_true"], gen["S_meas"]
    n = len(P)
    rows = np.arange(n)
    lab = ad.labels
    names_lim = tuple(k for k in ev.EVAL_METRICS if G.CONTROL_LIMITS.get(k))
    truth = ev.Store(n)
    fine = np.full((n, len(ev.EVAL_METRICS)), np.nan)
    ftrue = {}
    for i in rows:
        ftrue[i] = gv.voxelize(P[i])
        truth.put_frac(i, ftrue[i], params=P[i])
        fine[i] = R.metric_vector(G.true_metrics(P[i]), ev.EVAL_METRICS)

    def store_params(get):
        s = ev.Store(n)
        for i in rows:
            p = np.asarray(get(i), float)
            s.put_frac(i, gv.voxelize(p), ftrue[i], params=p)
        return s

    stores, algo_of = {}, {}
    have_cl, have_a, have_b = len(cl) == n, len(fa) == n, len(fb) == n
    have_ml = mlp is not None and len(mlp["proj"]) == n and os.path.exists(frac_path)
    if have_cl:
        stores[lab["classic"]] = store_params(lambda i: cl[i]["params"])
        algo_of["classic"] = lab["classic"]
    if have_a:
        stores[lab["A"]] = store_params(lambda i: fa[i]["params"])
        algo_of["A"] = lab["A"]
    if have_ml:
        frac = np.load(frac_path)
        s = ev.Store(n)
        for i in rows:
            s.put_frac(i, frac[i], ftrue[i], params=mlp["params_hat"][i])
        stores[lab["ml"]] = s
        algo_of["ml"] = lab["ml"]
        stores[lab["B_start"]] = store_params(lambda i: mlp["proj"][i]["params"])
    if have_b:
        stores[lab["B"]] = store_params(lambda i: fb[i]["params"])
        algo_of["B"] = lab["B"]
    if not stores:
        log("nothing to score")
        return
    methods = {k: ev.summarize(v, truth, fine, rows) for k, v in stores.items()}
    ch_t = [float(R.gof(S_meas[i], S_true[i])["chi2"]) for i in rows]

    def fit_block(fd, start_of):
        return dict(chi2_median=float(np.median([fd[i]["chi2"] for i in rows])),
                    chi2_init_median=float(np.median([fd[i]["chi2_init"] for i in rows])) if fd[0].get("chi2_init") is not None else None,
                    frac_chi2_lt_2=float(np.mean([fd[i]["chi2"] < 2 for i in rows])),
                    nsim_mean=float(np.mean([fd[i]["nsim"] for i in rows])),
                    time_s_mean=float(np.mean([fd[i]["time_s"] for i in rows])),
                    per_sample=[dict(row=int(i), chi2_init=fd[i].get("chi2_init"), chi2=fd[i]["chi2"],
                                     prior_chi2=fd[i].get("prior_chi2"), nsim=fd[i]["nsim"], time_s=fd[i]["time_s"],
                                     params=fd[i]["params"], start=start_of(i), truth_chi2=ch_t[i]) for i in rows])

    fits = {}
    if have_cl:
        fits["classic_fit"] = fit_block(cl, lambda i: cl[i].get("lib_params"))
    if have_a:
        fits["classic"] = fit_block(fa, lambda i: cl[i]["params"])
    if have_b:
        fits["ml"] = fit_block(fb, lambda i: mlp["proj"][i]["params"])

    # ---- aggregate (selection-rule) bootstrap: per-sample metric errors in adapter metric order
    mnames = list(ad.metric_names)
    jmap = [list(ev.EVAL_METRICS).index(k) for k in mnames]
    E = {al: stores[m].m[:, jmap] - truth.m[:, jmap] for al, m in algo_of.items()}
    agg = sel.aggregate_bootstrap(ad, E, B=a.n_boot, seed=1) if len(E) >= 2 else None

    # ---- per-algorithm table (same fields as select_algorithm.algo_table)
    table = {}
    for al, m in algo_of.items():
        me = methods[m]["metrics"]
        ratios = {k: me[k]["three_sigma"] / me[k]["limit_L0"] for k in names_lim
                  if k in me and me[k].get("limit_L0") and me[k].get("three_sigma") is not None}
        grp = {}
        for k, r in ratios.items():
            grp.setdefault(me[k].get("group", "-"), []).append(r)
        pc = ev.pass_counts(methods[m])
        if al == "classic":
            chi2, cost = fits["classic_fit"]["chi2_median"], dict(rcwa_solves=fits["classic_fit"]["nsim_mean"],
                                                                 cpu_s=fits["classic_fit"]["time_s_mean"])
        elif al == "A":
            chi2 = fits["classic"]["chi2_median"]
            cost = dict(rcwa_solves=fits["classic_fit"]["nsim_mean"] + fits["classic"]["nsim_mean"],
                        cpu_s=fits["classic_fit"]["time_s_mean"] + fits["classic"]["time_s_mean"])
        elif al == "B":
            chi2 = fits["ml"]["chi2_median"]
            cost = dict(rcwa_solves=fits["ml"]["nsim_mean"],
                        cpu_s=fits["ml"]["time_s_mean"] + float(np.mean([mlp["proj"][i]["time_s"] for i in rows])))
        else:
            chi2, cost = None, dict(rcwa_solves=0, cpu_s=mlp["predict_s"] / n)
        table[al] = dict(method_label=m, n=n, n_pass_L0=pc.get("_n_pass_L0"), n_limited_L0=pc.get("_n_limited_L0"),
                         pass_L0_groups={g: pc.get(f"_pass_L0_{g}") for g in ("A1", "A2", "B") if pc.get(f"_pass_L0_{g}")},
                         median_norm_3sigma_L0=float(np.median(list(ratios.values()))) if ratios else None,
                         group_median_norm_3sigma={g: float(np.median(v)) for g, v in sorted(grp.items())},
                         chi2_median=chi2, cost=cost, complexity=V.ALGORITHMS[al].complexity)
        log(f"  {al:7s} ({m:14s}) L0 {table[al]['n_pass_L0']}/{table[al]['n_limited_L0']} {table[al]['pass_L0_groups']}"
            f"  med 3s/L {table[al]['median_norm_3sigma_L0']:.3f}  chi2 {chi2}")

    # ---- start-error remaining (dram_05 style): |p_fit - p_true| / |p_start - p_true|
    remain = {}
    for al, fd, start_of in (("A", fa if have_a else None, lambda i: cl[i]["params"]),
                             ("B", fb if have_b else None, lambda i: mlp["proj"][i]["params"])):
        if fd is None:
            continue
        ratio = []
        for i in rows:
            pf, ps = np.asarray(fd[i]["params"], float), np.asarray(start_of(i), float)
            es = np.abs(ps - P[i])
            ratio.append(np.where(es > 0.02 * R.RANGE, np.abs(pf - P[i]) / np.maximum(es, 1e-12), np.nan))
        ratio = np.array(ratio)
        remain[al] = {nm: (float(np.nanmedian(ratio[:, j])) if np.isfinite(ratio[:, j]).any() else None)
                      for j, nm in enumerate(G.PARAM_NAMES)}
    # mean |start error| / range in the OOD directions (where does each start sit?)
    sel_idx = [list(G.PARAM_NAMES).index(k) for k in gen["design"]["params"]]
    start_err = {}
    mu_ = 0.5 * (R.LO + R.HI)
    for al, get in (("A_start(classic)", (lambda i: cl[i]["params"]) if have_cl else None),
                    ("B_start(projection)", (lambda i: mlp["proj"][i]["params"]) if have_ml else None),
                    ("A_final", (lambda i: fa[i]["params"]) if have_a else None),
                    ("B_final", (lambda i: fb[i]["params"]) if have_b else None),
                    ("prior_mean", lambda i: mu_)):
        if get is None:
            continue
        e = np.array([(np.asarray(get(i), float) - P[i]) / R.RANGE for i in rows])
        start_err[al] = {G.PARAM_NAMES[j]: float(np.sqrt(np.mean(e[:, j] ** 2))) for j in sel_idx}

    ref_ind = None
    selp = os.path.join(ROOT, "results", "algorithm_selection.json")
    if os.path.exists(selp):
        sj = json.load(open(selp))
        blk = sj.get("structures", {}).get(ad.name, {})
        if blk.get("status") == "done":
            bs = blk["bootstrap"]
            ref_ind = dict(point={k: bs["point"].get(k) for k in ("classic", "A", "B", "ml") if k in bs["point"]},
                           B_minus_A=bs["pairwise"].get("B-A") or bs["pairwise"].get("A-B"),
                           note="in-distribution (same generator) test rows, results/algorithm_selection.json")
    ba = None
    if agg and "A" in E and "B" in E:
        d, ci = sel._pair(agg, "A", "B")
        key = "B-A" if "B-A" in agg["pairwise"] else "A-B"
        pw = agg["pairwise"][key]
        sgn = 1 if key == "B-A" else -1
        ba = dict(median_norm_3sigma_diff=d, median_ci95=ci,
                  significant=bool(ci[0] > 0 or ci[1] < 0),
                  verdict="B better" if ci[1] < 0 else ("A better" if ci[0] > 0 else "n.s."),
                  n_pass_diff=sgn * pw["n_pass_diff"],
                  n_pass_ci95=pw["n_pass_ci95"] if sgn == 1 else [-pw["n_pass_ci95"][1], -pw["n_pass_ci95"][0]],
                  per_metric_B_better=agg["per_metric_significant"][key]["first_better" if sgn == 1 else "second_better"],
                  per_metric_A_better=agg["per_metric_significant"][key]["second_better" if sgn == 1 else "first_better"])
        log(f"B-A median normalised 3sigma {d:+.3f} CI [{ci[0]:+.3f}, {ci[1]:+.3f}] ({ba['verdict']}), "
            f"L0 pass {ba['n_pass_diff']:+d} CI {ba['n_pass_ci95']}")

    tagp = f"_{a.tag}" if a.tag else ""
    dsuf = "" if a.design == "tail" else f"_{a.design}"
    complete = have_cl and have_a and have_b
    res = dict(
        structure=ad.name, n=n, rows=rows.tolist(), complete=complete,
        available=dict(classic=have_cl, A=have_a, ml=have_ml, B=have_b),
        ood=gen["design"], noise=dict(model="same instrument noise model as 03 (gs.add_noise level 1)",
                                      seed=gen["noise_seed"]),
        truth_params=[dict(zip(G.PARAM_NAMES, map(float, p))) for p in P],
        recipe=dict(classic=settings["classic"], lib=settings["lib"], max_nfev=settings["max_nfev"], prior="range",
                    prior_mu=dict(zip(G.PARAM_NAMES, 0.5 * (R.LO + R.HI))),
                    prior_sigma=dict(zip(G.PARAM_NAMES, R.RANGE / np.sqrt(12.0))), harmonics=settings["harmonics"],
                    A=f"classic -> RCWA LM over {R.NP} params, range prior",
                    B=f"ML voxels -> projection -> RCWA LM over {R.NP} params, range prior"),
        scoring=ev.SCORING, labels={al: m for al, m in algo_of.items()},
        methods=methods, key_tables={k: ev.key_table(v) for k, v in methods.items()},
        pass_counts={k: ev.pass_counts(v) for k, v in methods.items() if v.get("n")},
        algorithms=table, chi2_truth_median=float(np.median(ch_t)),
        bootstrap=ev.paired_bootstrap(stores, truth, rows, names=names_lim, B=2000, seed=settings["seed"],
                                      ref=lab["classic"] if have_cl else list(stores)[0]),
        fits=fits, timing=timing)
    o1 = os.path.join(out_dir, f"refine_ood{dsuf}{tagp}.json")
    os.makedirs(out_dir, exist_ok=True)
    ev.dump(res, o1)
    cmp_ = dict(
        structure=ad.name, n=n, complete=complete, ood_design=gen["design"],
        B_minus_A=ba, aggregate_bootstrap=agg, in_distribution_reference=ref_ind,
        per_metric=ev.paired_bootstrap(stores, truth, rows, names=names_lim, B=a.n_boot, seed=1,
                                       ref=lab["A"]) if have_a else None,
        start_error_remaining_median=remain,
        start_error_remaining_note="median over rows of |p_fit - p_true| / |p_start - p_true| (rows with start error "
                                   "> 2 % of range); ~1 = LM did not move the parameter (start decides), ~0 = recovered",
        rms_error_over_range_in_ood_directions=start_err,
        algorithms={al: {k: t[k] for k in ("n_pass_L0", "n_limited_L0", "pass_L0_groups", "median_norm_3sigma_L0",
                                           "chi2_median", "cost")} for al, t in table.items()},
        source=os.path.relpath(o1, ROOT) if os.path.isabs(o1) else o1)
    o2 = os.path.join(out_dir, f"refine_compare_ood{dsuf}{tagp}.json")
    ev.dump(cmp_, o2)
    log(f"-> {o1}, {o2}")


if __name__ == "__main__":
    main()
