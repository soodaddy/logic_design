"""Accuracy-based recipe-algorithm selection across structures (SPEC v3.0 D2, owner: OCD metrology expert).

Reads the evaluation results of each structure (same measurement, same noise, same classic subset rows):
    <results>/refine.json          A (classic -> full), B (ML -> full), [P (ML prior)], starts, ML voxels, LM chi2 / time
    <results>/classic_vs_ml.json   classic OCD fit (chi2, nsim) on the same rows
    <results>/summary.json         seed / split / timing (classic CPU, workers)
    <results>/closure.json         ML-alone RCWA closure chi2 (closure subset)
    <results>/refine_compare_AB.json  (reported: per-metric A-vs-B paired bootstrap, ref A)
and builds, per structure x algorithm {classic, ml, A, B, P}: per-metric 3 sigma / RMSE / bias vs truth and L0
control limits, L0 pass count (A1 / A2 / B groups), the median over limited metrics of 3 sigma / L0 limit
("normalised 3 sigma"), chi2 median (GOF), online cost (RCWA solves, CPU s), and a paired bootstrap over rows of
the aggregate scores (all algorithms re-scored from their saved parameters / re-predicted ML voxels on the same rows).

Selection rule (reports/dram_metrology_expert.md, "알고리즘 선별"):
  0. GOF gate: an algorithm is eligible as a production recipe only if its chi2 median <= GOF_GATE (2.0): the fit
     quality is the only accuracy check available on a real wafer without reference metrology.
  1. Rank eligible algorithms by L0 pass count (desc), then median normalised 3 sigma (asc).
  2. Top-1 vs top-2: paired bootstrap of the median normalised 3 sigma difference.  If its 95 % CI contains 0
     (not significant), choose the simpler one (lower `complexity` of ocdvox.voxel_ocd_recipe.ALGORITHMS:
     fewer online components and no dependence on the training distribution), else top-1.
  3. Across structures: same choice -> common DEFAULT_ALGORITHM.  Different -> a structure's choice is accepted as
     the common default if, in the other structure, it is not significantly worse than that structure's choice
     (median-normalised-3-sigma CI contains 0); if both qualify the simpler wins; if neither, structure-specific
     defaults (STRUCTURE_DEFAULTS) with the better summed rank as DEFAULT_ALGORITHM.
     Structures without results are "pending"; the decision is then provisional (taken from the others).
  4. Distribution-shift robustness (OOD, scripts/ood_refine.py -> <results>/refine_compare_ood.json, applied per
     structure before step 3 when the OOD comparison of the in-distribution pick t1 and its top-2 partner t2 exists):
       - OOD GOF gate: t1 fails (OOD chi2 median > GOF_GATE) and t2 passes -> t2.
       - t1 was chosen by a significant in-distribution win (step 2):
           OOD diff CI still favours t1 -> t1 ("maintained");
           OOD CI contains 0 ("vanished") -> the more robust one = smaller relative degradation
             (OOD / in-distribution median normalised 3 sigma; within ROBUST_TOL -> lower complexity);
           OOD CI favours t2 ("reversed") -> t2.
       - t1 was chosen as the simpler of a tie: kept unless t2 is significantly better on OOD -> t2.
     Step 3 then also requires "not significantly worse on OOD" for a cross-structure common default.

    .venv/bin/python scripts/select_algorithm.py                     # all structures -> results/algorithm_selection.json
    .venv/bin/python scripts/select_algorithm.py --structures gaa --out <scratch>/sel.json
    .venv/bin/python scripts/select_algorithm.py --no-ml-rebuild     # do not re-predict ML voxels (ml excluded from bootstrap)
CPU: voxelize + extract_profile of ~5 x 24 structures and one batched ML prediction per structure (seconds).
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ocdvox import voxel_ocd_recipe as V  # noqa: E402

ALGOS = ("classic", "ml", "A", "B", "P")
INIT_OF = {"A": "classic", "B": "ml", "P": "mlprior"}         # refine.json 'fits' keys
GOF_GATE = 2.0
ROBUST_TOL = 0.05        # relative-degradation difference below which the simpler algorithm is taken (rule 4)


def log(m):
    print(f"[select] {m}", flush=True)


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def _rnd(x, sig=4):
    if isinstance(x, dict):
        return {k: _rnd(v, sig) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rnd(v, sig) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return float(f"{v:.{sig}g}") if np.isfinite(v) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _rnd(x.tolist(), sig)
    return x


# =============================================================================== measurement / truth
def measurement(ad, summ, refine):
    """Reproduce 03's noisy measurement for the evaluated split (same as gaa_04 / dram_04)."""
    db = summ.get("db") or refine.get("db") or ad.db
    d = np.load(os.path.join(ROOT, db))
    split = d["split"]
    sp = summ.get("split", "test")
    idx = np.arange(len(split)) if sp == "all" else np.flatnonzero(split == {"test": 2, "val": 1}[sp])
    nmax = summ.get("n_eval") or summ.get("max_test") or 0
    if nmax and nmax < idx.size:
        idx = idx[:nmax]
    S = ad.gs.add_noise(d["spectra"].astype(np.float64)[idx], np.random.default_rng(summ["seed"]), 1.0)
    return d["params"].astype(np.float64)[idx], S


# =============================================================================== per-structure table
def algo_table(ad, refine, cvm, summ, closure, names):
    """Official numbers (from the saved evaluation JSON) per algorithm."""
    lab = ad.labels
    meths = refine.get("methods", {})
    pcs = refine.get("pass_counts", {})
    fits = refine.get("fits", {})
    timing = refine.get("timing", {})
    n = refine["n"]
    workers = summ.get("workers") or 8
    cl_ps = (cvm or {}).get("classic_fit", {}).get("per_sample", [])
    cl_nsim = float(np.mean([r["nsim"] for r in cl_ps])) if cl_ps else None
    cl_cpu = (summ.get("timing") or {}).get("classic_fit_cpu_s_mean")
    lm_cpu = timing.get("rcwa_lm_cpu_s_mean")

    def lm_time(ini):
        f = fits.get(ini, {})
        if "time_s_mean" in f:
            return f["time_s_mean"]
        ps = f.get("per_sample", [])
        return float(np.mean([r["time_s"] for r in ps])) if ps and "time_s" in ps[0] else \
            (lm_cpu.get(ini) if isinstance(lm_cpu, dict) else lm_cpu)
    ml_s = (timing.get("ml_predict_s") or 0.0) / max(n, 1)
    proj_s = (timing.get("projection_s") or 0.0) * min(workers, n) / max(n, 1)
    out = {}
    for al in ALGOS:
        m = lab.get(al)
        ini = INIT_OF.get(al)
        if m not in meths or not meths[m].get("n"):
            out[al] = dict(available=False, method_label=m, status="not_run")
            continue
        me = meths[m]["metrics"]
        lim = {k: me[k].get("limit_L0") for k in names if k in me and me[k].get("limit_L0")}
        ratios = {k: me[k]["three_sigma"] / lim[k] for k in lim if me[k].get("three_sigma") is not None}
        grp = {}
        for k, r in ratios.items():
            grp.setdefault(me[k].get("group", "-"), []).append(r)
        pc = pcs.get(m, {})
        if al == "classic":
            chi2, chi2_src = (cvm or {}).get("classic_fit", {}).get("chi2_median"), "classic_vs_ml.classic_fit"
            cost = dict(rcwa_solves=cl_nsim, cpu_s=cl_cpu, note="library search + reduced LM (library build amortised)")
        elif al == "ml":
            cm = ((closure or {}).get("methods") or {}).get("ml", {})
            chi2, chi2_src = cm.get("chi2_median"), f"closure.json methods.ml (closure subset n={(closure or {}).get('n')})"
            cost = dict(rcwa_solves=0, cpu_s=ml_s, note="ML inference only (closure chi2 needs 1 extra RCWA solve)")
        else:
            f = fits.get(ini, {})
            chi2, chi2_src = f.get("chi2_median"), f"refine.json fits.{ini}"
            lm_n = f.get("nsim_mean")
            if al == "A":
                cost = dict(rcwa_solves=None if cl_nsim is None or lm_n is None else cl_nsim + lm_n,
                            cpu_s=None if cl_cpu is None or lm_time(ini) is None else cl_cpu + lm_time(ini),
                            note="classic fit + full LM")
            else:
                t = lm_time(ini)
                cost = dict(rcwa_solves=lm_n, cpu_s=None if t is None else t + ml_s + proj_s,
                            note="ML inference + voxel projection (no RCWA) + full LM")
        out[al] = dict(
            available=True, method_label=m, n=meths[m]["n"],
            n_pass_L0=pc.get("_n_pass_L0", me.get("_n_pass_L0")), n_limited_L0=pc.get("_n_limited_L0"),
            pass_L0_groups={g: pc.get(f"_pass_L0_{g}") for g in ("A1", "A2", "B") if pc.get(f"_pass_L0_{g}")},
            n_pass_L1=pc.get("_n_pass_L1"),
            median_norm_3sigma_L0=float(np.median(list(ratios.values()))) if ratios else None,
            group_median_norm_3sigma={g: float(np.median(v)) for g, v in sorted(grp.items())},
            chi2_median=chi2, chi2_source=chi2_src,
            chi2_init_median=fits.get(ini, {}).get("chi2_init_median") if ini else None,
            cost=cost, complexity=V.ALGORITHMS[al].complexity,
            metrics={k: dict(three_sigma=me[k].get("three_sigma"), rmse=me[k].get("rmse"), bias=me[k].get("bias"),
                             limit_L0=me[k].get("limit_L0"), ratio_L0=me[k].get("ratio_L0"),
                             pass_L0=me[k].get("pass_L0"), group=me[k].get("group"))
                     for k in names if k in me})
    return out


# =============================================================================== paired bootstrap of aggregates
def rebuild_errors(ad, refine, cvm, summ, ml_rebuild=True, models=None):
    """Per-sample metric errors (n_rows, M) per algorithm, re-scored from saved parameters (4 significant digits,
    3 sigma within ~2 % of the official table) and, for ml, re-predicted voxels on the same noisy measurement."""
    rows = [int(r) for r in refine["rows"]]
    names = ad.metric_names
    P, S = measurement(ad, summ, refine)
    vec = lambda m: np.array([float(m.get(k, np.nan)) for k in names])   # noqa: E731
    T = np.stack([vec(ad.metrics_of_params(P[i])) for i in rows])
    E, info = {}, {}
    per_c = {int(r["row"]): r for r in (cvm or {}).get("classic_fit", {}).get("per_sample", [])}
    if all(i in per_c for i in rows):
        E["classic"] = np.stack([vec(ad.metrics_of_params(np.array(per_c[i]["params"]))) for i in rows]) - T
    for al, ini in INIT_OF.items():
        f = refine.get("fits", {}).get(ini)
        if f:
            pp = {int(r["row"]): np.array(r["params"]) for r in f["per_sample"]}
            E[al] = np.stack([vec(ad.metrics_of_params(pp[i])) for i in rows]) - T
    if ml_rebuild and not refine.get("stub"):
        try:
            model = ad.load_model(models, torch_threads=2)
            r = model.predict(S[np.array(rows)])
            E["ml"] = np.stack([vec(ad.metrics_of_frac(r["frac"][j])) for j in range(len(rows))]) - T
        except FileNotFoundError as e:
            info["ml"] = f"not rebuilt: {e}"
    elif refine.get("stub"):
        info["ml"] = "stub run: ML not rebuilt"
    return rows, E, info


def aggregate_bootstrap(ad, E: dict, B=4000, seed=1):
    """Paired bootstrap over rows of (a) L0 pass count, (b) median over limited metrics of 3 sigma / L0 limit.
    Rows where any method is non-finite for a metric are dropped for that metric (as 03's paired_bootstrap)."""
    meth = list(E)
    names = list(ad.metric_names)
    lim = ad.control_limits
    ks = [j for j, k in enumerate(names) if lim.get(k)]
    L = np.array([lim[names[j]] for j in ks])
    X = np.stack([E[m][:, ks] for m in meth])                       # (M, n, K)
    ok = np.isfinite(X).all(0)                                       # (n, K)
    X2 = np.where(ok[None], X ** 2, 0.0)
    cnt = ok.astype(float)
    n = X.shape[1]
    rng = np.random.default_rng(seed)
    ib = rng.integers(0, n, size=(B, n))

    def stats(idx):                                                  # idx (..., n) -> (M, ..., K) 3sigma/limit
        num = X2[:, idx].sum(-2)                                     # (M, ..., K)
        den = cnt[idx].sum(-2)
        with np.errstate(invalid="ignore", divide="ignore"):
            s3 = 3.0 * np.sqrt(num / den)
        return s3 / L
    r_pt = stats(np.arange(n))                                       # (M, K)
    r_b = stats(ib)                                                  # (M, B, K)
    med_pt, med_b = np.nanmedian(r_pt, -1), np.nanmedian(r_b, -1)
    pas_pt, pas_b = (r_pt <= 1).sum(-1), (r_b <= 1).sum(-1)
    point = {m: dict(n_pass_L0=int(pas_pt[i]), n_limited=len(ks), median_norm_3sigma=float(med_pt[i]),
                     median_ci95=np.percentile(med_b[i], [2.5, 97.5]).tolist(),
                     n_pass_ci95=np.percentile(pas_b[i], [2.5, 97.5]).tolist())
             for i, m in enumerate(meth)}
    pair = {}
    for i, a in enumerate(meth):
        for j, b in enumerate(meth):
            if i >= j:
                continue
            dm = med_b[j] - med_b[i]
            dp = pas_b[j] - pas_b[i]
            pair[f"{b}-{a}"] = dict(
                median_norm_3sigma_diff=float(med_pt[j] - med_pt[i]), median_ci95=np.percentile(dm, [2.5, 97.5]).tolist(),
                p_first_better_median=float(np.mean(dm < 0)),
                n_pass_diff=int(pas_pt[j] - pas_pt[i]), n_pass_ci95=np.percentile(dp, [2.5, 97.5]).tolist(),
                p_first_better_pass=float(np.mean(dp > 0)))
    # per-metric significant wins between every pair (3 sigma difference CI excludes 0; uncorrected)
    s3b = r_b * L
    wins = {}
    for i, a in enumerate(meth):
        for j, b in enumerate(meth):
            if i >= j:
                continue
            d = s3b[j] - s3b[i]                                      # (B, K)
            lo, hi = np.nanpercentile(d, 2.5, 0), np.nanpercentile(d, 97.5, 0)
            wins[f"{b}-{a}"] = dict(first_better=[names[ks[k]] for k in range(len(ks)) if hi[k] < 0],
                                    second_better=[names[ks[k]] for k in range(len(ks)) if lo[k] > 0])
    return dict(B=B, seed=seed, n_rows=n, metrics=[names[j] for j in ks], point=point, pairwise=pair,
                per_metric_significant=wins)


def _pair(bs, a, b):
    """(diff b - a of median normalised 3 sigma, CI) from the pairwise table in either order."""
    if f"{b}-{a}" in bs["pairwise"]:
        d = bs["pairwise"][f"{b}-{a}"]
        return d["median_norm_3sigma_diff"], d["median_ci95"]
    d = bs["pairwise"][f"{a}-{b}"]
    return -d["median_norm_3sigma_diff"], [-d["median_ci95"][1], -d["median_ci95"][0]]


def choose(table, bs):
    elig = [al for al, t in table.items() if t.get("available") and t.get("chi2_median") is not None
            and t["chi2_median"] <= GOF_GATE]
    gated = {al: t.get("chi2_median") for al, t in table.items() if t.get("available") and al not in elig}
    rank = sorted(elig, key=lambda al: (-(table[al]["n_pass_L0"] or 0), table[al]["median_norm_3sigma_L0"]))
    res = dict(eligible=elig, gof_gated_out=gated, ranking=rank)
    if not rank:
        res.update(algorithm=None, reason="no eligible algorithm")
        return res
    if len(rank) == 1 or bs is None or rank[1] not in bs["point"] or rank[0] not in bs["point"]:
        res.update(algorithm=rank[0], reason="top-1 (no bootstrap comparison possible)")
        return res
    t1, t2 = rank[0], rank[1]
    d, ci = _pair(bs, t1, t2)                                        # t2 - t1 (>0: t1 better)
    sig = ci[0] > 0 or ci[1] < 0
    res["top2_test"] = dict(top1=t1, top2=t2, median_norm_3sigma_diff_top2_minus_top1=d, ci95=ci, significant=sig,
                            n_pass=(table[t1]["n_pass_L0"], table[t2]["n_pass_L0"]))
    if sig and ci[0] > 0:
        res.update(algorithm=t1, reason=f"{t1} ranks first and is significantly better than {t2} "
                                        f"(median normalised 3 sigma diff {d:+.3f}, CI [{ci[0]:+.3f}, {ci[1]:+.3f}])")
    elif sig:
        res.update(algorithm=t1, reason=f"{t1} ranks first on L0 pass count although {t2} has a significantly lower "
                                        f"median normalised 3 sigma - flagged")
    else:
        simp = min((t1, t2), key=lambda al: V.ALGORITHMS[al].complexity)
        res.update(algorithm=simp, reason=f"{t1} and {t2} not significantly different (diff {d:+.3f}, CI "
                                          f"[{ci[0]:+.3f}, {ci[1]:+.3f}]) -> simpler {simp}")
    return res


def ood_rule(choice, table, bs_id, ood_cmp):
    """Rule 4: distribution-shift robustness of the in-distribution pick (see module docstring)."""
    t1 = choice.get("algorithm")
    tt = choice.get("top2_test")
    out = dict(applied=False, algorithm=t1)
    if ood_cmp is None:
        out.update(status="not_run", reason="no OOD comparison (scripts/ood_refine.py) -> in-distribution pick kept")
        return out
    agg = ood_cmp.get("aggregate_bootstrap")
    if not tt or not agg:
        out.update(status="no_test", reason="no top-2 comparison or no OOD aggregate bootstrap")
        return out
    t2 = tt["top2"] if t1 == tt["top1"] else tt["top1"]
    pts = agg.get("point", {})
    if t1 not in pts or t2 not in pts:
        out.update(status="pending", reason=f"OOD results missing for {[x for x in (t1, t2) if x not in pts]}",
                   complete=ood_cmp.get("complete"))
        return out
    oalg = ood_cmp.get("algorithms", {})
    chi = {x: (oalg.get(x) or {}).get("chi2_median") for x in (t1, t2)}
    d, ci = _pair(agg, t1, t2)                                     # t2 - t1 (> 0: t1 better)
    med_id = {x: bs_id["point"][x]["median_norm_3sigma"] for x in (t1, t2)} if bs_id and \
        all(x in bs_id["point"] for x in (t1, t2)) else {x: table[x]["median_norm_3sigma_L0"] for x in (t1, t2)}
    med_ood = {x: pts[x]["median_norm_3sigma"] for x in (t1, t2)}
    degr = {x: med_ood[x] / med_id[x] if med_id[x] else None for x in (t1, t2)}
    out.update(applied=True, status="done", partner=t2, ood_diff_partner_minus_pick=d, ood_ci95=ci,
               ood_n_pass={x: pts[x]["n_pass_L0"] for x in (t1, t2)}, ood_median_norm_3sigma=med_ood,
               id_median_norm_3sigma=med_id, relative_degradation=degr, ood_chi2_median=chi,
               in_distribution_significant=bool(tt.get("significant")))
    if chi[t1] is not None and chi[t1] > GOF_GATE and (chi[t2] is None or chi[t2] <= GOF_GATE):
        out.update(algorithm=t2, verdict="ood_gof_fail", reason=f"{t1} fails the GOF gate on OOD (chi2 {chi[t1]:.2f})")
        return out
    if ci[1] < 0:
        out.update(algorithm=t2, verdict="reversed",
                   reason=f"OOD: {t2} significantly better than {t1} (diff {d:+.3f}, CI [{ci[0]:+.3f}, {ci[1]:+.3f}])")
    elif ci[0] > 0:
        out.update(algorithm=t1, verdict="maintained",
                   reason=f"OOD: {t1} still significantly better than {t2} (diff {d:+.3f}, CI [{ci[0]:+.3f}, {ci[1]:+.3f}])")
    elif not tt.get("significant"):
        out.update(algorithm=t1, verdict="tie_both",
                   reason=f"tie in-distribution and on OOD (CI [{ci[0]:+.3f}, {ci[1]:+.3f}]) -> simpler {t1} kept")
    else:
        if degr[t1] is None or degr[t2] is None or abs(degr[t1] - degr[t2]) < ROBUST_TOL:
            pick = min((t1, t2), key=lambda al: V.ALGORITHMS[al].complexity)
            why = f"similar degradation -> simpler {pick}"
        else:
            pick = min((t1, t2), key=lambda al: degr[al])
            why = f"smaller OOD/in-distribution degradation ({degr[pick]:.2f} vs " \
                  f"{degr[t2 if pick == t1 else t1]:.2f}) -> {pick}"
        out.update(algorithm=pick, verdict="vanished",
                   reason=f"in-distribution win of {t1} not significant on OOD (diff {d:+.3f}, CI [{ci[0]:+.3f}, "
                          f"{ci[1]:+.3f}]); {why}")
    return out


def structure_block(name, a):
    ad = V.get_adapter(name)
    rd = os.path.join(ROOT, ad.results_dir)
    refine = _load(os.path.join(rd, "refine.json"))
    if refine is None:
        return dict(status="pending", reason=f"{ad.results_dir}refine.json not found (evaluation / regression not run yet)")
    cvm = _load(os.path.join(rd, "classic_vs_ml.json"))
    summ = _load(os.path.join(rd, "summary.json")) or {}
    closure = _load(os.path.join(rd, "closure.json"))
    ab = _load(os.path.join(rd, "refine_compare_AB.json"))
    ood_cmp = _load(os.path.join(rd, "refine_compare_ood.json"))
    names = ad.metric_names
    t0 = time.time()
    table = algo_table(ad, refine, cvm, summ, closure, names)
    rows, E, info = rebuild_errors(ad, refine, cvm, summ, ml_rebuild=not a.no_ml_rebuild)
    bs = aggregate_bootstrap(ad, E, B=a.n_boot, seed=a.seed) if len(rows) >= 3 and len(E) >= 2 else None
    ch = choose(table, bs)
    ood = ood_rule(ch, table, bs, ood_cmp)
    log(f"{name}: n={refine['n']} rows, {len(E)} algorithms re-scored in {time.time() - t0:.0f}s -> in-distribution "
        f"{ch['algorithm']}, after OOD rule {ood['algorithm']} ({ood.get('verdict', ood['status'])})")
    for al in ALGOS:
        t = table[al]
        if t.get("available"):
            pt = (bs or {}).get("point", {}).get(al, {})
            log(f"  {al:7s} L0 {t['n_pass_L0']}/{t['n_limited_L0']} {t['pass_L0_groups']}  med 3s/L {t['median_norm_3sigma_L0']:.3f}"
                f"  chi2 {t['chi2_median']}  solves {t['cost']['rcwa_solves']}  | rebuilt L0 {pt.get('n_pass_L0')} "
                f"med {pt.get('median_norm_3sigma', float('nan')):.3f} CI {np.round(pt.get('median_ci95', [np.nan] * 2), 3)}")
        else:
            log(f"  {al:7s} {t['status']}")
    return dict(status="done", n_rows=refine["n"], rows=rows, seed=refine.get("seed"), stub=refine.get("stub"),
                choice_in_distribution=ch["algorithm"], ood_robustness=ood, final_algorithm=ood["algorithm"],
                ood_file=None if ood_cmp is None else f"{ad.results_dir}refine_compare_ood.json",
                ood_summary=None if ood_cmp is None else dict(
                    design=(ood_cmp.get("ood_design") or {}).get("design"), complete=ood_cmp.get("complete"),
                    params=(ood_cmp.get("ood_design") or {}).get("params"), B_minus_A=ood_cmp.get("B_minus_A"),
                    algorithms=ood_cmp.get("algorithms")),
                ood_aggregate_bootstrap=None if ood_cmp is None else ood_cmp.get("aggregate_bootstrap"),
                recipe=dict(max_nfev=refine["recipe"].get("max_nfev"), prior=refine["recipe"].get("prior"),
                            harmonics=refine["recipe"].get("harmonics"), ml_prior_frac=refine["recipe"].get("ml_prior_frac")),
                truth_chi2_median=refine.get("truth_chi2_median"),
                algorithms=table, bootstrap=bs, rebuild_info=info, choice=ch,
                ab_compare_file=None if ab is None else f"{ad.results_dir}refine_compare_AB.json",
                ab_per_metric=None if ab is None else {
                    k: dict(group=v.get("group"), **{kk: v["vs_ref"][kk] for kk in v.get("vs_ref", {})})
                    for k, v in ab.get("metrics", {}).items() if "vs_ref" in v})


def cross_structure(blocks):
    done = {s: b for s, b in blocks.items() if b.get("status") == "done" and b.get("final_algorithm")}
    pending = [s for s, b in blocks.items() if b.get("status") != "done"]
    if not done:
        return dict(status="pending", common_default=None, structure_defaults={})
    picks = {s: b["final_algorithm"] for s, b in done.items()}
    out = dict(picks=picks, pending=pending)
    if len(set(picks.values())) == 1:
        c = next(iter(picks.values()))
        out.update(common_default=c, structure_defaults={},
                   reason="same choice in all evaluated structures" if len(done) > 1 else
                   f"only {list(done)} evaluated - provisional")
    else:
        cand = sorted(set(picks.values()))
        ok = {}
        for c in cand:
            good = True
            for s, b in done.items():
                if picks[s] == c:
                    continue
                if c not in b["bootstrap"]["point"] or picks[s] not in b["bootstrap"]["point"]:
                    good = False
                    continue
                d, ci = _pair(b["bootstrap"], picks[s], c)            # c - pick (> 0: c worse)
                good &= ci[0] <= 0
                agg = (b.get("ood_aggregate_bootstrap") or {})
                if c in agg.get("point", {}) and picks[s] in agg.get("point", {}):
                    d, ci = _pair(agg, picks[s], c)                   # same test on the OOD set
                    good &= ci[0] <= 0
            ok[c] = good
        qual = [c for c in cand if ok[c]]
        if qual:
            c = min(qual, key=lambda al: V.ALGORITHMS[al].complexity)
            out.update(common_default=c, structure_defaults={}, qualifies=ok,
                       reason=f"{c} is not significantly worse than the per-structure choice anywhere")
        else:
            rk = {c: sum(b["choice"]["ranking"].index(c) if c in b["choice"]["ranking"] else 99 for b in done.values())
                  for c in cand}
            c = min(cand, key=lambda al: (rk[al], V.ALGORITHMS[al].complexity))
            out.update(common_default=c, structure_defaults={s: p for s, p in picks.items() if p != c}, qualifies=ok,
                       reason="per-structure choices differ significantly -> structure-specific defaults")
    out["status"] = "provisional" if pending else "final"
    return out


CAVEATS = [
    "B (and P) gain over A comes from the ML start / prior in weakly observed directions where both reach chi2 ~ 1: "
    "this is generator-distribution prior information and an optimistic upper bound when the test set shares the "
    "training distribution (SPEC G7).  A real process distribution differing from the generator reduces it - tested "
    "by rule 4 on the OOD set of scripts/ood_refine.py (weak-direction parameters in the outer 20 % of their range).",
    "Per-metric significance counts are uncorrected for multiple comparisons (21-31 metrics).",
    "n = 24 rows per structure, LM capped (GAA max_nfev 4); 3 sigma is the total error (3 x RMSE incl. bias) vs the "
    "voxel truth; parameters saved with 4 significant digits (re-scored 3 sigma within ~2 % of the official table).",
    "CPU seconds were measured inside 8 concurrent workers (contended); RCWA solves are the hardware-independent cost.",
    "Synthetic study: DB, measurement and regression share the RCWA model (GAA (3,2) nv ~28-117 sigma, DRAM (2,2) nv2 "
    "~94-125 sigma absolute convergence bias) - on real data every algorithm also carries this model bias.",
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structures", nargs="+", default=["gaa", "dram"])
    ap.add_argument("--out", default="results/algorithm_selection.json")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-ml-rebuild", action="store_true")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    T0 = time.time()
    blocks = {s: structure_block(s, a) for s in a.structures}
    cross = cross_structure(blocks)
    res = dict(
        generated=time.strftime("%Y-%m-%d %H:%M:%S"), script="scripts/select_algorithm.py",
        rule=dict(gof_gate=f"chi2 median <= {GOF_GATE}",
                  rank="L0 pass count (desc), then median over limited metrics of 3sigma / L0 limit (asc)",
                  tie="top-1 vs top-2 paired bootstrap (rows) of the median normalised 3 sigma: CI95 contains 0 -> "
                      "lower complexity (ocdvox.voxel_ocd_recipe.ALGORITHMS[*].complexity)",
                  ood_robustness="rule 4 (per structure, before cross-structure): OOD set of scripts/ood_refine.py; "
                                 "pick fails OOD GOF gate -> partner; significant in-distribution win kept only if "
                                 "the OOD paired bootstrap still favours it; vanished (CI contains 0) -> smaller "
                                 f"OOD/in-distribution degradation (within {ROBUST_TOL} -> simpler); reversed -> partner; "
                                 "in-distribution tie -> simpler kept unless partner significantly better on OOD",
                  cross_structure="same final pick -> common default; else a pick not significantly worse in the "
                                  "other structure (in-distribution and, when available, OOD) becomes common (simpler "
                                  "if both); else structure-specific defaults",
                  complexity={k: v.complexity for k, v in V.ALGORITHMS.items()}),
        structures=blocks, selection=cross,
        recipe_constants=dict(DEFAULT_ALGORITHM=cross.get("common_default"),
                              STRUCTURE_DEFAULTS=cross.get("structure_defaults", {}),
                              current_in_code=dict(DEFAULT_ALGORITHM=V.DEFAULT_ALGORITHM,
                                                   STRUCTURE_DEFAULTS=V.STRUCTURE_DEFAULTS)),
        caveats=CAVEATS, wall_s=time.time() - T0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(_rnd(res), f, indent=1, ensure_ascii=False)
    log(f"selection: {cross.get('common_default')} ({cross.get('status')}), structure defaults "
        f"{cross.get('structure_defaults')} -> {a.out} ({time.time() - T0:.0f}s)")
    if cross.get("common_default") and cross["common_default"] != V.DEFAULT_ALGORITHM:
        log(f"NOTE: ocdvox/voxel_ocd_recipe.py DEFAULT_ALGORITHM = {V.DEFAULT_ALGORITHM!r} differs -> update it")


if __name__ == "__main__":
    main()
