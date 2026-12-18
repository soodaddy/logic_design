"""DRAM: A (classic -> 13) vs B (ML -> 13) [vs P (ML prior)] paired comparison from results/dram/refine.json.
Rebuilds metric stores from the saved params and runs a paired bootstrap with ref = classic_to_13 (A), the
same test as scripts/gaa_05_compare_ab.py.  Also tests the GAA interpretation (SPEC v3 / agent notes): "the final
value stays near the start in weakly observed directions" - per parameter, the fraction of the start error that
remains after the LM, |p_fit - p_true| / |p_start - p_true| (median over rows), for A and B.

    .venv/bin/python scripts/dram_05_compare_ab.py            -> results/dram/refine_compare_AB.json
    .venv/bin/python scripts/dram_05_compare_ab.py --refine <scratch>/refine_test.json --out <scratch>/ab.json
Note: refine.json stores params rounded to 4 significant digits (3 sigma here may differ from refine.json key
tables by ~1-2 %; verdicts unchanged)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ocdvox import dram_geometry as G  # noqa: E402
from ocdvox import dram_recipe as R  # noqa: E402

spec = importlib.util.spec_from_file_location("dram_ev03", os.path.join(ROOT, "scripts", "dram_03_evaluate.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
LAB = {"classic": ("classic_to_13", "classic9"), "ml": ("ml_to_13", "ml_start"), "mlprior": ("ml_prior_13", None)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/dram/")
    ap.add_argument("--refine", default=None, help="default <results>/refine.json")
    ap.add_argument("--out", default=None, help="default <results>/refine_compare_AB.json")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    res = json.load(open(a.refine or os.path.join(a.results, "refine.json")))
    summ = json.load(open(os.path.join(a.results, "summary.json")))
    db = res.get("db") or summ.get("db", "data/dram/db.npz")
    idx, P, _, _, _ = ev.load_measurement(db, summ.get("split", "test"), summ.get("max_test", 0), res["seed"])
    n = idx.size
    rows = np.array(res["rows"], int)
    gv = R._gv()

    truth = ev.Store(n)
    for i in rows:
        truth.put_frac(i, gv.voxelize(P[i]), params=P[i])
    stores, remain = {}, {}
    for ini, f in res["fits"].items():
        fit_lab, start_lab = LAB[ini]
        sf, ss = ev.Store(n), ev.Store(n)
        ratio = []
        for r in f["per_sample"]:
            i = r["row"]
            ft = gv.voxelize(P[i])
            pf, ps = np.array(r["params"], float), np.array(r["start"], float)
            sf.put_frac(i, gv.voxelize(pf), ft, params=pf)
            ss.put_frac(i, gv.voxelize(ps), ft, params=ps)
            es = np.abs(ps - P[i])
            ratio.append(np.where(es > 0.02 * R.RANGE, np.abs(pf - P[i]) / np.maximum(es, 1e-12), np.nan))
        stores[fit_lab] = sf
        if start_lab:
            stores[start_lab] = ss
        ratio = np.array(ratio)
        remain[fit_lab] = {nm: (float(np.nanmedian(ratio[:, j])) if np.isfinite(ratio[:, j]).any() else None)
                           for j, nm in enumerate(G.PARAM_NAMES)}
    ref = "classic_to_13" if "classic_to_13" in stores else list(stores)[0]
    bs = ev.paired_bootstrap(stores, truth, rows, B=a.n_boot, seed=a.seed, ref=ref)
    bs["start_error_remaining_median"] = remain
    bs["start_error_remaining_note"] = ("median over rows of |p_fit - p_true| / |p_start - p_true| (rows with start error "
                                        "> 2 % of range); ~1 = the LM did not move the parameter towards the truth "
                                        "(weakly observed direction: the start decides), ~0 = recovered")
    order = [m for m in ("classic9", "classic_to_13", "ml_start", "ml_to_13", "ml_prior_13") if m in stores]
    print(f"n={len(rows)}  max_nfev={res['recipe']['max_nfev']}  prior={res['recipe']['prior']}")
    print("chi2 median:", {k: round(v["chi2_median"], 3) for k, v in res["fits"].items()},
          "init:", {k: round(v["chi2_init_median"], 3) for k, v in res["fits"].items()},
          "frac<2:", {k: round(v["frac_chi2_lt_2"], 3) for k, v in res["fits"].items()},
          "truth:", round(res["truth_chi2_median"], 3))
    other = "ml_to_13" if "ml_to_13" in stores and ref != "ml_to_13" else None
    print(f"\n{'metric':10s} {'grp':3s} {'L0':>5s} " + " ".join(f"{m:>14s}" for m in order)
          + ("   B-A diff [95%CI]  P(B<A)" if other else ""))
    for k, v in bs["metrics"].items():
        if "methods" not in v:
            continue
        cells = " ".join(f"{v['methods'][m]['three_sigma']:6.2f}[{v['methods'][m]['ci95'][1]:5.2f}]" for m in order)
        lim = v["limit_L0"]
        line = f"{k:10s} {v['group']:3s} {lim if lim is not None else float('nan'):5.2f} {cells}"
        if other:
            vr = v["vs_ref"][other]
            line += f"   {vr['diff']:+5.2f} [{vr['ci95'][0]:+5.2f},{vr['ci95'][1]:+5.2f}]  {vr['p_better']:.2f}"
        print(line)
    print("\npass count L0 (bootstrap):", json.dumps(ev.rnd(bs["_pass_count_L0"]), ensure_ascii=False))
    print("start error remaining (median):", json.dumps(ev.rnd(remain, 2), ensure_ascii=False))
    out = a.out or os.path.join(a.results, "refine_compare_AB.json")
    ev.dump(bs, out)
    print("->", out)


if __name__ == "__main__":
    main()
