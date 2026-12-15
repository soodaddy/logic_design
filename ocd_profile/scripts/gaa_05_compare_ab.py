"""A (classic -> 15) vs B (ML -> 15) paired comparison from results/gaa/refine.json.
Rebuilds metric stores from saved params and runs paired bootstrap with ref = classic_to_15.

    .venv/bin/python scripts/gaa_05_compare_ab.py   -> results/gaa/refine_compare_AB.json
Note (verification G2E3p): refine.json stores params rounded to 4 significant digits, so 3 sigma here differs from
refine.json key tables by <= 1.9 %; pass/fail verdicts are unchanged."""
import importlib.util
import json
import os
import sys

import numpy as np

ROOT = "/Users/soodaddy/claude-lesson/ocd_profile"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from ocdvox import gaa_geometry as G  # noqa: E402
from ocdvox import gaa_recipe as R  # noqa: E402

spec = importlib.util.spec_from_file_location("ev", os.path.join(ROOT, "scripts", "gaa_03_evaluate.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

res = json.load(open("results/gaa/refine.json"))
summ = json.load(open("results/gaa/summary.json"))
d = np.load("data/gaa/db.npz")
split = d["split"]
sp = summ.get("split", "test")
idx = np.arange(len(split)) if sp == "all" else np.flatnonzero(split == {"test": 2, "val": 1}[sp])
if summ.get("n_eval") and summ["n_eval"] < idx.size:
    idx = idx[:summ["n_eval"]]
P = d["params"].astype(np.float64)[idx]
n = idx.size
rows = np.array(res["rows"], int)
gv = R._gv()

truth = ev.Store(n)
for i in rows:
    truth.put_frac(i, gv.voxelize(P[i]), params=P[i])
stores = {}
for ini, f in res["fits"].items():
    sf, ss = ev.Store(n), ev.Store(n)
    for r in f["per_sample"]:
        i = r["row"]
        ft = gv.voxelize(P[i])
        sf.put_frac(i, gv.voxelize(np.array(r["params"])), ft, params=np.array(r["params"]))
        ss.put_frac(i, gv.voxelize(np.array(r["start"])), ft, params=np.array(r["start"]))
    stores[f"{ini}_to_15"] = sf
    stores["classic11" if ini == "classic" else "ml_start"] = ss

bs = ev.paired_bootstrap(stores, truth, rows, B=4000, seed=1, ref="classic_to_15")
order = ["classic11", "classic_to_15", "ml_start", "ml_to_15"]
print(f"n={len(rows)}  max_nfev={res['recipe']['max_nfev']}  prior={res['recipe']['prior']}")
print("chi2 median:", {k: round(v["chi2_median"], 3) for k, v in res["fits"].items()},
      "init:", {k: round(v["chi2_init_median"], 3) for k, v in res["fits"].items()},
      "frac<2:", {k: round(v["frac_chi2_lt_2"], 3) for k, v in res["fits"].items()},
      "truth:", round(res["truth_chi2_median"], 3))
print(f"\n{'metric':12s} {'grp':3s} {'L0':>5s} " + " ".join(f"{m:>14s}" for m in order)
      + "   B-A diff [95%CI]  P(B<A)")
for k, v in bs["metrics"].items():
    if "methods" not in v:
        continue
    cells = " ".join(f"{v['methods'][m]['three_sigma']:6.2f}[{v['methods'][m]['ci95'][1]:5.2f}]" for m in order)
    vr = v["vs_ref"]["ml_to_15"]
    lim = v["limit_L0"]
    print(f"{k:12s} {v['group']:3s} {lim if lim is not None else float('nan'):5.2f} {cells}   "
          f"{vr['diff']:+5.2f} [{vr['ci95'][0]:+5.2f},{vr['ci95'][1]:+5.2f}]  {vr['p_better']:.2f}")
print("\npass counts:", json.dumps(res["pass_counts"], ensure_ascii=False))
ev.dump(bs, "results/gaa/refine_compare_AB.json")
