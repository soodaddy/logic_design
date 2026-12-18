"""H_fin recipe, stage 5 'polish and re-certify' (SPEC v3.2 D4, owner: OCD metrology expert).

Since recipe v2 stage 5 is part of ocdvox.hfin_recipe.pipeline() (same rule: hfin_recipe.polish_eligible, LM
max_nfev POLISH_NFEV = 3 from every start's end point, certify once more; the stage-4 certificate is kept as
`first_pass`).  This script applies the identical stage to the stored hfin_01 run, whose case generator called
the stage-4 functions directly - it is how the reported "first pass M3 5/10 -> final 10/10" was produced.

The certificate of scripts/hfin_01_solve.py refuses a value when the multi-start LM end points disagree (criterion 4)
or the chi2 gate fails.  With the time budget of hfin_01 (base LM max_nfev 6, ext LM max_nfev 2) a refusal can be
caused simply by an unfinished LM.  The recipe's prescribed reaction is NOT to report anyway but to continue the
regression from every start's end point and certify again.  This script does that for the refused full13
pipelines whose chi2_red is not grossly inconsistent (chi2_red <= --max-chi2-factor x gate: a clear model /
measurement inconsistency such as S1 ext or S2 is left refused - more iterations cannot fix a wrong model).

Same measurement (re-simulated with hfin_01's seed rule, identical numbers), same certificate code.
    .venv/bin/python scripts/hfin_02_polish.py --workers 8 [--nfev 3]
Output: results/dram/hfin/polish.json (+ appended lines in solve.log)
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
from ocdvox.hfin_recipe import H, Task  # noqa: E402

_spec = importlib.util.spec_from_file_location("hfin01", os.path.join(ROOT, "scripts", "hfin_01_solve.py"))
S1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S1)
log = S1.log


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dir", default="results/dram/hfin")
    ap.add_argument("--nfev", type=int, default=3, help="LM max_nfev of the polish fits")
    ap.add_argument("--max-chi2-factor", type=float, default=1.5)
    ap.add_argument("--only", default="", help="comma list of case ids")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    S1.LOGF[0] = os.path.join(a.dir, "solve.log")
    solve = json.load(open(os.path.join(a.dir, "solve.json")))
    st = solve["settings"]
    args = argparse.Namespace(**{k: st[k] for k in ("db", "n_t", "s1_daoi", "seed")}, cases="")
    cases = {c["id"]: c for c in S1.build_cases(args)}
    todo = []
    for rec in solve["cases"]:
        if a.only and rec["id"] not in a.only.split(","):
            continue
        for mname, cfg in (("M2", "base"), ("M3", "ext")):
            m = rec["methods"].get(mname)
            if not m or m["cert"]["certified"]:
                continue
            ce = m["cert"]
            if not HR.polish_eligible(ce, a.max_chi2_factor):
                log(f"polish skip {rec['id']}/{mname}: chi2_red {ce['chi2_red']:.2f} > {a.max_chi2_factor} x gate")
                continue
            todo.append((rec["id"], mname, cfg))
    log(f"polish: {len(todo)} pipelines: " + ", ".join(f"{i}/{m}" for i, m, _ in todo))
    if not todo:
        return
    import multiprocessing as mp
    pool = mp.get_context("spawn").Pool(a.workers, initializer=HR.worker_init)
    ids = sorted({i for i, _, _ in todo})
    Js = pool.map(HR.run_task, [Task("jones", dict(p=cases[i]["params"], aoi=cases[i]["aoi"], config="ext")) for i in ids])
    meas = {i: HR.measure(cases[i]["params"], [args.seed, cases[i]["seed"]], aoi=cases[i]["aoi"], jones=J)["meas"]
            for i, J in zip(ids, Js)}
    out = {}

    def gen(cid, mname, cfg):
        case_file = json.load(open(os.path.join(a.dir, "cases", f"{cid}.json")))
        pl = case_file["pipelines"][f"full13/{cfg}"]
        starts = {f["name"]: np.asarray(f["params"], np.float64) for f in pl["fits"]}
        kind = case_file["kind"]
        prof = pl["cert"]["profile_kind"]
        prof = None if prof == "linear" else prof
        o = dict(max_nfev=a.nfev, profile=prof, profile_nfev=1, wide=("gn" if prof else None), gn_steps=2)
        res = yield from HR.pipeline(meas[cid], cfg, "full13", starts, o, log=log, tag=f"polish {cid}/{cfg}")
        return dict(id=cid, method=mname, config=cfg, kind=kind, res=res,
                    truth=float(cases[cid]["params"][H]), before=pl["cert"])

    t0 = time.time()
    done = HR.run_pipelines({f"{i}/{m}": gen(i, m, c) for i, m, c in todo}, pool, log=log)
    pool.close()
    pool.join()
    for k, v in done.items():
        r, ce = v["res"], v["res"]["cert"]
        cov = ce["ci997"][0] <= v["truth"] <= ce["ci997"][1]
        out[k] = dict(id=v["id"], method=v["method"], config=v["config"], kind=v["kind"], truth=v["truth"],
                      before={kk: v["before"].get(kk) for kk in ("certified", "reasons", "hfin", "ci997", "chi2_red")},
                      after={kk: ce.get(kk) for kk in ("certified", "reasons", "notes", "hfin", "ci68", "ci997", "interval",
                                                       "crb3", "sigma68", "ratio", "chi2", "chi2_red", "gate",
                                                       "start_spread", "recentred", "profile_kind", "checks")},
                      err_after=ce["hfin"] - v["truth"], covered997_after=bool(cov),
                      hfin_sdf_after=(S1.sdf_hfin(R._gv().voxelize(ce["params"])) or {}).get("h_fin"),
                      params_after=np.asarray(ce["params"]),
                      fits=[dict(name=f["name"], hfin=f["hfin"], chi2=f["chi2"], obj=f["obj"], nsim=f["nsim"])
                            for f in r["fits"]], timing=r["timing"])
        log(f"polish {k}: {'CERT' if ce['certified'] else 'no-cert'} h {ce['hfin']:.3f} (truth {v['truth']:.3f}, "
            f"err {ce['hfin'] - v['truth']:+.3f}) ci997 [{ce['ci997'][0]:.3f}, {ce['ci997'][1]:.3f}] "
            + ("; ".join(ce["reasons"]) if ce["reasons"] else ""))
    S1.dump(dict(description="polish (continue LM from each start's end point, max_nfev "
                             f"{a.nfev}) + re-certify for refused full13 pipelines", settings=vars(a),
                 results=out, wall_s=time.time() - t0), os.path.join(a.dir, "polish.json"))
    log(f"polish done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
