"""Manager glue (v3.2 D4): bring the per-case display data in line with the post-polish recipe output.

cases/*.json hold the stage-4 (pre-polish) M2/M3 solutions; polish.json holds params_after for the 9 refused
pipelines that were re-run.  This script recomputes, for those 9 entries only, what the H_fin page shows from
the final parameters: CD(z) profiles + RMSE, SDF cross-sections, level-set H_fin and the fitted spectra
(noise-free simulate(p_final, config)).  Output: results/dram/hfin/final_cases.json  {"<id>/<M>": {...}}.
No recipe logic is changed; the numbers here are display/consistency data.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ocdvox import hfin_recipe as HR  # noqa: E402
import hfin_01_solve as S  # noqa: E402

D = ROOT / "results/dram/hfin"


def main():
    pol = json.loads((D / "polish.json").read_text())["results"]
    out = {}
    t0 = time.time()
    for key, r in pol.items():
        cid, meth = key.split("/")
        case = json.loads((D / "cases" / f"{cid}.json").read_text())
        pt = np.asarray(case["truth"]["params"], np.float64)
        p = np.asarray(r["params_after"], np.float64)
        cfg = "ext" if meth == "M3" else "base"
        prof_t, pp = HR.profiles(pt), HR.profiles(p)
        e = S.method_entry(p)
        sim = HR.simulate(p, aoi=HR.ANGLE, config=cfg)
        out[key] = dict(
            params=p, config=cfg, hfin=float(p[9]), err=float(p[9] - pt[9]), hfin_sdf=e["hfin_sdf"],
            sdf_check=e["sdf_check"], hfin_voxel=e["hfin_voxel"],
            cert_after=r["after"], certified=bool(r["after"]["certified"]),
            covered997=bool(r["after"]["ci997"][0] <= pt[9] <= r["after"]["ci997"][1]),
            profile_rmse=HR.profile_rmse(prof_t, pp),
            cd_profile=dict(cd_aa=pp["cd_aa"], cd_sti=pp["cd_sti"], cd_aa_vox=pp["cd_aa_vox"],
                            cd_sti_vox=pp["cd_sti_vox"]),
            xsec=S.xsec_params(p), fit_sim=sim,
            note="post-polish (scripts/hfin_02_polish.py) solution; profile-likelihood curve in cases/*.json "
                 "is the pre-polish one (polish re-certified with a local LM profile, curve not stored)")
        print(f"{key}: err {out[key]['err']:+.3f} cert {out[key]['certified']} "
              f"rmse aa {out[key]['profile_rmse']['cd_aa']:.3f} sti {out[key]['profile_rmse']['cd_sti']:.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    S.dump(dict(description=__doc__.strip().splitlines()[0], entries=out, wall_s=time.time() - t0),
           D / "final_cases.json")


if __name__ == "__main__":
    main()
