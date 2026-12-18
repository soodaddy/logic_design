"""Build the outbound H_fin review packet data (hfin_review_data.json) for an independent reviewer.

Every number is read from results/dram/hfin/*.json (no hand-typed values).  stdlib only.
    python3 co-verify/outbound/build_hfin_packet.py
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "results/dram/hfin"
OUT = Path(__file__).resolve().parent / "hfin_review_data.json"


def load(p):
    return json.loads(Path(p).read_text())


def r(x, n=4):
    if isinstance(x, float):
        return None if not math.isfinite(x) else round(x, n)
    if isinstance(x, list):
        return [r(v, n) for v in x]
    if isinstance(x, dict):
        return {k: r(v, n) for k, v in x.items()}
    return x


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def v1_rows():
    solve = load(H / "solve.json")
    final = {(q["id"], q["method"]): q for q in solve["final_after_polish"]["rows"]}
    fc = load(H / "final_cases.json")["entries"]
    rows = []
    for f in sorted((H / "cases").glob("*.json")):
        c = load(f)
        row = dict(id=c["id"], kind=c["kind"], aoi_meas=c["aoi_meas"], seed=c["seed"], note=c.get("note"),
                   truth_hfin=c["truth"]["hfin"], truth_params=c["truth"]["params"], methods={})
        for m, e in c["methods"].items():
            out = dict(hfin=e["hfin"], err=e["err"])
            if "profile_rmse" in e:
                out["cd_rmse_aa"] = e["profile_rmse"]["cd_aa"]
                out["cd_rmse_sti"] = e["profile_rmse"]["cd_sti"]
            ce = e.get("cert")
            if ce:
                first = dict(certified=ce["certified"], chi2_red=ce["chi2_red"], gate=ce["gate"],
                             ci997=ce["ci997"], reasons=ce["reasons"])
                out.update(first_pass=first, certified=ce["certified"], chi2_red=ce["chi2_red"],
                           gate=ce["gate"], ci997=ce["ci997"], reasons=ce["reasons"],
                           covered997=e.get("covered997"), interval_valid=ce.get("interval_valid"),
                           crb3=ce.get("crb3"), checks=ce.get("checks"))
            key = f"{c['id']}/{m}"
            if (c["id"], m) in final:
                fq = final[(c["id"], m)]
                out.update(hfin=fq["hfin"], err=fq["err"], certified=fq["certified"], ci997=fq["ci997"],
                           covered997=fq["covered997"], reasons=fq["reasons"], source=fq["source"],
                           reported=fq.get("hfin_reported") is not None)
            if key in fc:
                ca = fc[key]["cert_after"]
                out.update(chi2_red=ca["chi2_red"], gate=ca["gate"], checks=ca.get("checks"),
                           cd_rmse_aa=fc[key]["profile_rmse"]["cd_aa"],
                           cd_rmse_sti=fc[key]["profile_rmse"]["cd_sti"], polished=True)
            row["methods"][m] = out
        rows.append(row)
    return rows, solve


def aoi_rows():
    out = []
    for name in ("aoi.json", "aoi2.json"):
        d = load(H / name)
        for q in d["runs"]["rows"]:
            row = dict(source=name, id=q["id"], base_case=q.get("base"), aoi_meas=q.get("aoi_meas"),
                       aoi_offset=q.get("aoi_offset"), truth_hfin=q["truth"], methods={})
            for m in ("M2a", "M3", "M4", "M5"):
                if m in q and q[m]:
                    e = q[m]
                    row["methods"][m] = {k: e.get(k) for k in (
                        "hfin", "err", "certified", "certified_wrong", "first_pass_certified", "ci997",
                        "covered997", "chi2_red", "gate", "interval_valid", "reasons", "aoi_hat", "aoi_hat_phi90",
                        "aoi_err", "aoi_post_sd", "crb3", "post3", "polished", "nsim") if k in e}
            out.append(row)
    return out


def main():
    rows, solve = v1_rows()
    a1, a2 = load(H / "aoi.json"), load(H / "aoi2.json")
    ext = a1["linear"]["configs"]["ext"]
    base = a1["linear"]["configs"]["base"]
    seeds = {}
    for f in sorted((H / "aoi_cases").glob("*.json")):
        c = load(f)
        seeds[c["id"]] = c.get("seed")
    sdf = load(H / "sdf_checks.json")
    data = dict(
        metadata=dict(
            title="BCAT H_fin from OCD spectra - certified recipe: independent review packet",
            date="2026-12-19",
            status="in-model simulation study (measurement and regression share the same RCWA path)",
            structure="DRAM BCAT 6F2 cell after WL trench etch (no metal); cell PX 40 x PY 32 nm; NZ 50 x 32 x 32 voxels; "
                      "materials air/Si/SiO2/Si3N4; 13 geometry params; H_fin = D_sti - D_act",
            rcwa="own RCWA, nv2 factorization, harmonics (2,2), mirror symmetry; ~1.6-2.4 s per sample",
            channels=dict(base="Rxx_0, Ryy_0 (normal incidence) + N/C/S at 65 deg, phi=0 (5 x 49 wl, 250-850 nm)",
                          ext="base + N/C/S at 65 deg, phi=90 (8 x 49)"),
            noise="spectra.add_noise instrument model; phi=90 N/C/S independent draw, same model",
            settings_v1=solve["settings"],
        ),
        method_ids=dict(
            M0="ML only (spectrum -> voxel, level-set H_fin)",
            M1="classic 9-parameter trapezoid OCD (library + LM)",
            M2="certified, base config, 13 params, AOI fixed",
            M3="certified, ext config, 13 params, AOI fixed (v1)",
            M2a="certified, base, 13 + 1 AOI nuisance",
            M4="certified, ext, 13 + 1 AOI nuisance, prior N(65, 0.05 deg) (v2)",
            M5="certified, ext, 13 + 2 AOI nuisances (phi0, phi90) (v2.1, recommended)",
            M2c_M3c="S2 only: classic 9-param model inside the certified pipeline (base / ext)",
        ),
        certificate=dict(
            criteria=["1 chi2_red <= 99% quantile of chi2(dof)/dof, dof = N - n_free (N 245 base / 392 ext); if failed the interval is INVALID",
                      "2 profile likelihood of h_fin: unimodal, delta-chi2 interval (local grid + wide 15-45 nm scan)",
                      "3 posterior/prior variance ratio < 0.1 (documented as non-binding for h_fin)",
                      "4 >= 2 starts (ML projection, classic) converge and agree",
                      "5 (v2+) |AOI_hat - 65 deg| <= 0.15 deg, else refuse (recalibrate)"],
            stage5="one polish retry of refused pipelines, then re-certify (added after first pass; reported first-pass and final)",
        ),
        cases_v1=rows,
        summary_v1=dict(first_pass=solve["summary"], final=solve["final_after_polish"]["summary"],
                        paired_bootstrap=solve["final_after_polish"]["bootstrap_in_model"]),
        cases_aoi=aoi_rows(),
        summary_aoi=dict(v2=a1["runs"]["table"], v21=a2["runs"]["table"],
                         linear_prediction=a2.get("linear_prediction"),
                         linear_prediction_B5B6=a2.get("linear_prediction_B5B6")),
        noise_seeds_aoi_cases=seeds,
        linear_aoi_analysis=dict(
            point=a1["linear"]["point"], prior_sigma=a1["linear"]["aoi_prior_sigma"], aoi_spec=a1["linear"]["aoi_spec"],
            ext=dict(N=ext["N"], crb3_h=ext["crb3_h"], aoi_data_sd=ext["aoi_data_sd"], corr_h_aoi=ext["corr_h_aoi"],
                     fraction_signature_absorbed_when_fixed=ext["fraction_absorbed_fixed"],
                     p_cert_wrong_vs_eps={k: dict(fixed=v["fixed"]["p_cert_wrong"], free=v["free"]["p_cert_wrong"],
                                                  fixed_bias=v["fixed"]["bias_h"], fixed_p_pass_gate=v["fixed"]["p_pass_gate"])
                                          for k, v in ext["table"].items()},
                     free_by_prior=ext["free_by_prior"], avg_over_tool_sigma=ext["avg_over_tool_sigma"],
                     split_aoi={k: {kk: vv for kk, vv in v.items() if kk != "table"} for k, v in ext["split_aoi"].items()}),
            base=dict(N=base["N"], crb3_h=base.get("crb3_h")),
        ),
        sdf_voxel_checks={k: sdf[k] for k in ("ns", "sdf", "extraction", "continuity", "spectra", "noise") if k in sdf},
        provenance={str(p.relative_to(ROOT)): sha(p) for p in
                    [H / "solve.json", H / "final_cases.json", H / "polish.json", H / "aoi.json", H / "aoi2.json",
                     H / "sdf_checks.json", ROOT / "ocdvox/hfin_recipe.py", ROOT / "ocdvox/dram_sdf.py",
                     ROOT / "reports/hfin_metrology.md", ROOT / "reports/verification_hfin.md"]},
    )
    OUT.write_text(json.dumps(r(data), ensure_ascii=False, indent=1))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
