"""ML red-team evidence extraction (co-verify, ocd-ml-expert).

Collects the project's own ablation numbers that bear on dossier Q4 (8-12D SDF-Voxel vs parametric OCD),
C2 (direct-inverse DL), Step 4 (surrogate) and Step 6 (OOD).  Read-only: it only reads results/*.json and
writes co-verify/calc/ml_evidence.out.json.

Run: .venv/bin/python co-verify/calc/ml_evidence.py
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "co-verify", "calc", "ml_evidence.out.json")


def J(p):
    with open(os.path.join(ROOT, p)) as f:
        return json.load(f)


def r(x, n=3):
    return None if x is None else round(float(x), n)


ev = {}

# ---------------- contact hole (README, SPEC v1.5) ----------------
a13 = J("results/ablation_classic13.json")["methods"]["hybrid"]
bml = J("results/ablation_ml_rangeprior.json")["methods"]["hybrid"]
hyb = J("results/hybrid.json")
cl = J("results/closure.json")["methods"]
ev["contact_hole"] = {
    "n_rows": 24,
    "D_eq_rmse_zpos_nm": {
        "classic_trapezoid7": 2.04,  # README table (classic_vs_ml subset)
        "A_classic_to_13param_LM_noML": r(a13["D_eq"]["rmse_zpos"]),
        "B_ML_start_rangeprior": r(bml["D_eq"]["rmse_zpos"]),
        "hybrid_ML_start_ML_prior": r(hyb["methods"]["hybrid"]["D_eq"]["rmse_zpos"]),
        "voxel_ML_alone_same24": 1.98,
    },
    "paired_diffs_README": {
        "classic_to_A": "-1.14 nm, 95% CI [-1.67, -0.63]",
        "A_to_B_ML_start": "-0.17 nm, 95% CI [-0.49, +0.17] (n.s.)",
        "B_to_hybrid_ML_prior": "+0.09 nm, 95% CI [+0.03, +0.15] (ML prior hurts)",
    },
    "share_of_gain_from_shape_model": None,
    "closure_chi2_median": {"ml_refined_latent": r(cl["ml_refined"]["chi2_median"], 2),
                            "ml_refined_gof_R2": r(cl["ml_refined"]["gof_r2_median"], 4),
                            "after_RCWA_LM": 0.97, "truth": 0.98},
}
tot = 2.04 - ev["contact_hole"]["D_eq_rmse_zpos_nm"]["B_ML_start_rangeprior"]
ev["contact_hole"]["share_of_gain_from_shape_model"] = r((2.04 - a13["D_eq"]["rmse_zpos"]) / tot, 3)

# ---------------- GAA (SPEC G7, algorithm_selection) ----------------
sel = J("results/algorithm_selection.json")["structures"]["gaa"]
alg = sel["algorithms"]
gref = J("results/gaa/refine.json")
ev["gaa"] = {
    "L0_pass_of_31": {k: alg[k]["n_pass_L0"] for k in ("classic", "ml", "A", "B")},
    "median_norm_3sigma_L0": {k: r(alg[k].get("median_norm_3sigma_L0")) for k in ("classic", "ml", "A", "B")},
    "chi2_median": {"A_classic_to_15": r(gref["fits"]["classic"]["chi2_median"], 3),
                    "B_ml_to_15": r(gref["fits"]["ml"]["chi2_median"], 3),
                    "truth": gref["truth_chi2_median"],
                    "start_classic": r(gref["fits"]["classic"]["chi2_init_median"], 3),
                    "start_ml_projection": r(gref["fits"]["ml"]["chi2_init_median"], 3)},
    "ml_alone_gof_gated_out_chi2": sel["choice"]["gof_gated_out"],
    "B_minus_A_top2": sel["choice"]["top2_test"],
    "Lg_gap_mean_B_minus_A": sel["ab_per_metric"]["Lg_gap_mean"]["ml_to_15"],
    "interpretation_SPEC_G7": "both A and B reach chi2~1 yet metrics differ -> weakly observed directions keep the start value; "
                              "B's extra gain = generator-distribution prior (optimistic upper bound)",
    "rcwa_lm_cpu_s_per_fit_mean": gref["timing"]["rcwa_lm_cpu_s_mean"],
}
tl = J("results/gaa/train_log.json")["calibration"]
ev["gaa"]["sigma_F_over_sigma_noise"] = r(tl["sig_F_mean"] / tl["sig_noise_mean"], 2)

# ---------------- DRAM (SPEC D, results/dram) ----------------
summ = J("results/dram/summary.json")["test_set"]
cvm = J("results/dram/classic_vs_ml.json")["methods"]
clo = J("results/dram/closure.json")
sens = J("results/dram/sensitivity.json")
tlog = J("results/dram/train_log.json")
keys = ("h_fin", "d_si", "d_sti", "w_fin", "cd_sad", "t_hm", "t_pad")
ev["dram"] = {
    "ml_alone_test400_3sigma": {k: r(summ["ml"]["key"][k]["three_sigma"]) for k in keys if k in summ["ml"]["key"]},
    "L0_limits": {k: summ["ml"]["key"][k]["limit_L0"] for k in keys if k in summ["ml"]["key"]},
    "subset24_3sigma": {m: {k: r(cvm[m]["metrics"][k]["three_sigma"]) for k in keys}
                        for m in ("classic", "ml", "ml_refined", "ml_params")},
    "crb_3sigma_13param_nominal": dict(zip(sens["full13"]["param_names"], sens["full13"]["crb_3sigma"])),
    "closure_chi2_median": {m: r(clo["methods"][m]["chi2_median"], 2) for m in ("ml", "ml_refined", "ml_params", "classic")},
    "closure_gof_R2_ml": clo["methods"]["ml"]["gof_r2_median"],
    "truth_chi2_median": clo["truth_reference"]["chi2_median"],
    "sigma_F_over_sigma_noise": r(tlog["calibration"]["sig_F_mean"] / tlog["calibration"]["sig_noise_mean"], 2),
    "ood_edge_vs_core_3sigma": {k: {"edge": r(tlog["ood"]["edge"]["metrics"][k]["s3"]),
                                    "core": r(tlog["ood"]["core"]["metrics"][k]["s3"]),
                                    "ratio": r(tlog["ood"]["edge"]["metrics"][k]["s3"] / tlog["ood"]["core"]["metrics"][k]["s3"])}
                                for k in ("h_fin", "d_sti", "d_si", "w_fin", "t_hm")},
    "n_train": tlog["n_train"], "train_time_s": r(tlog["t_total_s"], 0),
    "classic9_model_error_bias_rms": {k: v["bias_rms"] for k, v in sens["classic9"]["model_error"]["metrics"].items()
                                      if k in ("h_fin", "d_si", "d_sti", "t_hm", "cd_sad")},
    "regression_status": "results/dram/refine.json not produced (1/72 fits finished: classic #31 chi2 8.93 -> 1.03, 6239 s)",
}
ev["dram"]["h_fin_ml_over_crb"] = r(summ["ml"]["key"]["h_fin"]["three_sigma"] / sens["full13"]["crb_3sigma"][9], 2)
ev["contact_hole"]["sigma_F_over_sigma_noise_README"] = 3.0

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump(ev, f, indent=1, ensure_ascii=False)
print(json.dumps(ev, indent=1, ensure_ascii=False))
