"""MET calc 3 - statistics of the dossier's numbers, reference-metrology verifiability, OOD interlock, APC loop.

Sections (all closed-form or small Monte Carlo, seed 0; < 5 s)
  R2    R^2 vs chi2: our closure.json evidence + algebra (R^2 says nothing about fit quality at 1e-3 level)
  CHI   chi2_red = 1.62 p-value vs number of spectral points
  DEMO  worked example: n = 1 errors vs CRLB, antisymmetry, constant CRLB vs our crb_configs, n needed
  PROJ  track A/B projection ratios vs spec, exit gate 3sigma_CRLB <= 0.7 TMU
  REF   reference (>= 20-cell 3D STEM) uncertainty: cell sampling, interface definition, lamella projection,
        W_Si definition height / crest rounding, TMU = sqrt(D_M^2 - U_RMS^2) estimability
  OOD   union false-alarm rate, per-lot hold rate, Bonferroni power loss, gate-2 threshold in nm,
        STEM-audit power / minimum detectable bias, detection delay, EWMA bias transfer
  LINK  3-step shared-z link variance and registration
Run: .venv/bin/python co-verify/calc/metrology_stats_ood.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import metrology_common as M  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "metrology_stats_ood_out.json")
RD = json.load(open(os.path.join(M.ROOT, "co-verify/review_data.json")))


def r2_chi2():
    cl = json.load(open(os.path.join(M.ROOT, "results/dram/closure.json")))
    ev = {k: dict(chi2_median=v["chi2_median"], gof_r2_median=v.get("gof_r2_median"))
          for k, v in cl["methods"].items()}
    ev["truth_reference_chi2_median"] = cl["truth_reference"]["chi2_median"]
    # algebra: R^2 = 1 - chi2_red * N sigma^2 / SS_tot ; with signal dynamic range D = std(M)/sigma:
    # 1 - R^2 = chi2_red / D^2  (weighted R^2, per-point)
    D_implied = float(np.sqrt(1.62 / (1 - 0.9987)))
    table = []
    for D in (10, 20, 35.3, 50, 100, 300):
        table.append(dict(signal_std_over_noise=D, chi2_red_at_R2_0p9987=(1 - 0.9987) * D ** 2,
                          R2_at_chi2_1=1 - 1 / D ** 2, R2_at_chi2_39=1 - 39 / D ** 2))
    return dict(our_closure=ev, implied_signal_std_over_noise_for_demo=D_implied, table=table,
                note="chi2 here = mean whitened residual^2; R^2 is dominated by spectral dynamic range, so any chi2 "
                     "between 1 and ~1e2 maps to R^2 > 0.99 for D >= 100")


def chi_pvalues():
    rows = []
    for N, lab in ((30, "30 pts"), (100, "100 pts"), (245, "our 5ch x 49"), (1000, "1k"),
                   (8 * 15 * 200, "4az x 2AOI x 15 MM elements x 200 wl")):
        dof = N - 6
        x = 1.62 * dof
        rows.append(dict(points=N, label=lab, dof=dof, p_value=float(stats.chi2.sf(x, dof)),
                         z_equiv=float(stats.norm.isf(max(stats.chi2.sf(x, dof), 1e-300)))))
    # excess variance: 0.62 sigma^2 unexplained -> unmodelled signal RMS = sqrt(0.62) = 0.79 sigma per point
    return dict(chi2_red=1.62, rows=rows, unexplained_rms_over_noise=float(np.sqrt(0.62)))


def demo():
    p = RD["worked_example_cases_1a"]["demo_6d_map_inversion_sample_seed42"]["parameters"]
    out = {}
    z2 = 0.0
    for q in p:
        s = q["crlb_3sigma_nm"] / 3
        z = q["error_nm"] / s
        out[q["param"]] = dict(error_over_sigma=z, p_abs_err_le_observed=float(2 * stats.norm.cdf(abs(z)) - 1),
                               crlb3_over_0p7spec=q["crlb_3sigma_nm"] / (0.7 * q["spec_1a_nm"]),
                               passes_exit_gate=q["crlb_3sigma_nm"] <= 0.7 * q["spec_1a_nm"])
        if q["param"] != "D_sti":
            z2 += z ** 2
    out["chi2_5_independent"] = dict(value=z2, p_value=float(stats.chi2.sf(z2, 5)))
    # D_sti = D_act + H_fin consistency -> implied corr(H_fin, D_act)
    s = {q["param"]: q["crlb_3sigma_nm"] for q in p}
    r_hd = (s["D_sti"] ** 2 - s["H_fin"] ** 2 - s["D_act"] ** 2) / (2 * s["H_fin"] * s["D_act"])
    out["D_sti_is_derived"] = dict(err_sum=-0.13 + 0.06, err_reported=-0.06, implied_corr_Hfin_Dact=r_hd)
    # n needed
    def n_upper_ok(ratio, conf=0.95):
        for n in range(3, 100000):
            if np.sqrt((n - 1) / stats.chi2.ppf(1 - conf, n - 1)) <= ratio:
                return n
        return None
    need = {}
    for q in p:
        sig = q["crlb_3sigma_nm"] / 3
        gate = 0.7 * q["spec_1a_nm"] / 3
        need[q["param"]] = dict(n_for_95pct_upper_bound_below_0p7spec=(n_upper_ok(gate / sig) if gate > sig else "impossible (CRLB already > gate)"),
                                n_for_bias_halfwidth_0p05nm=int(np.ceil((1.96 * sig / 0.05) ** 2)))
    need["n_for_sigma_rel_halfwidth_10pct"] = int(np.ceil(0.5 * (1.96 / 0.10) ** 2))
    need["n_for_sigma_rel_halfwidth_20pct"] = int(np.ceil(0.5 * (1.96 / 0.20) ** 2))
    # paired comparison (MSE difference, delta method): detect RMSE ratio 1.2 at 80 % power, alpha 0.05
    pc = []
    for rho in (0.0, 0.5, 0.8, 0.9):
        s1, s2 = 1.2, 1.0
        var_d = 2 * s1 ** 4 + 2 * s2 ** 4 - 4 * rho ** 2 * s1 ** 2 * s2 ** 2
        mu = s1 ** 2 - s2 ** 2
        n = int(np.ceil(((1.96 + 0.84) * np.sqrt(var_d) / mu) ** 2))
        pc.append(dict(error_corr_between_methods=rho, n_paired_for_rmse_ratio_1p2=n))
    need["paired_rmse_ratio_1p2"] = pc
    out["n_needed"] = need
    # antisymmetry
    cases = RD["worked_example_cases_1a"]["cases"]
    a, c = cases[0], cases[2]
    out["antisymmetry"] = {k: dict(minus9=a[k], plus9=c[k], sum=a[k] + c[k])
                           for k in ("delta_M13_vs_27nm", "tcad_delta_Vth_mV", "tcad_delta_Ion_pct", "row_hammer_pge_mV",
                                     "fringe_shift_nm", "etcher_sti_r2r_correction_sec")}
    out["antisymmetry"]["gidl_log_multiplier"] = dict(minus9=float(np.log(a["gidl_multiplier"])),
                                                      plus9=float(np.log(c["gidl_multiplier"])))
    # Ion proportional to W_eff = 2H + W (first-order) is itself linear -> symmetric is not a red flag by itself
    W = 10.8
    out["antisymmetry"]["Ion_Weff_linear_reference_pct"] = dict(minus9=100 * ((2 * 18 + W) / (2 * 27 + W) - 1),
                                                                plus9=100 * ((2 * 36 + W) / (2 * 27 + W) - 1))
    cc = json.load(open(os.path.join(M.ROOT, "results/dram/crb_configs.json")))
    ours = [(s["params"]["h_fin"], s["configs"]["base"]["crb3"]["h_fin"]) for s in cc["structures"]]
    out["crlb_vs_hfin"] = dict(claimed=[(c["hFin_nm"], c["est_3sigma_crlb_hFin_nm"]) for c in cases],
                               ours_dram_bcat=ours,
                               ours_max_over_min=max(v for _, v in ours) / min(v for _, v in ours))
    return out


def projections():
    specs = {n["node"].split(" ")[0]: n["tmu_target_nm"] for n in RD["generation_scaling_6f2_bcat"]["nodes"]
             if "tmu_target_nm" in n}
    nodes = {n["node"].split(" ")[0]: n for n in RD["generation_scaling_6f2_bcat"]["nodes"]}
    tp = RD["track_performance_projections"]
    rows = []
    for tr, key in (("A", "track_A_pure_optical_mmse_sr"), ("B", "track_B_with_resonant_sxr_12p4nm")):
        for nd in ("1a", "1b", "1c"):
            v = tp[key][nd]
            sp = specs[nd]
            pitch = nodes[nd]["wl_pitch_nm"]
            rows.append(dict(track=tr, node=nd, wSi=v["wSi_tmu_nm"], hFin=v["hFin_tmu_nm"], corr=v["corr_r"],
                             wSi_over_spec=v["wSi_tmu_nm"] / sp["wSi"], hFin_over_spec=v["hFin_tmu_nm"] / sp["hFin"],
                             hFin_over_wSi=v["hFin_tmu_nm"] / v["wSi_tmu_nm"], spec_ratio_h_over_w=sp["hFin"] / sp["wSi"],
                             wSi_tmu_over_wSi=v["wSi_tmu_nm"] / nodes[nd]["si_saddle_fin_width_wSi_nm"],
                             pitch_over_12p4=pitch / 12.4,
                             n_prop_orders_normal_incidence_12p4=int(2 * np.floor(pitch / 12.4) + 1),
                             room_for_non_crlb_terms_if_crlb_0p7spec=float(np.sqrt(1 - 0.49))))
    return dict(rows=rows,
                note="TMU^2 >= precision^2 + TTTM^2 + residual-accuracy^2; if 3sigma_CRLB = 0.7 spec, all non-CRLB terms "
                     "must fit in sqrt(1-0.49) = 0.71 spec (quadrature)")


def reference():
    out = {}
    # cell-to-cell sampling of a 20-cell mean vs ~1e6 cells in a 30 um OCD spot
    cells_in_spot = (30e3) ** 2 / (6 * 11.0 ** 2)
    samp = []
    for sc in (0.3, 0.5, 0.75, 1.0):
        for n in (20, 100):
            samp.append(dict(sigma_cell=sc, n_cells=n, sem_1sigma=sc / np.sqrt(n), sem_3sigma=3 * sc / np.sqrt(n)))
    out["cell_sampling"] = dict(cells_in_30um_spot_1c=cells_in_spot, rows=samp,
                                n_cells_for_3sigma_0p05nm={sc: int(np.ceil((3 * sc / 0.05) ** 2)) for sc in (0.3, 0.5, 1.0)})
    # interface definition / atomic plane quantisation
    d100 = 0.5431 / 4
    out["interface_definition"] = dict(si_100_plane_spacing_nm=d100,
                                       one_plane_per_edge_width_offset_nm=2 * d100,
                                       suboxide_transition_0p5_1nm_half_per_edge_width_offset_nm=[0.5, 1.0],
                                       quantisation_sigma_per_edge_nm=d100 / np.sqrt(12))
    # lamella projection of a fin inclined to the lamella normal
    lam = []
    for beta in (63.4, 26.6):          # angle between active axis and the cut (WL) direction
        b = np.radians(beta)
        for t in (10, 15, 20, 30):
            lam.append(dict(active_vs_cut_deg=beta, lamella_nm=t, projected_edge_smear_nm=t / np.tan(b),
                            apparent_width_factor=1 / np.sin(b), apparent_width_1c_nm=7.5 / np.sin(b)))
    out["lamella_projection"] = lam
    out["width_definition_perpendicular_vs_along_WL_1c_nm"] = dict(perp=7.5, along_WL_63p4=7.5 / np.sin(np.radians(63.4)),
                                                                     along_WL_26p6=7.5 / np.sin(np.radians(26.6)))
    # W_Si definition height: taper and crest rounding
    taper = []
    for swa in (86, 87, 88, 89):
        for dz in (1, 2, 5):
            taper.append(dict(swa_deg=swa, dz_nm=dz, dW_nm=2 * dz / np.tan(np.radians(swa))))
    R = 3.7
    crest = [dict(depth_below_crest_nm=y, width_nm=2 * np.sqrt(R ** 2 - (R - y) ** 2) if y < R else 2 * R)
             for y in (0.5, 1, 2, 3, 3.7)]
    out["definition_height"] = dict(taper=taper, crest_R3p7_1c=crest)
    # TMU estimability: TMU^2 = D_M^2 - U_RMS^2 ; var(D_M^2) ~ 2/(n-2) D_M^4
    est = []
    for tmu3 in (0.15,):
        for urms3 in (0.15, 0.3, 0.6):
            t, u = tmu3 / 3, urms3 / 3
            for n in (10, 30, 100, 300):
                dm2 = t ** 2 + u ** 2
                se = np.sqrt(2 / (n - 2)) * dm2
                # n to bound TMU^2 within +-50 % (1.96 se <= 0.5 t^2)
                est.append(dict(tmu_3sigma=tmu3, u_rms_3sigma=urms3, n_sites=n,
                                tmu2_rel_halfwidth95=1.96 * se / t ** 2))
            est.append(dict(tmu_3sigma=tmu3, u_rms_3sigma=urms3,
                            n_sites_for_tmu2_halfwidth_50pct=int(np.ceil(2 * (1.96 * (t ** 2 + u ** 2) / (0.5 * t ** 2)) ** 2 + 2))))
    out["tmu_estimability"] = est
    return out


def ood():
    out = {}
    a = 0.01
    out["union_far"] = dict(independent=1 - (1 - a) ** 4, fully_correlated=a, bonferroni_per_gate=a / 4)
    # per-lot hold probability (gate decisions per site)
    lot = []
    for sites in (9, 27, 45):
        lot.append(dict(sites_per_lot=sites, p_hold_1gate_1pct=1 - (1 - a) ** sites,
                        p_hold_4gates_indep=1 - (1 - a) ** (4 * sites)))
    out["per_lot_hold"] = lot
    # detection power for a mean shift of delta sigma, two-sided
    pw = []
    for d in (2, 3, 4, 5):
        z1, z4 = stats.norm.isf(a / 2), stats.norm.isf(a / 8)
        pw.append(dict(shift_sigma=d, power_alpha_1pct=float(stats.norm.sf(z1 - d) + stats.norm.cdf(-z1 - d)),
                       power_alpha_0p25pct=float(stats.norm.sf(z4 - d) + stats.norm.cdf(-z4 - d))))
    out["power_vs_bonferroni"] = pw
    # gate 2: MAP vs FF discrepancy threshold (3 sigma of the difference)
    out["gate2_threshold_nm"] = {f"sigma_ff_{s}": 3 * np.sqrt(s ** 2 + 0.15 ** 2) for s in (0.8, 1.5, 2.5)}
    # STEM audit power for a 0.15 nm OCD bias
    rows = []
    for sref in (0.2, 0.3, 0.4):
        for scell in (0.0, 0.5, 1.0):
            for ssys in (0.0, 0.1):
                n = 20
                se = np.sqrt(0.05 ** 2 + (sref ** 2 + scell ** 2) / n + ssys ** 2)
                z = stats.norm.isf(0.025)
                power = float(stats.norm.sf(z - 0.15 / se) + stats.norm.cdf(-z - 0.15 / se))
                mdb80 = (z + stats.norm.isf(0.2)) * se
                # cells for 80 % power (if achievable)
                need = None
                base = 0.05 ** 2 + ssys ** 2
                tgt = (0.15 / (z + stats.norm.isf(0.2))) ** 2
                if tgt > base:
                    need = int(np.ceil((sref ** 2 + scell ** 2) / (tgt - base)))
                rows.append(dict(sigma_ref_cell=sref, sigma_cell_to_cell=scell, sigma_ref_systematic=ssys,
                                 se_nm=se, power_0p15nm=power, mdb80_nm=mdb80,
                                 cells_for_80pct=need if need is not None else "impossible (systematic floor)",
                                 expected_audits_to_detect=1 / max(power, 1e-9)))
    out["stem_audit"] = rows
    # EWMA APC: measurement bias b -> process moves by -b; fraction transferred after k lots
    ew = []
    for lam in (0.2, 0.3, 0.5):
        ew.append(dict(ewma_lambda=lam, frac_after_5=1 - (1 - lam) ** 5, frac_after_10=1 - (1 - lam) ** 10,
                       lots_to_90pct=float(np.ceil(np.log(0.1) / np.log(1 - lam)))))
    out["ewma_transfer"] = ew
    # lots exposed before the audit catches the bias: weekly audit, 3-5 d STEM turnaround, lots/week/chamber 40-80
    exp = []
    for row in rows:
        if row["sigma_ref_systematic"] != 0.0:
            continue
        p = row["power_0p15nm"]
        weeks = 0.5 + 0.6 + (1 / max(p, 1e-9) - 1)        # mean phase + turnaround + missed audits
        exp.append(dict(sigma_ref_cell=row["sigma_ref_cell"], sigma_cell=row["sigma_cell_to_cell"], power=p,
                        expected_weeks_to_detect=weeks, lots_exposed_40_80_per_week=[40 * weeks, 80 * weeks]))
    out["exposure"] = exp
    # exit-gate verifiability: 'silent poisoning = 0 events' over a >= 50-lot shadow run (rule of three),
    # 'OOD detection >= 95 %' with zero misses at 95 % confidence
    out["exit_gate_verifiability"] = dict(
        zero_events_in_50_lots_upper95_rate=1 - 0.05 ** (1 / 50),
        zero_events_in_200_lots_upper95_rate=1 - 0.05 ** (1 / 200),
        injected_excursions_needed_for_detect95_zero_miss=int(np.ceil(np.log(0.05) / np.log(0.95))),
        injected_needed_if_1_miss=int(next(n for n in range(2, 1000) if stats.binom.cdf(1, n, 0.05) <= 0.05)))
    # device impact of a silent 0.5 nm W_Si offset (dossier sensitivity -15..-35 mV/nm)
    out["vth_impact_mV_for_silent_bias"] = {f"{b}nm": [15 * b, 35 * b] for b in (0.15, 0.3, 0.5)}
    return out


def link():
    out = []
    s2 = 0.73 / 3          # data-only W_Si sigma from the prior toy (demo, equal allocation)
    s1 = 0.10              # upstream measurement of the same quantity
    for sl in (0.0, 0.1, 0.2, 0.3, 0.5):
        true_sd = 1 / np.sqrt(1 / s2 ** 2 + 1 / (s1 ** 2 + sl ** 2))
        reported_sd = 1 / np.sqrt(1 / s2 ** 2 + 1 / s1 ** 2)     # model assumes shared z (sl = 0)
        w_up = (1 / s1 ** 2) / (1 / s2 ** 2 + 1 / s1 ** 2)
        # actual error sd when the shared-z estimator is used and the true link has sd sl
        actual_sd = np.sqrt(w_up ** 2 * (s1 ** 2 + sl ** 2) + (1 - w_up) ** 2 * s2 ** 2)
        out.append(dict(link_sd=sl, optimal_3sigma=3 * true_sd, shared_z_reported_3sigma=3 * reported_sd,
                        shared_z_actual_3sigma=3 * actual_sd, under_report_factor=actual_sd / reported_sd,
                        bias_per_0p3nm_link_mean_error=w_up * 0.3))
    reg = []
    for g in (0.001, 0.01, 0.05):
        reg.append(dict(gradient_nm_per_um=g, misreg_um=5, bias_nm=g * 5))
    return dict(shared_z=out, registration=reg)


def main():
    out = dict(R2=r2_chi2(), CHI=chi_pvalues(), DEMO=demo(), PROJ=projections(), REF=reference(), OOD=ood(), LINK=link())
    M.dump(OUT, out)
    print(json.dumps(out, indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else str(o))[:200])


if __name__ == "__main__":
    main()
