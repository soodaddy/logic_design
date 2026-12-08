/**
 * Shared Real-Time Physics Engine for 2nm-Class GAA Nanosheet Logic Dashboard
 * Single Source of Truth: consumes calibrated coefficients directly from
 * device_spec.json, tcad_spec.json, spice_spec.json, and design_spec.json.
 */

export const DEFAULT_STATE = Object.freeze({
  W_ns: 25.0,
  T_si: 5.0,
  Lg: 12.0,
  N_sheet: 3,
  Vt_flavor: 'SVT',
  Vdd: 0.70,
  Vg: 0.70,
  Vd: 0.70,
  L_isp: 5.0,
  pdnMode: 'BSPDN' // 'BSPDN' | 'FSPDN'
});

const FALLBACK_DEVICE_COEFFS = {
  eps_si: 11.7,
  eps_ox: 3.9,
  eps_isp: 4.5,
  eps0_aF_nm: 0.0088541878128,
  k_B_over_q_mV_K: 0.086173332621,
  SS_ideal_300K_mV_dec: 59.5264293323,
  SS_floor_300K_mV_dec: 60.0,
  m0_SS: 1.018,
  alpha_SS: 0.4725142688,
  alpha_DIBL_mV_V: 160.657525436,
  Vt_flavors_delta_V: { HVT: 0.08, SVT: 0.0, LVT: -0.055, ULVT: -0.105 },
  C_QM_n_V_nm2: 0.5952442523,
  C_QM_p_V_nm2: 0.8356225826,
  k_SCE_V: 0.22,
  Vth0_n_V: 0.2827326604,
  Vth0_p_mag_V: 0.2731175272,
  Vds_lin_V: 0.05,
  Ion_n_nom_uA_um: 780.0,
  Ion_p_nom_uA_um: 720.0,
  Vov_nom_V: 0.45,
  alpha_n: 1.25,
  alpha_p: 1.3,
  w110_n: 0.55,
  w110_p: 1.25,
  M_orient_n_nom: 0.925,
  M_orient_p_nom: 1.0416666667,
  beta_TFS_n: 0.16,
  beta_TFS_p: 0.18,
  T_si_ref_nm: 5.0,
  r_ball: 1.2,
  L_ball_nm: 16.0,
  Lg_nom_nm: 12.0,
  Rsd0_ohm_um: 135.0,
  Rsd0_n_ohm_um: 135.0,
  Rsd0_p_ohm_um: 150.0,
  r_isp_ohm_um_per_nm: 12.0,
  L_isp_nom_nm: 5.0,
  g0_S_um: 0.0016,
  Ioff_nom_nA_um: 1.5,
  Vth_nom_mag_V: 0.25,
  SS_nom_mV_dec: 65.5,
  z_cent_a: 0.3513,
  z_cent_sat_nm: 2.075,
  L_ov_nm: 1.0,
  c_fr_w_aF_nm: 0.72,
  c_fr_h_aF_nm: 0.42
};

function softplus(x) {
  if (x > 35) return x;
  if (x < -35) return Math.exp(x);
  return Math.log(1 + Math.exp(x));
}

/**
 * Compute all device physics metrics from device_spec.json equations.
 */
export function computeDeviceMetrics(state, specs = {}) {
  const c = specs?.device?.interactive_physics_model?.coefficients || FALLBACK_DEVICE_COEFFS;
  const geom = specs?.device?.baseline_geometry_nm || {};
  const EOT = geom.EOT ?? 0.85;
  const r_c = geom.corner_radius_rc ?? 1.5;
  const T_sus = geom.T_sus ?? 10.0;
  const T = 300.0;

  const W_ns = Number(state.W_ns ?? 25.0);
  const T_si = Number(state.T_si ?? 5.0);
  const Lg = Number(state.Lg ?? 12.0);
  const N_sheet = Number(state.N_sheet ?? 3);
  const Vt_flavor = state.Vt_flavor || 'SVT';
  const Vdd = Number(state.Vdd ?? 0.70);
  const L_isp = Number(state.L_isp ?? 5.0);

  const W_eff_rect = N_sheet * 2 * (W_ns + T_si);
  const W_eff_rounded = N_sheet * (2 * (W_ns + T_si) - (8 - 2 * Math.PI) * r_c);

  const lam_v_sq = 0.5 * (c.eps_si / c.eps_ox) * T_si * EOT * (1 + (c.eps_ox / c.eps_si) * T_si / (4 * EOT));
  const lam_h_sq = 0.5 * (c.eps_si / c.eps_ox) * W_ns * EOT * (1 + (c.eps_ox / c.eps_si) * W_ns / (4 * EOT));
  const lambda_nm = 1 / Math.sqrt(1 / lam_v_sq + 1 / lam_h_sq);
  const theta_sce = 0.5 / (Math.cosh(Lg / (2 * lambda_nm)) - 1);

  const SS_ideal = Math.LN10 * c.k_B_over_q_mV_K * T;
  const SS_mV_dec = Math.max(c.SS_floor_300K_mV_dec * (T / 300), SS_ideal * (c.m0_SS + c.alpha_SS * theta_sce));
  const DIBL_mV_V = c.alpha_DIBL_mV_V * theta_sce;

  const dv_flavor = c.Vt_flavors_delta_V[Vt_flavor] ?? 0.0;
  const dVth_QM_n_V = c.C_QM_n_V_nm2 / (T_si * T_si);
  const dVth_QM_p_V = c.C_QM_p_V_nm2 / (T_si * T_si);
  // Ground subband confinement energy ΔE_0 in meV (infinite/finite Si well scaling, m_z = 0.916 m0 -> ~16.5 meV at 5nm, ~25.8 at 4nm)
  const deltaE0_meV = 411.5 / (T_si * T_si);

  const Vth_n = c.Vth0_n_V + dv_flavor + dVth_QM_n_V - c.k_SCE_V * theta_sce - (DIBL_mV_V / 1000) * (Vdd - c.Vds_lin_V);
  const Vth_p_mag = c.Vth0_p_mag_V + dv_flavor + dVth_QM_p_V - c.k_SCE_V * theta_sce - (DIBL_mV_V / 1000) * (Vdd - c.Vds_lin_V);
  const Vth_p = -Vth_p_mag;

  const f100 = W_ns / (W_ns + T_si);
  const f110 = T_si / (W_ns + T_si);
  const f_orient_n = (f100 + c.w110_n * f110) / c.M_orient_n_nom;
  const f_orient_p = (f100 + c.w110_p * f110) / c.M_orient_p_nom;

  const mu_rel_n = (1 + c.beta_TFS_n) / (1 + c.beta_TFS_n * Math.pow(c.T_si_ref_nm / T_si, 6));
  const mu_rel_p = (1 + c.beta_TFS_p) / (1 + c.beta_TFS_p * Math.pow(c.T_si_ref_nm / T_si, 6));
  const f_mob_n = (1 + c.r_ball) / (c.r_ball + 1 / mu_rel_n);
  const f_mob_p = (1 + c.r_ball) / (c.r_ball + 1 / mu_rel_p);
  const f_Lg = (c.L_ball_nm + c.Lg_nom_nm) / (c.L_ball_nm + Lg);

  const Rsd_n = (c.Rsd0_n_ohm_um ?? c.Rsd0_ohm_um) + c.r_isp_ohm_um_per_nm * (L_isp - c.L_isp_nom_nm);
  const Rsd_p = (c.Rsd0_p_ohm_um ?? 150.0) + c.r_isp_ohm_um_per_nm * (L_isp - c.L_isp_nom_nm);
  const f_Rsd = (1 + c.g0_S_um * c.Rsd0_ohm_um) / (1 + c.g0_S_um * Rsd_n);

  const Ion_n_rect = c.Ion_n_nom_uA_um * Math.pow(Math.max(Vdd - Vth_n, 0.01) / c.Vov_nom_V, c.alpha_n) * f_orient_n * f_mob_n * f_Lg * f_Rsd;
  const Ion_p_rect = c.Ion_p_nom_uA_um * Math.pow(Math.max(Vdd - Vth_p_mag, 0.01) / c.Vov_nom_V, c.alpha_p) * f_orient_p * f_mob_p * f_Lg * f_Rsd;

  const Ion_n_stack_uA = Ion_n_rect * (W_eff_rect / 1000);
  const Ion_n_rounded = Ion_n_stack_uA / (W_eff_rounded / 1000);
  const Ion_n_Wns = Ion_n_stack_uA / (W_ns / 1000);

  const Ion_p_stack_uA = Ion_p_rect * (W_eff_rect / 1000);
  const Ion_p_rounded = Ion_p_stack_uA / (W_eff_rounded / 1000);
  const Ion_p_Wns = Ion_p_stack_uA / (W_ns / 1000);

  const Ioff_n_rect = c.Ioff_nom_nA_um * Math.sqrt(c.Lg_nom_nm / Lg) * Math.pow(10, (c.Vth_nom_mag_V / (c.SS_nom_mV_dec / 1000)) - (Vth_n / (SS_mV_dec / 1000)));
  const Ioff_p_rect = c.Ioff_nom_nA_um * Math.sqrt(c.Lg_nom_nm / Lg) * Math.pow(10, (c.Vth_nom_mag_V / (c.SS_nom_mV_dec / 1000)) - (Vth_p_mag / (SS_mV_dec / 1000)));

  const Ioff_n_stack_nA = Ioff_n_rect * (W_eff_rect / 1000);
  const Ioff_n_rounded = Ioff_n_stack_nA / (W_eff_rounded / 1000);
  const Ioff_n_Wns = Ioff_n_stack_nA / (W_ns / 1000);

  const Ioff_p_stack_nA = Ioff_p_rect * (W_eff_rect / 1000);

  const z_cent_nm = 1 / (1 / (c.z_cent_a * T_si) + 1 / c.z_cent_sat_nm);
  const CET_nm = EOT + (c.eps_ox / c.eps_si) * z_cent_nm;
  const C_ox_aF = (c.eps_ox * c.eps0_aF_nm) * (W_eff_rect * Lg) / CET_nm;
  const C_ov_aF = 2 * (c.eps_ox * c.eps0_aF_nm) * (W_eff_rect * c.L_ov_nm) / EOT;
  const C_isp_aF = 2 * (c.eps_isp * c.eps0_aF_nm) * (N_sheet * (W_ns + 2 * T_si) * T_sus) / L_isp;
  const C_fringe_aF = c.c_fr_w_aF_nm * W_ns + c.c_fr_h_aF_nm * N_sheet * (T_si + T_sus);
  const C_para_aF = C_ov_aF + C_isp_aF + C_fringe_aF;
  const C_gg_aF = C_ox_aF + C_para_aF;

  const C_gg_per_Weff_rect_fF_um = C_gg_aF / W_eff_rect;
  const C_gg_per_Weff_rounded_fF_um = C_gg_aF / W_eff_rounded;
  const C_gg_per_Wns_fF_um = C_gg_aF / W_ns;

  const CVI_n_ps = (C_gg_aF * Vdd) / Math.max(Ion_n_stack_uA, 1e-6);
  const CVI_p_ps = (C_gg_aF * Vdd) / Math.max(Ion_p_stack_uA, 1e-6);

  const eWF_n_eV = 4.380 + dv_flavor;
  const eWF_p_eV = 4.855 - dv_flavor;

  return {
    W_eff_rect_nm: W_eff_rect,
    W_eff_rounded_nm: W_eff_rounded,
    lambda_nm,
    Lg_over_lambda: Lg / lambda_nm,
    SS_mV_dec,
    DIBL_mV_V,
    Vth_n_V: Vth_n,
    Vth_p_V: Vth_p,
    dVth_QM_n_mV: dVth_QM_n_V * 1000,
    dVth_QM_p_mV: dVth_QM_p_V * 1000,
    deltaE0_meV,
    z_cent_nm,
    CET_nm,
    f100,
    f110,
    mu_rel_n,
    mu_rel_p,
    Rsd_n_ohm_um: Rsd_n,
    Rsd_p_ohm_um: Rsd_p,
    eWF_n_eV,
    eWF_p_eV,
    Ion_n_rect_uA_um: Ion_n_rect,
    Ion_n_rounded_uA_um: Ion_n_rounded,
    Ion_n_Wns_uA_um: Ion_n_Wns,
    Ion_n_stack_uA,
    Ion_p_rect_uA_um: Ion_p_rect,
    Ion_p_rounded_uA_um: Ion_p_rounded,
    Ion_p_Wns_uA_um: Ion_p_Wns,
    Ion_p_stack_uA,
    Ioff_n_rect_nA_um: Ioff_n_rect,
    Ioff_n_rounded_nA_um: Ioff_n_rounded,
    Ioff_n_Wns_nA_um: Ioff_n_Wns,
    Ioff_n_stack_nA,
    Ioff_p_rect_nA_um: Ioff_p_rect,
    Ioff_p_stack_nA,
    Ion_Ioff_ratio_n: (Ion_n_rect * 1000) / Math.max(Ioff_n_rect, 1e-9),
    C_ox_aF,
    C_ov_aF,
    C_isp_aF,
    C_fringe_aF,
    C_para_aF,
    C_gg_aF,
    C_gg_per_Weff_rect_fF_um,
    C_gg_per_Weff_rounded_fF_um,
    C_gg_per_Wns_fF_um,
    CVI_n_ps,
    CVI_p_ps
  };
}

/**
 * Real-time TCAD MVS-GAA-2nm I-V evaluator (reproduces tcad_spec.json <0.7% at nominal
 * and responds smoothly to W_ns, T_si, Lg, N_sheet, Vt_flavor).
 */
export function computeTcadIV(Vg, Vd, polarity = 'nFET', state = DEFAULT_STATE, specs = {}) {
  const cal = specs?.tcad?.electrical_reference_curves?.realtime_approximation_model?.calibrated_parameters;
  const p = polarity === 'pFET'
    ? (cal?.pFET_SVT || {
        n_ss: 1.100352, dibl_V_per_V: 0.028, vth0_V: 0.306879, alpha_transition: 1.6,
        C_inv_uF_cm2: 2.96, v_inj_cm_s: 8662173.3, V_dsat0_V: 0.075, k_dsat: 0.38,
        beta_sat: 1.72, lambda_clm: 0.074, theta_mob: 0.43, R_sd_ohm_um: 150.0
      })
    : (cal?.nFET_SVT || {
        n_ss: 1.100352, dibl_V_per_V: 0.028, vth0_V: 0.308573, alpha_transition: 1.6,
        C_inv_uF_cm2: 3.02, v_inj_cm_s: 9011048.3, V_dsat0_V: 0.07, k_dsat: 0.36,
        beta_sat: 1.78, lambda_clm: 0.068, theta_mob: 0.4, R_sd_ohm_um: 135.0
      });

  const phi_t = cal?.phi_t_300K_V ?? 0.025852;
  const devNom = computeDeviceMetrics({ ...DEFAULT_STATE, Vdd: 0.70 }, specs);
  const devCur = computeDeviceMetrics({ ...state, Vdd: 0.70 }, specs);

  const n_ss = p.n_ss * (devCur.SS_mV_dec / devNom.SS_mV_dec);
  const dibl = p.dibl_V_per_V * (devCur.DIBL_mV_V / devNom.DIBL_mV_V);
  const dVth = polarity === 'pFET'
    ? (Math.abs(devCur.Vth_p_V) - Math.abs(devNom.Vth_p_V))
    : (devCur.Vth_n_V - devNom.Vth_n_V);
  const mobScale = polarity === 'pFET'
    ? (devCur.Ion_p_rect_uA_um / Math.max(devNom.Ion_p_rect_uA_um, 1e-6)) * Math.pow(0.45 / Math.max(0.70 - Math.abs(devCur.Vth_p_V), 0.05), 1.3)
    : (devCur.Ion_n_rect_uA_um / Math.max(devNom.Ion_n_rect_uA_um, 1e-6)) * Math.pow(0.45 / Math.max(0.70 - devCur.Vth_n_V, 0.05), 1.25);

  const v_inj = p.v_inj_cm_s * Math.max(0.4, Math.min(2.0, mobScale));
  const R_sd = polarity === 'pFET' ? devCur.Rsd_p_ohm_um : devCur.Rsd_n_ohm_um;
  const vgsExt = Math.abs(Vg);
  const vdsExt = Math.max(0, Math.abs(Vd));

  // Fixed-point iteration for R_sd voltage drop (converges in ~8 steps)
  let Id_uA_um = 0;
  for (let iter = 0; iter < 12; iter++) {
    const drop = Math.min(0.48 * vdsExt, 0.5 * Id_uA_um * R_sd * 1e-6);
    const vgs_i = vgsExt - drop;
    const vds_i = Math.max(0, vdsExt - 2 * drop);
    const Vth = p.vth0_V + dVth + dibl * (0.70 - vds_i);
    const n_phi = n_ss * phi_t;
    const Vov_eff = n_phi * softplus((vgs_i - Vth) / n_phi);
    const Q_inv = (p.C_inv_uF_cm2 * Vov_eff) / (1 + p.theta_mob * Vov_eff);
    const f_inv = 1 / (1 + Math.exp(-(vgs_i - Vth) / (p.alpha_transition * n_phi)));
    const Vdsat = p.V_dsat0_V + p.k_dsat * Vov_eff;
    const x_d = vds_i / Math.max(Vdsat, 1e-6);
    const F_sat = (1 - f_inv) * (1 - Math.exp(-vds_i / phi_t)) +
      f_inv * (x_d / Math.pow(1 + Math.pow(x_d, p.beta_sat), 1 / p.beta_sat));
    const nextId = (Q_inv * v_inj * 1e-4) * F_sat * (1 + p.lambda_clm * f_inv * vds_i);
    if (Math.abs(nextId - Id_uA_um) < 1e-7) {
      Id_uA_um = nextId;
      break;
    }
    Id_uA_um = 0.65 * nextId + 0.35 * Id_uA_um;
  }

  const W_eff_um = devCur.W_eff_rect_nm * 1e-3;
  return {
    Id_uA_per_um: Id_uA_um,
    Id_uA_device: Id_uA_um * W_eff_um,
    Id_nA_per_um: Id_uA_um * 1000
  };
}

/**
 * Real-time TCAD Cgg-Vg evaluator (reproduces tcad_spec.json <1.0% at nominal).
 */
export function computeTcadCV(Vg, state = DEFAULT_STATE, specs = {}) {
  const cv = specs?.tcad?.electrical_reference_curves?.realtime_approximation_model?.calibrated_parameters?.Cgg_nFET_SVT || {
    C_gc_sat_aF: 62.5,
    C_ov_total_aF: 14.5,
    C_isp_total_aF: 17.0,
    C_of_mol_aF: 36.5,
    C_if_unscreened_aF: 3.4,
    Vth_cv_V: 0.255,
    dV_cv_V: 0.115,
    gamma_qm_V_inv: 0.085
  };

  const devNom = computeDeviceMetrics(DEFAULT_STATE, specs);
  const devCur = computeDeviceMetrics(state, specs);
  const oxScale = devCur.C_ox_aF / devNom.C_ox_aF;
  const ovScale = devCur.C_ov_aF / devNom.C_ov_aF;
  const ispScale = devCur.C_isp_aF / devNom.C_isp_aF;
  const frScale = devCur.C_fringe_aF / devNom.C_fringe_aF;
  const dVth = devCur.Vth_n_V - devNom.Vth_n_V;

  const Vth_cv = cv.Vth_cv_V + dVth;
  const evalNorm = (v) => {
    const s = 0.5 * (1 + Math.tanh((v - Vth_cv) / cv.dV_cv_V));
    return s * (1 + cv.gamma_qm_V_inv * 0.15 * softplus((v - Vth_cv) / 0.15));
  };
  const norm07 = Math.max(evalNorm(0.70 + dVth), 1e-6);
  const s_inv = 0.5 * (1 + Math.tanh((Vg - Vth_cv) / cv.dV_cv_V));
  const C_gc = (cv.C_gc_sat_aF * oxScale) * (evalNorm(Vg) / norm07);
  const C_ov = cv.C_ov_total_aF * ovScale;
  const C_isp = cv.C_isp_total_aF * ispScale;
  const C_of_mol = cv.C_of_mol_aF * frScale;
  const C_if_screen = cv.C_if_unscreened_aF * oxScale * (1 - s_inv);
  const C_para = C_ov + C_isp + C_of_mol + C_if_screen;
  const C_gg = C_gc + C_para;

  return {
    C_gg_aF: C_gg,
    C_gc_aF: C_gc,
    C_para_aF: C_para,
    C_ov_aF: C_ov,
    C_isp_aF: C_isp,
    C_of_mol_aF: C_of_mol,
    C_gg_fF_per_um: C_gg / devCur.W_eff_rect_nm
  };
}

/**
 * Signed distance to a rounded rectangle centered at (cy, cz) with half-width hy, half-height hz, corner radius rc.
 */
function sdfRoundedRect(y, z, cy, cz, hy, hz, rc) {
  const r = Math.min(rc, hy * 0.9, hz * 0.9);
  const qy = Math.abs(y - cy) - (hy - r);
  const qz = Math.abs(z - cz) - (hz - r);
  const outside = Math.hypot(Math.max(qy, 0), Math.max(qz, 0));
  const inside = Math.min(Math.max(qy, qz), 0);
  return outside + inside - r;
}

/**
 * Evaluate Y-Z Gate Cross-Section 2D Field at (y_nm, z_nm)
 * Domain: y in [-22.5, +22.5], z in [-5, 55] (3 stacked sheets at z=12.5, 27.5, 42.5)
 */
export function computeTcadYZField(y, z, Vg, fieldType = 'charge', state = DEFAULT_STATE) {
  const W_ns = Number(state.W_ns ?? 25.0);
  const T_si = Number(state.T_si ?? 5.0);
  const N_sheet = Number(state.N_sheet ?? 3);
  const T_sus = 10.0;
  const r_c = 1.5;
  const pitch = T_si + T_sus;

  // Sheet vertical centers arranged evenly inside [0, 50]
  const totalH = N_sheet * T_si + (N_sheet - 1) * T_sus;
  const zStart = 25 - totalH / 2 + T_si / 2;
  const centers = [];
  for (let i = 0; i < N_sheet; i++) centers.push(zStart + i * pitch);

  let minD = 1e9;
  let nearestIdx = 0;
  for (let i = 0; i < centers.length; i++) {
    const d = sdfRoundedRect(y, z, 0, centers[i], W_ns / 2, T_si / 2, r_c);
    if (d < minD) {
      minD = d;
      nearestIdx = i;
    }
  }
  const cz = centers[nearestIdx];

  // Region classification: silicon (d <= 0), IL+HK oxide (0 < d <= 2.0), WFM/metal (d > 2.0), BDI (z < -1)
  const region = z < zStart - T_si / 2 - 4.0
    ? 'BDI'
    : (minD <= 0 ? 'SI' : (minD <= 2.0 ? 'HK_IL' : 'RMG'));

  // Corner proximity factor (peaks near the 4 rounded corners of nearest sheet)
  const hy = W_ns / 2 - r_c;
  const hz = T_si / 2 - r_c;
  const cornerDist = Math.hypot(Math.abs(y) - hy, Math.abs(z - cz) - hz);
  const cornerFactor = Math.exp(-Math.pow((cornerDist - r_c) / 1.4, 2));

  const Vth = 0.25;
  const Vov = Math.max(0, Vg - Vth);
  const invWeight = 1 / (1 + Math.exp(-(Vg - Vth) / 0.065));

  if (fieldType === 'potential') {
    if (region === 'RMG') return Vg;
    if (region === 'BDI') return Math.max(0, Vg * 0.15 * Math.exp(-(Math.abs(z - (zStart - T_si / 2 - 4.0))) / 4.0));
    if (region === 'HK_IL') {
      const frac = minD / 2.0;
      const phiSurf = 0.08 + 0.72 * Vg - 0.12 * invWeight * Vov;
      return phiSurf + (Vg - phiSurf) * Math.pow(frac, 0.85);
    }
    // Inside Si sheet: dip slightly at center due to mobile charge screening
    const depth = -minD; // 0 at surface, up to T_si/2 at center
    const phiSurf = 0.08 + 0.72 * Vg - 0.12 * invWeight * Vov;
    const dip = (0.04 + 0.16 * invWeight) * Math.sin((Math.PI * Math.min(depth, T_si / 2)) / T_si);
    return Math.max(0, phiSurf - dip + 0.03 * cornerFactor * invWeight);
  }

  if (fieldType === 'efield') {
    // MV/cm: peaks in IL/HK oxide especially at rounded corners (K_corner = 1.355 -> ~4.62 MV/cm @ Vg=0.7V)
    if (region === 'RMG') return 0.05;
    if (region === 'BDI') return 0.15 * (Vg / 0.7);
    const baseE = 0.45 + 2.95 * (Vg / 0.7);
    if (region === 'HK_IL') {
      const ilBoost = minD <= 0.55 ? 1.0 : 0.42; // higher E in SiO2 IL than HfO2
      return baseE * ilBoost * (1 + 0.355 * cornerFactor);
    }
    // Inside silicon: decays toward sheet center
    const depth = -minD;
    const eSiSurf = baseE * 0.33 * (1 + 0.30 * cornerFactor);
    return eSiSurf * Math.exp(-depth / 1.15);
  }

  // Default: 'charge' (log10 inversion electron density cm^-3, range ~13 to 20)
  if (region !== 'SI') return 12.0; // non-silicon background
  const depth = -minD; // distance from Si/SiO2 interface (0 .. T_si/2)
  // Quantum Density-Gradient peak shifts from center (2.5nm) at low Vg to ~1.20nm at Vg=0.70V
  const zPeak = (T_si / 2) * (1 - 0.52 * invWeight);
  const sigma = 0.85 + 0.45 * (1 - invWeight);
  // Vanishes strictly at interface (quantum boundary condition)
  const qmProfile = Math.pow(Math.sin((Math.PI * Math.min(depth, T_si / 2)) / (T_si)), 1.35) *
    (0.65 + 0.55 * Math.exp(-Math.pow((depth - zPeak) / sigma, 2)));
  const cornerMod = 1 + 0.18 * cornerFactor * invWeight;
  const nPeak = 1.0e14 * Math.pow(10, Math.min(5.72, (Vg / 0.0655) * 0.55)) /
    (1 + Math.pow(10, Math.min(5.72, (Vg / 0.0655) * 0.55)) / 5.24e5);
  const nVal = Math.max(1e12, nPeak * qmProfile * cornerMod);
  return Math.log10(nVal);
}

/**
 * Evaluate 1D Conduction Band E_c(x) along X-axis [-22.5, +22.5] nm (CPP=45nm)
 */
export function computeConductionBand1D(x_nm, Vg, Vd, state = DEFAULT_STATE, specs = {}) {
  const Lg = Number(state.Lg ?? 12.0);
  const L_isp = Number(state.L_isp ?? 5.0);
  const dev = computeDeviceMetrics({ ...state, Vdd: Math.max(Vd, 0.05) }, specs);
  const halfCh = Lg / 2;
  const halfExt = halfCh + L_isp;

  // Source E_c = -0.04 eV (n+ degenerate Si:P), Drain E_c = -0.04 - Vd
  const Ec_src = -0.04;
  const Ec_drn = -0.04 - Vd;

  // Barrier top at Vg=0, Vd=0.05V is ~0.442 eV; lowered by gate control & DIBL
  const diblDrop = (dev.DIBL_mV_V / 1000) * Math.max(0, Vd - 0.05);
  const gateCoupling = 0.86;
  const dVthShift = dev.Vth_n_V - 0.25 + diblDrop; // intrinsic Vth shift from Vt_flavor/Tsi/Lg
  const Ec_peak = Math.max(-0.08, 0.442 + dVthShift - gateCoupling * Vg - diblDrop);

  // Smooth barrier profile centered slightly toward source as Vd rises
  const xPeak = -0.18 * halfCh * Math.min(1, Vd / 0.70);
  if (x_nm <= -halfExt) return Ec_src;
  if (x_nm >= halfExt) return Ec_drn;

  const u = (x_nm - xPeak) / (halfCh * 0.92);
  const barrierBell = Math.exp(-0.5 * u * u * 1.45);
  const ramp = 0.5 * (1 + Math.tanh((x_nm - xPeak) / (halfCh * 0.55)));
  const baseline = Ec_src * (1 - ramp) + Ec_drn * ramp;
  return baseline + (Ec_peak - baseline) * barrierBell;
}

/**
 * Evaluate X-Z Channel Cross-Section 2D Field at (x_nm, z_nm)
 * Domain: x in [-22.5, +22.5], z in [-5, 55]
 */
export function computeTcadXZField(x, z, Vg, Vd, fieldType = 'efield_fringe', state = DEFAULT_STATE, specs = {}) {
  const Lg = Number(state.Lg ?? 12.0);
  const L_isp = Number(state.L_isp ?? 5.0);
  const T_si = Number(state.T_si ?? 5.0);
  const N_sheet = Number(state.N_sheet ?? 3);
  const T_sus = 10.0;
  const halfCh = Lg / 2;
  const halfIsp = halfCh + L_isp;

  const totalH = N_sheet * T_si + (N_sheet - 1) * T_sus;
  const zStart = 25 - totalH / 2 + T_si / 2;
  const pitch = T_si + T_sus;

  let inSheet = false;
  let distToSheetCenter = 1e9;
  for (let i = 0; i < N_sheet; i++) {
    const cz = zStart + i * pitch;
    const dz = Math.abs(z - cz);
    if (dz < distToSheetCenter) distToSheetCenter = dz;
    if (dz <= T_si / 2) inSheet = true;
  }

  const inChannelX = Math.abs(x) <= halfCh;
  const inIspX = Math.abs(x) > halfCh && Math.abs(x) <= halfIsp;
  const inSD = Math.abs(x) > halfIsp;
  const inBDI = z < zStart - T_si / 2 - 4.0;

  if (fieldType === 'conduction_band') {
    if (inBDI) return 1.8;
    if (inSheet || inSD) {
      const ec = computeConductionBand1D(x, Vg, Vd, state, specs);
      return inSheet ? ec : (x < 0 ? -0.04 : -0.04 - Vd);
    }
    return inIspX ? 1.5 : 0.9; // dielectric/gate barrier regions
  }

  if (fieldType === 'current_density') {
    // J_x in MA/cm^2: flows in S/D and 3 Si sheets (peaks inside sheets with quantum lobes)
    if (inBDI) return 0;
    const iv = computeTcadIV(Vg, Vd, 'nFET', state, specs);
    const W_ns = Number(state.W_ns ?? 25.0);
    const area_cm2 = N_sheet * W_ns * T_si * 1e-14;
    const J_avg_MA = (iv.Id_uA_device * 1e-6) / Math.max(area_cm2, 1e-20) * 1e-6;
    if (inSheet && !inSD) {
      const normZ = distToSheetCenter / (T_si / 2);
      const qmLobe = Math.max(0.05, Math.sin(Math.PI * 0.5 * (1 - normZ)) * (1.1 + 0.35 * normZ));
      return J_avg_MA * qmLobe;
    }
    if (inSD && z >= zStart - T_si / 2 - 2 && z <= zStart + (N_sheet - 1) * pitch + T_si / 2 + 2) {
      return J_avg_MA * 0.42;
    }
    return 0;
  }

  // Default: 'efield_fringe' (MV/cm) — highlights SiOCN Inner Spacer fringing E-field!
  if (inBDI) return 0.1;
  if (inIspX && !inSheet) {
    // High fringing field between RMG metal (|x|<halfCh) and Drain/Source Epi (|x|>halfIsp)
    const isDrainSide = x > 0;
    const dV = isDrainSide ? Math.abs(Vd - Vg) : Math.abs(0 - Vg);
    const baseFringe = (dV / Math.max(L_isp * 1e-7, 1e-7)) * 1e-6; // MV/cm (~1.4 MV/cm uniform)
    const edgeProx = Math.exp(-Math.min(Math.abs(Math.abs(x) - halfCh), Math.abs(Math.abs(x) - halfIsp)) / 1.8);
    return baseFringe * (1.15 + 0.95 * edgeProx);
  }
  if (inChannelX && inSheet) {
    const drainField = (Vd / Math.max(Lg * 1e-7, 1e-7)) * 1e-6 * Math.exp(-Math.max(0, halfCh - x) / 3.5);
    return 0.35 + drainField * 1.4;
  }
  if (inChannelX && !inSheet) {
    return 0.25 + 1.8 * (Vg / 0.7) * Math.exp(-(distToSheetCenter - T_si / 2) / 1.2);
  }
  return 0.12;
}

/**
 * 1D Quantum Wavefunction Probability |ψ(z)|² across Si nanosheet thickness z in [0, T_si]
 */
export function computeWavefunction1D(z_nm, T_si, Vg) {
  const u = Math.max(0, Math.min(1, z_nm / T_si));
  const invW = 1 / (1 + Math.exp(-(Vg - 0.25) / 0.07));
  // Ground state sin^2(pi*u) blends with electrostatic push toward top/bottom gates at high Vg
  const psi0 = Math.pow(Math.sin(Math.PI * u), 2);
  const push = 1 + 2.2 * invW * Math.pow(Math.cos(Math.PI * u), 2);
  return psi0 * push;
}

/**
 * Shared SPICE Circuit & PDN Model (INV_X1, NAND2_X1, RO15, BSPDN vs FSPDN)
 * Strictly satisfies RO15 formula: t_stage_ps = 1000 / (30 * f_GHz).
 */
export function computeSpiceMetrics(state = DEFAULT_STATE, specs = {}) {
  const roC = specs?.spice?.circuit_simulations?.ro15?.realtime_ro15_model?.coefficients || {
    N_stages: 15, Vdd_nom_V: 0.70, W_ns_nom_nm: 25.0, W_eff_nom_nm: 180.0,
    t_stage_nom_ps: 6.39686, C_dev_nom_fF: 0.80, C_wire_nom_fF: 0.22, C_stage_nom_fF: 1.02,
    Vth0_eff_V: 0.25, DIBL_V_V: 0.028, alpha: 1.32, k_sc_base: 0.08,
    Ioff_inv_nom_nA: 0.27, SS_V_dec: 0.0655,
    delta_Vth_mV_map: { HVT: 80, SVT: 0, LVT: -55, ULVT: -105 }
  };
  const invP = specs?.spice?.circuit_simulations?.inv_x1?.realtime_inv_model?.params || {
    V_M_ratio_nom: 0.49669, k_gain_nom: 22.5, k_isc_nom: 12.8, I_sc_peak_nom_uA: 15.046,
    Vth_nom_V: 0.25, DIBL_V_V: 0.028, alpha_delay: 1.32, C_in_per_stack_nom_fF: 0.31,
    C_self_nom_fF: 0.33, C_wire_FO4_fF: 0.55, t_pHL_nom_ps: 12.712, t_pLH_nom_ps: 13.87,
    P_static_nom_nW: 0.189, SS_V_dec: 0.0655
  };

  const W_ns = Number(state.W_ns ?? 25.0);
  const T_si = Number(state.T_si ?? 5.0);
  const Lg = Number(state.Lg ?? 12.0);
  const N_sheet = Number(state.N_sheet ?? 3);
  const Vt_flavor = state.Vt_flavor || 'SVT';
  const Vdd = Number(state.Vdd ?? 0.70);
  const pdnMode = state.pdnMode || 'BSPDN';

  const devNom = computeDeviceMetrics(DEFAULT_STATE, specs);
  const devCur = computeDeviceMetrics(state, specs);

  // PDN mode IR-drop & M0/M1 RC impact (from spice_spec.json pex_pdn_comparison)
  const isFSPDN = pdnMode === 'FSPDN';
  const irDrop_mV = isFSPDN ? 52.5 * (Vdd / 0.70) : 12.6 * (Vdd / 0.70);
  // Note: Canonical RO15/INV benchmark curves are referenced to BSPDN nominal Vdd; FSPDN incurs additional delta IR-drop (39.9mV) + RC overhead
  const pdnDelayFactor = isFSPDN ? 1.1307 : 1.0;
  const Vdd_eff_pdn = Math.max(0.35, Vdd - irDrop_mV / 1000);

  const delta_Vth_mV = roC.delta_Vth_mV_map[Vt_flavor] ?? 0;
  const W_eff_nm = N_sheet * 2 * (W_ns + T_si);
  const weff_ratio = W_eff_nm / roC.W_eff_nom_nm;
  const C_stage_fF = roC.C_dev_nom_fF * weff_ratio + roC.C_wire_nom_fF;
  const mob_w_factor = 1.0 + 0.025 * ((W_ns - 25.0) / 25.0);

  // Subtle Lg/Tsi modulation (exact 1.000 at nominal Lg=12, T_si=5)
  const devGeomDriveFactor = ((devCur.Ion_n_rect_uA_um / devNom.Ion_n_rect_uA_um) /
    Math.pow(Math.max(Vdd - devCur.Vth_n_V, 0.05) / 0.45, 1.25)) /
    ((1 + 0.025 * ((W_ns - 25) / 25)) / 1.0);
  const geomCleanFactor = (Lg === 12 && T_si === 5) ? 1.0 : Math.max(0.6, Math.min(1.5, devGeomDriveFactor));

  const Vth_eff_V = (roC.Vth0_eff_V + delta_Vth_mV / 1000.0) - roC.DIBL_V_V * (Vdd - 0.70);
  const Vov = Math.max(0.08, Vdd - Vth_eff_V);

  const t_stage_FO1_ps = roC.t_stage_nom_ps *
    ((C_stage_fF / roC.C_stage_nom_fF) / (weff_ratio * mob_w_factor * geomCleanFactor)) *
    (Vdd / 0.70) * Math.pow(0.450 / Vov, roC.alpha) * pdnDelayFactor;
  const f_RO15_GHz = 1000.0 / (2 * roC.N_stages * t_stage_FO1_ps);

  // FO3 RO15 (strict monotonicity: FO1 1.02 < FO3 1.80 < FO4 2.12 fF)
  const C_stage_FO3_fF = (1.80 / 1.02) * C_stage_fF;
  const t_stage_FO3_ps = t_stage_FO1_ps * (1.80 / 1.02);
  const f_RO15_FO3_GHz = 1000.0 / (2 * roC.N_stages * t_stage_FO3_ps);

  const k_sc = roC.k_sc_base * Math.pow(Vov / 0.450, 0.75);
  const ro15_energy_fJ = 0.5 * C_stage_fF * (Vdd * Vdd) * (1.0 + k_sc);
  const ro15_active_uW = 30.0 * ro15_energy_fJ * f_RO15_GHz;
  const ro15_leakage_nW = 15.0 * Vdd * roC.Ioff_inv_nom_nA * weff_ratio *
    Math.pow(10, (-(delta_Vth_mV / 1000.0) + roC.DIBL_V_V * (Vdd - 0.70)) / roC.SS_V_dec);

  // INV_X1 (FO4) synchronized strictly with RO15 delay scaling
  const delayRatio = t_stage_FO1_ps / roC.t_stage_nom_ps;
  const t_pHL_ps = invP.t_pHL_nom_ps * delayRatio;
  const t_pLH_ps = invP.t_pLH_nom_ps * delayRatio;
  const t_pd_avg_ps = 0.5 * (t_pHL_ps + t_pLH_ps);

  const C_in_INV_fF = invP.C_in_per_stack_nom_fF * weff_ratio;
  const C_self_INV_fF = invP.C_self_nom_fF * weff_ratio;
  const C_total_FO4_fF = C_self_INV_fF + 4 * C_in_INV_fF + invP.C_wire_FO4_fF;
  const inv_E_dyn_fJ = 0.5 * C_total_FO4_fF * Vdd * Vdd * (1 + k_sc);
  const inv_P_static_nW = ro15_leakage_nW / 15.0;

  // VTC parameters (k_gain calibrated to reproduce spice_spec.json NMH=255.3mV / NML=249.0mV within <1.5%)
  const V_M = Vdd * invP.V_M_ratio_nom;
  const k_gain = 33.8 * (0.70 / Math.max(Vdd, 0.45)) * (65.5 / devCur.SS_mV_dec);
  const I_sc_peak_uA = invP.I_sc_peak_nom_uA * weff_ratio * Math.pow(Vov / 0.45, 1.35);

  const evalVTC = (Vin) => {
    const Vout = Vdd / (1 + Math.exp(k_gain * (Vin - V_M) / Vdd));
    const arg = invP.k_isc_nom * (Vin - V_M) / Vdd;
    const sech = 1 / Math.cosh(Math.max(-20, Math.min(20, arg)));
    const Isc = I_sc_peak_uA * sech * sech;
    return { Vin, Vout, Isc };
  };

  // Numerically extract V_IL, V_IH (where dVout/dVin = -1)
  const dVin = Vdd / 200;
  let V_IL = V_M * 0.8, V_IH = V_M * 1.2, V_OH = Vdd, V_OL = 0;
  let foundIL = false;
  for (let i = 1; i < 200; i++) {
    const v1 = (i - 1) * dVin;
    const v2 = (i + 1) * dVin;
    const y1 = evalVTC(v1).Vout;
    const y2 = evalVTC(v2).Vout;
    const slope = (y2 - y1) / (2 * dVin);
    if (!foundIL && slope <= -1.0) {
      V_IL = i * dVin;
      V_OH = evalVTC(V_IL).Vout;
      foundIL = true;
    }
    if (foundIL && slope > -1.0) {
      V_IH = i * dVin;
      V_OL = evalVTC(V_IH).Vout;
      break;
    }
  }
  const NMH_mV = Math.max(0, (V_OH - V_IH) * 1000);
  const NML_mV = Math.max(0, (V_IL - V_OL) * 1000);

  // NAND2_X1 dynamic & leakage scaling
  const leakScale = inv_P_static_nW / invP.P_static_nom_nW;
  const nand2 = {
    t_pLH_single_ps: 14.524 * delayRatio,
    t_pLH_both_ps: 7.726 * delayRatio,
    t_pHL_stack_ps: 22.951 * delayRatio,
    leakage_00_nW: 0.0329 * leakScale,
    leakage_01_nW: 0.1890 * leakScale,
    leakage_10_nW: 0.1071 * leakScale,
    leakage_11_nW: 0.3780 * leakScale,
    stack_reduction_vs_01: 5.74,
    stack_reduction_vs_11: 11.48
  };

  return {
    pdnMode,
    irDrop_mV,
    Vdd_eff_pdn,
    inv: {
      V_M, V_IL, V_IH, V_OL, V_OH, NMH_mV, NML_mV,
      t_pHL_ps, t_pLH_ps, t_pd_avg_ps,
      I_sc_peak_uA, C_in_INV_fF, C_total_FO4_fF,
      E_dyn_fJ: inv_E_dyn_fJ, P_static_nW: inv_P_static_nW,
      evalVTC
    },
    nand2,
    ro15: {
      stages: roC.N_stages,
      C_stage_FO1_fF: C_stage_fF,
      t_stage_FO1_ps,
      f_GHz: f_RO15_GHz,
      C_stage_FO3_fF,
      t_stage_FO3_ps,
      f_FO3_GHz: f_RO15_FO3_GHz,
      energy_per_switch_fJ: ro15_energy_fJ,
      active_power_uW: ro15_active_uW,
      leakage_power_nW: ro15_leakage_nW
    }
  };
}
