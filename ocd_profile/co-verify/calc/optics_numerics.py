"""OPT clue 7b-d: numerical-electromagnetics budget for the proposal's 'skewed-lattice adaptive RCWA
benchmarked once against 3D FEM/DGTD (max|dM_ij| < 3e-4)'.

1. Cost: measured single-thread complex eigen-decomposition (numpy/LAPACK zgeev) time for the
   RCWA layer matrix 2N x 2N, N = (2Mx+1)(2My+1); extrapolated to one surrogate training sample
   (L distinct slices x W wavelengths x incidence configurations x NA-cone points).
2. Translation of the 3e-4 Mueller tolerance into parameter bias using OUR DRAM BCAT Jacobians
   (results/dram/sensitivity.json, values = dS/dp * (range/10) / sigma) and our recorded truncation
   errors (SPEC D3, reports/dram_optics_expert.md: nv2 (2,2) vs (7,7) 94-125 sigma; nv (6,6)
   29-66 sigma; nv vs nv2 at (7,7) 31 sigma) converted to absolute N/C/S units.
3. Negative-permittivity corner singularity: for a 2D wedge of opening angle alpha between Si
   (eps_-) and air (eps_+), the lossless problem is ill-posed (no H1 solution, 'black-hole' corner
   waves) when kappa = eps_-/eps_+ lies in [-b, -1/b], b = (2 pi - alpha)/alpha
   (Bonnet-Ben Dhia, Chesnel, Claeys, Math. Models Methods Appl. Sci. 2012-13; Dauge & Texier 1997).
   Losses regularise it, but convergence of ANY discretisation (RCWA, FEM, DGTD) degrades near it.
   Si Re(eps) (Franta 2017) vs that interval for alpha = 90, 26.6, 153.4 deg.
Run: OMP_NUM_THREADS=1 .venv/bin/python co-verify/calc/optics_numerics.py -> optics_numerics.json
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import optics_common as oc  # noqa: E402

out = {}
# ------------------------------------------------------------------ 1. eig timing
rng = np.random.default_rng(0)
tim = {}
for M in (4, 6, 8, 10):
    N = (2 * M + 1) ** 2
    A = rng.standard_normal((2 * N, 2 * N)) + 1j * rng.standard_normal((2 * N, 2 * N))
    t0 = time.perf_counter()
    reps = 2 if M >= 8 else 4
    for _ in range(reps):
        np.linalg.eig(A)
    tim[M] = (time.perf_counter() - t0) / reps
    print(f"M={M} N={N} 2N={2 * N} eig {tim[M]:.3f} s", flush=True)
out["eig_seconds_single_thread"] = {f"M{M}_2N{2 * (2 * M + 1) ** 2}": round(t, 4) for M, t in tim.items()}
# fit t = c (2N)^3
Ms = np.array(list(tim))
n2 = 2 * (2 * Ms + 1) ** 2
c = float(np.median(np.array(list(tim.values())) / n2 ** 3))
out["eig_cost_coeff_s_per_n3"] = float(f"{c:.3e}")

# skewed lattice 28 x 42 nm: reciprocal lattice non-orthogonal; harmonics needed per direction for
# a ~3e-4 target are unknown -> scan (Mx, My) with My ~ 1.5 Mx (42/28)
L, W = 30, 200            # distinct patterned slices (proposal 25-45), wavelengths 150-1700 nm
CONF = 9                  # 4 azimuths x 2 AOI + normal-incidence SR
CONE = (1, 9)             # NA-cone quadrature points per configuration
cost = {}
for Mx, My in ((4, 6), (6, 9), (8, 12), (10, 15)):
    N = (2 * Mx + 1) * (2 * My + 1)
    t_eig = c * (2 * N) ** 3
    per = {f"cone{k}": round(t_eig * L * W * CONF * k / 3600, 2) for k in CONE}
    cost[f"({Mx},{My})"] = dict(N=N, matrix=2 * N, t_eig_s=round(t_eig, 3), core_hours_per_sample=per,
                                core_years_for_1e4_samples_cone1=round(t_eig * L * W * CONF * 1e4 / 3600 / 8766, 2))
    print(Mx, My, cost[f"({Mx},{My})"], flush=True)
out["cost_model"] = dict(assumptions=f"L={L} slices, W={W} wavelengths, {CONF} incidence configs, zgeev ~ c (2N)^3 "
                         "(uniform layers and symmetry ignored; a skewed 26.6 deg cell has no mirror symmetry)",
                         table=cost)

# ------------------------------------------------------------------ 2. tolerance -> bias, our DRAM records
d = json.load(open(os.path.join(ROOT, "results", "dram", "sensitivity.json")))
V = d["sens_spectra"]["values"]
rngp = d["param_range"]
sig = np.array(d["noise_sigma"])
sigNCS = float(sig[2:].mean())
tb = {}
for p in ("h_fin", "w_aa", "cd_top", "d_si"):
    J = np.array(V[p]) / (rngp[p] / 10.0) * sig        # absolute dS/dp per nm
    rms_ncs = float(np.sqrt((J[2:] ** 2).mean()))
    # LSQ bias if a systematic model error of 3e-4 rms has the same spectral shape as J (worst case)
    tb[p] = dict(rms_abs_dNCS_per_nm=float(f"{rms_ncs:.2e}"),
                 bias_nm_for_3e4_collinear=round(3e-4 / rms_ncs, 3),
                 bias_nm_with_corr_r094=round(3e-4 / rms_ncs / np.sqrt(1 - 0.94 ** 2), 3),
                 bias_nm_with_corr_r075=round(3e-4 / rms_ncs / np.sqrt(1 - 0.75 ** 2), 3))
out["tolerance_to_bias_DRAM_jacobians"] = tb
out["our_truncation_errors_abs_NCS"] = {
    "sigma_NCS": round(sigNCS, 5),
    "nv2_(2,2)_vs_(7,7)_94_125sigma": [round(94 * sigNCS, 3), round(125 * sigNCS, 3)],
    "nv_(6,6)_vs_(7,7)_29_66sigma": [round(29 * sigNCS, 3), round(66 * sigNCS, 3)],
    "nv_vs_nv2_at_(7,7)_31sigma": round(31 * sigNCS, 3),
    "ratio_to_3e-4": [round(29 * sigNCS / 3e-4), round(125 * sigNCS / 3e-4)],
    "sensitivity_direction_cos_nv_(2,2)": [0.84, 0.91], "nv2_(2,2)": [0.92, 0.99],
    "source": "SPEC.md D3; reports/dram_optics_expert.md sections 1.2-1.3"}

# ------------------------------------------------------------------ 3. corner critical interval
wl = np.arange(150.0, 300.0, 2.0)
e = oc.nk_interp("Si_Franta-300K.yml", wl) ** 2
crit = {}
for a in (90.0, 26.6, 153.4, 63.4):
    b = (360.0 - a) / a
    lo, hi = -max(b, 1 / b), -min(b, 1 / b)
    inside = (e.real >= lo) & (e.real <= hi)
    crit[f"alpha_{a:g}"] = dict(interval=[round(lo, 3), round(hi, 3)],
                                wl_inside_nm=[float(wl[inside].min()), float(wl[inside].max())] if inside.any() else None,
                                n_inside=int(inside.sum()))
out["corner_critical_interval"] = crit
out["si_eps_150_294"] = dict(re_min=round(float(e.real.min()), 2), re_at_150=round(float(e[0].real), 2),
                             im_range=[round(float(e.imag.min()), 2), round(float(e.imag.max()), 2)])
print(json.dumps(out["tolerance_to_bias_DRAM_jacobians"], indent=0))
print(json.dumps(out["our_truncation_errors_abs_NCS"]))
print(json.dumps(crit))
with open(os.path.join(HERE, "optics_numerics.json"), "w") as f:
    json.dump(out, f, indent=1)
