"""OPT clues 3-4: hard X-ray CD-SAXS contrast and resonant soft X-ray (Si L2,3 / O K) numbers.

* electron densities and (Delta rho_e)^2 ratios (Si 2.33, thermal SiO2 2.20, SOD/low-density 2.0-2.1)
* CXRO/Henke atomic scattering factors (optics_data/si.nff, o.nff) -> delta, beta, attenuation
  length, normal-incidence and grazing Fresnel reflectance near 99.8 eV and 543 eV, 17.7 keV.
  CAVEAT: Henke factors are atomic; the Si L2,3 edge of SiO2 is chemically shifted to ~105-106 eV
  and near-edge fine structure is absent, so Si-vs-SiO2 contrast between ~100 and ~106 eV is
  UNDER-estimated by the table (this is the real physical basis of the "resonant" claim).
* incidence footprint vs DRAM mat size; number of propagating diffraction orders.
Run: .venv/bin/python co-verify/calc/optics_xray.py -> optics_xray.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optics_common as oc  # noqa: E402

out = {}
SI = ({"si": 1}, 2.33)
OXS = {"thermal_SiO2_2.20": ({"si": 1, "o": 2}, 2.20),
       "SOD_SiO2_2.10": ({"si": 1, "o": 2}, 2.10),
       "SOD_SiO2_2.00": ({"si": 1, "o": 2}, 2.00)}

rho_si = oc.electron_density(2.33, {"si": 1})
out["rho_e_Si"] = round(rho_si, 4)
hard = {}
for k, (c, r) in OXS.items():
    ro = oc.electron_density(r, c)
    rel = ((rho_si - ro) / rho_si) ** 2
    hard[k] = dict(rho_e=round(ro, 4), d_rho=round(rho_si - ro, 4), rel_contrast_vs_Si_air=float(f"{rel:.4g}"),
                   one_over=round(1 / rel, 0))
out["hard_xray_contrast"] = hard
out["claimed"] = "Si 0.70 vs SiO2 0.66 e/A3 -> ~1/200"


def nidx(E, comp, rho):
    d, b = oc.delta_beta(np.atleast_1d(E).astype(float), comp, rho)
    return 1 - d + 1j * b


def fresnel_R(n, theta_graz_deg):
    """s-pol reflectance from vacuum onto a half space, theta measured from the surface."""
    th = np.deg2rad(theta_graz_deg)
    ci = np.sin(th)                    # cos of angle from the normal
    ct = np.sqrt(n ** 2 - np.cos(th) ** 2 + 0j) / n
    rs = (ci - n * ct) / (ci + n * ct)
    return np.abs(rs) ** 2


energies = [90.0, 95.0, 99.0, 100.5, 102.0, 105.0, 110.0, 120.0, 525.0, 535.0, 540.0, 545.0, 560.0, 17700.0]
sx = []
for E in energies:
    nS = nidx(E, *SI)[0]
    nO = nidx(E, *OXS["thermal_SiO2_2.20"])[0]
    lam = oc.HC / E
    att = lambda n: lam / (4 * np.pi * n.imag)  # noqa: E731
    rel = abs(nS - nO) ** 2 / abs(nS - 1) ** 2
    sx.append(dict(E_eV=E, lam_nm=round(lam, 4),
                   Si_delta=float(f"{1 - nS.real:.3e}"), Si_beta=float(f"{nS.imag:.3e}"),
                   SiO2_delta=float(f"{1 - nO.real:.3e}"), SiO2_beta=float(f"{nO.imag:.3e}"),
                   att_len_Si_nm=round(att(nS), 1), att_len_SiO2_nm=round(att(nO), 1),
                   abs_dn_Si_SiO2=float(f"{abs(nS - nO):.3e}"),
                   rel_contrast_SiSiO2_vs_Si_air=float(f"{rel:.3e}"),
                   R_normal_Si=float(f"{fresnel_R(nS, 90.0):.2e}"),
                   R_graz5_Si=float(f"{fresnel_R(nS, 5.0):.2e}"),
                   R_graz15_Si=float(f"{fresnel_R(nS, 15.0):.2e}"),
                   R_graz45_Si=float(f"{fresnel_R(nS, 45.0):.2e}"),
                   crit_angle_deg_Si=round(float(np.degrees(np.sqrt(2 * max(1 - nS.real, 0)))), 2)))
out["henke_table"] = sx
hx = [r for r in sx if r["E_eV"] == 17700.0][0]
for r in sx:
    r["abs_dn_gain_vs_hardxray"] = round(r["abs_dn_Si_SiO2"] / hx["abs_dn_Si_SiO2"], 1)
    r["rel_contrast_gain_vs_hardxray"] = round(r["rel_contrast_SiSiO2_vs_Si_air"] / hx["rel_contrast_SiSiO2_vs_Si_air"], 1)

# round-trip transmission to the bottom of a 140 nm deep structure (pure Si or pure SiO2 column)
rt = {}
for r in sx:
    if r["E_eV"] in (99.0, 100.5, 105.0, 540.0, 545.0):
        rt[str(r["E_eV"])] = dict(Si_2x140=float(f"{np.exp(-280 / r['att_len_Si_nm']):.2e}"),
                                  SiO2_2x140=float(f"{np.exp(-280 / r['att_len_SiO2_nm']):.2e}"),
                                  Si_2x140_graz15=float(f"{np.exp(-2 * 140 / np.sin(np.radians(15)) / r['att_len_Si_nm']):.2e}"))
out["roundtrip_140nm_normal"] = rt

# footprint vs mat size
mats = {}
for node, F in (("1a", 14.0), ("1b", 12.5), ("1c", 11.0)):
    mats[node] = dict(WL_dir_um=[round(512 * 2 * F / 1e3, 1), round(1024 * 2 * F / 1e3, 1)],
                      BL_dir_um=[round(512 * 3 * F / 1e3, 1), round(1024 * 3 * F / 1e3, 1)])
out["mat_size_um"] = mats
fp = {}
for b in (10.0, 20.0):
    fp[f"beam_{int(b)}um"] = {f"{a}deg": round(b / np.sin(np.radians(a)), 1) for a in (2, 5, 10, 15, 20, 30, 45, 60, 90)}
out["footprint_um_vs_grazing_angle"] = fp


def n_orders(P, lam, theta_from_normal_deg=0.0):
    s = np.sin(np.radians(theta_from_normal_deg))
    m = np.arange(-200, 201)
    ok = np.abs(s + m * lam / P) <= 1
    return int(ok.sum()), [int(m[ok].min()), int(m[ok].max())]


orders = {}
for P in (22.0, 25.0, 28.0, 33.0, 42.0):
    for lam in (12.42, 2.283):
        for th in (0.0, 75.0):
            n, rng = n_orders(P, lam, th)
            orders[f"P{P:g}_lam{lam}_th{th:g}"] = dict(n_propagating=n, m_range=rng)
out["diffraction_orders_1D"] = orders
# 2D: WL pitch x BL pitch rectangular reciprocal lattice approximation, normal incidence
o2 = {}
for (px, py) in ((28.0, 42.0), (22.0, 33.0)):
    for lam in (12.42, 2.283):
        p = np.arange(-60, 61)
        P_, Q_ = np.meshgrid(p, p)
        ok = (P_ * lam / px) ** 2 + (Q_ * lam / py) ** 2 <= 1
        o2[f"{px:g}x{py:g}_lam{lam}"] = int(ok.sum())
out["diffraction_orders_2D_normal"] = o2

with open(os.path.join(HERE, "optics_xray.json"), "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(hard, indent=0))
for r in sx:
    print(r["E_eV"], r["lam_nm"], "Si d/b", r["Si_delta"], r["Si_beta"], "SiO2 d/b", r["SiO2_delta"], r["SiO2_beta"],
          "att Si/SiO2", r["att_len_Si_nm"], r["att_len_SiO2_nm"], "|dn|", r["abs_dn_Si_SiO2"],
          "gain|dn|", r["abs_dn_gain_vs_hardxray"], "relC", r["rel_contrast_SiSiO2_vs_Si_air"], "gainRel", r["rel_contrast_gain_vs_hardxray"],
          "R90", r["R_normal_Si"], "R45", r["R_graz45_Si"], "R15", r["R_graz15_Si"], "R5", r["R_graz5_Si"], "thc", r["crit_angle_deg_Si"])
print(rt)
print(mats)
print(fp)
print(orders)
print(o2)
