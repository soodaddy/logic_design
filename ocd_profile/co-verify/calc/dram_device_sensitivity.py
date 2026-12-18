"""DRAM co-verify: first-order physics checks of the proposal's device-sensitivity claims.

 1. dVth/dW_Si : quantum confinement (infinite well) vs fully-depleted double-gate depletion charge.
 2. R_top -> peak field: cylindrical (2D edge) and spherical (3D corner) capacitor models.
 3. Kane BTBT sensitivity to a field increase (to show what +x% field means for GIDL), with caveat on location.
 4. Demo TCAD surrogate (review_data.json worked_example_cases_1a): linear/exponential symmetry check.
 5. Ion vs H_fin from wrapped perimeter W_eff = W_Si + 2 H_fin.
Run: .venv/bin/python co-verify/calc/dram_device_sensitivity.py
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = json.loads((ROOT / "co-verify/review_data.json").read_text())
nodes = {n["node"][:2]: n for n in D["generation_scaling_6f2_bcat"]["nodes"]}

HB2PI2_2M0 = 0.376  # eV nm^2 : hbar^2 pi^2 / (2 m0)
q = 1.602e-19
eps0 = 8.854e-12

print("1. dVth/dW_Si")
print("  (a) quantum confinement, ground state of infinite well, dE/dW = -2E/W  [mV/nm]")
for k in ("1a", "1b", "1c"):
    W = nodes[k]["si_saddle_fin_width_wSi_nm"]
    s = []
    for m in (0.19, 0.916):
        E = HB2PI2_2M0 / m / W**2
        s.append(f"m*={m}: E={1e3*E:5.1f} meV, dE/dW={-2e3*E/W:6.2f}")
    print(f"   {k} W={W}: " + " | ".join(s))
print("  (b) FD double-gate depletion charge: Vth term q N_A W / (2 Cox) -> dVth/dW = + q N_A / (2 Cox)  [mV/nm]")
for k in ("1a", "1b", "1c"):
    tox = nodes[k]["gate_ox_physical_nm"] * 1e-9
    cox = 3.9 * eps0 / tox
    s = "  ".join(f"N_A {na:.0e}: {q*na*1e6/(2*cox)*1e-6:+5.1f}" for na in (1e17, 5e17, 1e18, 3e18))
    # full depletion check: double gate fully depleted if W < 2*W_dmax
    wd = math.sqrt(4 * 11.7 * eps0 * 0.45 / (q * 1e18 * 1e6)) * 1e9
    print(f"   {k} t_ox {tox*1e9:.1f}: {s}   (W_dmax @1e18 = {wd:.0f} nm -> FD)")
print("   literature: Sun et al. Micromachines 13,1476 (2022) BCAT TCAD: 'narrower W_fin -> lower Vth' (positive dVth/dW)")
print("   proposal: dVth/dW = -15..-35 mV/nm attributed to quantum confinement -> sign opposite to TCAD literature;")
print("   QC magnitude only -0.6..-9 mV/nm at W 7.5-10.8 nm.")

print("\n2. R_top -> field at the Si surface of a rounded crest (oxide t_ox), relative to planar V/t_ox")
def f_cyl(r, t):
    return (t / r) / math.log(1 + t / r)
def f_sph(r, t):
    return 1 + t / r
for k in ("1a", "1b", "1c"):
    n = nodes[k]
    t, r = n["gate_ox_physical_nm"], n["fin_top_radius_rTop_nm"]
    c0, c1 = f_cyl(r, t), f_cyl(r - 1, t)
    s0, s1 = f_sph(r, t), f_sph(r - 1, t)
    print(f"   {k} t_ox {t} R_top {r}->{r-1}: cylinder (2D edge) {c0:.2f}->{c1:.2f} (+{100*(c1/c0-1):.0f}%), "
          f"sphere (3D corner) {s0:.2f}->{s1:.2f} (+{100*(s1/s0-1):.0f}%)   claim +15..30%")

print("\n3. Kane BTBT G ~ E^2 exp(-B/E); B(Si) ~ 2.1e7 V/cm (estimate, TCAD default order); ratio for field +x%")
for E0 in (0.8e6, 1.0e6, 1.5e6):
    s = "  ".join(f"+{p:>2d}%: x{((1+p/100)**2)*math.exp(2.1e7/E0*(1-1/(1+p/100))):6.2f}" for p in (5, 8, 15, 30))
    print(f"   E0 {E0/1e6:.1f} MV/cm: {s}")
print("   -> IF the crest were the GIDL site, +8..20% field would give x2..x50, not +30..80%; but in BCAT GIDL is generated")
print("      at the gate/SN-junction overlap near the WL top (recess level), ~"
      f"{nodes['1a']['active_recess_dAct_nm']:.0f} nm above the fin crest: R_top mainly drives oxide-field reliability/corner Vth.")

print("\n4. Demo TCAD surrogate symmetry (worked_example_cases_1a)")
cases = {c["case_id"]: c for c in D["worked_example_cases_1a"]["cases"]}
a, c = cases["A_shallow"], cases["C_deep"]
dh = c["hFin_nm"] - 27.0
print(f"   dVth: {a['tcad_delta_Vth_mV']} / {c['tcad_delta_Vth_mV']} mV for -/+{dh} nm -> {c['tcad_delta_Vth_mV']/dh:.2f} mV/nm, exact antisymmetry")
print(f"   dIon: {a['tcad_delta_Ion_pct']} / {c['tcad_delta_Ion_pct']} % -> {c['tcad_delta_Ion_pct']/dh:.2f} %/nm linear antisymmetric")
print(f"   GIDL: {a['gidl_multiplier']} x {c['gidl_multiplier']} = {a['gidl_multiplier']*c['gidl_multiplier']:.3f} (pure exponential gives 1);"
      f" rate ln(3.8)/9 = {math.log(c['gidl_multiplier'])/dh:.4f}/nm, -ln(0.26)/9 = {-math.log(a['gidl_multiplier'])/dh:.4f}/nm"
      f" -> {100*(math.exp(math.log(c['gidl_multiplier'])/dh)-1):.1f} %/nm")
print(f"   PGE: {a['row_hammer_pge_mV']} / {c['row_hammer_pge_mV']} -> {c['row_hammer_pge_mV']/dh:.2f} mV/nm")
print(f"   CRLB H_fin 3sig: {a['est_3sigma_crlb_hFin_nm']} / {cases['B_nominal_1a']['est_3sigma_crlb_hFin_nm']} / {c['est_3sigma_crlb_hFin_nm']}")

print("\n5. Ion vs H_fin via wrapped perimeter (fin-dominated upper bound)")
W = nodes["1a"]["si_saddle_fin_width_wSi_nm"]
for h in (18, 27, 36):
    print(f"   H_fin {h}: W_eff = {W + 2*h:.1f} nm ({100*((W+2*h)/(W+54)-1):+.1f}% vs 27)")
