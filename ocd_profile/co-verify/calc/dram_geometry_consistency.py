"""DRAM co-verify: node-scaling table geometric / process consistency checks.

Reads co-verify/review_data.json (generation_scaling_6f2_bcat) and checks:
  (a) ISSG Si consumption 0.44*t_ox per side vs table (active_arch_width - W_Si) vs claimed dW_Si = -3.8 nm
  (b) trench bottom CD left for TiN/W after oxide outward growth (0.56*t_ox per side), +/- high-k
  (c) aspect-ratio definitions (dossier 6.5->9.7 vs JSON 9.0->13.3), R_top vs W_Si/2
  (d) Si left between adjacent WL trenches (S/D for BL/SN contacts) after oxidation
  (e) ISSG top consumption shifts D_act / H_fin (ignored by Window-B model)
  (f) WL pitch vs public teardown (cell area) -> table pitch underestimate
  (g) 6F2 tilt -> sidewall crystal plane; orientation-dependent oxidation -> dW_Si error
  (h) ISSG thickness uniformity -> intrinsic dW_Si spread (what Window B would measure)
  (i) fin width definition ambiguity (along WL vs perpendicular to AA)
Run: .venv/bin/python co-verify/calc/dram_geometry_consistency.py
All numbers printed; provenance noted inline.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = json.loads((ROOT / "co-verify/review_data.json").read_text())
nodes = D["generation_scaling_6f2_bcat"]["nodes"]

# --- constants (computed from densities / literature physics) ---
NA = 6.02214e23
V_si = 28.0855 / 2.329            # cm3/mol, c-Si
V_ox_thermal = 60.084 / 2.27      # cm3/mol, thermal SiO2 (2.20-2.27 g/cm3)
V_ox_low = 60.084 / 2.20
R_CONS = V_si / V_ox_thermal       # Si consumed / oxide thickness
R_CONS_LOW = V_si / V_ox_low
print(f"Si consumption ratio = {R_CONS:.3f} (rho_ox 2.27) .. {R_CONS_LOW:.3f} (rho_ox 2.20)")
r = 0.44  # value used by manager / textbook
out = 1 - r

print("\n(a) ISSG consumption vs table vs claimed dW_Si (claimed -3.8, range -5.2..-3.6)")
print(f"{'node':12s} {'t_ox':>5s} {'2*.44t':>7s} {'arch-WSi':>8s} {'gap':>6s} {'claim':>6s}")
rows_a = []
for n in nodes:
    t = n["gate_ox_physical_nm"]
    cons = 2 * r * t
    tab = n["active_arch_width_nm"] - n["si_saddle_fin_width_wSi_nm"]
    rows_a.append((n["node"], t, cons, tab))
    print(f"{n['node']:12s} {t:5.1f} {cons:7.2f} {tab:8.2f} {cons - tab:6.2f} {'-3.8' if n['node'].startswith('1a') else '':>6s}")
# what t_ox would the table imply, and what t_ox would -3.8 imply
for n in nodes:
    if n["node"].startswith("1a"):
        tab = n["active_arch_width_nm"] - n["si_saddle_fin_width_wSi_nm"]
        print(f"  1a: table dW=2.2 implies ISSG t_ox = {tab/(2*r):.2f} nm (table says 5.8); "
              f"claimed 3.8 implies t_ox = {3.8/(2*r):.2f} nm; range 3.6..5.2 -> t_ox {3.6/(2*r):.1f}..{5.2/(2*r):.1f}")
        print(f"  1a: if W_Si(post)=10.8 and dW=5.1 -> pre-GOX fin width must be {10.8 + 2*r*5.8:.1f} nm (table arch 13.0)")
        print(f"  1a: if arch 13.0 is pre-GOX -> post-ISSG W_Si = {13.0 - 2*r*5.8:.1f} nm (table 10.8)")

print("\n(b) Space left in Si-trench bottom after ISSG outward growth (0.56 t_ox per side)")
print(f"{'node':12s} {'CDbot':>6s} {'-ox':>6s} {'left':>6s} {'-TiN2x1.5':>9s} {'-hk2x1.5':>8s}  gate_stack")
for n in nodes:
    t = n["gate_ox_physical_nm"]
    cd = n["wl_cd_bot_nm"]
    left = cd - 2 * out * t
    after_tin = left - 2 * 1.5
    hk = "High-k" in n["gate_stack"] or "high-k" in n["gate_stack"].lower()
    after_hk = after_tin - (2 * 1.5 if hk else 0)
    print(f"{n['node']:12s} {cd:6.1f} {2*out*t:6.2f} {left:6.2f} {after_tin:9.2f} {after_hk:8.2f}  {n['gate_stack']}")
print("  (TiN 1.5 nm/side and high-k 1.5 nm/side are estimates of minimum continuous films.)")

print("\n(c) Aspect ratios / R_top")
print(f"{'node':12s} {'Dsti/top':>8s} {'Dsti/bot':>8s} {'json':>5s} {'Hfin/W':>6s} {'json':>5s} {'Rtop':>5s} {'W/2':>5s} {'R/(W/2)':>7s}")
for n in nodes:
    ar_top = n["sti_recess_dSti_nm"] / n["wl_cd_top_nm"]
    ar_bot = n["sti_recess_dSti_nm"] / n["wl_cd_bot_nm"]
    arf = n["fin_height_hFin_nm"] / n["si_saddle_fin_width_wSi_nm"]
    w2 = n["si_saddle_fin_width_wSi_nm"] / 2
    print(f"{n['node']:12s} {ar_top:8.2f} {ar_bot:8.2f} {n['trench_aspect_ratio_dSti_over_wBot']:5.1f} {arf:6.2f} "
          f"{n['fin_aspect_ratio']:5.2f} {n['fin_top_radius_rTop_nm']:5.1f} {w2:5.2f} {n['fin_top_radius_rTop_nm']/w2:7.2f}")
    assert abs(n["active_recess_dAct_nm"] + n["fin_height_hFin_nm"] - n["sti_recess_dSti_nm"]) < 1e-6
print("  dossier says AR_trench = D_sti/W_WL 6.5 -> 9.7 ; D_sti/CD_top gives 6.84 (2x) -> 9.69 (1c); JSON uses D_sti/CD_bot 9.0 -> 13.3")
print("  R_top: table 1a = 4.8, demo (worked_example) = 4.20 nm")

print("\n(d) Si left between adjacent WL trenches at the top (S/D for BL/SN contact), pre / post ISSG")
for n in nodes:
    s_pre = n["wl_pitch_nm"] - n["wl_cd_top_nm"]
    s_post = s_pre - 2 * r * n["gate_ox_physical_nm"]
    print(f"  {n['node']:12s} pitch {n['wl_pitch_nm']:4.1f} CDtop {n['wl_cd_top_nm']:4.1f} -> Si {s_pre:5.1f} pre, {s_post:5.1f} nm post-ISSG")

print("\n(e) ISSG on the 3-sided fin also consumes the crest (0.44 t_ox) -> D_act deeper, H_fin(Si) lower")
for n in nodes:
    dz = r * n["gate_ox_physical_nm"]
    print(f"  {n['node']:12s} crest drop {dz:4.2f} nm ; with clean dH_fin +2.5 -> net dH_fin(Si) = {2.5 - dz:+.2f} nm")

print("\n(f) WL pitch vs public teardown data (literature)")
pub = {
    "SK hynix 21nm gen2 (TechInsights)": (55.0, 63.0),
    "Samsung 18nm (1x) (TechInsights)": (48.0, 54.0),
    "CXMT D1z (SemiWiki/TechInsights quote, estimate grade)": (41.7, 47.9),
}
for k, (wl, bl) in pub.items():
    cell = wl * bl
    print(f"  {k:55s} WL {wl:5.1f} BL {bl:5.1f} cell {cell:6.0f} nm2  BL/WL {bl/wl:.2f}")
cell_1a = 1672.0  # Micron D1alpha cell, TechInsights
ratio = 1.15      # BL/WL pitch ratio from the public points above (1.13-1.15)
wl1a = math.sqrt(cell_1a / ratio)
print(f"  Micron D1a cell 1672 nm2 -> WL pitch ~ {wl1a:.1f} nm, BL ~ {wl1a*ratio:.1f} (BL/WL 1.15 assumed)")
for n in nodes:
    print(f"  table {n['node']:12s} WL {n['wl_pitch_nm']:4.1f} x BL {n['bl_pitch_nm']:4.1f} = cell {n['wl_pitch_nm']*n['bl_pitch_nm']:6.0f} nm2")
# extrapolate 1b,1c with 0.9-0.92 D/R shrink (TechInsights projection) -> area x0.81-0.85
for name, k in (("1b", 1), ("1c", 2)):
    for s in (0.90, 0.92):
        a = cell_1a * (s ** 2) ** k
        print(f"  estimate {name} (D/R shrink {s}): cell {a:6.0f} nm2 -> WL pitch {math.sqrt(a/ratio):4.1f} nm")
tab1a = [n for n in nodes if n["node"].startswith("1a")][0]
print(f"  1a table WL pitch {tab1a['wl_pitch_nm']} vs teardown-based {wl1a:.1f}: {100*(tab1a['wl_pitch_nm']/wl1a-1):+.0f} %")

print("\n(g) 6F2 tilt -> AA sidewall plane (WL || <110>, (001) wafer); orientation-dependent oxidation")
for a in (18.4, 21.0, 26.6):
    phi = 45.0 - a  # angle of sidewall normal from [100]
    print(f"  tilt {a:4.1f} deg: sidewall normal {phi:4.1f} deg from [100] (tan={math.tan(math.radians(phi)):.3f}; (310)=0.333, (210)=0.5)"
          f"; WL-trench walls {{110}}, fin crest (100); parallelogram angles {90-a:.1f}/{90+a:.1f} deg")
print("  dW_Si error if fin-side oxidation rate differs from planar (100) monitor by (rr-1):")
for n in nodes:
    if n["node"][:2] in ("1a", "1b", "1c"):
        t = n["gate_ox_physical_nm"]
        s = "  ".join(f"{p:>2d}%:{2*r*t*p/100:4.2f}" for p in (2, 5, 10))
        print(f"   {n['node']:12s} t_ox {t}: {s} nm   (TMU W_Si {n['tmu_target_nm']['wSi']})")

print("\n(h) Intrinsic dW_Si spread from ISSG thickness non-uniformity (what Window B would measure)")
for n in nodes:
    if n["node"][:2] in ("1a", "1b", "1c"):
        t = n["gate_ox_physical_nm"]
        for u in (1.5, 3.0, 4.5):  # 3sigma % (estimate for single-wafer RTP/ISSG)
            print(f"   {n['node']:12s} t_ox {t} 3sig {u:3.1f}% -> dW_Si 3sig {2*r*t*u/100:4.2f} nm", end="")
            print()
# Bayesian gain of a measurement with 3sigma 0.2 on a quantity with prior 3sigma 0.2
sp = sm = 0.2 / 3
post = 1 / math.sqrt(1 / sp**2 + 1 / sm**2)
print(f"  Window B gain: prior 3sig 0.20, meas 3sig 0.20 -> posterior 3sig {3*post:.3f} nm ({100*(1-post/sp):.0f}% reduction)")
# planar-monitor FF: SE t_ox precision 0.01 nm (1sigma) + 3D factor k uncertainty
for sk in (0.005, 0.01, 0.02):
    t = 5.8
    s = math.hypot(2 * r * 0.01, 2 * r * t * sk)
    print(f"  monitor-FF 1a: sigma(t_ox)=0.01, sigma(k)={sk:.3f} -> dW_Si 3sig {3*s:.3f} nm")

print("\n(i) W_Si definition: along WL (as in a symmetric model) vs perpendicular to AA")
for a in (21.0, 26.6):
    for w in (10.8, 9.0, 7.5):
        print(f"   tilt {a}: W_perp {w} -> W_alongWL {w/math.cos(math.radians(a)):.2f} (diff {w/math.cos(math.radians(a))-w:.2f} nm)")

print("\n(j) Hard X-ray electron-density contrast check (dossier: 1/200)")
def rho_e(rho, M, Z):
    return rho / M * Z * NA * 1e-24  # e/A^3
rsi = rho_e(2.329, 28.0855, 14)
for rox in (2.20, 2.27):
    ro = rho_e(rox, 60.084, 30)
    print(f"   rho_e Si {rsi:.3f}, SiO2({rox}) {ro:.3f} e/A3 ; (Si-SiO2)^2/(Si-air)^2 = 1/{(rsi/(rsi-ro))**2:.0f}; "
          f"(SiO2-air)^2/(Si-air)^2 = {(ro/rsi)**2:.2f}")
print("   -> at Window A (open trench) fin crest/sides and STI pocket walls are Si/air and SiO2/air: full contrast for CD-SAXS")
