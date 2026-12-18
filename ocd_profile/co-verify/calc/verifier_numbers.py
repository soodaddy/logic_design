"""Co-Verify (2026-12-19) - independent numeric audit of review_dossier.md + review_data.json.

Every number the two documents state that can be recomputed is recomputed here, independently,
and compared with the document value.  Output:
  co-verify/findings/verifier_table.json   full check table (id, section, item, doc, ours, rel_err,
                                           status PASS/WARN/FAIL/N/A, rule, note, source)
  co-verify/findings/verifier.json         protocol-schema findings (FAIL/WARN only), numbers filled
                                           from this script's computations
Run:  .venv/bin/python co-verify/calc/verifier_numbers.py

Status rules (default, overridden per check where stated in `rule`):
  PASS  value reproduced within the document's own rounding (half last digit) or rel <= 1 %
  WARN  1 % < rel <= 10 %, or reproducible only under an unstated assumption, or internally
        consistent but physically/statistically suspicious
  FAIL  rel > 10 %, or the document contradicts itself / its own exit criterion
  N/A   not reproducible from the documents (recorded, not counted as a defect)

Optical-constant data (public-domain refractiveindex.info database, sampled at the grid below by
linear interpolation of the original tables; values embedded for reproducibility):
  c-Si  : D. Franta et al., Appl. Surf. Sci. 421, 405 (2017), FZ c-Si 300 K (main/Si/nk/Franta-300K)
          + this repo's ocdvox.materials (Green 2008 / Aspnes-Studna 1983) for 206-910 nm cross-check
  W     : J. H. Weaver, C. G. Olson, D. W. Lynch, PRB 12, 1293 (1975) (main/W/nk/Weaver)
  TiN   : J. Pflueger, J. Fink, Palik HOC II (1991) (main/TiN/nk/Pfluger), bulk-like TiN
          + this repo's ocdvox.materials ALD TiN (Shkondin 2017, 250-850 nm)
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.stats import chi2 as chi2_dist

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
DOSSIER = os.path.join(ROOT, "co-verify", "review_dossier.md")
DATA = os.path.join(ROOT, "co-verify", "review_data.json")
OUT_TABLE = os.path.join(ROOT, "co-verify", "findings", "verifier_table.json")
OUT_FIND = os.path.join(ROOT, "co-verify", "findings", "verifier.json")
SCRIPT = "co-verify/calc/verifier_numbers.py"

HC = 1239.84193          # eV nm (document uses 1239.84)
NA = 6.02214076e23
M_SI, Z_SI = 28.0855, 14
M_SIO2, Z_SIO2 = 60.0843, 30

D = open(DOSSIER, encoding="utf-8").read()
J = json.load(open(DATA, encoding="utf-8"))

ROWS: list[dict] = []


def q(s: str) -> bool:
    """True if the quoted fragment literally appears in the dossier (provenance of doc values)."""
    return s in D


def rel(doc, ours):
    if doc is None or ours is None:
        return None
    if ours == 0:
        return 0.0 if doc == 0 else float("inf")
    return (float(doc) - float(ours)) / abs(float(ours))


def add(cid, section, item, doc, ours, status=None, rule="default", note="", source="computed",
        decimals=None, quote=None):
    r = rel(doc, ours) if isinstance(doc, (int, float)) and isinstance(ours, (int, float)) else None
    if status is None:
        if r is None:
            status = "N/A"
        else:
            ok_round = decimals is not None and abs(float(doc) - float(ours)) <= 0.5 * 10 ** (-decimals) + 1e-9
            if ok_round or abs(r) <= 0.01:
                status = "PASS"
            elif abs(r) <= 0.10:
                status = "WARN"
            else:
                status = "FAIL"
    row = dict(id=cid, section=section, item=item, doc=doc, ours=ours,
               rel_err=None if r is None else round(r, 5), status=status, rule=rule, note=note,
               source=source)
    if quote is not None:
        row["dossier_quote"] = quote
        row["quote_found"] = q(quote)
    ROWS.append(row)
    return row


def r3(x, n=4):
    return float(np.round(x, n))


# ================================================================================================
# A. photon energy <-> wavelength
# ================================================================================================
ox = J["optical_and_xray_physics"]
ev = lambda nm: HC / nm
nm_ = lambda e: HC / e
add("E-01", "A energy", "IPE 4.25 eV -> cutoff wavelength [nm] (JSON ipe_cutoff_wavelength_nm)",
    ox["ipe_cutoff_wavelength_nm"], r3(nm_(ox["si_sio2_ipe_barrier_eV"]), 3), decimals=1)
add("E-02", "A energy", "dossier 'lambda < 292 nm' for E > 4.25 eV", 292.0, r3(nm_(4.25), 3), decimals=0,
    quote="λ < 292 nm")
add("E-03", "A energy", "320 nm -> eV (JSON window_b_max_photon_energy_eV)",
    ox["window_b_max_photon_energy_eV"], r3(ev(320.0), 4), decimals=3)
add("E-04", "A energy", "dossier 'E < 3.87 eV' at 320 nm", 3.87, r3(ev(320.0), 4), decimals=2,
    quote="E < 3.87 eV < 4.25 eV")
add("E-05", "A energy", "Window B margin below IPE barrier [eV] = 4.25 - E(320 nm)", 0.375,
    r3(4.25 - ev(320.0), 4), decimals=3, note="margin 0.375 eV = 8.8 % of barrier")
k = 6
for b in ox["bands"]:
    if "photon_energy_eV_range" not in b:
        continue
    lo_nm, hi_nm = b["wavelength_nm_range"]
    e_hi, e_lo = ev(lo_nm), ev(hi_nm)
    add(f"E-{k:02d}", "A energy", f"{b['band']} {hi_nm} nm -> eV", b["photon_energy_eV_range"][0], r3(e_lo), decimals=2); k += 1
    add(f"E-{k:02d}", "A energy", f"{b['band']} {lo_nm} nm -> eV", b["photon_energy_eV_range"][1], r3(e_hi), decimals=2); k += 1
# soft X-ray edges (literature: X-ray Data Booklet, LBNL 2009, Table 1-1 electron binding energies:
# Si L3 99.42 eV, L2 99.82 eV; O K 543.1 eV)
add(f"E-{k:02d}", "A energy", "Si L-edge 12.4 nm -> eV (dossier '~100 eV')", 100.0, r3(ev(12.4), 2), decimals=-1,
    quote="Si L-edge (12.4 nm, ~100 eV)"); k += 1
add(f"E-{k:02d}", "A energy", "Si L2,3 edge literature 99.42-99.82 eV -> nm vs doc 12.4 nm", 12.4,
    r3(nm_(99.82), 3), decimals=1, source="literature",
    note=f"L3 99.42 eV -> {nm_(99.42):.3f} nm, L2 99.82 eV -> {nm_(99.82):.3f} nm (X-ray Data Booklet). "
         f"In SiO2 the Si L-edge is chemically shifted to ~105-106 eV ({nm_(105.5):.2f} nm) - that shift, not 12.4 nm itself, is the Si/SiO2 contrast lever"); k += 1
add(f"E-{k:02d}", "A energy", "O K-edge 2.3 nm -> eV vs literature 543.1 eV", 2.3, r3(nm_(543.1), 4),
    decimals=1, source="literature", note=f"2.3 nm = {ev(2.3):.1f} eV; 543.1 eV = {nm_(543.1):.3f} nm (rel {rel(ev(2.3),543.1)*100:+.2f} %)"); k += 1
add(f"E-{k:02d}", "A energy", "hard X-ray 0.07 nm -> keV", None, r3(ev(0.07) / 1e3, 3), status="N/A",
    note=f"0.07 nm = {ev(0.07)/1e3:.2f} keV (Mo K-alpha 17.48 keV = {nm_(17480):.4f} nm); doc gives no keV value"); k += 1
add(f"E-{k:02d}", "A energy", "Si->SiO2 barrier for Si CONDUCTION-band electrons (3.1-3.2 eV) -> nm", "4.25 eV (VB)", f"3.15 eV (CB) = {nm_(3.15):.1f} nm",
    status="WARN", source="literature",
    rule="override: 4.25 eV is the valence-band-electron threshold; CB-electron threshold is lower",
    note=f"Williams, Phys. Rev. 140, A569 (1965): Si VB->SiO2 CB 4.25 eV, Si CB->SiO2 CB ~3.15 eV. "
         f"3.15 eV = {nm_(3.15):.1f} nm, 3.10 eV = {nm_(3.10):.1f} nm; Window B (>=320 nm, <=3.875 eV) and the "
         f"'safe' VIS band edge (380 nm = {ev(380):.3f} eV) are ABOVE the CB-electron barrier by up to {ev(320)-3.15:.2f} eV. "
         "Relevance depends on CB electron density (n+ regions, photo-generated carriers) and photon dose - confidence medium"); k += 1

# ================================================================================================
# B. node table internal consistency
# ================================================================================================
nodes = J["generation_scaling_6f2_bcat"]["nodes"]
NODE = {n["node"].split()[0]: n for n in nodes}
TMU_KEYS = ("wSi", "hFin", "dAct")
for n in nodes:
    tag = n["node"].split()[0]
    dr = n["design_rule_nm"]
    add(f"N-{tag}-1", "B node", f"{tag} wl_pitch = 2 x DR", n["wl_pitch_nm"], 2 * dr, decimals=1)
    add(f"N-{tag}-2", "B node", f"{tag} bl_pitch = 3 x DR", n["bl_pitch_nm"], 3 * dr, decimals=1)
    add(f"N-{tag}-3", "B node", f"{tag} fin_aspect_ratio = H_fin / W_Si", n["fin_aspect_ratio"],
        r3(n["fin_height_hFin_nm"] / n["si_saddle_fin_width_wSi_nm"]), decimals=2)
    add(f"N-{tag}-4", "B node", f"{tag} D_sti = D_act + H_fin", n["sti_recess_dSti_nm"],
        n["active_recess_dAct_nm"] + n["fin_height_hFin_nm"], decimals=1)
    add(f"N-{tag}-5", "B node", f"{tag} trench AR = D_sti / W_bot", n["trench_aspect_ratio_dSti_over_wBot"],
        r3(n["sti_recess_dSti_nm"] / n["wl_cd_bot_nm"]), decimals=1)
    add(f"N-{tag}-6", "B node", f"{tag} 6F2 cell area = wl_pitch x bl_pitch [nm2] vs 6 DR^2",
        n["wl_pitch_nm"] * n["bl_pitch_nm"], 6 * dr * dr, decimals=0,
        note=f"{6*dr*dr:.1f} nm2 = {6*dr*dr*1e-6:.6f} um2")
    rt, w = n["fin_top_radius_rTop_nm"], n["si_saddle_fin_width_wSi_nm"]
    ratio = rt / (w / 2)
    add(f"N-{tag}-7", "B node", f"{tag} R_top / (W_Si/2) (geometric limit 1 = semicircular crest)", None, r3(ratio, 3),
        status="WARN" if ratio >= 0.95 else "PASS",
        rule="WARN if >= 0.95: R_top and W_Si become degenerate (crest fully round)",
        note=f"R_top {rt} nm, W_Si/2 {w/2} nm; vs pre-GOX width W_Si+3.8: {rt/((w+3.8)/2):.3f}")
    has = "tmu_target_nm" in n
    add(f"N-{tag}-8", "B node", f"{tag} tmu_target_nm present", None, None,
        status="PASS" if has else "WARN", rule="dossier says the full 2x->1c TMU table is in JSON",
        note="" if has else "2x-nm node has no tmu_target_nm although dossier §1 says 'full 2x→1c table in review_data.json'",
        quote="full `2x→1c` table in `review_data.json`")

add("G-01", "B node", "arctan(1/2) [deg] vs 26.6", 26.6, r3(math.degrees(math.atan(0.5)), 4), decimals=1)
add("G-02", "B node", "4th MMSE azimuth 116.6 = 26.6 + 90", 116.6, r3(math.degrees(math.atan(0.5)) + 90, 3), decimals=1,
    quote="0°/90°/26.6°/116.6°")
p1c = NODE["1c"]["wl_pitch_nm"]
hx = next(b for b in ox["bands"] if b["band"].startswith("Hard"))
sx = next(b for b in ox["bands"] if b["band"].startswith("Resonant"))
add("G-03", "B node", "pitch/lambda 1c hard X-ray 22/0.07", hx["pitch_over_lambda_1c"], r3(p1c / 0.07, 2), decimals=0)
add("G-04", "B node", "pitch/lambda 1c SXR 22/12.4", sx["pitch_over_lambda_1c_at_12p4nm"], r3(p1c / 12.4, 4), decimals=2)
for tag in ("1a", "1b", "1c"):
    P = NODE[tag]["wl_pitch_nm"]
    mmax = math.floor(P / 12.4)
    both2 = P / 12.4 >= 2.0
    add(f"G-05-{tag}", "B node", f"{tag} SXR 12.4 nm: highest propagating |m| at normal incidence (P={P})", None, mmax,
        status="PASS" if tag != "1c" else "WARN",
        rule="1c: JSON claims m=+-1,+-2 propagating; dossier claims m=+-1",
        note=f"P/lambda={P/12.4:.3f}; m=+2 and m=-2 propagate simultaneously only if P/lambda>=2 (in-plane): {both2}. "
             "At 1c only one sign of |m|=2 can propagate (oblique incidence), never both")
w_top = [n["sti_recess_dSti_nm"] / n["wl_cd_top_nm"] for n in nodes]
w_bot = [n["sti_recess_dSti_nm"] / n["wl_cd_bot_nm"] for n in nodes]
add("G-06", "B node", "dossier AR_trench lower end '6.5' vs JSON D_sti/W_bot (2x)", 6.5, r3(w_bot[0], 3),
    quote="AR_trench = D_sti / W_WL ≈ 6.5 → 9.7",
    note=f"D_sti/W_top 2x = {w_top[0]:.2f}; no definition in JSON reproduces 6.5")
add("G-07", "B node", "dossier AR_trench upper end '9.7' vs JSON D_sti/W_bot (1c)", 9.7, r3(w_bot[-1], 3),
    note=f"9.7 matches D_sti/W_top 1c = {w_top[-1]:.2f} (top CD), but JSON field is D_sti/W_bot = {w_bot[-1]:.2f}")
add("G-08", "B node", "dossier AR_fin 1.85 (2x)", 1.85, r3(36 / 19.5), decimals=2, quote="1.85 → 2.80")
add("G-09", "B node", "dossier AR_fin 2.80 (1c)", 2.80, r3(21 / 7.5), decimals=2)
hf = [n["fin_height_hFin_nm"] for n in nodes]
add("G-10", "B node", "dossier H_fin range '21–36 nm' vs node table min/max", "21-36", f"{min(hf)}-{max(hf)}",
    status="PASS" if (min(hf), max(hf)) == (21, 36) else "FAIL", quote="H_fin = 21–36 nm",
    note="worked example A_shallow uses 18 nm (outside, intended excursion)")
# dossier §1 key-parameter values vs JSON (1a/1b/1c)
dmap = {"W_Si": ("si_saddle_fin_width_wSi_nm", [10.8, 9.0, 7.5], "`10.8 nm (1a) → 9.0 nm (1b) → 7.5 nm (1c)`"),
        "H_fin": ("fin_height_hFin_nm", [27, 24, 21], "`27 nm (1a) → 24 nm (1b) → 21 nm (1c)`"),
        "D_act": ("active_recess_dAct_nm", [115, 110, 105], "`115 → 110 → 105 nm`"),
        "R_top": ("fin_top_radius_rTop_nm", [4.8, 4.5, 3.7], "`4.8 → 4.5 → 3.7 nm`")}
for pname, (key, vals, qt) in dmap.items():
    for tag, v in zip(("1a", "1b", "1c"), vals):
        add(f"G-11-{pname}-{tag}", "B node", f"dossier §1 {pname} {tag} vs JSON", v, NODE[tag][key], decimals=1, quote=qt)
tq = {"wSi": ([0.30, 0.20, 0.15], "**`0.30 → 0.20 → 0.15 nm`**"), "hFin": ([0.60, 0.45, 0.35], "**`0.60 → 0.45 → 0.35 nm`**"),
      "dAct": ([0.80, 0.70, 0.60], "**`0.80 → 0.70 → 0.60 nm`**")}
for pk, (vals, qt) in tq.items():
    for tag, v in zip(("1a", "1b", "1c"), vals):
        add(f"G-12-{pk}-{tag}", "B node", f"dossier TMU {pk} {tag} vs JSON tmu_target", v, NODE[tag]["tmu_target_nm"][pk],
            decimals=2, quote=qt)
add("G-13", "B node", "TMU sigma level (1σ / 3σ / 2σ) stated?", None, None, status="WARN",
    rule="TMU spec without sigma convention cannot be compared with '3σ_CRLB <= 0.7 TMU' or 'TTTM 3σ < 0.25'",
    note="neither the dossier §1 table nor JSON tmu_target_nm states the sigma level")

# ================================================================================================
# C. ISSG Si consumption Delta W_Si
# ================================================================================================
pv = J["process_variation_and_hidden_layers"]
dw = pv["issg_oxidation_si_consumption_delta_wSi_nm"]
add("W-01", "C dWSi", "dossier ΔW_Si -3.8 vs JSON mean", -3.8, dw["mean"], decimals=1, quote="ΔW_Si ≈ -3.8 ± 0.2 nm")
lo, hi = dw["range"]
sig = dw["variation_3sigma"] / 3
add("W-02", "C dWSi", "JSON ΔW_Si range width / σ (σ = 3σ/3 = 0.0667 nm)", None, r3((hi - lo) / sig, 2),
    status="FAIL", rule="range [-5.2,-3.6] spans 24σ and mean sits 0.2 nm from one end -> range and 3σ cannot describe the same distribution",
    note=f"(mean-lo)/σ = {(dw['mean']-lo)/sig:.1f}, (hi-mean)/σ = {(hi-dw['mean'])/sig:.1f}")
for n in nodes[3:]:   # 1a, 1b, 1c: the ΔW_Si budget is discussed for these nodes only
    tag = n["node"].split()[0]
    arch_minus = n["active_arch_width_nm"] - n["si_saddle_fin_width_wSi_nm"]
    ox_cons = 2 * 0.44 * n["gate_ox_physical_nm"]
    add(f"W-03-{tag}", "C dWSi", f"{tag} |ΔW_Si| JSON 3.8 vs node table active_arch_width - W_Si", 3.8, r3(arch_minus, 3),
        rule="FAIL if differs > 10 %", note=f"arch {n['active_arch_width_nm']} - W_Si {n['si_saddle_fin_width_wSi_nm']}")
    add(f"W-04-{tag}", "C dWSi", f"{tag} |ΔW_Si| 3.8 vs 2 x 0.44 x t_ox (two sidewalls, t_ox = gate_ox_physical {n['gate_ox_physical_nm']} nm)",
        3.8, r3(ox_cons, 3), source="computed",
        status="PASS" if abs(rel(3.8, ox_cons)) <= 0.05 else "FAIL",
        rule="PASS within 5 % (0.44-0.46 consumption ratio uncertainty), FAIL > 10 % otherwise WARN",
        note="0.44 = Si thickness consumed per unit SiO2 grown (density/molar-volume ratio, Deal-Grove; literature 0.44-0.46)")
    wpre = n["si_saddle_fin_width_wSi_nm"] + 3.8
    add(f"W-05-{tag}", "C dWSi", f"{tag} implied pre-GOX fin width W_Si+3.8 vs active_arch_width", n["active_arch_width_nm"], r3(wpre, 2),
        status="FAIL" if wpre > n["active_arch_width_nm"] else "PASS",
        rule="FAIL if fin before oxidation would be wider than the active arch it is cut from",
        note=f"W_pre/DR = {wpre/n['design_rule_nm']:.2f}")
add("W-06", "C dWSi", "dossier 'bare 4–5 nm ISSG GateOx' vs JSON gate_ox_physical 1a", 5.8, 4.5, status="WARN",
    rule="1a/1x/1y/2x gate_ox (5.8-7.5 nm) outside the '4–5 nm' quoted in §2 #3", quote="bare `4–5 nm` ISSG GateOx",
    note="1b 5.0 and 1c 4.2 are inside; 2x 7.5, 1x 7.0, 1y 6.5, 1a 5.8 are not")
add("W-07", "C dWSi", "JSON range lower end -5.2 vs 2x0.44x5.9 (1a-like oxide)", 5.2, r3(2 * 0.44 * 5.9, 3), decimals=1,
    note="range [-5.2,-3.6] = 2x0.44x[5.9, 4.1] nm oxide: looks like a node span (1a..1c), not a within-node variation")

# ================================================================================================
# D. X-ray electron density contrast
# ================================================================================================
def rho_e(dens, Z, M):
    return dens * NA * Z / M * 1e-24  # e/A^3


rs = rho_e(2.33, Z_SI, M_SI)
ro = rho_e(2.20, Z_SIO2, M_SIO2)
add("X-01", "D xray", "Si electron density 2.33 g/cm3 [e/A3]", 0.70, r3(rs, 4), decimals=2, quote="`ρ_e = 0.70 e/Å³`")
add("X-02", "D xray", "SiO2 electron density 2.20 g/cm3 [e/A3]", 0.66, r3(ro, 4), decimals=2, quote="(`0.66 e/Å³`)")
ratio = (rs - ro) ** 2 / rs ** 2
ratio_rounded = (0.70 - 0.66) ** 2 / 0.70 ** 2
add("X-03", "D xray", "(Δρ)^2 Si/SiO2 over Si/air (claimed ~1/200 = 0.005)", 1 / 200, r3(ratio, 6), status="WARN",
    rule="override: rel -41 %, but error direction makes the doc's 'poor contrast' conclusion stronger, not weaker",
    note=f"exact = 1/{1/ratio:.1f}; from the doc's own rounded 0.70/0.66 = 1/{1/ratio_rounded:.1f}", quote="`~1/200` relative contrast")
for dens, lab in ((2.0, "SOD 2.0"), (2.1, "SOD 2.1"), (2.27, "thermal oxide 2.27")):
    rx = rho_e(dens, Z_SIO2, M_SIO2)
    rr = (rs - rx) ** 2 / rs ** 2
    add(f"X-04-{dens}", "D xray", f"(Δρ)^2 ratio with {lab} g/cm3 STI fill", 1 / 200, r3(rr, 6), status="WARN",
        rule="sensitivity: single quoted number hides a >30x spread over realistic oxide densities",
        note=f"rho_e={rx:.4f} e/A3, contrast = 1/{1/rr:.1f} ({rr/ratio:.2f}x the 2.20 g/cm3 value)")
add("X-05", "D xray", "Window A geometry: fraction of fin sidewall that faces air (H_fin/(H_fin)) above STI recess", None, 1.0,
    status="WARN", rule="Window A is a 'bare open trench, n = 1' (dossier Step 1): the H_fin-tall saddle-fin sidewalls are Si/air, not Si/SiO2",
    note=f"1a: fin sidewalls exposed from D_act=115 to D_sti=142 nm (27 nm) -> Si/air contrast {rs**2:.3f} (e/A3)^2 = {1/ratio:.0f}x the Si/SiO2 value; "
         f"the doc's 'Si/SiO2' premise applies only below D_sti / outside the WL trench", quote="Pre-GOX bare open trench, `n = 1`")
add("X-06", "D xray", "SXR 'orders of magnitude / ~100x+' Si/SiO2 contrast boost", None, None, status="N/A",
    note="needs CXRO/Henke f1,f2 near 99-106 eV; not recomputed here")

# ================================================================================================
# E. optical constants: skin depths, metal transmission, Si permittivity
# ================================================================================================
GRID = np.array([150, 160, 170, 180, 190, 200, 220, 240, 250, 260, 270, 280, 290, 300, 320, 350, 380, 400, 450,
                 500, 600, 633, 700, 780, 800, 900, 1000, 1100, 1200, 1400, 1700], float)
SI_FRANTA = np.array([(0.5759, 1.8331), (0.6395, 1.9761), (0.6584, 2.1608), (0.7483, 2.3811), (0.8709, 2.5764),
    (0.9943, 2.7586), (1.2793, 3.1498), (1.6409, 3.3499), (1.645, 3.6028), (1.741, 4.0087), (2.0719, 4.657),
    (2.9518, 5.1895), (4.3314, 5.1871), (4.9986, 4.1355), (5.0469, 3.2916), (5.4469, 2.9421), (6.5727, 0.9338),
    (5.607, 0.3355), (4.6865, 0.1027), (4.2964, 0.0536), (3.9427, 0.0209), (3.8747, 0.0155), (3.773, 0.0095),
    (3.6927, 0.0066), (3.6774, 0.0061), (3.6179, 0.0027), (3.5757, 0.0005), (3.5455, 0.0), (3.5236, 0.0),
    (3.4941, 0.0), (3.4688, 0.0)])
W_WEAVER = np.array([(0.9321, 1.8355), (0.9192, 2.0744), (0.9719, 2.3704), (1.0911, 2.6413), (1.2603, 2.9349),
    (1.4783, 3.2382), (2.335, 3.69), (3.2894, 3.208), (3.3442, 2.8182), (3.2974, 2.5537), (3.2235, 2.3963),
    (3.1445, 2.3354), (3.0553, 2.3135), (3.0012, 2.3469), (2.9768, 2.4882), (3.1833, 2.6743), (3.4589, 2.5473),
    (3.4069, 2.4159), (3.3149, 2.516), (3.4017, 2.6796), (3.5576, 2.8607), (3.6245, 2.9128), (3.8683, 2.8803),
    (3.7794, 2.7336), (3.6722, 2.7399), (3.177, 3.058), (2.9742, 3.4029), (2.978, 3.953), (3.1023, 4.3077),
    (3.1231, 4.4579), (2.1242, 5.3098)])
TIN_PFL = np.array([(1.3251, 1.508), (1.4188, 1.5543), (1.4958, 1.6039), (1.5799, 1.6443), (1.6828, 1.659),
    (1.7836, 1.6892), (1.9997, 1.6601), (2.1827, 1.5754), (2.2544, 1.5284), (2.2762, 1.4702), (2.298, 1.412),
    (2.3048, 1.3604), (2.2932, 1.317), (2.2816, 1.2735), (2.2406, 1.1915), (2.1524, 1.0762), (1.9654, 1.0513),
    (1.83, 1.0445), (1.5001, 1.311), (1.204, 1.6844), (1.3007, 2.5231), (1.3517, 2.761), (1.5138, 3.124),
    (1.7073, 3.5575), (1.7557, 3.6659), (1.9745, 4.0284), (2.185, 4.326), (2.3955, 4.6237), (2.606, 4.9213),
    (2.9263, 5.4545), (3.3691, 6.2313)])


def dI(lam, kk):  # intensity 1/e penetration depth  lambda/(4 pi k)
    return lam / (4 * np.pi * kk)


def band(tab, a, b):
    m = (GRID >= a) & (GRID <= b) & (tab[:, 1] > 0)
    d = dI(GRID[m], tab[m, 1])
    return float(d.min()), float(d.max()), GRID[m][np.argmin(d)], GRID[m][np.argmax(d)]


wI = band(W_WEAVER, 150, 1000)
tI = band(TIN_PFL, 150, 1000)
# repo ALD TiN and Rakic W (250-850 nm) cross-check
try:
    from ocdvox import materials as MAT
    g2 = np.arange(250, 851, 10.0)
    tin_repo = dI(g2, MAT.nk("TiN", g2).imag)
    w_repo = dI(g2, MAT.nk("W", g2).imag)
    si_repo = MAT.nk("Si", np.array([260.0, 275.0, 280.0]))
    REPO = dict(tin_min=float(tin_repo.min()), tin_max=float(tin_repo.max()), w_min=float(w_repo.min()),
                w_max=float(w_repo.max()), si260=complex(si_repo[0] ** 2), si275=complex(si_repo[1] ** 2))
except Exception as e:  # pragma: no cover
    REPO = {"error": str(e)}

add("M-01", "E optics", "δ_p(W) 150–1000 nm: doc 6–12 nm vs Weaver intensity depth λ/4πk", "6-12",
    f"{wI[0]:.1f}-{wI[1]:.1f} (min@{wI[2]:.0f}, max@{wI[3]:.0f} nm)", status="FAIL",
    rule="FAIL: doc upper bound 12 nm vs data max differs > 10 %", source="literature",
    note=f"amplitude depth (λ/2πk) = {2*wI[0]:.1f}-{2*wI[1]:.1f} nm; repo Rakic W 250-850 nm intensity depth "
         f"{REPO.get('w_min', float('nan')):.1f}-{REPO.get('w_max', float('nan')):.1f} nm", quote="`δ_p(W) ≈ 6–12 nm`")
add("M-02", "E optics", "δ_p(TiN) 150–1000 nm: doc 12–20 nm vs Pflüger intensity depth", "12-20",
    f"{tI[0]:.1f}-{tI[1]:.1f} (min@{tI[2]:.0f}, max@{tI[3]:.0f} nm)", status="FAIL", source="literature",
    rule="FAIL: data range differs > 10 % at both ends",
    note=f"repo ALD TiN (Shkondin) 250-850 nm intensity depth {REPO.get('tin_min', float('nan')):.1f}-{REPO.get('tin_max', float('nan')):.1f} nm",
    quote="`δ_p(TiN) ≈ 12–20 nm`")
# round-trip transmission, both interpretations
TCASE = []
for mat, (dlo, dhi) in (("W", (6, 12)), ("TiN", (12, 20))):
    for d in (40, 80):
        for interp, fac in (("delta=intensity depth: T=exp(-2d/δ)", 2), ("delta=amplitude depth: T=exp(-4d/δ)", 4)):
            Tworst = math.exp(-fac * d / dhi)
            Tbest = math.exp(-fac * d / dlo)
            TCASE.append((mat, d, interp, Tworst, Tbest))
            add(f"M-03-{mat}-{d}-{fac}", "E optics", f"{mat} d={d} nm, {interp}, worst δ={dhi}", 1e-4, Tworst,
                status="PASS" if Tworst < 1e-4 else "FAIL", rule="claim: round-trip transmission < 0.01 % (1e-4)",
                note=f"T_worst={Tworst*100:.3g} %, T_best(δ={dlo})={Tbest*100:.3g} %", quote="round-trip transmission `< 0.01%`")
# with literature data
Tlit = []
for mat, tab in (("W", W_WEAVER), ("TiN", TIN_PFL)):
    m = (GRID >= 150) & (GRID <= 1000)
    T40 = np.exp(-2 * 40 * 4 * np.pi * tab[m, 1] / GRID[m])
    T80 = np.exp(-2 * 80 * 4 * np.pi * tab[m, 1] / GRID[m])
    i = int(np.argmax(T40))
    Tlit.append((mat, float(T40.max()), float(GRID[m][i]), float(T80.max())))
    add(f"M-04-{mat}", "E optics", f"{mat} literature n,k: max round-trip exp(-2d·4πk/λ) over 150–1000 nm, d=40 nm", 1e-4,
        float(T40.max()), status="PASS" if T40.max() < 1e-4 else "FAIL", source="literature",
        note=f"max at {GRID[m][i]:.0f} nm = {T40.max()*100:.3g} %; d=80 nm max {T80.max()*100:.3g} %. Bulk absorption only (interface reflection would lower T further, but the claim is stated as a skin-depth bound)")
# entrance/exit interface factor (normal-incidence air/metal (1-R)^2) at the wavelength of max transmission
for mat, tab, lam in (("W", W_WEAVER, 1000.0), ("TiN", TIN_PFL, 400.0)):
    nn, kk_ = tab[GRID == lam][0]
    R = ((nn - 1) ** 2 + kk_ ** 2) / ((nn + 1) ** 2 + kk_ ** 2)
    Tb = math.exp(-2 * 40 * 4 * math.pi * kk_ / lam)
    add(f"M-04b-{mat}", "E optics", f"{mat} at {lam:.0f} nm, d=40 nm: bulk T x (1-R)^2 interface factor", 1e-4, Tb * (1 - R) ** 2,
        status="PASS" if Tb * (1 - R) ** 2 < 1e-4 else "FAIL", source="literature",
        note=f"R={R:.3f}, (1-R)^2={(1-R)**2:.3f}, bulk {Tb*100:.3g} % -> {Tb*(1-R)**2*100:.3g} % (still ignores the metal/Si back-reflection < 1)")
# Si skin depths (JSON)
vuv = next(b for b in ox["bands"] if b["band"] == "VUV")
duv = next(b for b in ox["bands"] if b["band"] == "DUV")
sv = band(SI_FRANTA, 150, 190)
sd = band(SI_FRANTA, 190, 380)
add("M-05", "E optics", "c-Si VUV 150–190 nm skin depth: JSON vs Franta λ/4πk", str(vuv["cSi_skin_depth_nm_approx"]),
    f"{sv[0]:.2f}-{sv[1]:.2f}", status="FAIL" if abs(rel(vuv["cSi_skin_depth_nm_approx"][0], sv[0])) > 0.10 else "WARN",
    source="literature", note=f"amplitude depth {2*sv[0]:.1f}-{2*sv[1]:.1f} nm; neither convention gives 4.0-5.5")
add("M-06", "E optics", "c-Si DUV 190–380 nm skin depth: JSON vs Franta", str(duv["cSi_skin_depth_nm_approx"]),
    f"{sd[0]:.2f}-{sd[1]:.2f} (min@{sd[2]:.0f}, max@{sd[3]:.0f} nm)", status="WARN", source="literature",
    rule="WARN: lower end within 10 %, upper end (380 nm, k drops past E1) ~2x larger than 15 nm",
    note="Green 2008 at 380 nm: k=0.946 -> 31.9 nm")
wv = band(W_WEAVER, 150, 190)
tv = band(TIN_PFL, 150, 190)
add("M-07", "E optics", "W VUV skin depth JSON vs Weaver", str(vuv["w_skin_depth_nm_approx"]), f"{wv[0]:.2f}-{wv[1]:.2f}",
    status="PASS" if abs(rel(vuv["w_skin_depth_nm_approx"][1], wv[1])) <= 0.10 else "WARN", source="literature",
    rule="PASS if both ends within 10 %; WARN otherwise")
add("M-08", "E optics", "TiN VUV skin depth JSON vs Pflüger", str(vuv["tin_skin_depth_nm_approx"]), f"{tv[0]:.2f}-{tv[1]:.2f}",
    status="FAIL", source="literature", rule="> 10 % at both ends",
    note=f"amplitude convention {2*tv[0]:.1f}-{2*tv[1]:.1f} nm: claim lies between conventions -> definition of δ_p unstated")
# Re(eps_Si) < 0 region
eps1 = SI_FRANTA[:, 0] ** 2 - SI_FRANTA[:, 1] ** 2
neg = GRID[eps1 < 0]
# finer crossing estimate with Franta grid points 290/300
x0 = 290 + 10 * (0 - eps1[GRID == 290][0]) / (eps1[GRID == 300][0] - eps1[GRID == 290][0])
add("M-09", "E optics", "Re(ε_Si)<0 wavelength region: JSON '~200–290 nm'", "200-290",
    f"{neg.min():.0f}(grid start)-{x0:.0f}", status="WARN", source="literature",
    rule="region extends through the whole VUV band (150-190 nm), not only DUV",
    note=f"ε1(150 nm) = {eps1[0]:.2f}, ε1(190 nm) = {eps1[GRID==190][0]:.2f}; zero crossing ≈ {x0:.0f} nm")
e260 = complex(SI_FRANTA[GRID == 260][0][0], SI_FRANTA[GRID == 260][0][1]) ** 2
claimed = complex(-20, 24)
add("M-10", "E optics", "ε_Si near 260 nm: JSON -20+24i vs Franta/Green", "-20+24i", f"{e260.real:.1f}{e260.imag:+.1f}i",
    status="FAIL", source="literature", rule="|Δε|/|ε| > 10 %",
    note=f"|Δε|/|ε_data| = {abs(claimed-e260)/abs(e260):.2f}; repo Green 2008: 260 nm {REPO.get('si260', 0):.1f}, "
         f"275 nm {REPO.get('si275', 0):.1f} (the quoted value matches ~275 nm)")
add("M-11", "E optics", "c-Si k≈0 above 1100 nm", 0.0, float(SI_FRANTA[GRID == 1100][0][1]), decimals=3, source="literature",
    note=f"Eg 1.12 eV = {nm_(1.12):.0f} nm; k(1000 nm) = {SI_FRANTA[GRID==1000][0][1]}")

# ================================================================================================
# F. underdetermination, EMT
# ================================================================================================
add("U-01", "F dof", "~6,600x = 1e5 / 15", 6600, r3(1e5 / 15, 1), status="PASS",
    rule="'~' approximate: 6,667 truncated to 6,600 (1.0 %); reproducible only with the unstated denominator 15", quote="`~6,600×` underdetermined")
add("U-02", "F dof", "1e5 / (10..25) stated DOF range", "6600", f"{1e5/25:.0f}-{1e5/10:.0f}", status="WARN",
    rule="stated DOF range 10-25 gives 4,000-10,000x; single value 6,600 hides a 2.5x span",
    note=f"geometric mean of 10 and 25 = {math.sqrt(250):.2f} -> {1e5/math.sqrt(250):.0f}x")
cellA = 6 * 14.0 ** 2
vol = cellA * NODE["1a"]["sti_recess_dSti_nm"]
add("U-03", "F dof", "1a voxel count per 6F2 cell x D_sti at 1.0 / 1.5 nm", 1e5, r3(vol / 1.0, 0), status="PASS",
    rule="PASS if 1e5 lies between the 1.0 and 1.5 nm voxel counts",
    note=f"cell {cellA:.0f} nm2 x {NODE['1a']['sti_recess_dSti_nm']} nm = {vol:.0f} nm3 -> {vol:.0f} (1 nm) / {vol/3.375:.0f} (1.5 nm) voxels")
add("U-04", "F dof", "'zero gradient (∂M/∂W=0) for 0.1–0.4 nm shifts' with 1–1.5 nm voxels", None,
    "shift/voxel = 0.07-0.40", status="WARN",
    rule="true only for binary occupancy; partial-volume (fractional) voxels have nonzero gradient (this repo's voxel.py uses fractions)",
    quote="zero gradient (`∂M/∂W = 0`) for `0.1–0.4 nm` shifts")
for tag in ("1a", "1b", "1c"):
    P = NODE[tag]["wl_pitch_nm"]
    lmin = P / 0.07
    frac = (1700 - lmin) / (1700 - 150)
    add(f"F-01-{tag}", "F EMT", f"{tag} P={P} nm: λ above which P/λ<0.07", None, r3(lmin, 1), status="PASS",
        note=f"P/λ over 150-1700 nm = {P/150:.3f}-{P/1700:.4f}; fraction of band in 'quasi-static EMT' = {frac*100:.1f} %; "
             f"zero-order-only (P/λ<0.5) everywhere: {P/150 < 0.5}")
A_fin = {t: NODE[t]["si_saddle_fin_width_wSi_nm"] * NODE[t]["fin_height_hFin_nm"] for t in ("1a", "1b", "1c")}
add("F-03", "F EMT", "fin cross-section W_Si x H_fin [nm2] 1a/1b/1c and ratio to 1a (signal-volume proxy)", None,
    f"{A_fin['1a']:.1f}/{A_fin['1b']:.1f}/{A_fin['1c']:.1f} = 1/{A_fin['1b']/A_fin['1a']:.3f}/{A_fin['1c']/A_fin['1a']:.3f}",
    status="N/A", note="fin volume fraction per cell: " + "/".join(
        f"{A_fin[t]*NODE[t]['design_rule_nm']/(6*NODE[t]['design_rule_nm']**2*NODE[t]['sti_recess_dSti_nm'])*100:.3f} %" for t in ("1a", "1b", "1c"))
        + " (W x H x DR-long segment / cell volume; rough)")
add("F-02", "F EMT", "EMT 'physical wall' at 1b/1c but not 1a: P/λ change 1a->1b / 1a->1c", None,
    f"{28/25:.3f} / {28/22:.3f}", status="WARN",
    rule="the EMT threshold λ moves only 400 -> 357 -> 314 nm; the doc's 1a PASS vs 1c FAIL is not a P/λ regime change",
    quote="quasi-static EMT (`P/λ < 0.07`)")

# ================================================================================================
# G. worked example (demo)
# ================================================================================================
we = J["worked_example_cases_1a"]
A_, B_, C_ = we["cases"]
lin_keys = ["delta_M13_vs_27nm", "fringe_shift_nm", "tcad_delta_Vth_mV", "tcad_delta_Ion_pct", "row_hammer_pge_mV",
            "etcher_sti_r2r_correction_sec"]
res = {kk: A_[kk] + C_[kk] - 2 * B_[kk] for kk in lin_keys}
add("X-D-01", "G demo", "second difference f(18)+f(36)-2f(27) for 6 outputs (exact linearity test)", None,
    max(abs(v) for v in res.values()), status="WARN",
    rule="exact antisymmetry (residual 0 in 6 outputs) => linear surrogate; physical M13/Vth/Ion are nonlinear in H_fin over ±9 nm",
    note=json.dumps(res))
lg = math.log(A_["gidl_multiplier"]) + math.log(C_["gidl_multiplier"])
add("X-D-02", "G demo", "GIDL multiplier log-symmetry ln(0.26)+ln(3.8)", 0.0, r3(lg, 4), status="PASS",
    note=f"per-nm factor deep {C_['gidl_multiplier']**(1/9):.4f}, shallow {(1/A_['gidl_multiplier'])**(1/9):.4f} -> +{(C_['gidl_multiplier']**(1/9)-1)*100:.1f} %/nm (doc +10–25 %/nm)")
add("X-D-03", "G demo", "PGE slope [mV/nm] vs dossier +3–8 mV/nm", "3-8", r3(C_["row_hammer_pge_mV"] / 9, 3), status="PASS")
add("X-D-04", "G demo", "est_3sigma_crlb_hFin 18/27/36 nm", "0.44/0.44/0.47", "equal at 18 & 27, +6.8 % at 36", status="WARN",
    rule="a linear surrogate (X-D-01) has a constant Jacobian -> CRLB should be identical at all three; a nonlinear one should differ at 18 as well")
for c in we["cases"]:
    add(f"X-D-05-{c['case_id']}", "G demo", f"{c['case_id']} D_sti = D_act + H_fin", c["dSti_nm"], c["dAct_nm"] + c["hFin_nm"], decimals=1)
    rest = c["adaptive_rcwa_slices"]["total"] - c["adaptive_rcwa_slices"]["fin_sidewall"]
    add(f"X-D-06-{c['case_id']}", "G demo", f"{c['case_id']} slices: total in 25–45, non-fin slices, nm per fin slice", 24, rest,
        status="PASS" if 25 <= c["adaptive_rcwa_slices"]["total"] <= 45 and rest == 24 else "WARN",
        note=f"fin sidewall {c['hFin_nm']/c['adaptive_rcwa_slices']['fin_sidewall']:.2f} nm/slice (doc: 5–10 nm on straight walls)")
add("X-D-07", "G demo", "etcher STI correction ±2 s for ±9 nm -> implied rate", None, 4.5, status="N/A",
    note="4.5 nm/s; 1 s granularity = 4.5 nm = 7.5x the 1a H_fin TMU 0.60 (demo integer rounding)")

ex = we["demo_6d_map_inversion_sample_seed42"]
P6 = {p["param"]: p for p in ex["parameters"]}
for p in ex["parameters"]:
    add(f"X-I-{p['param']}", "G demo", f"{p['param']} error = inferred - true", p["error_nm"], r3(p["inferred_nm"] - p["true_nm"], 4), decimals=2)
add("X-I-c1", "G demo", "constraint D_sti = D_act + H_fin (inferred)", P6["D_sti"]["inferred_nm"],
    r3(P6["D_act"]["inferred_nm"] + P6["H_fin"]["inferred_nm"], 3), decimals=2, rule="within 0.01 nm display rounding",
    note="D_sti is linearly dependent on D_act, H_fin -> '6D' has 5 independent geometric+liner DOF")
sH, sA, sS = (P6[x]["crlb_3sigma_nm"] for x in ("H_fin", "D_act", "D_sti"))
rHA = (sS ** 2 - sH ** 2 - sA ** 2) / (2 * sH * sA)
add("X-I-c2", "G demo", "implied corr(H_fin, D_act) from CRLB(D_sti)^2 = CRLB_H^2 + CRLB_A^2 + 2 r CRLB_H CRLB_A", None, r3(rHA, 3),
    status="PASS" if abs(rHA) <= 1 else "FAIL", rule="|r| <= 1 required; also exit gate |r(H_fin,D_act)| < 0.75")
errs = np.array([p["error_nm"] for p in ex["parameters"]])
rms6 = float(np.sqrt(np.mean(errs ** 2)))
rms5 = float(np.sqrt(np.mean(errs[:5] ** 2)))
rms4 = float(np.sqrt(np.mean(errs[:4] ** 2)))
add("X-I-rms", "G demo", "rms_3d_geom_error_nm 0.10 vs RMS of the 6 parameter errors", ex["rms_3d_geom_error_nm"], r3(rms6, 4),
    status="WARN", decimals=2, rule="definition unstated; reproduced only as RMS of 5 params (excl. t_dmg)",
    note=f"RMS6 {rms6:.4f}, RMS5(no t_dmg) {rms5:.4f}, RMS4(H,W,Dact,Dsti) {rms4:.4f}")
z = np.array([p["error_nm"] / (p["crlb_3sigma_nm"] / 3) for p in ex["parameters"]])
chi_e = float(np.sum(z ** 2))
add("X-I-z", "G demo", "Σ(error/σ_CRLB)^2 over 6 params (expect ~6)", None, r3(chi_e, 3), status="PASS",
    note=f"z = {np.round(z,2).tolist()}; p = {chi2_dist.sf(chi_e, 6):.2f} -- consistent, but n=1 sample (seed 42) cannot validate CRLB calibration")
cr = ex["chi2_red"]
pv_txt = "; ".join(f"N_dof={nd}: p={chi2_dist.sf(cr*nd, nd):.1e} ({(cr-1)/math.sqrt(2/nd):.1f}σ)" for nd in (50, 200, 1000))
add("X-I-chi2", "G demo", "chi2_red 1.62: probability under a correct model", 1.0, cr, status="WARN",
    rule="chi2_red 1.62 rejects the model or the noise model at any N_dof >= ~50",
    note=pv_txt)
snr = cr / (1 - ex["spectrum_R2"])
add("X-I-R2", "G demo", "R² 0.9987 & chi2_red 1.62 -> implied signal variance / noise variance", None, r3(snr, 1), status="WARN",
    rule="R² measures fraction of signal variance, not adequacy; implied signal std / noise std = sqrt",
    note=f"Var(M)/σ² ≈ chi2_red/(1-R²) = {snr:.0f} -> signal/noise std {math.sqrt(snr):.1f}. Project precedent: results/closure.json ml_refined R² median 0.9996 with χ² median 34.85")
infl = math.sqrt(cr)
add("X-I-seed", "G demo", "number of noise realisations behind CRLB/error claims", None, 1, status="WARN",
    rule="single seed (42): no coverage / bias statistics")
for p in ex["parameters"]:
    gate = 0.7 * p["spec_1a_nm"]
    add(f"X-G-{p['param']}", "G demo", f"exit gate 3σ_CRLB <= 0.7·spec: {p['param']} {p['crlb_3sigma_nm']} vs {gate:.3f}",
        gate, p["crlb_3sigma_nm"], status="PASS" if p["crlb_3sigma_nm"] <= gate + 1e-12 else "FAIL",
        rule="Step 5 exit criterion applied to the demo's own CRLB",
        note=f"CRLB/spec = {p['crlb_3sigma_nm']/p['spec_1a_nm']:.3f}; with chi2_red inflation sqrt(1.62)={infl:.3f}: "
             f"{p['crlb_3sigma_nm']*infl:.3f} nm ({p['crlb_3sigma_nm']*infl/p['spec_1a_nm']:.2f} of spec)")
add("X-S-1", "G demo", "demo spec_1a W/H/Dact vs node tmu_target 1a", "0.30/0.60/0.80",
    f"{NODE['1a']['tmu_target_nm']['wSi']}/{NODE['1a']['tmu_target_nm']['hFin']}/{NODE['1a']['tmu_target_nm']['dAct']}", status="PASS")
add("X-S-2", "G demo", "demo spec_1a for D_sti/R_top/t_dmg (0.90/0.50/0.45) defined elsewhere?", None, None, status="WARN",
    rule="specs appear only in the demo; no node-table or dossier source")
add("X-S-3", "G demo", "demo R_top true vs node table 1a R_top", NODE["1a"]["fin_top_radius_rTop_nm"], P6["R_top"]["true_nm"],
    rule="FAIL if > 10 %", note="dossier §1 and JSON node table: 4.8 nm; demo 'nominal 1a': 4.20 nm")
add("X-S-4", "G demo", "demo nominal W_Si / D_act / H_fin vs node table 1a", "10.8/115/27",
    f"{P6['W_Si']['true_nm']}/{P6['D_act']['true_nm']}/{P6['H_fin']['true_nm']}", status="PASS")
add("X-S-5", "G demo", "demo CRLB vs track A 1a projection (W_Si / H_fin)", "0.24/0.46",
    f"{P6['W_Si']['crlb_3sigma_nm']}/{P6['H_fin']['crlb_3sigma_nm']}", status="WARN",
    rule="W matches; H 0.44 vs 0.46 (4.5 %): projection 'TMU' appears to equal a CRLB (precision), not a total TMU")

# ================================================================================================
# H. track projections and exit gate
# ================================================================================================
tp = J["track_performance_projections"]
for trk, tname in (("track_A_pure_optical_mmse_sr", "A"), ("track_B_with_resonant_sxr_12p4nm", "B")):
    for tag in ("1a", "1b", "1c"):
        v = tp[trk][tag]
        spec = NODE[tag]["tmu_target_nm"]
        claims_pass = v["verdict"].upper().startswith("PASS")
        for pk, sk in (("wSi_tmu_nm", "wSi"), ("hFin_tmu_nm", "hFin")):
            ratio_ = v[pk] / spec[sk]
            gate_ok = ratio_ <= 0.7 + 1e-9
            if claims_pass and not gate_ok:
                st = "FAIL"
            else:
                st = "PASS"
            add(f"T-{tname}-{tag}-{sk}", "H track", f"track {tname} {tag} {sk}: TMU/spec, gate 0.7, verdict '{v['verdict'][:28]}'",
                0.7, r3(ratio_, 4), status=st,
                rule="FAIL if the doc verdict is PASS while value/spec > 0.7 (Step 5 exit: 3σ_CRLB <= 0.7·TMU); value treated as 3σ",
                note=f"{v[pk]} / {spec[sk]} = {ratio_:.3f} ({'meets' if gate_ok else 'violates'} gate; {'meets' if ratio_<=1 else 'violates'} spec)")
        st = "FAIL" if (claims_pass and v["corr_r"] >= 0.75) else "PASS"
        add(f"T-{tname}-{tag}-r", "H track", f"track {tname} {tag} corr_r {v['corr_r']} vs gate 0.75", 0.75, v["corr_r"], status=st,
            rule="gate is on r(H_fin,D_act) whereas the projections/dossier quote r(H_fin,W_Si) - pair mismatch noted in T-r-pair")
tb = tp["track_B_with_resonant_sxr_12p4nm"]
add("T-B-trend", "H track", "track B W_Si TMU 1a->1b->1c while P/λ(12.4 nm) 2.26->2.02->1.77",
    "0.18/0.15/0.12", f"P/λ {28/12.4:.2f}/{25/12.4:.2f}/{22/12.4:.2f}; max |m| 2/2/1", status="WARN",
    rule="TMU improves 33 % while W_Si shrinks 31 % and propagating orders drop -> unexplained")
add("T-B-r", "H track", "track B corr_r identical 0.52 at 1a/1b/1c", None, len({tb[t]['corr_r'] for t in ('1a', '1b', '1c')}),
    status="WARN", rule="placeholder-like constant; a CRLB-derived correlation changes with geometry")
ta = tp["track_A_pure_optical_mmse_sr"]
add("T-A-scale", "H track", "track A ratios 1b/1a, 1c/1a for W and H", None,
    f"W {ta['1b']['wSi_tmu_nm']/ta['1a']['wSi_tmu_nm']:.3f},{ta['1c']['wSi_tmu_nm']/ta['1a']['wSi_tmu_nm']:.3f}; "
    f"H {ta['1b']['hFin_tmu_nm']/ta['1a']['hFin_tmu_nm']:.3f},{ta['1c']['hFin_tmu_nm']/ta['1a']['hFin_tmu_nm']:.3f}; "
    f"H/W {[round(ta[t]['hFin_tmu_nm']/ta[t]['wSi_tmu_nm'],2) for t in ('1a','1b','1c')]}", status="N/A",
    note="H ≈ 2·W at every node in both tracks: looks rule-of-thumb scaled, not computed")
add("T-r-doss", "H track", "dossier '|r| ~0.58–0.63 (optical)' vs JSON track A corr_r 1a/1b/1c", "0.58-0.63",
    f"{ta['1a']['corr_r']}/{ta['1b']['corr_r']}/{ta['1c']['corr_r']}", status="WARN",
    rule="dossier range covers 1a only; 1b 0.69, 1c 0.76 outside", quote="`~0.58–0.63` (optical)")
add("T-r-pair", "H track", "exit gate pair r(H_fin,D_act) vs reported pair r(H_fin,W_Si)", "H_fin,D_act", "H_fin,W_Si", status="WARN",
    rule="different parameter pairs: the reported r cannot be used to pass the gate (gate text is in JSON architecture step 5)")
add("T-R2R", "H track", "§5 Q2 1b R2R precision 3σ<0.25 vs track A 1b W_Si 0.28 / spec 0.20", 0.25, ta["1b"]["wSi_tmu_nm"],
    status="WARN", rule="R2R precision target is looser than the 1b absolute TMU spec and is itself exceeded by the projection",
    quote="`3σ < 0.25 nm`")

# ================================================================================================
# I. budgets, OOD, throughput, notation
# ================================================================================================
for tag in ("1a", "1b", "1c"):
    s = NODE[tag]["tmu_target_nm"]["wSi"]
    add(f"B-TTTM-{tag}", "I budget", f"TTTM 3σ<0.25 nm vs {tag} W_Si TMU {s}", s, 0.25,
        status="WARN" if 0.25 > s else "PASS", rule="TTTM alone larger than the TMU budget",
        note=f"TTTM/TMU = {0.25/s:.2f}; remaining budget sqrt(TMU²-TTTM²) {'undefined' if 0.25>s else f'{math.sqrt(s*s-0.0625):.3f}'}")
s1c = NODE["1c"]["tmu_target_nm"]["wSi"]
add("B-bias", "I budget", "model-to-reference bias <0.15 nm vs 1c W_Si TMU", s1c, 0.15, status="WARN",
    rule="bias alone = 100 % of 1c W_Si TMU", note="1b: 75 %, 1a: 50 %")
add("B-ref", "I budget", "3D STEM reference RMS <0.15 nm vs 1c W_Si TMU (TUR)", None, round(s1c / 0.15, 3), status="WARN",
    rule="reference uncertainty equals the TMU being certified (TUR 1:1; common practice 3-4:1)", source="estimate")
msum = math.sqrt(3e-4 ** 2 + 2e-4 ** 2)
sens = abs(C_["delta_M13_vs_27nm"]) / 9
add("B-model", "I budget", "model error sqrt(3e-4²+2e-4²) vs MMSE repeatability 5e-4; H_fin-equivalent bias via demo dM13/dH",
    None, r3(msum / 5e-4, 3), status="PASS",
    note=f"model/noise = {msum/5e-4:.2f}; demo |dM13/dH| = {sens:.2e}/nm -> 3e-4 ≙ {3e-4/sens:.3f} nm H_fin (≤ 0.7·0.60). W_Si sensitivity not given")
# OOD
fa = 0.01
u4 = 1 - (1 - fa) ** 4
add("O-01", "I OOD", "4 independent gates at 1 % each -> union false alarm", 0.01, r3(u4, 5), status="FAIL",
    rule="exit criterion: false alarm < 1 % (composite)", note=f"union {u4*100:.2f} %; per-gate needed {(1-(1-fa)**0.25)*100:.3f} %")
p3 = 2 * (1 - 0.99865010196837)  # two-sided 3σ
add("O-02", "I OOD", "gate ② '>3σ' on 4 MAP-vs-FF params alone", 0.01, r3(1 - (1 - p3) ** 4, 5),
    status="WARN", rule="if gate ② tests 4 parameters separately at 3σ (independent, Gaussian), it alone exceeds 1 %; a single joint Mahalanobis test would not",
    note=f"per-param two-sided 3σ = {p3*100:.3f} %")
add("O-03", "I OOD", "per-wafer false hold with 9 in-die sites (union per site 3.94 %)", None, r3(1 - (1 - u4) ** 9, 4), status="N/A",
    note="interlock granularity (site/wafer/lot) not stated; per-wafer rate would be "
         f"{(1-(1-u4)**9)*100:.1f} %")
# throughput
add("P-01", "I budget", "30 WPH, 9 sites, 4 az x 2 AOI MMSE + SR = 9 acquisitions/site -> time per acquisition", None,
    r3(3600 / 30 / 9 / 9, 3), status="N/A", source="estimate",
    note="120 s/wafer gross, 13.3 s/site, <=1.48 s per acquisition INCLUDING wafer exchange, alignment, azimuth rotation")
for th in (2, 5, 10, 20):
    add(f"P-02-{th}", "I budget", f"grazing footprint of a 30 µm beam at {th}° incidence from surface", None,
        r3(30 / math.sin(math.radians(th)), 1), status="N/A", note="footprint = beam / sin(θ); > 100 µm below 17.5°")
add("P-03", "I budget", "30 µm spot vs ±15 µm step-scan", 30, 2 * 15, decimals=0, quote="`±15 µm` step-scan")
for kk, docv, jv in (("wet clean ΔH_fin 3σ 0.4–0.8", "0.4-0.8", str(pv["pre_gox_wet_clean_delta_hFin_nm"]["local_variation_3sigma"])),
                     ("DBO TDO 1.0–2.5", "1.0-2.5", str(pv["upstream_ff_realistic_uncertainties_nm"]["dbo_overlay_tdo_range"])),
                     ("SOD Δn 0.010–0.020", "0.010-0.020", str(pv["sti_sod_depth_index_gradient_delta_n"]["range"])),
                     ("t_dmg 1–3 nm", "1-3", str(pv["rie_damaged_si_sidewall_liner_nm"]["thickness_range"])),
                     ("registration <5 µm", "5", str(pv["upstream_ff_realistic_uncertainties_nm"]["site_to_site_registration_max_um"]))):
    add(f"P-04-{kk[:6]}", "I budget", f"dossier {kk} vs JSON", docv, jv, status="PASS")
# notation
add("Z-01", "I notation", "'M13–M24' as a Mueller range", "M13–M24", "row-major M13..M24 = {M13,M14,M21,M22,M23,M24}",
    status="WARN", rule="range includes on-diagonal-block M21, M22; off-diagonal blocks are {M13,M14,M23,M24} and {M31,M32,M41,M42}",
    quote="`M13–M24`")
add("Z-02", "I notation", "'skin depth δ_p' convention (amplitude λ/2πk vs intensity λ/4πk)", None, 2.0, status="WARN",
    rule="factor-2 ambiguity propagates into the transmission bound (M-03)")
add("Z-03", "I notation", "JSON SXR wavelength_nm_range [2.3, 12.4] written as a continuous range", None, None, status="WARN",
    rule="two discrete edges (O K 539-543 eV, Si L 99-106 eV); 2.3-12.4 nm is not a band")

# ================================================================================================
# output table + summary
# ================================================================================================
cnt = {s: sum(1 for r in ROWS if r["status"] == s) for s in ("PASS", "WARN", "FAIL", "N/A")}
missing_quotes = [r["id"] for r in ROWS if r.get("quote_found") is False]
table = dict(script=SCRIPT, n_checks=len(ROWS), counts=cnt, missing_dossier_quotes=missing_quotes, rows=ROWS)
os.makedirs(os.path.dirname(OUT_TABLE), exist_ok=True)
with open(OUT_TABLE, "w", encoding="utf-8") as f:
    json.dump(table, f, ensure_ascii=False, indent=1, default=str)

if __name__ == "__main__":
    print(f"checks={len(ROWS)}  {cnt}  missing_quotes={missing_quotes}")
    for r in ROWS:
        if r["status"] in ("FAIL", "WARN"):
            print(f"{r['status']:4s} {r['id']:22s} {r['item'][:70]:70s} doc={r['doc']} ours={r['ours']} rel={r['rel_err']}")
