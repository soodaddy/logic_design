"""OPT clue 2: is 'OCD light (lambda < 292 nm) damages the bare ISSG gate oxide' a barrier
question or a dose question?  Order-of-magnitude injected charge from internal photoemission.

Barriers (literature):  Si CB -> SiO2 CB  3.1-3.25 eV; Si VB -> SiO2 CB = 3.15 + 1.12 = 4.25-4.3 eV
  (R. Williams, Phys. Rev. 140, A569 (1965); V. V. Afanas'ev, "Internal Photoemission
  Spectroscopy", Elsevier 2008/2014);  Si VB -> SiO2 VB (hole) ~4.5-4.7 eV (Afanas'ev & Stesmans).
IPE quantum yield (electrons per ABSORBED photon) near/above threshold: ~1e-5 - 1e-3 under
  0.5-2 MV/cm collecting field (Powell, J. Appl. Phys. 41, 2424 (1970); Afanas'ev 2008), orders lower
  at zero field (most carriers fall back, image force); range 1e-6 - 1e-3 scanned here (estimate).
Hot-electron trap creation in SiO2 needs electron kinetic energy in the oxide CB >~2 eV
  (DiMaria & Stasiak, J. Appl. Phys. 65, 2342 (1989)); hv - 4.25 eV kinetic energy: DUV 250 nm
  0.7 eV, 220 nm 1.4 eV, VUV 170 nm 3.0 eV.  Measurable trap/SILC generation typically after
  >~1e-3 - 1e-2 C/cm^2 of hot (>2 eV) electrons; Q_bd of 4-5 nm oxides >~1-10 C/cm^2.
OCD illumination (estimate given by the manager): spot 30-50 um, DUV power 10-300 uW, 1-5 s.
Plasma VUV reference: etch/ash plasmas 1e14 - 1e16 ph cm^-2 s^-1 for 10-100 s (e.g. Shohet group;
  Lee & Graves, J. Phys. D 2010) -- gate stacks survive these and are annealed (FGA 400-450 C).
Run: .venv/bin/python co-verify/calc/optics_ipe_dose.py -> optics_ipe_dose.json
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
Q = 1.602176634e-19
HC = 1239.84193
out = {"barriers_eV": {"Si_CB_to_SiO2_CB": [3.1, 3.25], "Si_VB_to_SiO2_CB": [4.2, 4.3],
                       "Si_VB_to_SiO2_VB_hole": [4.5, 4.7]},
       "cutoffs_nm": {"4.25eV": round(HC / 4.25, 1), "3.15eV": round(HC / 3.15, 1),
                      "window_B_320nm_eV": round(HC / 320, 3)},
       "electron_kinetic_energy_in_SiO2_eV": {f"{w}nm": round(HC / w - 4.25, 2) for w in (280, 250, 220, 190, 170, 150)}}
rows = []
R_si = 0.65          # Si reflectance in 220-290 nm (~0.6-0.7), absorbed fraction 0.35
Ephot = 5.0          # mean DUV photon energy above 4.25 eV
for d_um in (30.0, 50.0):
    A = np.pi * (d_um * 1e-4 / 2) ** 2
    for P_uW in (10.0, 100.0, 300.0):
        for t in (1.0, 5.0):
            F = P_uW * 1e-6 * t / (A * Ephot * Q)
            I_W = P_uW * 1e-6 / A
            for Y in (1e-6, 1e-5, 1e-4, 1e-3):
                Qinj = F * (1 - R_si) * Y * Q
                rows.append(dict(spot_um=d_um, P_uW=P_uW, t_s=t, intensity_W_cm2=round(I_W, 2),
                                 photon_fluence_cm2=float(f"{F:.2e}"), yield_per_abs_photon=Y,
                                 injected_C_cm2=float(f"{Qinj:.1e}")))
out["dose_table"] = rows
q = [r["injected_C_cm2"] for r in rows]
out["injected_C_cm2_range"] = [min(q), max(q)]
typ = [r for r in rows if r["spot_um"] == 30 and r["P_uW"] == 100 and r["t_s"] == 5]
out["typical_30um_100uW_5s"] = {str(r["yield_per_abs_photon"]): r["injected_C_cm2"] for r in typ}
out["plasma_VUV_reference_ph_cm2"] = {"low_1e14x10s": 1e15, "high_1e16x100s": 1e18}
out["note"] = ("Per unit area the focused OCD spot (~14 W/cm2, ~1e19-1e20 ph/cm2 per measurement) is FAR "
               "brighter than plasma VUV, so the dose argument must be made via IPE yield x kinetic energy, "
               "not photon fluence.  DUV photons (4.25-5.6 eV) inject electrons with <1.4 eV kinetic energy "
               "(below the ~2 eV trap-creation threshold); the 150-190 nm VUV band (3-4 eV) is the real risk.  "
               "Conclusion must be fixed by a split-lot WAT/TDDB/CV test on measured vs unmeasured cells, not by "
               "barrier arithmetic.")
with open(os.path.join(HERE, "optics_ipe_dose.json"), "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "dose_table"}, indent=1))
