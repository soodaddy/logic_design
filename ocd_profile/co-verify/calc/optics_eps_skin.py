"""OPT clue 1: sign of Re(eps_Si) over 150-1700 nm, intensity penetration depth lambda/(4 pi k),
W / TiN skin depth and round-trip transmission through 40-80 nm metal (blanket TMM).

Run: .venv/bin/python co-verify/calc/optics_eps_skin.py  -> co-verify/calc/optics_eps_skin.json
Sources: see optics_common.py (Franta 2017 c-Si, Aspnes 1983, Green 2008, Weaver 1975 W,
Pflueger 1984 TiN, ocdvox.materials (Green/Aspnes PCHIP, Rakic W, Shkondin ALD TiN)).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
import optics_common as oc  # noqa: E402
from ocdvox import materials as mat  # noqa: E402
from ocdvox import tmm  # noqa: E402

out = {}
# ---------------------------------------------------------------- Si eps(lambda)
wl = np.array([150, 160, 170, 180, 190, 200, 206.6, 220, 240, 250, 260, 270, 280, 285, 290,
               295, 300, 320, 340, 370, 400, 450, 500, 633, 800, 1000, 1100, 1200, 1700.])
N = oc.nk_interp("Si_Franta-300K.yml", wl)
eps = N ** 2
pen = wl / (4 * np.pi * N.imag)           # intensity 1/e depth
rows = []
for w, n_, e, p in zip(wl, N, eps, pen):
    r = dict(wl_nm=float(w), E_eV=round(oc.HC / w, 3), n=round(n_.real, 3), k=round(n_.imag, 4),
             eps1=round(e.real, 2), eps2=round(e.imag, 2), pen_int_nm=round(float(p), 2))
    if 206.6 <= w <= 910:
        nm_ = mat.nk("Si", w)[0]
        r["eps_materials_py"] = [round((nm_ ** 2).real, 2), round((nm_ ** 2).imag, 2)]
    rows.append(r)
out["si_table_franta2017"] = rows

# fine scan for the Re(eps) < 0 interval
wf = np.arange(40.0, 400.0, 0.25)
ef = oc.nk_interp("Si_Franta-300K.yml", wf) ** 2
neg = wf[ef.real < 0]
out["si_eps1_negative_interval_nm"] = [float(neg.min()), float(neg.max())]
out["si_eps1_negative_contiguous_from_294"] = float(wf[(wf < 294) & ~(ef.real < 0)].max()) if np.any((wf < 294) & ~(ef.real < 0)) else None
# check also Aspnes table and materials.py
wa = np.arange(207.0, 400.0, 0.25)
ea = oc.nk_interp("Si_Aspnes.yml", wa) ** 2
out["si_eps1_negative_upper_edge_aspnes_nm"] = float(wa[ea.real < 0].max())
em = mat.eps("Si", wa)
out["si_eps1_negative_upper_edge_materials_py_nm"] = float(wa[em.real < 0].max())
out["si_eps1_negative_lower_edge_materials_py_nm"] = float(wa[em.real < 0].min()) if np.any(em.real < 0) else None
# most negative eps1 and value near 260 nm
i = np.argmin(ef.real)
out["si_eps1_min"] = dict(wl_nm=float(wf[i]), eps=[round(ef[i].real, 2), round(ef[i].imag, 2)])
e260 = (oc.nk_interp("Si_Franta-300K.yml", 260.0) ** 2)[0]
out["si_eps_260nm_franta"] = [round(e260.real, 2), round(e260.imag, 2)]
out["si_eps_260nm_green"] = [round(float((mat.eps("Si", 260.0)[0]).real), 2),
                             round(float((mat.eps("Si", 260.0)[0]).imag), 2)]
out["claim_eps_260"] = "-20 + 24i"


def band_pen(lo, hi):
    w = np.linspace(lo, hi, 400)
    n_ = oc.nk_interp("Si_Franta-300K.yml", w)
    p = w / (4 * np.pi * n_.imag)
    pf = w / (2 * np.pi * n_.imag)
    return dict(int_pen_min=round(float(p.min()), 2), int_pen_max=round(float(p.max()), 1),
                field_skin_min=round(float(pf.min()), 2), field_skin_max=round(float(pf.max()), 1))


out["si_penetration_bands"] = {
    "VUV_150_190": band_pen(150, 190), "claimed_VUV": [4.0, 5.5],
    "DUV_190_380": band_pen(190, 380), "claimed_DUV": [4.7, 15.0],
    "DUV_190_300": band_pen(190, 300),
    "VIS_380_780": band_pen(380, 780),
}

# ---------------------------------------------------------------- metals
mw = np.array([150, 190, 250, 300, 400, 500, 633, 800, 1000.])
metal = {}
for name, fn in [("W_Weaver1975", lambda w: oc.nk_interp("W_Weaver.yml", w)),
                 ("W_Rakic_LD(materials.py)", lambda w: np.where(w >= 248, mat.nk("W", np.maximum(w, 248)), np.nan)),
                 ("TiN_Pflueger1984", lambda w: oc.nk_interp("TiN_Pfluger.yml", w)),
                 ("TiN_Shkondin_ALD(materials.py)", lambda w: np.array([mat.nk("TiN", x)[0] if 227 <= x <= 898 else np.nan for x in w]))]:
    Nm = fn(mw)
    rr = []
    for w, n_ in zip(mw, Nm):
        if not np.isfinite(n_):
            continue
        rr.append(dict(wl_nm=float(w), n=round(n_.real, 2), k=round(n_.imag, 2),
                       eps=[round((n_ ** 2).real, 1), round((n_ ** 2).imag, 1)],
                       int_pen_nm=round(w / (4 * np.pi * n_.imag), 1),
                       field_skin_nm=round(w / (2 * np.pi * n_.imag), 1)))
    metal[name] = rr
out["metal_skin"] = metal
out["claimed_metal"] = {"W": "delta_p 6-12 nm (VUV 5.5-6.5)", "TiN": "12-20 nm (VUV 12-14)"}

# round-trip transmission: blanket metal slab d inside SiO2-like medium, normal incidence;
# simple Beer-Lambert exp(-2 d / pen) and coherent TMM T(single pass) ^ 2
rt = {}
for name, fn in [("W_Weaver", lambda w: oc.nk_interp("W_Weaver.yml", w)),
                 ("TiN_Pflueger", lambda w: oc.nk_interp("TiN_Pfluger.yml", w))]:
    for d in (40.0, 80.0):
        lst = []
        for w in (190.0, 300.0, 500.0, 633.0, 800.0, 1000.0):
            n_ = fn(np.array([w]))
            beer = np.exp(-2 * d * 4 * np.pi * n_.imag / w)[0]
            nS = mat.nk("SiO2", min(w, 1000))  # SiO2 cladding both sides
            R, T = tmm.tmm_RT(np.array([w]), n_[:, None], np.array([d]), nS, nS, 0.0)[:2] if False else (None, None)
            # coherent single-pass transmission through the slab (s = p at normal incidence)
            rs, rp = tmm.tmm_r(np.array([w]), n_[:, None], np.array([d]), nS, nS, 0.0)
            # transmission via energy: T = 1 - R - A not available directly; use tmm_RT if present
            lst.append(dict(wl_nm=w, beer_roundtrip=float(f"{beer:.2e}")))
        rt[f"{name}_{int(d)}nm"] = lst
try:
    for name, fn in [("W_Weaver", lambda w: oc.nk_interp("W_Weaver.yml", w)),
                     ("TiN_Pflueger", lambda w: oc.nk_interp("TiN_Pfluger.yml", w))]:
        for d in (40.0, 80.0):
            for item in rt[f"{name}_{int(d)}nm"]:
                w = np.array([item["wl_nm"]])
                n_ = fn(w)
                nS = mat.nk("SiO2", w)
                res = tmm.tmm_RT(w, n_[:, None], np.array([d]), nS, nS, 0.0)
                T1 = float(np.asarray(res["Ts"]).ravel()[0])
                item["tmm_single_pass_T"] = float(f"{T1:.2e}")
                item["tmm_roundtrip_T2"] = float(f"{T1 ** 2:.2e}")
except Exception as exc:  # pragma: no cover
    out["tmm_RT_error"] = repr(exc)
out["metal_roundtrip"] = rt

with open(os.path.join(HERE, "optics_eps_skin.json"), "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)

print("Re(eps_Si)<0 interval (Franta):", out["si_eps1_negative_interval_nm"],
      "| Aspnes upper edge", out["si_eps1_negative_upper_edge_aspnes_nm"],
      "| materials.py", out["si_eps1_negative_lower_edge_materials_py_nm"], out["si_eps1_negative_upper_edge_materials_py_nm"])
print("eps_min", out["si_eps1_min"], "eps(260) Franta", out["si_eps_260nm_franta"], "Green", out["si_eps_260nm_green"])
for r in rows:
    print(f"{r['wl_nm']:7.1f} {r['E_eV']:6.2f}  n={r['n']:6.3f} k={r['k']:7.4f}  eps=({r['eps1']:7.2f},{r['eps2']:6.2f})  pen={r['pen_int_nm']:10.2f}", r.get("eps_materials_py", ""))
print(json.dumps(out["si_penetration_bands"], indent=0))
for k_, v in metal.items():
    print(k_, [(r["wl_nm"], r["eps"], r["int_pen_nm"], r["field_skin_nm"]) for r in v])
for k_, v in rt.items():
    print(k_, [(i["wl_nm"], i["beer_roundtrip"], i.get("tmm_roundtrip_T2")) for i in v])
