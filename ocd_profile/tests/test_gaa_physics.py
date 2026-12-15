"""Independent physics verification of the GAA nanosheet-gate modules (ocd-physics-verifier, GAA round 1).

Run from the project root (single process; BLAS threads forced to 1):
    .venv/bin/python -m pytest tests/test_gaa_physics.py -q -rfEw              # all, light RCWA (~3-5 min under load)
    .venv/bin/python -m pytest tests/test_gaa_physics.py -q -m "not rcwa"      # no RCWA calls (~1 min)
    GAA_VERIFY_FULL=1 .venv/bin/python -m pytest tests/test_gaa_physics.py -q  # production harmonics (3,2), 49 wl (slow)

Principles (same as tests/test_physics.py)
  * references are computed here independently: point classifier gaa_geometry.material_at sampled on fine
    grids / Monte Carlo / line scans (not slice_rects / voxelize), own Fresnel-TMM (ocdvox.tmm, verified in
    round 1 of the contact hole), own Fisher matrix with spectra.noise_cov, literature trends;
  * RCWA runs are small: harmonics (1,1)-(3,2), 2-7 wavelengths unless GAA_VERIFY_FULL=1;
  * a failing test = a defect listed in reports/verification_gaa_round1.md;
    `warnings.warn(VerifierWarning)` = WARN item (test passes, shown in the summary);
  * every check records (id, status, value, threshold, owner).
  * Round 2 (section R2 at the end, ids G2*): full DB data/gaa/db.npz, trained model models/gaa/, result JSONs
    results/gaa/*.json, CRB / crb_configs, round-1 WARN dispositions.  At teardown the module writes
    results/gaa/verification_round2.json (round-2 items + the round-1 items re-run as regression + heavy
    one-off measurements).  results/gaa/verification_round1.json is the frozen round-1 record and is only
    rewritten with GAA_VERIFY_WRITE_ROUND1=1.
    .venv/bin/python -m pytest tests/test_gaa_physics.py -q -k R2                 # round 2 only (~4-6 min)
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import time
import warnings

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ocdvox import gaa_geometry as G  # noqa: E402
from ocdvox import gaa_voxel as GV  # noqa: E402
from ocdvox import materials as M  # noqa: E402
from ocdvox import rcwa, spectra, tmm  # noqa: E402

FULL = os.environ.get("GAA_VERIFY_FULL", "0") == "1"
HARM = (3, 2) if FULL else (1, 1)
WL_LIGHT = np.array([250.0, 320.0, 400.0, 500.0, 633.0, 750.0, 850.0])
rcwa_mark = pytest.mark.rcwa
SMOKE = os.path.join(ROOT, "data", "gaa", "db_smoke.npz")
SMOKE_VOX = os.path.join(ROOT, "data", "gaa", "voxels_smoke.npy")
OUT_JSON = os.path.join(ROOT, "results", "gaa", "verification_round1.json")
OUT_JSON2 = os.path.join(ROOT, "results", "gaa", "verification_round2.json")


class VerifierWarning(UserWarning):
    """WARN-level finding (not a hard failure)."""


def warn(msg):
    warnings.warn(msg, VerifierWarning, stacklevel=2)


# --------------------------------------------------------------------------------------- result log
RESULTS: dict = {}
RESULTS2: dict = {}


def rec2(cid, name, status, value, threshold, owner, note=""):
    RESULTS2[cid] = dict(id=cid, name=name, status=status, value=value, threshold=threshold, owner=owner,
                         note=note, mode="full" if FULL else "light")


def rec(cid, name, status, value, threshold, owner, note=""):
    RESULTS[cid] = dict(id=cid, name=name, status=status, value=value, threshold=threshold, owner=owner,
                        note=note, mode="full" if FULL else "light")


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# Heavy one-off measurements of round 1 (production settings; reproduced in the report with commands).
HEAVY = {
    "GO3_full_optical_vs_exact": dict(
        setting="harmonics (3,2), symmetry=True, NV, 49 wl, |S_optical_layers - S_exact_layers| / noise_sigma",
        structures="NOMINAL + sample_params(default_rng(11), 3)",
        max_sigma=[0.062, 0.034, 0.188, 0.258], median_sigma=[0.0048, 0.0035, 0.0161, 0.0182],
        worst_negative_fraction_structure_max_sigma=0.303, same_with_IPF_ITERS_2000=0.239,
        expert_claim="worst 0.385 sigma (45 structures), median of maxima 0.115", status="PASS"),
    "GR2_full_symmetry": dict(setting="(3,2), 7 wl, 3 structures, J sym=True vs False", max_abs_dJ=8.1e-15,
                              spec_claim="<= 2e-14", status="PASS"),
    "GP1_full_crb": dict(setting="NOMINAL, (3,2), central differences h = 0.1 / 0.05 / 0.05 nm, full noise_cov",
                         single_3sigma=dict(t_sh=0.00258, t_spc=0.00933, isp_off=0.0384),
                         report_table=dict(t_sh=0.003, t_spc=0.009, isp_off=0.038),
                         sens_per_range=dict(t_sh=2324.4, t_spc=964.5, isp_off=312.4),
                         report_sens_per_range=dict(t_sh=2327, t_spc=964, isp_off=312),
                         joint3_crb3=dict(t_sh=0.00658, t_spc=0.01283, isp_off=0.0835),
                         module_vs_independent_rel=1.3e-14, jacobian_module_vs_independent_rel=3.5e-15,
                         status="PASS"),
    "GD3_full_spectrum_regen": dict(rows=[0, 5], max_abs=2.9e-8, max_sigma=1.7e-5, status="PASS"),
    "GD4_u8_voxel_floor": dict(setting="(3,2), smoke row 0: optical_layers(voxels_smoke u8/255) vs DB spectrum",
                               max_sigma=0.623, median_sigma=0.071, chi2=0.020, n_layers_u8=43, n_layers_float=49,
                               status="WARN"),
    "GM3_full_contact_hole_regen": dict(setting="data/db.npz row 0, spectra.simulate_params (2,2)", max_abs=2.9e-8,
                                        max_sigma=1.8e-5, status="PASS"),
    "GP2_full_lm": dict(setting="(1,1), 6 free (t_sh, t_gap, w_sh, cd_bot, t_spc, isp_off), start +-3-5 % range",
                        chi2_init=133.6, chi2_final=9.0e-14, max_rel_err=1e-6, nfev=15, status="PASS"),
    "GO4_full_continuity": dict(setting="(1,1), 49 wl, 11 points step 0.02 nm, ||dS/sigma|| max/median",
                                t_gap_9p45=1.004, t_sh_6p00=1.005, cd_bot_16p26=1.001, isp_off_0=1.005,
                                status="PASS"),
    "GO2_negative_fraction_survey": dict(
        setting="44 structures (NOMINAL + rng(11) 3 + rng(5) 40), optical_layers(voxelize(p))",
        n_with_frac_below_minus_1e6=44, min_frac=-0.0082, n_with_Im_eps_negative=35, min_Im_eps=-0.353,
        clip_renorm_effect_sigma=0.096, IPF_ITERS_1000_min=-3.4e-5, IPF_ITERS_10000_min=0.0, status="FAIL"),
}


@pytest.fixture(scope="module", autouse=True)
def _write_json():
    yield
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    items = list(RESULTS.values())
    cnt = {s: sum(1 for r in items if r["status"] == s) for s in ("PASS", "FAIL", "WARN")}
    if items and os.environ.get("GAA_VERIFY_WRITE_ROUND1", "0") == "1":
        out = dict(round="GAA module round 1", generated=time.strftime("%Y-%m-%d %H:%M:%S"),
                   mode="full" if FULL else "light", harmonics=list(HARM), counts=cnt, items=items,
                   heavy_measurements=HEAVY,
                   report="reports/verification_gaa_round1.md",
                   command=".venv/bin/python -m pytest tests/test_gaa_physics.py -q -rfEw")
        with open(OUT_JSON, "w") as fh:
            json.dump(_jsonable(out), fh, indent=1, ensure_ascii=False)
    items2 = list(RESULTS2.values())
    if items2 or items:
        cnt2 = {s: sum(1 for r in items2 if r["status"] == s) for s in ("PASS", "FAIL", "WARN", "NOT_CHECKED")}
        out2 = dict(round="GAA round 2", generated=time.strftime("%Y-%m-%d %H:%M:%S"),
                    mode="full" if FULL else "light", counts=cnt2, items=items2,
                    round1_regression=dict(counts=cnt, items=items),
                    heavy_measurements=HEAVY2, report="reports/verification_gaa_round2.md",
                    command=".venv/bin/python -m pytest tests/test_gaa_physics.py -q -rfEw -k R2")
        with open(OUT_JSON2, "w") as fh:
            json.dump(_jsonable(out2), fh, indent=1, ensure_ascii=False)


# --------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def P21():
    rng = np.random.default_rng(2026)
    return np.vstack([G.NOMINAL, G.sample_params(rng, 20)])


@pytest.fixture(scope="module")
def VOX21(P21):
    return [GV.voxelize(p).astype(np.float64) for p in P21]


def _with_res(P):
    """first sample with residual SiGe > 0"""
    for p in P:
        if p[14] > 0:
            return p
    raise AssertionError("no residual-SiGe sample")


# =============================================================================================
# 1. structure / voxel
# =============================================================================================
def test_GV1_fraction_sum_range_symmetry(VOX21):
    s = max(np.abs(f.sum(-1) - 1).max() for f in VOX21)
    lo = min(f.min() for f in VOX21)
    hi = max(f.max() for f in VOX21)
    asym = max(max(np.abs(f - f[:, :, ::-1]).max(), np.abs(f - f[:, ::-1]).max()) for f in VOX21)
    ok = s < 1e-6 and lo >= 0 and hi <= 1 + 1e-7 and asym == 0
    rec("GV1", "voxel 분율 합=1, 0<=f<=1, x·y 거울대칭 (21 구조)", "PASS" if ok else "FAIL",
        dict(sum_dev=s, min=lo, max=hi, asym=asym), "sum dev<1e-6 (float32), asym=0", "voxel")
    assert ok


def test_GV2_volume_conservation(P21, VOX21):
    # (a) exact analytic SiGe volume: 3 gaps x t_gap x res_w x Lg_i (res_w <= w_sh-6 < W(z))
    p = _with_res(P21)
    f = GV.voxelize(p).astype(np.float64)
    d = G.derived(p)
    exact = p[1] * p[14] * d["Lg_gap"].sum()
    vsige = f[..., G.SIGE].sum() * G.DXV * G.DYV * G.DZ
    # (b) per-voxel fine stratified sampling of material_at on interface slices (quadrant), convergence
    bps = G.layer_breakpoints(p)
    ks = sorted({int((G.Z_TOP - b) // G.DZ) for b in bps if G.Z_BOT < b < G.Z_TOP})[:3]
    e = G.z_edges()

    def fine(k, n):
        xs = (np.arange(16 * n[0]) + 0.5) / n[0] * G.DXV
        ys = (np.arange(16 * n[1]) + 0.5) / n[1] * G.DYV
        zs = e[k + 1] + (np.arange(n[2]) + 0.5) / n[2] * G.DZ
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
        oh = np.eye(G.N_MAT)[G.material_at(p, X, Y, Z)]
        return oh.reshape(n[2], 16, n[1], 16, n[0], G.N_MAT).mean((0, 2, 4))

    errs = [max(np.abs(fine(k, n) - f[k, :16, :16]).max() for k in ks) for n in ((8, 8, 20), (32, 32, 80))]
    # (c) Monte Carlo total volume per material (2e6 points), NOMINAL
    f0 = VOX21[0]
    r = np.random.default_rng(1)
    n = 2_000_000
    m = G.material_at(G.NOMINAL, r.uniform(0, G.PX, n), r.uniform(0, G.PY, n), r.uniform(G.Z_BOT, G.Z_TOP, n))
    cnt = np.bincount(m, minlength=G.N_MAT) / n
    Vt = G.PX * G.PY * (G.Z_TOP - G.Z_BOT)
    se = np.sqrt(cnt * (1 - cnt) / n) * Vt
    vv = f0.sum((0, 1, 2)) * G.DXV * G.DYV * G.DZ
    z = np.abs(vv - cnt * Vt) / np.maximum(se, 1e-9)
    ok = abs(vsige - exact) / exact < 1e-6 and errs[1] < 0.5 * errs[0] and errs[1] < 0.012 and z.max() < 4.5
    rec("GV2", "물질별 부피: SiGe 해석식, voxel별 미세 샘플 수렴, MC 총부피", "PASS" if ok else "FAIL",
        dict(sige_exact=exact, sige_voxel=vsige, fine_err_8x8x20=errs[0], fine_err_32x32x80=errs[1],
             mc_z=z.max()), "rel<1e-6; fine err ~1/n; |z|<4.5", "voxel")
    assert ok


def test_GV3_constraints_and_rejection():
    rng = np.random.default_rng(77)
    P = G.sample_params(rng, 3000)
    d = G.derived(P)
    inr = bool(((P >= G.PARAM_LO) & (P <= G.PARAM_HI)).all())
    vals = dict(t_isp_min=d["t_isp"].min(), Lg_min=d["Lg_gap"].min(), sd_x_min=d["sd_x"].min(),
                res_margin_ok=bool((P[:, 14] <= P[:, 2] - G.RES_MARGIN + 1e-12).all()), in_range=inr,
                res0_frac=float(np.mean(P[:, 14] == 0)))
    bad = []
    for j, v in ((10, -4.0), (14, 30.0), (5, 6.0), (13, 20.0)):   # t_isp<2.5, res_w>w_sh-6, trench CD<8, z_sti<-15
        q = G.NOMINAL.copy()
        q[j] = v
        try:
            G.validate_params(q)
            bad.append(G.PARAM_NAMES[j])
        except ValueError:
            pass
    ok = (vals["t_isp_min"] >= 2.5 and vals["Lg_min"] >= 9 and vals["sd_x_min"] >= 12 and vals["res_margin_ok"]
          and inr and not bad and 0.45 < vals["res0_frac"] < 0.55)
    vals["accepted_impossible"] = bad
    rec("GV3", "물리 제약: 내부 스페이서>=2.5, Lg>=9, S/D>=12, 범위, 불가능 입력 거부", "PASS" if ok else "FAIL",
        vals, "t_isp>=2.5, Lg>=9, sd_x>=12, 4 impossible inputs rejected", "logic")
    assert ok


def test_GV4_no_floating_material_no_air_below_sti_sheet_positions(P21, VOX21):
    from scipy import ndimage
    n_float, air_below, sheet_dev, bot_air = 0, 0.0, 0.0, 0.0
    e = G.z_edges()
    for p, f in zip(P21, VOX21):
        d = G.derived(p)
        lab, n = ndimage.label((1.0 - f[..., G.AIR]) > 1e-6)
        n_float += n - len(set(np.unique(lab[-1])) - {0})
        below = e[:-1] <= d["z_sti"]
        if below.any():
            air_below = max(air_below, f[below][..., G.AIR].max())
        bot_air = max(bot_air, f[-1][..., G.AIR].max())
        si = f[:, 15:17, 15:17, G.SI].mean((1, 2))
        for j in range(3):
            a, b = d["z_sh_bot"][j], d["z_sh_top"][j]
            ov = np.clip(np.minimum(e[:-1], b) - np.maximum(e[1:], a), 0, None) > 0
            sheet_dev = max(sheet_dev, abs((si * ov * G.DZ).sum() - (b - a)))
    ok = n_float == 0 and air_below == 0 and bot_air == 0 and sheet_dev < 1e-5
    rec("GV4", "떠 있는 물질 없음(6-연결), STI 아래·격자 바닥 air 없음, 시트 위치·두께(중심축)",
        "PASS" if ok else "FAIL", dict(floating_components=n_float, air_below_sti=air_below, air_bottom_slice=bot_air,
                                       sheet_thickness_dev_nm=sheet_dev), "0, 0, 0, <1e-5 nm", "voxel/logic")
    assert ok


def test_GV5_extract_profile_vs_reference(P21, VOX21):
    keys = ("a_u", "lg_c", "isp_c", "w_c", "res_c", "lt_e", "sp_e", "si_c")
    m_fine, m_200 = {}, {}
    for p, f in list(zip(P21, VOX21))[:5]:
        pe = GV.extract_profile(f)
        rf = G.reference_profile(p, nsub=20000)
        r2 = G.reference_profile(p)
        for k in keys:
            a = np.nan_to_num(pe[k])
            m_fine[k] = max(m_fine.get(k, 0), np.abs(a - np.nan_to_num(rf[k])).max())
            m_200[k] = max(m_200.get(k, 0), np.abs(a - np.nan_to_num(r2[k])).max())
    ok = max(m_fine.values()) < 2e-3
    rec("GV5", "extract_profile(voxelize) vs reference_profile (nsub 20000)", "PASS" if ok else "FAIL",
        dict(fine=m_fine, nsub200=m_200), "max < 0.002 nm (reference midpoint error ~1/nsub)", "voxel")
    doc = open(os.path.join(ROOT, "reports", "logic_expert.md"), encoding="utf-8").read()
    if max(m_200.values()) > 0.01 and "검증 GV5w" in doc:
        rec("GV5w", "reference_profile 기본 nsub=200 중점 오차 — logic_expert.md 4절 정정 확인 (round 2)", "PASS",
            dict(max_nsub200=max(m_200.values()), key=max(m_200, key=m_200.get), doc_corrected=True),
            "doc states the nsub error", "logic", "round 2: 문서 정정으로 해소")
    elif max(m_200.values()) > 0.01:
        rec("GV5w", "reference_profile 기본 nsub=200 중점 오차 (logic_expert.md 4절 '0.0000 nm' 주장과 불일치)",
            "WARN", dict(max_nsub200=max(m_200.values()), key=max(m_200, key=m_200.get)),
            "doc claim 0.0000 nm", "logic", "지표용 true_metrics 는 미세 격자라 영향 없음; 문서 정정 권장")
        warn(f"GV5w reference_profile(nsub=200) differs from exact voxel profile by {max(m_200.values()):.3f} nm")
    assert ok


def test_GV6_metrics_extract_vs_true():
    rng = np.random.default_rng(31)
    P = np.vstack([G.NOMINAL, G.sample_params(rng, 60)])
    worst, nok = {}, 0
    for p in P:
        me = GV.extract_metrics(GV.voxelize(p))
        mt = G.true_metrics(p)
        nok += int(me["ok"] and mt["ok"])
        for k, lim in G.CONTROL_LIMITS.items():
            worst[k] = max(worst.get(k, 0.0), abs(me[k] - mt[k]) / lim)
    wk = max(worst, key=worst.get)
    ok = nok == len(P) and worst[wk] < 0.15
    rec("GV6", "logic_metrics(extract_profile(voxel)) vs true_metrics (61 구조)", "PASS" if ok else "FAIL",
        dict(ok_rate=nok / len(P), worst_ratio_to_limit=worst[wk], worst_metric=wk,
             top=dict(sorted(worst.items(), key=lambda t: -t[1])[:5])), "ok 100 %, |d| < 15 % of 3σ limit", "voxel/logic")
    assert ok


def test_GV7_metric_definitions_independent_scans(P21):
    """Lg_gap_i = x length of the air(+SiGe) cavity between the inner spacers at the stack centre plane,
    tisp_i = one-sided SiN length, Lg_top5 = mean trench air width over z_ts..z_ts+5, t_sh = Si length on
    the stack axis: all measured by dense line scans of material_at (independent of profile/metric code)."""
    nx = 48001
    x = np.linspace(0, G.PX, nx)
    dx = x[1] - x[0]
    out = dict(Lg=0.0, tisp=0.0, Lg_param=0.0, top5=0.0, t_sh=0.0, t_sh_param=0.0, t_gap_param=0.0)
    topo_bad = 0
    for p in P21[:10]:
        d = G.derived(p)
        mt = G.true_metrics(p)
        for i in range(3):
            zm = 0.5 * (d["z_gap_bot"][i] + d["z_gap_top"][i])
            m = G.material_at(p, x, np.full(nx, G.PY / 2 + 1e-7), np.full(nx, zm))
            cav = (m == G.AIR) | (m == G.SIGE)
            idx = np.flatnonzero(cav)
            topo_bad += int(not (idx.size == idx.max() - idx.min() + 1 and m[idx.min() - 1] == G.SIN
                                 and m[idx.max() + 1] == G.SIN and m[0] == G.SI and m[-1] == G.SI))
            out["Lg"] = max(out["Lg"], abs(cav.sum() * dx - mt[f"Lg_gap{i + 1}"]))
            out["Lg_param"] = max(out["Lg_param"], abs(mt[f"Lg_gap{i + 1}"] - d["Lg_gap"][i]))
            out["tisp"] = max(out["tisp"], abs((m[: nx // 2] == G.SIN).sum() * dx - mt[f"tisp_gap{i + 1}"]))
            out["t_sh_param"] = max(out["t_sh_param"], abs(mt[f"t_sh{i + 1}"] - p[0]))
            out["t_gap_param"] = max(out["t_gap_param"], abs(mt[f"t_gap{i + 1}"] - p[1]))
        zs = d["z_ts"] + (np.arange(100) + 0.5) / 100 * G.FOOT_WIN
        xs = np.linspace(0, G.PX, 9601)
        w = [(G.material_at(p, xs, G.PY / 2, z) == G.AIR).sum() * (xs[1] - xs[0]) for z in zs]
        out["top5"] = max(out["top5"], abs(np.mean(w) - mt["Lg_top5"]))
        zz = np.linspace(-5, d["z_ts"] + 1, 120001)
        mz = G.material_at(p, G.PX / 2, G.PY / 2, zz)
        for j in range(3):
            sel = (zz > d["z_sh_bot"][j] - 0.5) & (zz < d["z_sh_top"][j] + 0.5)
            out["t_sh"] = max(out["t_sh"], abs((mz[sel] == G.SI).sum() * (zz[1] - zz[0]) - mt[f"t_sh{j + 1}"]))
    out["topology_violations"] = topo_bad
    ok = (topo_bad == 0 and out["Lg"] < 3e-3 and out["tisp"] < 3e-3 and out["top5"] < 0.01 and out["t_sh"] < 0.02
          and out["Lg_param"] < 1e-6)
    rec("GV7", "지표 정의 타당성: Lg_gap=내부 스페이서 사이 캐비티 x 길이(선 스캔), tisp, Lg_top5, t_sh",
        "PASS" if ok else "FAIL", out, "scan resolution (0.001 nm), t_sh < 0.02", "logic")
    if out["t_sh_param"] > 5e-3:
        rec("GV7i", "true_metrics t_sh/t_gap 미세격자(0.05 nm, nsub 4) 양자화", "WARN",
            dict(t_sh=out["t_sh_param"], t_gap=out["t_gap_param"]), "정답 기준 오차 << 한계(0.3/0.4)", "logic",
            "한계의 ~4 % — 정보성")
    assert ok


def test_GV8_material_at_equals_slice_rects():
    rng = np.random.default_rng(5)
    P = G.sample_params(rng, 8)
    bad, area_dev = 0, 0.0
    for p in P:
        for z in rng.uniform(G.Z_BOT, G.Z_TOP, 25):
            rects = G.slice_rects(p, z)
            area_dev = max(area_dev, abs(sum((r[1] - r[0]) * (r[3] - r[2]) for r in rects) - G.PX * G.PY / 4))
            for r in rects:   # random interior points of each rectangle, all four quadrants
                u = rng.uniform(0.01, 0.99, (6, 2))
                X = r[0] + u[:, 0] * (r[1] - r[0])
                Y = r[2] + u[:, 1] * (r[3] - r[2])
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        m = G.material_at(p, G.PX / 2 + sx * X, G.PY / 2 + sy * Y, np.full(6, z))
                        bad += int((m != r[4]).sum())
    ok = bad == 0 and area_dev < 1e-9
    rec("GV8", "material_at ≡ slice_rects (4 사분면 무작위 점), 분할 면적=PX·PY/4", "PASS" if ok else "FAIL",
        dict(mismatches=bad, area_dev=area_dev), "0", "logic")
    assert ok


# =============================================================================================
# 2. materials
# =============================================================================================
def test_GM1_sige_literature_and_trend():
    w = np.array([633.0])
    n_si, n_sg = M.nk("Si", w)[0], M.nk("SiGe", w)[0]
    trend = [M.nk(f"SiGe{x}", w)[0] for x in (15, 25, 30, 35)]
    wl = np.linspace(250, 850, 601)
    kmin = min(M.nk(nm, wl).imag.min() for nm in ("air", "Si", "SiO2", "Si3N4", "SiGe"))
    alias = np.abs(M.nk("SiGe30", wl) - M.nk("SiGe", wl)).max()
    # literature: Si 633 nm 3.88+0.02i (Aspnes/Green); Ge 633 nm n > 5 (Aspnes-Studna 1983, ~5.3-5.6);
    # Si0.7Ge0.3: n ~4.1, k ~0.03-0.05 (Jellison 1993 interpolation; n rises with Ge at 632.8 nm, Jeng 1992)
    ok = (n_si.real < n_sg.real < 5.0 and n_si.imag < n_sg.imag < 0.7 and 4.0 <= n_sg.real <= 4.25
          and 0.02 <= n_sg.imag <= 0.07 and all(np.diff([t.real for t in trend]) > 0)
          and all(np.diff([t.imag for t in trend]) > 0) and kmin >= 0 and alias == 0)
    rec("GM1", "SiGe30 n,k 대표값(633 nm, Si<SiGe<Ge), Ge 분율 단조, k>=0", "PASS" if ok else "FAIL",
        dict(Si=str(np.round(n_si, 4)), SiGe30=str(np.round(n_sg, 4)), n_trend_15_25_30_35=[t.real for t in trend],
             k_min_all=kmin), "n in [4.0,4.25], k in [0.02,0.07], monotone in x", "optics")
    assert ok


def test_GM2_sige_critical_points():
    wl = np.linspace(250, 850, 1201)
    E = 1239.84193 / wl
    sel = (E > 2.4) & (E < 3.8)

    def e1max(nm):
        e = M.eps(nm, wl)
        return E[np.argmax(np.where(sel, e.real, -1e9))]

    def e2peak(nm):
        e = M.eps(nm, wl).imag
        s2 = (E > 3.8) & (E < 4.8)
        return E[np.argmax(np.where(s2, e, -1e9))]

    def e2_at(nm, x):
        return float(np.interp(x, E[::-1], M.eps(nm, wl).imag[::-1]))

    shift = e1max("Si") - e1max("SiGe")
    vals = dict(eps1max_Si=e1max("Si"), eps1max_SiGe15=e1max("SiGe15"), eps1max_SiGe30=e1max("SiGe"),
                E1_shift_eV=shift, E2_Si=e2peak("Si"), E2_SiGe=e2peak("SiGe"),
                eps2_3p0eV_Si=e2_at("Si", 3.0), eps2_3p0eV_SiGe=e2_at("SiGe", 3.0))
    # E1(x) of relaxed Si1-xGex moves from 3.40 (Si) towards 2.1 eV (Ge): ~ -0.35 eV at x = 0.3; E2 ~ constant
    ok = (0.2 < shift < 0.55 and e1max("SiGe15") > e1max("SiGe") and abs(vals["E2_Si"] - vals["E2_SiGe"]) < 0.08
          and vals["eps2_3p0eV_SiGe"] > 4 * vals["eps2_3p0eV_Si"])
    rec("GM2", "SiGe E1 임계점 저에너지 이동(ε1 최대), E2 불변, 3.0 eV 흡수 증가", "PASS" if ok else "FAIL", vals,
        "shift 0.2-0.55 eV, |ΔE2|<0.08", "optics")
    assert ok


def test_GM4_sige_k_monotonic_below_gap_region():
    wl = np.linspace(500, 850, 3501)
    out = {}
    for nm in ("Si", "SiGe"):
        k = M.nk(nm, wl).imag
        out[nm] = dict(n_rises=int((np.diff(k) > 0).sum()), max_bump=float((k - np.minimum.accumulate(k)).max()))
    ok = out["SiGe"]["n_rises"] == 0
    st = "PASS" if ok else "WARN"
    rec("GM4", "SiGe k(λ) 500–850 nm 단조 감소 (간접 갭 흡수단 아래)", st, out, "k decreasing with λ (as Si)",
        "optics", "" if ok else "Jellison 표 k 양자화(3자리)로 630–840 nm에 ±0.002 요철; 잔류 SiGe 부피 작아 영향 미미")
    if not ok:
        warn(f"GM4 SiGe k non-monotonic in 500-850 nm: bump {out['SiGe']['max_bump']:.4f}")


def test_GM3_existing_materials_unchanged():
    """Old four materials: literature anchor values (same as contact-hole round 1) and the stored contact-hole
    DB row reproduced through the default (symmetry=False) RCWA path is done in the heavy block."""
    w = np.array([300.0, 633.0])
    si, ox, sn = M.nk("Si", w), M.nk("SiO2", w), M.nk("Si3N4", w)
    ok = (abs(si[1].real - 3.88) < 0.03 and abs(si[1].imag - 0.018) < 0.01 and abs(ox[1].real - 1.457) < 0.005
          and ox.imag.max() == 0 and abs(sn[1].real - 2.01) < 0.03 and M.MATERIALS == ("air", "Si", "SiO2", "Si3N4"))
    rec("GM3", "기존 4물질 불변(문헌 앵커 + 이름·순서)", "PASS" if ok else "FAIL",
        dict(Si633=str(np.round(si[1], 4)), SiO2_633=float(ox[1].real), Si3N4_633=float(sn[1].real)),
        "Si 3.88+0.018i, SiO2 1.457, SiN 2.01", "optics")
    assert ok


@rcwa_mark
def test_GM3b_contact_hole_db_row_reproduced():
    d = np.load(os.path.join(ROOT, "data", "db.npz"))
    i = 0
    wl = np.asarray(d["wavelengths"], np.float64)[::12]
    s = spectra.simulate_params(d["params"][i].astype(np.float64), harmonics=tuple(d["harmonics"]), wl=wl)
    ref = d["spectra"][i][:, ::12]
    e = np.abs(s - ref) / spectra.noise_sigma(s)
    ok = e.max() < 1e-3
    rec("GM3b", "컨택 홀 DB 행 재현 (물질·rcwa 기본 경로 불변)", "PASS" if ok else "FAIL",
        dict(max_sigma=e.max()), "< 1e-3 σ (float32 저장)", "optics")
    assert ok


# =============================================================================================
# 3. RCWA
# =============================================================================================
def _eps(wl):
    return M.eps_table(wl, names=G.MATERIALS), M.eps("Si", wl)


@pytest.fixture(scope="module")
def NOM_LAYERS():
    return GV.optical_layers(GV.voxelize(G.NOMINAL))


@rcwa_mark
def test_GR1_uniform_stack_with_sige_equals_tmm():
    wl = WL_LIGHT
    E, Es = _eps(wl)
    mats = [G.SIGE, G.SIO2, G.SIN, G.SIGE, G.SI]
    d = np.array([10.0, 5.0, 7.0, 3.0, 4.0])
    fl = np.zeros((len(mats), 8, 8, G.N_MAT))
    for j, m in enumerate(mats):
        fl[j, ..., m] = 1.0
    nl = np.sqrt(E[:, mats])
    worst = 0.0
    for th, ph in ((0, 0), (65, 0), (40, 30)):
        rs, rp = tmm.tmm_r(wl, nl, d, 1.0, np.sqrt(Es), th)
        for fast in (True, False):
            for sym in (False, True):
                J = rcwa.reflect_zero_order(wl, fl, d, E, 1.0, Es, G.PX, G.PY, th, ph, harmonics=(1, 1),
                                            uniform_fast_path=fast, symmetry=sym)
                worst = max(worst, np.abs(J[:, 0, 0] - rs).max(), np.abs(J[:, 1, 1] - rp).max(),
                            np.abs(J[:, 0, 1]).max(), np.abs(J[:, 1, 0]).max())
    ok = worst < 1e-12
    rec("GR1", "균일층(SiGe 포함) RCWA = TMM (복소 r, 0°/65°/40°φ30°, 두 엔진, 대칭 on/off)",
        "PASS" if ok else "FAIL", dict(max_abs_dr=worst), "< 1e-12", "optics")
    assert ok


@rcwa_mark
def test_GR2_symmetry_reduction_equals_full(NOM_LAYERS):
    fl, th = NOM_LAYERS
    wl = WL_LIGHT[[1, 4]]
    E, Es = _eps(wl)
    h = (3, 2)
    a = rcwa.reflect_zero_order_multi(wl, fl, th, E, 1.0, Es, G.PX, G.PY, angles=((0, 0), (65, 0), (65, 30)),
                                      harmonics=h, symmetry=True)
    b = rcwa.reflect_zero_order_multi(wl, fl, th, E, 1.0, Es, G.PX, G.PY, angles=((0, 0), (65, 0), (65, 30)),
                                      harmonics=h, symmetry=False)
    # non-symmetric map (shifted by 5 voxels in x): symmetry=True must fall back to the full solve
    fr = np.roll(fl, 5, axis=2)
    c = rcwa.reflect_zero_order(wl, fr, th, E, 1.0, Es, G.PX, G.PY, 65, 0, harmonics=(1, 1), symmetry=True)
    c0 = rcwa.reflect_zero_order(wl, fr, th, E, 1.0, Es, G.PX, G.PY, 65, 0, harmonics=(1, 1), symmetry=False)
    v = dict(sym_vs_full=np.abs(a - b).max(), asym_fallback=np.abs(c - c0).max())
    ok = v["sym_vs_full"] < 2e-13 and v["asym_fallback"] < 1e-14
    rec("GR2", "symmetry=True = 대칭 끔 (NOMINAL, (3,2), 0°/65°/65°φ30°), 비대칭 맵 자동 전체풀이",
        "PASS" if ok else "FAIL", v, "<= 2e-13 (SPEC 2e-14 수준)", "optics")
    assert ok


@rcwa_mark
def test_GR3_energy_conservation_lossless(NOM_LAYERS):
    fl, th = NOM_LAYERS
    wl = np.array([300.0, 800.0])
    El = np.tile(np.array([1.0, 12.0, 2.1, 4.0, 16.0]), (wl.size, 1)).astype(complex)
    worst = 0.0
    for ang in ((0, 0), (65, 0), (40, 30)):
        for pol in ("s", "p"):
            r = rcwa.reflect_orders(wl, fl, th, El, 1.0, 12.0, G.PX, G.PY, ang[0], ang[1], harmonics=(2, 2), pol=pol)
            worst = max(worst, np.abs(r["R"] + r["T"] - 1).max())
    r = rcwa.reflect_orders(wl, fl, th, M.eps_table(wl, names=G.MATERIALS), 1.0, M.eps("Si", wl), G.PX, G.PY, 65, 0,
                            harmonics=(2, 2), pol="p")
    passive = bool((r["R"] + r["T"] <= 1 + 1e-12).all() and (r["R"] >= 0).all())
    ok = worst < 1e-10 and passive
    rec("GR3", "무손실 GAA 구조 에너지 보존 ΣR+ΣT=1, 흡수 시 수동성", "PASS" if ok else "FAIL",
        dict(max_abs_RT_minus_1=worst, absorbing_R_plus_T=(r["R"] + r["T"]).tolist()), "< 1e-10", "optics")
    assert ok


@rcwa_mark
def test_GR4_lateral_shift_invariance(NOM_LAYERS):
    fl, th = NOM_LAYERS
    wl = WL_LIGHT[[1, 4]]
    E, Es = _eps(wl)
    b = rcwa.reflect_zero_order_multi(wl, fl, th, E, 1.0, Es, G.PX, G.PY, harmonics=(2, 2), symmetry=False)
    v = {}
    for name, (sy, sx) in (("half_cell_x", (0, G.NX // 2)), ("x5_y3", (3, 5))):
        fr = np.roll(np.roll(fl, sx, axis=2), sy, axis=1)
        c = rcwa.reflect_zero_order_multi(wl, fr, th, E, 1.0, Es, G.PX, G.PY, harmonics=(2, 2), symmetry=False)
        v[name] = np.abs(c - b).max()
    ok = max(v.values()) < 1e-12
    rec("GR4", "측면 평행이동 불변(반 셀 x, (5,3) voxel), 0차 Jones", "PASS" if ok else "FAIL", v, "< 1e-12", "optics")
    assert ok


@rcwa_mark
def test_GR5_crosspol_phi0_and_transpose_phi90(NOM_LAYERS):
    fl, th = NOM_LAYERS
    wl = WL_LIGHT[[1, 4]]
    E, Es = _eps(wl)
    b = rcwa.reflect_zero_order_multi(wl, fl, th, E, 1.0, Es, G.PX, G.PY, harmonics=(2, 2), symmetry=False)
    xp = max(np.abs(b[..., 0, 1]).max(), np.abs(b[..., 1, 0]).max())
    t = rcwa.reflect_zero_order(wl, np.swapaxes(fl, 1, 2), th, E, 1.0, Es, G.PY, G.PX, 65, 90, harmonics=(2, 2),
                                symmetry=False)
    tr = np.abs(t - b[1]).max()
    ok = xp < 1e-13 and tr < 1e-12
    rec("GR5", "φ=0 교차편광≈0 (거울대칭), x↔y 전치 + φ=90° ≡ φ=0", "PASS" if ok else "FAIL",
        dict(crosspol=xp, transpose_phi90=tr), "< 1e-13 / < 1e-12", "optics")
    assert ok


# =============================================================================================
# 4. optical layers (G4)
# =============================================================================================
def test_GO1_optical_layers_volume_sum_thickness(P21, VOX21):
    vres, sdev, tdev = 0.0, 0.0, 0.0
    for f in VOX21[:8]:
        fl, th = GV.optical_layers(f)
        vres = max(vres, np.abs((fl * th[:, None, None, None]).sum(0) - f.sum(0) * G.DZ).max())
        sdev = max(sdev, np.abs(fl.sum(-1) - 1).max())
        tdev = max(tdev, abs(th.sum() - G.NZ * G.DZ))
    ok = vres < 1e-5 and sdev < 1e-12 and tdev < 1e-9
    rec("GO1", "optical_layers 물질 부피 보존(voxel 컬럼별), 하위층 합=1, 총두께 120 nm", "PASS" if ok else "FAIL",
        dict(volume_residual_nm=vres, sum_dev=sdev, thick_dev=tdev), "< 1e-5 nm", "voxel")
    assert ok


def test_GO2_optical_layers_nonnegative_and_passive(P21, VOX21):
    """0 <= f in every optical sub-layer, and hence Im eps_mix >= 0 (passive medium). DEFECT G-F1."""
    wl = np.linspace(250, 850, 49)
    E = M.eps_table(wl, names=G.MATERIALS)
    mins, ims = [], []
    for f in VOX21[:10]:
        fl, th = GV.optical_layers(f)
        mins.append(fl.min())
        ims.append(np.einsum("lyxm,wm->wlyx", fl, E).imag.min())
    v = dict(n_struct=len(mins), n_negative=int(np.sum(np.array(mins) < -1e-6)), min_frac=min(mins),
             n_active_medium=int(np.sum(np.array(ims) < -1e-9)), min_Im_eps=min(ims))
    ok = v["min_frac"] >= -1e-6 and v["min_Im_eps"] >= -1e-9
    rec("GO2", "optical_layers 분율 >= 0, 혼합 ε 수동성(Im ε >= 0)", "PASS" if ok else "FAIL", v,
        "min frac >= -1e-6, Im eps >= 0", "voxel",
        "원인: IPF_ITERS=100 미수렴 → 덧셈 부피 보정이 음수 생성 (1000회 -3e-5, 10000회 0). 스펙트럼 영향 <= 0.1σ")
    assert ok, f"G-F1: negative sub-layer fractions {v}"


@rcwa_mark
def test_GO3_optical_layers_vs_exact_layers():
    rng = np.random.default_rng(11)
    P = np.vstack([G.NOMINAL, G.sample_params(rng, 1 if not FULL else 3)])
    from ocdvox import gaa_spectra as gs
    wl = gs.WAVELENGTHS if FULL else WL_LIGHT
    mx, med = [], []
    for p in P:
        fl, th = GV.optical_layers(GV.voxelize(p))
        fe, te = GV.exact_layers(p)
        s1 = gs.simulate_layers(fl, th, harmonics=HARM, wl=wl)
        s2 = gs.simulate_layers(fe, te, harmonics=HARM, wl=wl)
        e = np.abs(s1 - s2) / spectra.noise_sigma(s2)
        mx.append(e.max())
        med.append(np.median(e))
    ok = max(mx) <= 1.0 and np.median(med) < 0.1
    rec("GO3", f"optical_layers vs exact_layers |ΔS|/σ (harmonics {HARM})", "PASS" if ok else "FAIL",
        dict(max_sigma=mx, median_sigma=med), "worst <= 1σ, median << 1σ (SPEC G4)", "voxel")
    assert ok


@rcwa_mark
def test_GO4_continuity_t_gap_sweep():
    from ocdvox import gaa_spectra as gs
    wl = WL_LIGHT
    xs = 9.45 + 0.02 * np.arange(-3, 4)
    S, L = [], []
    for x in xs:
        p = G.NOMINAL.copy()
        p[1] = x
        fl, th = GV.optical_layers(GV.voxelize(p))
        L.append(len(th))
        S.append(gs.simulate_layers(fl, th, harmonics=(1, 1), wl=wl))
    S = np.array(S)
    D = np.diff(S, axis=0) / spectra.noise_sigma(S[3])
    nrm = np.sqrt((D ** 2).sum((1, 2)))
    r = nrm.max() / np.median(nrm)
    ok = r <= 1.5
    rec("GO4", "연속성: t_gap 9.39–9.51, 0.02 nm 스텝 ||ΔS/σ|| 최대/중앙", "PASS" if ok else "FAIL",
        dict(ratio=r, n_layers=sorted(set(L))), "<= 1.5 (v1.3 F1 기준)", "voxel")
    assert ok


# =============================================================================================
# 5. DB smoke
# =============================================================================================
@pytest.fixture(scope="module")
def SMK():
    if not os.path.exists(SMOKE):
        pytest.skip("data/gaa/db_smoke.npz missing")
    return np.load(SMOKE)


def test_GD1_smoke_format(SMK):
    from ocdvox import gaa_spectra as gs
    S = SMK["spectra"].astype(np.float64)
    P = SMK["params"].astype(np.float64)
    ncs = (S[:, 2:] ** 2).sum(1)
    v = dict(shape=list(S.shape), finite=bool(np.isfinite(S).all()), R_min=S[:, :2].min(), R_max=S[:, :2].max(),
             ncs_dev=np.abs(ncs - 1).max(), params_in_range=bool(((P >= G.PARAM_LO) & (P <= G.PARAM_HI)).all()),
             feasible=bool(G.constraint_ok(P).all()), harmonics=SMK["harmonics"].tolist(),
             symmetry=bool(SMK["symmetry"]), layering_matches=str(SMK["layering"]) == gs.layering(),
             channels=SMK["channels"].tolist(), materials=SMK["materials"].tolist())
    ok = (v["finite"] and 0 <= v["R_min"] and v["R_max"] <= 1 and v["ncs_dev"] < 1e-6 and v["params_in_range"]
          and v["feasible"] and tuple(v["harmonics"]) == tuple(gs.HARMONICS) and v["symmetry"]
          and v["layering_matches"] and tuple(v["materials"]) == G.MATERIALS and tuple(v["channels"]) == spectra.CHANNELS)
    rec("GD1", "db_smoke 형식: NaN 없음, R∈[0,1], N²+C²+S²=1(무소편), 범위·제약, 메타데이터", "PASS" if ok else "FAIL",
        v, "ncs dev < 1e-6 (float32)", "metrology")
    assert ok


def test_GD2_smoke_voxels_split_reproducible(SMK):
    from ocdvox import gaa_database as gdb
    from ocdvox.database import make_split
    P = SMK["params"].astype(np.float64)
    Vx = np.load(SMOKE_VOX, mmap_mode="r")
    mx = 0
    for i in range(len(P)):
        v = np.rint(np.clip(GV.voxelize(P[i]), 0, 1) * 255).astype(np.int16)
        mx = max(mx, int(np.abs(v - Vx[i].astype(np.int16)).max()))
    split_ok = np.array_equal(SMK["split"], make_split(len(P), int(SMK["seed"])))
    prm = np.abs(gdb.sample_db_params(len(P), int(SMK["seed"])) - P).max()
    uniq = np.unique(P, axis=0).shape[0] == len(P)
    ok = mx == 0 and split_ok and prm == 0 and uniq and Vx.dtype == np.uint8
    rec("GD2", "voxel 재생성 일치(u8), split·params 재현, 중복 행 없음(누수 없음)", "PASS" if ok else "FAIL",
        dict(voxel_u8_maxdiff=mx, split_reproducible=split_ok, params_maxdiff=prm, unique_rows=uniq,
             split_counts=np.bincount(SMK["split"], minlength=3).tolist()), "0 / True", "metrology")
    assert ok


@rcwa_mark
def test_GD3_smoke_spectrum_regenerated(SMK):
    from ocdvox import gaa_spectra as gs
    i = 0
    p = SMK["params"][i].astype(np.float64)
    if FULL:
        s = gs.simulate_params(p)
        ref = SMK["spectra"][i]
    else:   # light: same production layers + harmonics, 2 wavelengths only
        idx = [8, 32]
        s = gs.simulate_spectrum(GV.voxelize(p), wl=gs.WAVELENGTHS[idx])
        ref = SMK["spectra"][i][:, idx]
    e = np.abs(s - ref) / spectra.noise_sigma(s)
    ok = e.max() < 1e-3
    rec("GD3", "db_smoke 스펙트럼 재계산 일치 (실사용 경로)", "PASS" if ok else "FAIL", dict(max_sigma=e.max()),
        "< 1e-3 σ (float32)", "metrology")
    assert ok


# =============================================================================================
# 6. recipe
# =============================================================================================
@rcwa_mark
def test_GP1_crb_independent_recomputation():
    from ocdvox import gaa_recipe as R
    from ocdvox import gaa_spectra as gs
    from ocdvox.recipe import Whitener
    idx = [0, 9, 10]
    h = {0: 0.1, 9: 0.05, 10: 0.05}
    p = G.NOMINAL.copy()
    S0 = gs.simulate_params(p, harmonics=HARM)
    J = []
    for j in idx:
        a, b = p.copy(), p.copy()
        a[j] += h[j]
        b[j] -= h[j]
        J.append((gs.simulate_params(a, harmonics=HARM) - gs.simulate_params(b, harmonics=HARM)) / (2 * h[j]))
    J = np.stack(J, -1)
    C = spectra.noise_cov(S0, 1.0)
    Jf = J.reshape(-1, len(idx))
    F = Jf.T @ np.linalg.solve(C, Jf)
    crb3 = 3 * np.sqrt(np.diag(np.linalg.inv(F)))
    Gm = np.array([[1.0, 0.0, 0.0], [0.0, -2.0, -2.0]])   # e.g. t_sh, and a Lg-like combination
    _, cov, sd, _, msd = R._crb_block(J, idx, Whitener(S0, 1.0), Gm)
    m_ind = 3 * np.sqrt(np.diag(Gm @ np.linalg.inv(F) @ Gm.T))
    rel = max(np.abs(crb3 - 3 * sd).max() / crb3.max(), np.abs(m_ind - 3 * msd).max() / m_ind.max())
    ok = rel < 1e-8
    rec("GP1", f"CRB 독립 재계산 (자체 중앙차분 J + noise_cov 직접 풀이, harmonics {HARM})", "PASS" if ok else "FAIL",
        dict(crb3_independent=crb3, crb3_module=3 * sd, metric_crb3=m_ind, rel=rel), "rel < 1e-8", "metrology")
    assert ok


@rcwa_mark
def test_GP2_lm_recovers_noise_free_self_data():
    from ocdvox import gaa_recipe as R
    from ocdvox import gaa_spectra as gs
    rng = np.random.default_rng(3)
    pt = G.sample_params(rng)
    pt[14] = 0.0
    free = [0, 5, 9]
    meas = gs.simulate_params(pt, harmonics=(1, 1))
    p0 = pt.copy()
    p0[free] += R.RANGE[free] * np.array([0.04, -0.03, 0.04])
    r = R.refine(meas, p0, free, harmonics=(1, 1), max_nfev=8, ftol=1e-10, xtol=1e-10)
    err = np.abs((r["params"] - pt)[free] / R.RANGE[free]).max()
    ok = err < 1e-4 and r["chi2"] < 1e-6
    rec("GP2", "LM 무노이즈 자기 데이터 복원 ((1,1), 3 부동)", "PASS" if ok else "FAIL",
        dict(chi2_init=r["chi2_init"], chi2=r["chi2"], max_rel_err=err, nsim=r["nsim"]), "rel err < 1e-4", "metrology")
    assert ok


def test_GP3_projection_and_init_from_profile():
    from ocdvox import gaa_recipe as R
    rng = np.random.default_rng(9)
    P = G.sample_params(rng, 3)
    errs, init_err = [], []
    for p in P:
        f = GV.voxelize(p).astype(np.float64)
        r = R.project_to_params(f)
        errs.append(np.abs((r["params"] - p) / R.RANGE).max())
        q = R.init_from_profile(GV.extract_profile(f))
        keep = [i for i in range(G.N_PARAMS) if i not in (5, 6, 7, 8)]   # trench cd/swa/foot degenerate (CRB)
        init_err.append(np.abs((q - p)[keep] / R.RANGE[keep]).max())
    ok = max(errs) < 1e-5 and max(init_err) < 0.02
    rec("GP3", "voxel→15 파라미터 투영 정확 복원, init_from_profile", "PASS" if ok else "FAIL",
        dict(project_max_rel=max(errs), init_max_rel_excl_trench=max(init_err)), "< 1e-5 / < 2 %", "metrology")
    assert ok


# =============================================================================================
# 7. ML code
# =============================================================================================
def test_GML1_torch_profile_equals_official(P21, VOX21):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from ocdvox import gaa_ml as ML
    F = np.stack(VOX21[:7])
    q = ML.full_to_quadrant(F)
    pt = {k: v.numpy() for k, v in ML.profile_torch(torch.from_numpy(q)).items()}
    mx = 0.0
    for i in range(len(F)):
        pe = GV.extract_profile(F[i])
        one = 1 - pe["a_u"]
        for a, b in (("lgA", "lg_c"), ("ispA", "isp_c"), ("wA", "w_c"), ("resA", "res_c"), ("lteA", "lt_e"),
                     ("speA", "sp_e")):
            mx = max(mx, np.abs(pt[a][i] - np.nan_to_num(pe[b]) * one).max())
        mx = max(mx, np.abs(pt["siA"][i] - pe["si_c"] * G.DZ).max(), np.abs(pt["auA"][i] - pe["a_u"] * G.DZ).max())
    m1 = ML.metrics_from_quadrants(q, official=True)
    m2 = ML.metrics_from_quadrants(q, official=False)
    md = max(np.nanmax(np.abs(m1[k] - m2[k])) for k in G.METRIC_NAMES)
    ok = mx < 1e-5 and md < 1e-5
    rec("GML1", "torch profile 손실(면적형) = 공식 extract_profile, 빠른 사분면 지표 = 공식", "PASS" if ok else "FAIL",
        dict(profile_max_nm=mx, metric_max=md), "< 1e-5 nm", "ml")
    assert ok


def test_GML2_prediction_sum_symmetry_all_decoders():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from ocdvox import gaa_ml as ML
    torch.manual_seed(0)
    S = np.random.default_rng(0).uniform(0.05, 0.5, (2, 5, 49)).astype(np.float32)
    v = {}
    for mode in ("band", "raster", "dense"):
        m = ML.GAAModel(ML.Config(decoder=mode), 49)
        out = m.predict(S)
        f = out["frac"]
        v[mode] = dict(sum_dev=float(np.abs(f.sum(-1) - 1).max()), min=float(f.min()), max=float(f.max()),
                       asym=float(max(np.abs(f - f[..., :, ::-1, :]).max(), np.abs(f - f[..., ::-1, :, :]).max())))
    ok = all(d["sum_dev"] < 1e-5 and d["min"] >= 0 and d["max"] <= 1 and d["asym"] == 0 for d in v.values())
    rec("GML2", "ML 출력 구조: 분율 합=1, [0,1], x·y 대칭 보장 (band/raster/dense, 미학습 모델)",
        "PASS" if ok else "FAIL", v, "sum dev < 1e-5, asym = 0", "ml")
    assert ok


def test_GML3_no_leakage_in_code():
    pytest.importorskip("torch")
    from ocdvox import gaa_ml as ML
    src = inspect.getsource(ML.train_all)
    checks = dict(
        norm_train_only="Str = data[\"spectra\"][itr]" in src and "mu = Str.mean(0)" in src,
        latent_whitening_train_only="Zt[torch.as_tensor(itr" in src,
        calibration_on_val="calibrate(model, S_dev, VQ, iva" in src,
        test_only_in_final="final_evaluation(model, data, S_dev, VQ, iva, ite" in src and src.count("ite") >= 2,
    )
    tune = inspect.getsource(ML.calibrate)
    checks["sige_threshold_on_val"] = "params[iva[:nsel]]" in tune
    ok = all(checks.values())
    rec("GML3", "데이터 누수 위험(코드 검토): 정규화·잠재 백색화=train, 보정·SiGe 임계=val, test=최종 평가만",
        "PASS" if ok else "FAIL", checks, "all True", "ml")
    assert ok


def test_GML4_clean_frac_keeps_gate_cavity(VOX21, P21):
    pytest.importorskip("torch")
    from ocdvox import gaa_ml as ML
    p = _with_res(P21)
    f = GV.voxelize(p)
    g = ML.clean_frac(f, sige_min=1.01)          # all SiGe -> air
    a, b = GV.extract_profile(f), GV.extract_profile(g)
    dlg = np.nanmax(np.abs(a["lg_c"] - b["lg_c"]))
    ok = dlg < 1e-5 and np.nanmax(b["res_c"]) == 0 and np.abs(g.sum(-1) - 1).max() < 1e-6
    rec("GML4", "SiGe→air 정리가 게이트 캐비티(lg_c) 불변, res만 변경", "PASS" if ok else "FAIL",
        dict(max_dlg=dlg), "< 1e-5", "ml")
    assert ok


def test_GD4_u8_storage_floor_info():
    """uint8 voxel storage: profile/metric floor (no RCWA; spectral floor measured once in HEAVY)."""
    if not os.path.exists(SMOKE):
        pytest.skip("smoke DB missing")
    d = np.load(SMOKE)
    Vx = np.load(SMOKE_VOX)
    P = d["params"].astype(np.float64)
    w = {}
    for i in range(len(P)):
        a = GV.extract_metrics(GV.voxelize(P[i]))
        b = GV.extract_metrics(Vx[i].astype(np.float32) / 255)
        for k, lim in G.CONTROL_LIMITS.items():
            w[k] = max(w.get(k, 0.0), abs(a[k] - b[k]) / lim)
    wk = max(w, key=w.get)
    rec("GD4", "uint8 voxel 저장 바닥: 지표 오차/한계 (스펙트럼 바닥 0.62σ max, χ² 0.02 — HEAVY)", "WARN",
        dict(worst_metric=wk, worst_ratio=w[wk], spectral_floor=HEAVY["GD4_u8_voxel_floor"]),
        "metric floor < 5 % of limit; spectral max < 1σ", "metrology/ml",
        "u8 정답 voxel 로 폐루프 χ²를 계산하면 0.02 바닥, 점별 0.6σ; 정답은 voxelize(p) float 사용 권장 (03은 이미 사용)")
    warn(f"GD4 uint8 storage floor: metric {wk} {w[wk]:.3f} x limit; spectral max 0.62 sigma (optical_layers on u8)")
    assert w[wk] < 0.05


def test_GD5_metrology_report_matches_smoke_db():
    """Documentation consistency: reports/gaa_metrology_expert.md section 4 describes db_smoke.npz."""
    if not os.path.exists(SMOKE):
        pytest.skip("smoke DB missing")
    d = np.load(SMOKE)
    txt = open(os.path.join(ROOT, "reports", "gaa_metrology_expert.md"), encoding="utf-8").read()
    sec = txt[txt.find("## 4."):txt.find("## 5.")]
    import re
    seed_ok = re.search(rf"seed\s*{int(d['seed'])}\b", sec) is not None
    lay_ok = str(d["layering"]) in sec
    ok = seed_ok and lay_ok
    rec("GD5", "계측 보고서 4절 smoke DB 기술 = 실제 파일 (seed, layering)", "PASS" if ok else "WARN",
        dict(file_seed=int(d["seed"]), file_layering=str(d["layering"]), report_mentions_seed=seed_ok,
             report_mentions_layering=lay_ok), "일치", "metrology",
        "" if ok else "보고서는 '--seed 7', layering 'TAU_EPS=0.0001,BETA_EPS=3.0,T_DROP=0.001' — 파일은 seed 0, "
                      "'TAU_EPS=0.0001,T_DROP=1e-07+sym' (재생성 후 문서 미갱신)")
    if not ok:
        warn("GD5 metrology report section 4 describes an older db_smoke.npz (seed/layering)")


def test_GML5_final_evaluation_reference_vs_spec_G1():
    """SPEC G1: evaluation always extract_profile(frac_pred) vs extract_profile(frac_true). gaa_ml.final_evaluation
    scores against true_metrics(params) (0.05 nm analytic). Difference = voxel floor (GV6: <= 9 % of limits)."""
    pytest.importorskip("torch")
    from ocdvox import gaa_ml as ML
    src = inspect.getsource(ML.final_evaluation)
    uses_fine = "true_metrics_batch(P)" in src
    uses_voxel_truth = "metrics_from_quadrants(tq)" in src and "vox_floor" in src
    st = "WARN" if uses_fine else "PASS"
    rec("GML5", "ML 학습 로그 최종 평가 기준 = SPEC G1(voxel 정답 추출)인가", st,
        dict(reference_true_metrics_fine=uses_fine, reports_vox_floor=uses_voxel_truth), "G1: voxel truth",
        "ml", "gaa_02 로그 수치는 0.05 nm 해석 정답 기준 — 대시보드·03(G1 기준)과 혼용 금지, 라벨 명시 권장")
    if uses_fine:
        warn("GML5 gaa_ml.final_evaluation scores vs true_metrics (fine), not voxel truth (SPEC G1)")


# #############################################################################################
# R2. ROUND 2 (2026-12-16): full DB, trained model, result JSONs, CRB, round-1 WARN dispositions
# #############################################################################################
DB = os.path.join(ROOT, "data", "gaa", "db.npz")
DB_VOX = os.path.join(ROOT, "data", "gaa", "voxels.npy")
RES = os.path.join(ROOT, "results", "gaa")
EVAL_SEED = 2024     # gaa_03_evaluate.py default, recorded in summary.json "seed"

# Heavy one-off measurements of round 2 (production settings (3,2)+sym, 49 wl, 2 workers; reproduced in the
# report).  The light pytest re-runs a subset (1-2 RCWA solves each).
HEAVY2 = {
    "G2D3_full_db_regen": dict(rows=[0, 1234, 3999], max_sigma=[1.66e-5, 1.70e-5, 1.72e-5], max_abs=2.95e-8,
                               setting="gaa_spectra.simulate_params(params) vs db.npz spectra, 49 wl", status="PASS"),
    "G2M3_full_closure": dict(
        setting="model.predict(S_meas, refine=False/True) float frac -> simulate_spectrum; chi2 = r'C^-1 r / 245, "
                "C = spectra.noise_cov(meas); S_meas = add_noise(test spectra, default_rng(2024))",
        ml_367=[103.768, 103.8], ml_328=[27.104, 27.1], ml_23=[79.807, 79.81], ml_refined_367=[6.481, 6.481],
        ml_params_367=[8.146, 8.146], classic_23_from_4digit_params=[2.913, 2.948], truth_23=1.0115,
        note="[recomputed, closure.json]; classic from the 4-significant-digit params in classic_vs_ml.json", status="PASS"),
    "G2E5_full_refine_chi2": dict(
        setting="refine.json per_sample params (4 significant digits) -> simulate_params -> chi2 vs S_meas",
        classic_23=[1.048, 1.040], classic_367=[1.134, 1.131], ml_23=[1.061, 1.057], ml_367=[0.889, 0.885],
        truth_23=[1.0115, 1.012], truth_367=[0.9465, 0.9465], max_rel=0.008, status="PASS"),
    "G2C1_full_crb": dict(
        setting="own J at NOMINAL: central FD with DEFAULT_STEPS (res_w one-sided at 0), (3,2)+sym 49 wl, 31 solves; "
                "own metric Jacobian (logic_metrics(extract_profile(voxelize))); F = J' noise_cov^-1 J",
        worst_rel=dict(full15_no_prior=4e-4, full15_range_prior=3e-4, classic11=2e-4, classic11_model_error=2e-4,
                       classic11_bias_rms=3e-4), pass_flag_mismatch=0, J_vs_sensitivity_json_rel_max=4.9e-4,
        status="PASS"),
    "G2E3_bootstrap_seed_robustness": dict(
        setting="B-A paired bootstrap, B=4000, 200 seeds, metrics recomputed from refine.json per_sample params",
        frac_seeds_CI_upper_below_0=dict(Lg_gap2=0.35, Lg_gap3=0.84, Lg_gap_mean=0.0, tisp_mean=1.0, t_sh2=0.0,
                                         tisp_gap2=0.0),
        CI_upper_median=dict(Lg_gap2=0.0064, Lg_gap3=-0.0144, Lg_gap_mean=0.059), status="WARN"),
    "G2M2_air_below_true_sti": dict(
        n=16, of=400, note="ML puts the STI top ~1-2.7 nm (one slice) too low; the air stays connected to the top "
                           "(enclosed air components 0), bottom slice air <= 2.2e-4 -> regression error, not an "
                           "impossible structure", status="INFO"),
}


def _chi2(meas, sim):
    """Independent chi2: r' C^-1 r / N with the full instrument covariance at the measured spectrum."""
    C = spectra.noise_cov(meas, 1.0)
    r = (np.asarray(meas) - np.asarray(sim)).ravel()
    return float(r @ np.linalg.solve(C, r) / r.size)


def _mvec(frac):
    m = G.logic_metrics(GV.extract_profile(np.asarray(frac)))
    return np.array([float(m.get(k, np.nan)) for k in G.METRIC_NAMES]), bool(m.get("ok", False))


_GROUP = {**{k: "A1" for k in G.OBSERVABLE_METRICS}, **{k: "A2" for k in G.PRIOR_METRICS},
          **{k: "B" for k in G.WEAK_METRICS}}


def _table(E):
    """own 3 sigma (= 3 RMSE over finite rows) / pass L0, L1 / group counts from errors E (n, METRIC_NAMES)."""
    out, cnt = {}, {}
    for j, k in enumerate(G.METRIC_NAMES):
        e = E[:, j]
        e = e[np.isfinite(e)]
        s3 = float(3 * np.sqrt(np.mean(e ** 2))) if e.size else np.nan
        out[k] = dict(three_sigma=s3, bias=float(e.mean()) if e.size else np.nan)
        for ln, L in (("L0", G.CONTROL_LIMITS_L0), ("L1", G.CONTROL_LIMITS_L1)):
            if k in L:
                out[k][f"pass_{ln}"] = bool(s3 <= L[k])
    for ln, L in (("L0", G.CONTROL_LIMITS_L0), ("L1", G.CONTROL_LIMITS_L1)):
        cnt[f"_n_pass_{ln}"] = sum(out[k][f"pass_{ln}"] for k in L)
        for g in ("A1", "A2", "B"):
            ks = [k for k in L if _GROUP.get(k) == g]
            cnt[f"_pass_{ln}_{g}"] = f"{sum(out[k][f'pass_{ln}'] for k in ks)}/{len(ks)}"
    return out, cnt


def _json_counts(pc):
    return {k: pc[k] for k in pc if k.startswith("_n_pass_") or k.startswith("_pass_")}


@pytest.fixture(scope="module")
def R2DB():
    if not os.path.exists(DB):
        pytest.skip("data/gaa/db.npz missing")
    return np.load(DB)


@pytest.fixture(scope="module")
def R2TEST(R2DB):
    """test split, measured spectra of gaa_03 (seed 2024), truth metrics (voxel and 0.05 nm analytic)."""
    idx = np.flatnonzero(R2DB["split"] == 2)
    P = R2DB["params"].astype(np.float64)[idx]
    S_true = R2DB["spectra"].astype(np.float64)[idx]
    S_meas = spectra.add_noise(S_true, np.random.default_rng(EVAL_SEED), 1.0)
    T = np.array([_mvec(GV.voxelize(p))[0] for p in P])
    Tf = np.array([[float(G.true_metrics(p).get(k, np.nan)) for k in G.METRIC_NAMES] for p in P])
    return dict(idx=idx, P=P, S_true=S_true, S_meas=S_meas, T=T, Tf=Tf)


def _json(name):
    pth = os.path.join(RES, name)
    if not os.path.exists(pth):
        pytest.skip(f"{name} missing")
    return json.load(open(pth))


# ------------------------------------------------------------------------------------------- R2 DB
def test_R2_G2D1_full_db_format(R2DB):
    from ocdvox import gaa_spectra as gs
    S = R2DB["spectra"].astype(np.float64)
    P = R2DB["params"].astype(np.float64)
    ncs = (S[:, 2:] ** 2).sum(1)
    v = dict(shape=list(S.shape), finite=bool(np.isfinite(S).all() and np.isfinite(P).all()),
             R_min=S[:, :2].min(), R_max=S[:, :2].max(), ncs_max=ncs.max(), ncs_dev=np.abs(ncs - 1).max(),
             params_in_range=bool(((P >= G.PARAM_LO) & (P <= G.PARAM_HI)).all()),
             feasible=float(G.constraint_ok(P).mean()), harmonics=R2DB["harmonics"].tolist(),
             symmetry=bool(R2DB["symmetry"]), factorization=str(R2DB["factorization"]),
             layering_matches=str(R2DB["layering"]) == gs.layering(),
             wavelengths_ok=bool(np.allclose(R2DB["wavelengths"], gs.WAVELENGTHS)),
             channels=R2DB["channels"].tolist(), materials=R2DB["materials"].tolist(),
             n_layers=[int(R2DB["n_layers"].min()), int(R2DB["n_layers"].max())])
    # N = (1-|rho|^2)/(1+|rho|^2), C, S = 2 Re/Im rho/(1+|rho|^2) -> N^2+C^2+S^2 = 1 exactly (no cross-pol at phi=0)
    ok = (v["shape"] == [4000, 5, 49] and v["finite"] and v["R_min"] >= 0 and v["R_max"] <= 1
          and v["ncs_max"] <= 1 + 1e-6 and v["ncs_dev"] < 1e-6 and v["params_in_range"] and v["feasible"] == 1.0
          and tuple(v["harmonics"]) == tuple(gs.HARMONICS) and v["symmetry"] and v["factorization"] == "nv"
          and v["layering_matches"] and v["wavelengths_ok"] and tuple(v["channels"]) == spectra.CHANNELS
          and tuple(v["materials"]) == G.MATERIALS)
    rec2("G2D1", "전체 DB 형식: (4000,5,49), NaN 없음, R∈[0,1], N²+C²+S²≤1 (=1 무소편), 범위·제약, 메타데이터",
         "PASS" if ok else "FAIL", v, "ncs dev < 1e-6 (float32)", "metrology")
    assert ok


def test_R2_G2D2_full_db_split_voxels_leakage(R2DB):
    from scipy.spatial import cKDTree
    from ocdvox import gaa_database as gdb
    from ocdvox.database import make_split
    P = R2DB["params"].astype(np.float64)
    sp = R2DB["split"]
    Vx = np.load(DB_VOX, mmap_mode="r")
    rows = np.sort(np.random.default_rng(123).choice(len(P), 60, replace=False))
    vmax, asym, nl_dev = 0, 0, 0
    for i in rows:
        v = np.asarray(Vx[i]).astype(np.int16)
        f = GV.voxelize(P[i])
        vmax = max(vmax, int(np.abs(np.rint(np.clip(f, 0, 1) * 255).astype(np.int16) - v).max()))
        asym = max(asym, int(np.abs(v - v[:, :, ::-1]).max()), int(np.abs(v - v[:, ::-1]).max()))
        nl_dev = max(nl_dev, abs(len(GV.optical_layers(f)[1]) - int(R2DB["n_layers"][i])))
    smin, smax = 999, 0
    for s0 in range(0, len(P), 500):
        ss = np.asarray(Vx[s0:s0 + 500]).astype(np.int16).sum(-1)
        smin, smax = min(smin, int(ss.min())), max(smax, int(ss.max()))
    Pn = (P - G.PARAM_LO) / (np.asarray(G.PARAM_HI) - G.PARAM_LO)
    tree = cKDTree(Pn[sp == 0])
    d_te = tree.query(Pn[sp == 2])[0]
    d_tr = tree.query(Pn[sp == 0], k=2)[0][:, 1]
    v = dict(split_counts=np.bincount(sp, minlength=3).tolist(),
             split_reproducible=bool(np.array_equal(sp, make_split(len(P), int(R2DB["seed"])))),
             params_regen_maxdiff=float(np.abs(gdb.sample_db_params(len(P), int(R2DB["seed"])) - P).max()),
             unique_params=int(np.unique(P, axis=0).shape[0]),
             unique_spectra=int(np.unique(R2DB["spectra"].reshape(len(P), -1), axis=0).shape[0]),
             nn_test_train_min=float(d_te.min()), nn_test_train_median=float(np.median(d_te)),
             nn_train_train_median=float(np.median(d_tr)), vox_dtype=str(Vx.dtype), vox_shape=list(Vx.shape),
             vox_regen_maxdiff_60=vmax, vox_asym_60=asym, n_layers_regen_dev_60=nl_dev, u8_sum_range=[smin, smax])
    ok = (v["split_counts"] == [3200, 400, 400] and v["split_reproducible"] and v["params_regen_maxdiff"] == 0
          and v["unique_params"] == 4000 and v["unique_spectra"] == 4000 and vmax == 0 and asym == 0 and nl_dev == 0
          and 253 <= smin and smax <= 257 and Vx.dtype == np.uint8
          and v["nn_test_train_min"] > 0.1 and abs(v["nn_test_train_median"] / v["nn_train_train_median"] - 1) < 0.1)
    rec2("G2D2", "split 3200/400/400 재현, params 재현, 중복 없음·누수 없음(최근접 거리), voxel u8 재생성·대칭·n_layers",
         "PASS" if ok else "FAIL", v, "0 diff; NN test-train ~ NN train-train", "metrology")
    assert ok


@rcwa_mark
def test_R2_G2D3_full_db_spectra_regenerated(R2DB):
    """Current code (G-F1 fix in optical_layers) reproduces the stored spectra -> DB was made with the fixed code."""
    from ocdvox import gaa_spectra as gs
    rows = [0, 3999]
    worst = 0.0
    for i in rows:
        p = R2DB["params"][i].astype(np.float64)
        if FULL:
            s, ref = gs.simulate_params(p), R2DB["spectra"][i]
        else:
            idx = [8, 32]
            s = gs.simulate_spectrum(GV.voxelize(p), wl=gs.WAVELENGTHS[idx])
            ref = R2DB["spectra"][i][:, idx]
        worst = max(worst, float((np.abs(s - ref) / spectra.noise_sigma(s)).max()))
    ok = worst < 1e-3
    rec2("G2D3", "DB 스펙트럼 재계산 일치 (현재 코드 = DB 생성 코드, G-F1 수정 포함)", "PASS" if ok else "FAIL",
         dict(max_sigma=worst, rows=rows, heavy=HEAVY2["G2D3_full_db_regen"]), "< 1e-3 σ (float32)", "metrology")
    assert ok


# ------------------------------------------------------------------------------------------- R2 G-F1
def test_R2_G2O1_GF1_fixed_survey():
    wl = np.linspace(250, 850, 49)
    E = M.eps_table(wl, names=G.MATERIALS)
    P = np.vstack([G.NOMINAL, G.sample_params(np.random.default_rng(11), 3), G.sample_params(np.random.default_rng(5), 40)])
    mins, ims, vres = [], [], []
    for p in P:
        f = GV.voxelize(p).astype(np.float64)
        fl, th = GV.optical_layers(f)
        mins.append(fl.min())
        ims.append(np.einsum("lyxm,wm->wlyx", fl, E).imag.min())
        vres.append(np.abs((fl * th[:, None, None, None]).sum(0) - f.sum(0) * G.DZ).max())
    rng = np.random.default_rng(7)
    noisy = []
    for s in (0.02, 0.1):
        for p in P[:3]:
            f = np.clip(GV.voxelize(p).astype(np.float64) + s * rng.standard_normal((G.NZ, G.NY, G.NX, G.N_MAT)), 0, None)
            noisy.append(GV.optical_layers(f / f.sum(-1, keepdims=True))[0].min())
    v = dict(n=len(P), n_negative=int(np.sum(np.array(mins) < -1e-12)), min_frac=float(min(mins)),
             n_Im_eps_negative=int(np.sum(np.array(ims) < -1e-12)), min_Im_eps=float(min(ims)),
             max_volume_residual_nm=float(max(vres)), noisy_min_frac=float(min(noisy)),
             round1=dict(n_negative=44, min_frac=-0.0082, n_Im_negative=35, min_Im=-0.353))
    ok = v["n_negative"] == 0 and v["n_Im_eps_negative"] == 0 and v["noisy_min_frac"] >= 0 and v["max_volume_residual_nm"] < 1e-5
    rec2("G2O1", "G-F1 수정 확인: Round 1의 44 구조 조사 재현 (분율 ≥ 0, Im ε ≥ 0, 부피 보존) + 노이즈 voxel",
         "PASS" if ok else "FAIL", v, "0 negative, Im eps >= 0, vol res < 1e-5 nm", "voxel")
    assert ok


# ------------------------------------------------------------------------------------------- R2 ML
@pytest.fixture(scope="module")
def R2ML(R2TEST):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(2)
    from scipy import ndimage
    from ocdvox import gaa_ml as ML
    from ocdvox import gaa_recipe as R
    if not os.path.exists(os.path.join(ROOT, "models", "gaa", "gaa_ml.pt")):
        pytest.skip("models/gaa missing")
    model = ML.GAAModel.load(os.path.join(ROOT, "models", "gaa"), device="cpu")
    P, S = R2TEST["P"], R2TEST["S_meas"]
    n = len(P)
    wl = np.linspace(250, 850, 49)
    E = M.eps_table(wl, names=G.MATERIALS)
    zc, e = G.z_centers(), G.z_edges()
    out = {m: dict(M=np.full((n, len(G.METRIC_NAMES)), np.nan), ok=np.zeros(n, bool)) for m in ("ml", "ml_refined", "ml_params")}
    phys = {m: dict(sum_dev=0.0, fmin=1.0, fmax=0.0, asym=0.0, floating=0, enclosed_air=0, air_bottom=0.0,
                    air_below_true_sti=0, sheets3=0, ol_min=1.0, ol_min_Im=1e9) for m in ("ml", "ml_refined")}
    keep = {}
    for s0 in range(0, n, 40):
        rows = np.arange(s0, min(n, s0 + 40))
        for mode, refine in (("ml", False), ("ml_refined", True)):
            r = model.predict(S[rows], refine=refine)
            for j, i in enumerate(rows):
                f = np.asarray(r["frac"][j], np.float64)
                out[mode]["M"][i], out[mode]["ok"][i] = _mvec(r["frac"][j])
                ph = phys[mode]
                ph["sum_dev"] = max(ph["sum_dev"], float(np.abs(f.sum(-1) - 1).max()))
                ph["fmin"], ph["fmax"] = min(ph["fmin"], float(f.min())), max(ph["fmax"], float(f.max()))
                ph["asym"] = max(ph["asym"], float(np.abs(f - f[:, :, ::-1]).max()), float(np.abs(f - f[:, ::-1]).max()))
                lab, nc = ndimage.label((1.0 - f[..., G.AIR]) > 0.5)              # solid components
                ph["floating"] += int(nc - len(set(np.unique(lab[-1])) - {0}) > 0)
                la, na = ndimage.label(f[..., G.AIR] > 0.5)                       # air components
                ph["enclosed_air"] += int(na - len(set(np.unique(la[0])) - {0}) > 0)
                ph["air_bottom"] = max(ph["air_bottom"], float(f[-1, ..., G.AIR].max()))
                below = e[:-1] <= -P[i, 13]
                ph["air_below_true_sti"] += int(below.any() and f[below][..., G.AIR].max() > 0.5)
                si = f[:, 15:17, 15:17, G.SI].mean((1, 2))                        # stack-centre column, z > 0
                b = ((si > 0.5) & (zc > 0)).astype(int)
                ph["sheets3"] += int(int(np.sum(np.diff(b) == 1) + b[0]) == 3)
                fl, _ = GV.optical_layers(f)
                ph["ol_min"] = min(ph["ol_min"], float(fl.min()))
                ph["ol_min_Im"] = min(ph["ol_min_Im"], float(np.einsum("lyxm,wm->wlyx", fl, E).imag.min()))
                if int(i) == 367:
                    keep[mode] = np.asarray(r["frac"][j], np.float32)
            if mode == "ml":
                for j, i in enumerate(rows):
                    out["ml_params"]["M"][i], out["ml_params"]["ok"][i] = _mvec(GV.voxelize(R.make_feasible(r["params_hat"][j])))
    return dict(out=out, phys=phys, keep=keep, n=n)


def test_R2_G2M1_test_metrics_recomputed(R2TEST, R2ML):
    mt = _json("metrics_test.json")
    sm = _json("summary.json")
    v, ok = {}, True
    for m, d in R2ML["out"].items():
        tb, cnt = _table(d["M"] - R2TEST["T"])
        tbf, _ = _table(d["M"] - R2TEST["Tf"])
        js = mt["methods"][m]
        rel = {k: abs(tb[k]["three_sigma"] - js["metrics"][k]["three_sigma"]) / max(js["metrics"][k]["three_sigma"], 1e-9)
               for k in G.METRIC_NAMES}
        relf = max(abs(tbf[k]["three_sigma"] - js["metrics_vs_fine"][k]["three_sigma"])
                   / max(js["metrics_vs_fine"][k]["three_sigma"], 1e-9) for k in G.METRIC_NAMES)
        pm = [k for k in G.CONTROL_LIMITS_L0 if tb[k]["pass_L0"] != js["metrics"][k]["pass_L0"]
              or tb[k]["pass_L1"] != js["metrics"][k]["pass_L1"]]
        cj = _json_counts(js["metrics"])
        sk = sm["test_set"][m]
        s_dev = max(abs(sk["key"][k]["three_sigma"] - js["metrics"][k]["three_sigma"]) for k in sk["key"])
        v[m] = dict(max_rel_3sigma=max(rel.values()), worst=max(rel, key=rel.get), max_rel_vs_fine=relf,
                    pass_mismatch=pm, counts=cnt, counts_equal=cnt == cj, ok_rate=float(d["ok"].mean()),
                    ok_rate_json=js["ok_rate"], summary_key_dev=s_dev,
                    summary_counts_equal=_json_counts(sk["pass_counts"]) == cj)
        ok &= (v[m]["max_rel_3sigma"] < 2e-3 and relf < 2e-3 and not pm and v[m]["counts_equal"]
               and v[m]["ok_rate"] == js["ok_rate"] and s_dev == 0 and v[m]["summary_counts_equal"])
    rec2("G2M1", "test 400 지표 독립 재계산 (predict(add_noise seed 2024) → extract_profile → logic_metrics, 자체 3σ·판정·집계) "
         "vs metrics_test.json·summary.json", "PASS" if ok else "FAIL", v, "rel < 2e-3 (4 유효숫자), 판정·집계 동일", "ml/metrology")
    assert ok


def test_R2_G2M2_predicted_voxels_physical(R2ML):
    ph = R2ML["phys"]
    n = R2ML["n"]
    v = {m: dict(d, sheets3_rate=d["sheets3"] / n) for m, d in ph.items()}
    ok = all(d["sum_dev"] < 1e-5 and d["fmin"] >= 0 and d["fmax"] <= 1 + 1e-6 and d["asym"] == 0 and d["floating"] == 0
             and d["enclosed_air"] == 0 and d["air_bottom"] < 1e-2 and d["sheets3"] == n and d["ol_min"] >= 0
             and d["ol_min_Im"] >= 0 for d in ph.values())
    rec2("G2M2", "예측 voxel 물리 가능성 (400×2): 분율 합=1·[0,1]·대칭, 떠 있는 고체 0, 갇힌 air 0, 격자 바닥 air, "
         "시트 3개(독립 컬럼 계수), optical_layers ≥ 0·Im ε ≥ 0", "PASS" if ok else "FAIL", v,
         "0 / 0 / < 1e-2 / 100 %", "ml",
         "air_below_true_sti = 정답 STI 상면 아래에 예측 air>0.5 (STI 높이 회귀 오차, 위쪽 air와 연결 — 불가능 구조 아님)")
    assert ok


@rcwa_mark
def test_R2_G2M3_closure_chi2_recomputed(R2TEST, R2ML):
    from ocdvox import gaa_spectra as gs
    clo = _json("closure.json")
    i = 367
    j = clo["rows"].index(i)
    S_meas = R2TEST["S_meas"][i]
    v = {}
    for mode in ("ml",) if not FULL else ("ml", "ml_refined"):
        s = gs.simulate_spectrum(R2ML["keep"][mode].astype(np.float64))
        v[mode] = dict(recomputed=_chi2(S_meas, s), json=clo["methods"][mode]["chi2"][j])
    v["truth"] = dict(recomputed=_chi2(S_meas, R2TEST["S_true"][i]))
    med = {m: float(np.median(d["chi2"])) for m, d in clo["methods"].items()}
    sm = _json("summary.json")
    v["median_consistency"] = max(abs(med[m] - clo["methods"][m]["chi2_median"]) / clo["methods"][m]["chi2_median"] for m in med)
    v["summary_equal"] = all(sm["closure_chi2_median"][m] == clo["methods"][m]["chi2_median"] for m in med)
    v["heavy"] = HEAVY2["G2M3_full_closure"]
    ok = (all(abs(d["recomputed"] - d["json"]) / d["json"] < 2e-3 for k, d in v.items() if isinstance(d, dict) and "json" in d)
          and v["median_consistency"] < 2e-3 and v["summary_equal"])
    rec2("G2M3", "예측 voxel RCWA 폐루프 χ² 재계산 (row 367, 독립 χ² = r'C⁻¹r/N) vs closure.json·summary.json",
         "PASS" if ok else "FAIL", v, "rel < 2e-3", "metrology")
    assert ok


# ------------------------------------------------------------------------------------------- R2 evaluation JSONs
@pytest.fixture(scope="module")
def R2REF(R2TEST):
    ref = _json("refine.json")
    rows = ref["rows"]
    T = np.array([R2TEST["T"][i] for i in rows])
    meth = {}
    for ini, a, b in (("classic", "classic_to_15", "classic11"), ("ml", "ml_to_15", "ml_start")):
        ps = {r["row"]: r for r in ref["fits"][ini]["per_sample"]}
        meth[a] = np.array([_mvec(GV.voxelize(np.array(ps[i]["params"], np.float64)))[0] for i in rows])
        meth[b] = np.array([_mvec(GV.voxelize(np.array(ps[i]["start"], np.float64)))[0] for i in rows])
    return dict(ref=ref, rows=rows, T=T, meth=meth)


def test_R2_G2E1_summary_cross_consistency():
    sm, cv, se, rf = _json("summary.json"), _json("classic_vs_ml.json"), _json("sensitivity.json"), _json("refine.json")
    iss = []
    for m in cv["key_tables"]:
        if cv["key_tables"][m] != sm["classic_subset"]["key"].get(m):
            iss.append(("classic_subset.key", m))
        if _json_counts(cv["methods"][m]["metrics"]) != _json_counts(sm["classic_subset"]["pass_counts"].get(m, {})):
            iss.append(("classic_subset.pass_counts", m))
    for blk, src in (("full15_no_prior", se["full15"]["metrics"]), ("full15_range_prior", se["full15"]["metrics_prior"]),
                     ("classic11", se["classic11"]["metrics"]), ("classic11_model_error", se["classic11"]["model_error"]["metrics"])):
        iss += [("crb", blk, k) for k, val in sm["crb"][blk].items() if val != src[k]]
    for m in rf["key_tables"]:
        if rf["key_tables"][m] != sm["refine"]["key"][m] or rf["pass_counts"][m] != sm["refine"]["pass_counts"][m]:
            iss.append(("refine", m))
    if rf["rows"] != cv["rows"]:
        iss.append(("rows",))
    per = {p["row"]: p for p in cv["classic_fit"]["per_sample"]}
    st = max(float(np.abs(np.array(r["start"]) - np.array(per[r["row"]]["params"])).max()) for r in rf["fits"]["classic"]["per_sample"])
    if st > 0:
        iss.append(("A start != classic params", st))
    ok = not iss
    rec2("G2E1", "결과 JSON 교차 일관성: summary ↔ classic_vs_ml·sensitivity·refine (key 표, 통과 집계, CRB 블록, 행, A 출발점)",
         "PASS" if ok else "FAIL", dict(issues=iss), "동일", "metrology")
    assert ok


def test_R2_G2E2_refine_metrics_recomputed(R2REF):
    ref = R2REF["ref"]
    v, ok = {}, True
    for m, X in R2REF["meth"].items():
        tb, cnt = _table(X - R2REF["T"])
        js = ref["methods"][m]["metrics"]
        rel = {k: abs(tb[k]["three_sigma"] - js[k]["three_sigma"]) / max(js[k]["three_sigma"], 1e-9) for k in G.CONTROL_LIMITS_L0}
        pm = [k for k in G.CONTROL_LIMITS_L0 if tb[k]["pass_L0"] != js[k]["pass_L0"] or tb[k]["pass_L1"] != js[k]["pass_L1"]]
        v[m] = dict(max_rel_3sigma=max(rel.values()), worst=max(rel, key=rel.get), pass_mismatch=pm, counts=cnt,
                    counts_equal=cnt == _json_counts(ref["pass_counts"][m]))
        ok &= v[m]["max_rel_3sigma"] < 0.03 and not pm and v[m]["counts_equal"]
    rec2("G2E2", "refine.json per_sample params(4 유효숫자) → voxelize → 지표 독립 재계산: key 3σ·L0/L1 판정·집계",
         "PASS" if ok else "FAIL", v, "rel < 3 % (파라미터 반올림), 판정·집계 동일", "metrology")
    assert ok


def test_R2_G2E3_ab_bootstrap_and_spec_g7(R2REF):
    """refine_compare_AB.json (B=4000, ref A) and the numbers of SPEC G7."""
    ab = _json("refine_compare_AB.json")
    ref = R2REF["ref"]
    A, B, T = R2REF["meth"]["classic_to_15"], R2REF["meth"]["ml_to_15"], R2REF["T"]
    names = tuple(G.KEY_METRICS) + tuple(G.WEAK_METRICS)
    rng = np.random.default_rng(12345)
    pt_dev, sig_own, sig_json, border = 0.0, [], [], {}
    for k in names:
        j = G.METRIC_NAMES.index(k)
        EA, EB = A[:, j] - T[:, j], B[:, j] - T[:, j]
        n = EA.size
        dd = 3 * np.sqrt(np.mean(EB ** 2)) - 3 * np.sqrt(np.mean(EA ** 2))
        jj = ab["metrics"][k]["vs_ref"]["ml_to_15"]
        pt_dev = max(pt_dev, abs(dd - jj["diff"]) / max(abs(jj["diff"]), 1e-3))
        ups = []
        for _ in range(40):                    # 40 independent bootstrap runs (B = 4000): is the decision seed-stable?
            ib = rng.integers(0, n, (4000, n))
            d = 3 * np.sqrt((EB[ib] ** 2).mean(-1)) - 3 * np.sqrt((EA[ib] ** 2).mean(-1))
            ups.append(float(np.percentile(d, 97.5)))
        frac_sig = float(np.mean(np.array(ups) < 0))
        if frac_sig > 0.5:
            sig_own.append(k)
        if jj["ci95"][1] < 0:
            sig_json.append(k)
        if 0.05 < frac_sig < 0.95:
            border[k] = dict(diff=dd, ci_upper_json=jj["ci95"][1], ci_upper_median=float(np.median(ups)),
                             frac_runs_significant=frac_sig)
    spec_sig = ["Lg_top5", "cd_mid", "tisp_mean", "W_sh2", "cd_side", "Lg_gap3", "Lg_spread", "swa", "foot5"]
    fits = ref["fits"]
    g7 = dict(chi2_A=fits["classic"]["chi2_median"], chi2_B=fits["ml"]["chi2_median"], chi2_truth=ref["truth_chi2_median"],
              start_classic=fits["classic"]["chi2_init_median"], start_ml=fits["ml"]["chi2_init_median"],
              pass_classic11=ref["pass_counts"]["classic11"]["_n_pass_L0"], pass_A=ref["pass_counts"]["classic_to_15"]["_n_pass_L0"],
              pass_B=ref["pass_counts"]["ml_to_15"]["_n_pass_L0"],
              B_groups=[ref["pass_counts"]["ml_to_15"][f"_pass_L0_{g}"] for g in ("A1", "A2", "B")],
              all_B_0of10=all(ref["pass_counts"][m]["_pass_L0_B"] == "0/10" for m in ref["pass_counts"]),
              Lg_gap_mean=[ab["metrics"]["Lg_gap_mean"]["vs_ref"]["ml_to_15"]["diff"]] + ab["metrics"]["Lg_gap_mean"]["vs_ref"]["ml_to_15"]["ci95"],
              ab_B=ab["B"], ab_ref=ab["ref"], n_rows=ab["n_rows"])
    spec_ok = (round(g7["chi2_A"], 2) == 1.02 and round(g7["chi2_B"], 2) == 0.97 and round(g7["chi2_truth"], 2) == 1.01
               and round(g7["start_classic"], 2) == 1.61 and round(g7["start_ml"], 1) == 11.6
               and (g7["pass_classic11"], g7["pass_A"], g7["pass_B"]) == (6, 11, 16) and g7["B_groups"] == ["7/7", "3/4", "0/10"]
               and g7["all_B_0of10"] and abs(g7["Lg_gap_mean"][0] + 0.60) < 0.005 and abs(g7["Lg_gap_mean"][1] + 1.37) < 0.005
               and abs(g7["Lg_gap_mean"][2] - 0.07) < 0.005 and g7["ab_B"] == 4000 and g7["ab_ref"] == "classic_to_15"
               and sorted(sig_json) == sorted(spec_sig))
    # 3 sigma of A/B in the AB file vs refine.json (AB is computed from the rounded per_sample params)
    ab_vs_ref = max(abs(ab["metrics"][k]["methods"][m]["three_sigma"] - ref["methods"][m]["metrics"][k]["three_sigma"])
                    / ref["methods"][m]["metrics"][k]["three_sigma"] for k in names for m in ("classic_to_15", "ml_to_15"))
    v = dict(point_estimate_max_rel_dev=pt_dev, sig_json=sig_json, sig_own_majority_of_40_runs=sig_own, spec_sig=spec_sig,
             borderline=border, g7=g7, spec_numbers_match=spec_ok, ab_vs_refine_3sigma_max_rel=ab_vs_ref,
             seed_robustness=HEAVY2["G2E3_bootstrap_seed_robustness"])
    ok = pt_dev < 2e-3 and spec_ok
    rec2("G2E3", "A/B 짝 bootstrap 재계산 (점추정·CI·유의 목록) + SPEC G7 수치 = JSON", "PASS" if ok else "FAIL", v,
         "점추정 rel < 2e-3, G7 수치 일치", "metrology/manager")
    if border:
        rec2("G2E3w", "G7 유의/비유의 분류의 경계 지표 (CI 상한이 bootstrap MC 오차 안에서 0)", "WARN",
             dict(borderline=border, frac_seeds_significant_200=HEAVY2["G2E3_bootstrap_seed_robustness"]["frac_seeds_CI_upper_below_0"]),
             "유의 판정이 bootstrap 시드에 안정 (5–95 % 밖)", "metrology/manager",
             "Lg_gap2(SPEC: n.s.)는 200 시드 중 35 %에서 유의, Lg_gap3(SPEC: 유의)는 84 % — '경계'로 표기 권장")
        warn(f"G2E3w borderline B-A significance: {sorted(border)}")
    if ab_vs_ref > 2e-3:
        rec2("G2E3p", "refine_compare_AB.json 출처·정밀도: 생성 스크립트 없음, 4 유효숫자 per_sample params에서 재계산 → "
             f"refine.json·summary.json 3σ와 최대 {ab_vs_ref:.1%} 차; gaa_04의 A 출발점도 반올림 params (χ²_init 중앙 1.611 vs 고전 1.586)",
             "WARN", dict(ab_vs_refine_3sigma_max_rel=ab_vs_ref), "같은 값", "metrology",
             "AB 생성 코드를 scripts/gaa_04_refine.py(또는 별도 스크립트)에 넣고 full-precision params(npz)로 계산 권장")
        warn(f"G2E3p refine_compare_AB.json differs from refine.json by up to {ab_vs_ref:.1%} (rounded params, no script)")
    assert ok


@rcwa_mark
def test_R2_G2E5_refine_chi2_recomputed(R2TEST):
    from ocdvox import gaa_spectra as gs
    ref = _json("refine.json")
    ps = {r["row"]: r for r in ref["fits"]["classic"]["per_sample"]}
    i = 23
    s = gs.simulate_params(np.array(ps[i]["params"], np.float64))
    v = dict(classic_23=dict(recomputed=_chi2(R2TEST["S_meas"][i], s), json=ps[i]["chi2"]),
             truth_23=dict(recomputed=_chi2(R2TEST["S_meas"][i], R2TEST["S_true"][i]), json=ps[i]["truth_chi2"]),
             heavy=HEAVY2["G2E5_full_refine_chi2"])
    ok = (abs(v["classic_23"]["recomputed"] - v["classic_23"]["json"]) / v["classic_23"]["json"] < 0.02
          and abs(v["truth_23"]["recomputed"] - v["truth_23"]["json"]) < 1e-3)
    rec2("G2E5", "refine 최종 χ² RCWA 재계산 (4 유효숫자 params) vs refine.json", "PASS" if ok else "FAIL", v,
         "rel < 2 % (반올림), truth < 1e-3", "metrology")
    assert ok


# ------------------------------------------------------------------------------------------- R2 CRB
def test_R2_G2C1_crb_summary_independent():
    """summary.json crb block: own Fisher (noise_cov solve) + own metric Jacobian.  Light: J rebuilt from
    sensitivity.json (4-digit values, 2 % tolerance); FULL: own central-difference RCWA Jacobian (0.2 %)."""
    sm = _json("summary.json")["crb"]
    se = _json("sensitivity.json")
    lo, hi = np.asarray(G.PARAM_LO, float), np.asarray(G.PARAM_HI, float)
    RG = hi - lo
    st = np.array([0.1, 0.1, 0.2, 0.1, 0.2, 0.1, 0.05, 0.05, 0.1, 0.05, 0.05, 0.05, 0.05, 0.2, 0.2])
    p0 = np.asarray(G.NOMINAL, float)
    pts = []
    for j in range(G.N_PARAMS):
        a, b = p0.copy(), p0.copy()
        a[j] += st[j]
        b[j] -= st[j]
        if not G.constraint_ok(b[None])[0]:
            b = p0.copy()                                   # res_w = 0 at NOMINAL: one-sided
        pts.append((a, b))
    Gm = np.nan_to_num(np.stack([(_mvec(GV.voxelize(a))[0] - _mvec(GV.voxelize(b))[0]) / (a[j] - b[j])
                                 for j, (a, b) in enumerate(pts)], -1))
    if FULL:
        from ocdvox import gaa_spectra as gs
        S0 = gs.simulate_params(p0)
        J = np.stack([(gs.simulate_params(a) - gs.simulate_params(b)) / (a[j] - b[j]) for j, (a, b) in enumerate(pts)], -1)
        tol = 2e-3
    else:
        sig = np.asarray(se["noise_sigma"])
        J = np.stack([np.asarray(se["sens_spectra"]["values"][nm]) * sig * 10 / RG[j] for j, nm in enumerate(G.PARAM_NAMES)], -1)
        S0 = np.asarray(se["nominal_spectrum"])
        tol = 0.02
    C = spectra.noise_cov(S0, 1.0)

    def cov_of(idx, prior):
        Jf = J[..., idx].reshape(-1, len(idx))
        F = Jf.T @ np.linalg.solve(C, Jf)
        return np.linalg.inv(F + np.diag(12.0 / RG[idx] ** 2)) if prior else np.linalg.pinv(F, rcond=1e-13)

    def m3(cov, idx):
        return 3 * np.sqrt(np.clip(np.einsum("mi,ij,mj->m", Gm[:, idx], cov, Gm[:, idx]), 0, None))
    allp, cf, fx = list(range(G.N_PARAMS)), list(G.CLASSIC_FREE), list(G.CLASSIC_FIXED)
    vals = dict(full15_no_prior=m3(cov_of(allp, False), allp), full15_range_prior=m3(cov_of(allp, True), allp),
                classic11=m3(cov_of(cf, False), cf))
    Jf, Jx = J[..., cf].reshape(-1, len(cf)), J[..., fx].reshape(-1, len(fx))
    K = np.linalg.solve(Jf.T @ np.linalg.solve(C, Jf), Jf.T @ np.linalg.solve(C, Jx))
    A = Gm[:, cf] @ K - Gm[:, fx]
    mu = 0.5 * (lo[fx] + hi[fx])
    br = np.sqrt(np.einsum("mi,ij,mj->m", A, np.outer(mu, mu) + np.diag(RG[fx] ** 2 / 12), A))
    vals["classic11_model_error"] = np.sqrt(9 * br ** 2 + vals["classic11"] ** 2)
    worst, pm = {}, []
    for blk, arr in vals.items():
        key = "total_3sigma" if blk == "classic11_model_error" else "crb_3sigma"
        r = {k: abs(arr[G.METRIC_NAMES.index(k)] - sm[blk][k][key]) / sm[blk][k][key] for k in G.KEY_METRICS}
        worst[blk] = (max(r, key=r.get), max(r.values()))
        pm += [(blk, k) for k in G.KEY_METRICS if (arr[G.METRIC_NAMES.index(k)] <= G.CONTROL_LIMITS_L0[k]) != sm[blk][k]["pass_L0"]]
    ok = all(w[1] < tol for w in worst.values()) and not pm
    rec2("G2C1", "summary.json CRB 블록 독립 재계산 (15 no prior / range prior / 고전 11 / 고전 모델오차, KEY 11지표)",
         "PASS" if ok else "FAIL", dict(worst_rel=worst, pass_mismatch=pm, J_source="own RCWA" if FULL else "sensitivity.json",
                                       heavy=HEAVY2["G2C1_full_crb"]), f"rel < {tol}", "metrology")
    assert ok


def test_R2_G2C2_crb_configs():
    pth = os.path.join(RES, "crb_configs.json")
    if not os.path.exists(pth):
        rec2("G2C2", "측정 구성 확장 CRB (crb_configs.json)", "NOT_CHECKED", None, "-", "metrology", "파일 없음")
        pytest.skip("crb_configs.json missing")
    c = json.load(open(pth))
    S = c["structures"]
    L1 = G.CONTROL_LIMITS_L1
    sup = [("base", "a_phi90")]
    for s_ in ("1", "3", "10"):
        sup += [("base", f"b_phase_{s_}mrad"), ("a_phi90", f"c_phi90+phase_{s_}mrad"), (f"b_phase_{s_}mrad", f"c_phi90+phase_{s_}mrad")]
    sup += [("b_phase_10mrad", "b_phase_3mrad"), ("b_phase_3mrad", "b_phase_1mrad"),
            ("c_phi90+phase_10mrad", "c_phi90+phase_3mrad"), ("c_phi90+phase_3mrad", "c_phi90+phase_1mrad")]
    worst, nviol, nprior = 0.0, 0, 0
    for s in S:
        for lo_, hi_ in sup:
            for tab in ("metrics", "metrics_prior"):
                for k, a in s["configs"][lo_][tab].items():
                    b = s["configs"][hi_][tab][k]["crb_3sigma"]
                    r = (b - a["crb_3sigma"]) / max(a["crb_3sigma"], 1e-12)
                    worst = max(worst, r)
                    nviol += int(r > 1e-3)
        for cf in s["configs"]:
            for k, a in s["configs"][cf]["metrics"].items():
                nprior += int(s["configs"][cf]["metrics_prior"][k]["crb_3sigma"] > a["crb_3sigma"] * (1 + 1e-6))
    focus = c["focus_metrics"]

    def npass(cf, tab, agg):
        return int(sum(agg([s["configs"][cf][tab][k]["crb_3sigma"] for s in S]) <= L1[k] for k in focus))
    table = {cf: [npass(cf, "metrics", np.median), npass(cf, "metrics_prior", np.median)] for cf in S[0]["configs"]}
    spec_g8 = {"base": [1, 6], "a_phi90": [2, 8], "b_phase_1mrad": [4, 9], "b_phase_3mrad": [2, 7], "b_phase_10mrad": [2, 7],
               "c_phi90+phase_1mrad": [7, 10]}
    rep = {cf: [round(float(np.median([s["configs"][cf]["metrics"][k]["crb_3sigma"] for s in S])), 2)
                for k in ("Lg_gap_mean", "Lg_gap2", "Lg_top5", "cd_mid")] for cf in S[0]["configs"]}
    spec_rep = {"base": [1.13, 3.52, 5.04, 1.78], "a_phi90": [0.56, 2.66, 1.89, 0.86], "b_phase_1mrad": [0.42, 1.49, 2.24, 0.81],
                "c_phi90+phase_1mrad": [0.29, 1.19, 1.47, 0.56]}
    c1_out = [k for k in focus if np.median([s["configs"]["c_phi90+phase_1mrad"]["metrics"][k]["crb_3sigma"] for s in S]) > L1[k]]
    worst_c1 = npass("c_phi90+phase_1mrad", "metrics", np.max)
    summ = _json("summary.json")["crb"]["full15_no_prior"]
    nom = S[0]["configs"]["base"]["metrics"]
    nom_dev = max(abs(nom[k]["crb_3sigma"] - summ[k]["crb_3sigma"]) / summ[k]["crb_3sigma"] for k in G.KEY_METRICS)
    spec_ok = (all(table[k] == v for k, v in spec_g8.items()) and all(rep[k] == v for k, v in spec_rep.items())
               and sorted(c1_out) == sorted(["swa", "foot5", "Lg_top5", "Lg_gap2", "Lg_spread"]) and worst_c1 == 3)
    v = dict(n_structures=len(S), monotonic_violations=nviol, max_rel_increase=worst, prior_gt_noprior=nprior,
             g8_table=table, g8_rep=rep, c1_outside=c1_out, c1_worst_structure_pass=worst_c1, spec_g8_match=spec_ok,
             nominal_base_vs_summary_rel=nom_dev)
    ok = nviol == 0 and nprior == 0 and spec_ok and nom_dev < 1e-3
    rec2("G2C2", "crb_configs: 정보 추가 단조성(구성 포함관계·σφ 1<3<10 mrad), prior ≤ no prior, SPEC G8 표, NOMINAL base = summary CRB",
         "PASS" if ok else "FAIL", v, "위반 0, G8 수치 일치", "metrology/manager")
    assert ok


# ------------------------------------------------------------------------------------------- R2 round-1 WARN dispositions
def test_R2_G2W_round1_warn_dispositions():
    rd = lambda f: open(os.path.join(ROOT, "reports", f), encoding="utf-8").read()   # noqa: E731
    logic, metro, opt, ml = rd("logic_expert.md"), rd("gaa_metrology_expert.md"), rd("gaa_optics_expert.md"), rd("gaa_ml_expert.md")
    d = np.load(SMOKE) if os.path.exists(SMOKE) else None
    sec4 = metro[metro.find("## 4."):metro.find("## 5.")]
    import re
    st = {
        "GV5w": ("PASS" if "검증 GV5w" in logic and "0.083" in logic else "WARN", "logic", "logic_expert.md 4절 정정(중점 규칙 0.083 nm 명시)"),
        "GD5": ("PASS" if d is not None and re.search(rf"seed\s*{int(d['seed'])}\b", sec4) and str(d["layering"]) in sec4 else "WARN",
                "metrology", "계측 보고서 4절이 현재 smoke·본 DB(seed 0, layering 문자열) 기술"),
        "GD4": ("PASS" if "GD4" in sec4 and "uint8" in sec4 else "WARN", "metrology/ml",
                "폐루프·정답 스펙트럼은 float voxelize 경로(closure.json closure_path에도 명시) — 바닥은 수용(문서화)"),
        "GM4": ("PASS" if "## 7. GM4" in opt and "0.17σ" in opt else "WARN", "optics",
                "광학 보고서 7절 영향 평가: 단조 보정 시 최악 0.17σ, 지표 편향 ≤ L0의 2 % → 수용"),
        "GV7i": ("PASS", "logic", "정보성(한계의 ~3 %), 수용"),
    }
    # GML5: labels added (1 절 머리, 8.4절 대조표, 9절 규칙) but 2절 표에 무라벨 문장 1개가 남음
    stale = "평가는 항상 `logic_metrics(extract_profile(frac))` vs `true_metrics(params)`" in ml
    labelled = "채점 기준 라벨 (GML5)" in ml and "### 8.4" in ml
    st["GML5"] = ("PASS" if labelled and not stale else "WARN", "ml",
                  "라벨·8.4 대조표·9절 표기 규칙 반영" + ("; 잔여: 2절 표 '평가는 항상 … vs true_metrics(params)' (SPEC G1과 반대, 무라벨)" if stale else ""))
    for k, (s_, own, note) in st.items():
        rec2(f"G2W-{k}", f"Round 1 WARN {k} 처리 확인", s_, None, "보고서 반영", own, note)
    if stale:
        warn("G2W-GML5 gaa_ml_expert.md section 2 still states evaluation vs true_metrics(params) without label")
    rec2("G2X-dash", "결과 JSON ↔ 대시보드 GAA 수치 일치", "NOT_CHECKED", None, "-", "dashboard",
         "dashboard/에 GAA 내용 없음(검색 0건) — 대시보드 반영 후 Round 3")
    assert all(v[0] in ("PASS", "WARN") for v in st.values())
