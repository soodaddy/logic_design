"""Build compact dashboard datasets ({rows, meta} JSON) from the Voxel-OCD evaluation results.

Usage (from the project root; standard library only, any python3 works):
    python3 dashboard/build_datasets.py                       # results/ -> dashboard/datasets/
    python3 dashboard/build_datasets.py path/to/results --out path/to/datasets \
        --verification path/to/verification.json             # default: <results>/verification.json

Inputs  (written by scripts/03_evaluate.py, plus the physics verifier's verification.json):
    summary.json, metrics_test.json, classic_vs_ml.json, closure.json, noise_robustness.json,
    sensitivity.json, examples.json, hybrid.json (04_hybrid.py, optional), verification.json (optional)
Outputs (one file per dataset id, each {"rows": [...], "meta": [{label, value, type?, lang?}]}):
    headline, summary, depth_rmse, strata, cases, case_params, case_profile, case_xsec, case_xsec_std,
    case_spectra, grid, noise, sensitivity, sens_profile, correlation, sens_spectra, nominal_spectrum,
    closure, closure_stats, classic_vs_ml, hybrid, verification, run_info

Every number is copied or derived here (never typed in by hand); derived values (deltas, the noise-scaled
CRB line, the ML profile uncertainty band, verification counts) are rows so the page can mark them.
Floats are rounded to 4 significant digits, NaN/inf -> null. A missing input gives empty rows and a meta
note instead of an error, so the page shows "no data" for that part only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ------------------------------------------------------------------------------------------- labels
METHOD_KO = {
    "ml_refined": "voxel-ML (잠재 보정)",
    "ml_direct": "voxel-ML (직접 디코딩)",
    "ml_params": "ML 파라미터 회귀 (기준선)",
    "classic": "고전 OCD (사다리꼴, 라이브러리+LM)",
    "classic_oracle": "고전 OCD (정답 근방 시작)",
    "hybrid_ml+lm13": "ML 파라미터 → 13-파라미터 LM",
    "hybrid": "ML + 물리 정밀화 (하이브리드)",
    "hybrid_init": "하이브리드 초기값 (voxel → 13-파라미터 투영)",
    "truth": "정답 구조 (노이즈 바닥)",
    "crb_classic7_1s": "고전 7-파라미터 CRB 1σ (노이즈 비례)",
}
SCOPE_KO = {"test": "테스트셋 전체", "subset": "고전 비교 부분집합"}
CASE_KO = {
    "typical (median ML error)": ("대표 사례 (ML 오차 중앙값)", "대표"),
    "strongly bowed": ("강한 보잉", "강한 보잉"),
    "strongly elliptical": ("강한 타원", "강한 타원"),
    "worst ML case": ("ML 최악 사례", "ML 최악"),
    "large free-form residual": ("큰 자유형 잔차", "자유형 잔차"),
    "near-trapezoid (classic model valid)": ("사다리꼴에 가까움 (고전 모델 유효)", "사다리꼴형"),
    "strong taper": ("강한 테이퍼", "강한 테이퍼"),
    "large mask/oxide CD step": ("큰 마스크/산화막 CD 단차", "CD 단차"),
}
STRATA_KO = {
    "bow<4": "보잉 < 4 nm",
    "bow4-8": "보잉 4–8 nm",
    "bow>=8": "보잉 ≥ 8 nm",
    "near_trapezoid(bow<3,|a|sum<2)": "사다리꼴형 (보잉 < 3, Σ|a| < 2)",
}
PARAM_INFO = {  # name: (Korean label, unit)
    "t_mask": ("Si3N4 마스크 두께", "nm"),
    "t_ox": ("SiO2 두께", "nm"),
    "d_rec": ("Si 리세스 깊이", "nm"),
    "cd_top": ("산화막 상단 CD", "nm"),
    "taper_r": ("테이퍼 비 cd_bot/cd_top", ""),
    "bow_amp": ("보잉 진폭", "nm"),
    "bow_pos": ("보잉 위치 (깊이 비 u)", ""),
    "bow_w": ("보잉 폭 (u 단위 σ)", ""),
    "a2": ("자유형 잔차 P2 계수", "nm"),
    "a3": ("자유형 잔차 P3 계수", "nm"),
    "a4": ("자유형 잔차 P4 계수", "nm"),
    "mask_dcd": ("마스크 CD − cd_top", "nm"),
    "ell": ("타원비 Dy/Dx", ""),
}
FILM_INFO = {"t_mask": "Si3N4 마스크 두께", "t_ox": "SiO2 두께", "d_rec": "Si 리세스 깊이", "top_z": "스택 상단 높이"}
CHANNELS_DEFAULT = ("Rxx_0", "Ryy_0", "N_65", "C_65", "S_65")
MATS = ("air", "Si", "SiO2", "Si3N4")
MAT_COL = {"air": "air", "Si": "si", "SiO2": "sio2", "Si3N4": "sin"}


# ------------------------------------------------------------------------------------------- utils
def num(x, sig=4):
    """Round to `sig` significant digits; NaN/inf/None/non-numeric -> None."""
    if x is None or isinstance(x, bool):
        return x
    if isinstance(x, int):
        return x
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    if v == 0:
        return 0.0
    return float(f"{v:.{sig}g}")


def get(d, *path, default=None):
    for p in path:
        if isinstance(d, dict) and p in d:
            d = d[p]
        elif isinstance(d, list) and isinstance(p, int) and -len(d) <= p < len(d):
            d = d[p]
        else:
            return default
    return d


def median(vals):
    v = sorted(x for x in vals if x is not None and math.isfinite(x))
    if not v:
        return None
    m = len(v) // 2
    return v[m] if len(v) % 2 else 0.5 * (v[m - 1] + v[m])


def shown_path(v):
    """Never publish absolute local paths: project-relative inside the project, else '…/<parent>/<name>'."""
    if not v or not os.path.isabs(str(v)):
        return v
    v = os.path.normpath(str(v))
    if v.startswith(ROOT + os.sep):
        return os.path.relpath(v, ROOT)
    return os.path.join("…", *v.split(os.sep)[-2:])


def sub(a, b):
    return None if a is None or b is None else a - b


class Builder:
    def __init__(self, results, out, verification):
        self.results = results
        self.out = out
        self.verification = verification
        self.loaded = {}
        self.written = {}
        with open(os.path.abspath(__file__), encoding="utf-8") as f:
            self.source = f.read()
        self.stamp = time.strftime("%Y-%m-%d %H:%M:%S")

    def load(self, name, path=None):
        path = path or os.path.join(self.results, name)
        if name in self.loaded:
            return self.loaded[name][0]
        data = None
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        self.loaded[name] = (data, path)
        return data

    def describe_inputs(self, names):
        parts = []
        for n in names:
            data, path = self.loaded.get(n, (None, os.path.join(self.results, n)))
            rel = shown_path(os.path.abspath(path))
            if data is None:
                parts.append(f"{rel} (없음)")
            else:
                st = os.stat(path)
                parts.append(f"{rel} ({st.st_size / 1e3:.0f} kB, {time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))})")
        return "; ".join(parts)

    def write(self, ds_id, rows, desc, inputs, extra_meta=()):
        missing = [n for n in inputs if self.loaded.get(n, (None,))[0] is None]
        meta = [{"label": "설명", "value": desc},
                {"label": "입력 파일", "value": self.describe_inputs(inputs)}]
        if missing:
            meta.append({"label": "주의", "value": "입력 파일 없음: " + ", ".join(missing) + " — 이 데이터셋은 비어 있거나 일부만 채워짐"})
        meta += [{"label": str(k), "value": str(v)} for k, v in extra_meta if v is not None and str(v) != ""]
        meta += [{"label": "생성 시각", "value": self.stamp},
                 {"label": "생성 명령", "value": "python3 dashboard/build_datasets.py <results 디렉터리> --out <datasets 디렉터리>"},
                 {"label": "생성 스크립트 (dashboard/build_datasets.py)", "value": self.source, "type": "code", "lang": "python"}]
        os.makedirs(self.out, exist_ok=True)
        path = os.path.join(self.out, f"{ds_id}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "meta": meta}, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        self.written[ds_id] = (len(rows), os.path.getsize(path))

    # --------------------------------------------------------------------------------- datasets
    def build_all(self):
        for n in ("summary.json", "metrics_test.json", "classic_vs_ml.json", "closure.json",
                  "noise_robustness.json", "sensitivity.json", "examples.json", "hybrid.json"):
            self.load(n)
        self.load("verification.json", self.verification)
        self.ds_summary()
        self.ds_depth()
        self.ds_strata()
        self.ds_cases()
        self.ds_noise()
        self.ds_sensitivity()
        self.ds_closure()
        self.ds_classic_vs_ml()
        self.ds_hybrid()
        self.ds_verification()
        self.ds_headline()
        self.ds_run_info()

    def hyb(self):
        return self.loaded.get("hybrid.json", (None,))[0] or {}

    def hyb_rows(self):
        """hybrid per-sample results keyed by evaluation row."""
        return {r.get("row"): r for r in get(self.hyb(), "hybrid_fit", "per_sample") or []}

    # summary ------------------------------------------------------------------------------
    @staticmethod
    def method_row(scope, method, v):
        films = v.get("films", {})
        ps = v.get("per_sample_D_eq_zpos_rmse", {})
        iou = v.get("iou", {})
        return {
            "key": f"{scope}:{method}", "scope": scope, "scope_ko": SCOPE_KO[scope],
            "method": method, "method_ko": METHOD_KO.get(method, method), "n": v.get("n"),
            "iou_mean": num(iou.get("mean")), "iou_air": num(iou.get("air")), "iou_si": num(iou.get("Si")),
            "iou_sio2": num(iou.get("SiO2")), "iou_sin": num(iou.get("Si3N4")),
            "D_eq_rmse_zpos": num(get(v, "D_eq", "rmse_zpos")), "D_eq_bias_zpos": num(get(v, "D_eq", "bias_zpos")),
            "D_eq_rmse": num(get(v, "D_eq", "rmse")),
            "Dx_rmse": num(get(v, "Dx", "rmse")), "Dy_rmse": num(get(v, "Dy", "rmse")),
            "t_mask_rmse": num(get(films, "t_mask", "rmse")), "t_ox_rmse": num(get(films, "t_ox", "rmse")),
            "d_rec_rmse": num(get(films, "d_rec", "rmse")), "top_z_rmse": num(get(films, "top_z", "rmse")),
            "t_ox_bias": num(get(films, "t_ox", "bias")),
            "ps_median": num(ps.get("median")), "ps_p90": num(ps.get("p90")), "ps_max": num(ps.get("max")),
            "valid_mismatch": num(v.get("valid_mismatch")),
        }

    def ds_summary(self):
        rows = []
        mt = self.loaded["metrics_test.json"][0] or {}
        cv = self.loaded["classic_vs_ml.json"][0] or {}
        for scope, src in (("test", mt), ("subset", cv)):
            for m, v in (src.get("methods") or {}).items():
                if v and v.get("n"):
                    rows.append(self.method_row(scope, m, v))
        # hybrid recipe (04_hybrid.py) on the same classic subset (same rows, same measurement noise)
        for m in ("hybrid", "hybrid_init"):
            v = get(self.hyb(), "methods", m)
            if v and v.get("n"):
                rows.append(self.method_row("subset", m, v))
        self.summary_rows = {r["key"]: r for r in rows}
        self.write("summary", rows,
                   "방법별 핵심 지표. scope=test: 테스트셋 전체(ML 방법만), scope=subset: 고전 OCD를 적합한 같은 부분집합(모든 방법). "
                   "D_eq_rmse_zpos = 산화막 구간(z>0) 등가직경 D_eq(z) RMSE [nm], *_rmse 막 두께 RMSE [nm], iou_* = 물질별 soft IoU, "
                   "ps_* = 샘플별 D_eq(z>0) RMSE의 분위수 [nm]. 모든 profile은 extract_profile(예측) vs extract_profile(정답).",
                   ["metrics_test.json", "classic_vs_ml.json", "hybrid.json"],
                   [("노이즈 수준", mt.get("noise_level")), ("평가 split", mt.get("split")),
                    ("하이브리드", "method=hybrid / hybrid_init 행은 hybrid.json (같은 부분집합 행, 같은 측정 노이즈)")])

    # depth ----------------------------------------------------------------------------------
    def ds_depth(self):
        rows = []
        hy = self.hyb()
        hsrc = {"z": hy.get("z"), "methods": {m: v for m, v in (hy.get("methods") or {}).items() if m in ("hybrid", "hybrid_init")}}
        for scope, src in (("test", self.loaded["metrics_test.json"][0] or {}), ("subset", self.loaded["classic_vs_ml.json"][0] or {}),
                           ("subset", hsrc)):
            z = src.get("z") or []
            for m, v in (src.get("methods") or {}).items():
                if not v or not v.get("n"):
                    continue
                for iz, zz in enumerate(z):
                    rows.append({"scope": scope, "method": m,
                                 "method_ko": METHOD_KO.get(m, m), "iz": iz, "z": num(zz),
                                 "deq_rmse": num(get(v, "D_eq", "rmse_z", iz)), "deq_bias": num(get(v, "D_eq", "bias_z", iz)),
                                 "dx_rmse": num(get(v, "Dx", "rmse_z", iz)), "dy_rmse": num(get(v, "Dy", "rmse_z", iz)),
                                 "count": get(v, "D_eq", "count_z", iz)})
        self.write("depth_rmse", rows,
                   "깊이(z, 슬라이스 중심 [nm])별 CD 오차. deq_rmse/deq_bias = D_eq(z) RMSE/평균 편향 [nm], dx/dy_rmse = Dx/Dy RMSE [nm], "
                   "count = 그 깊이에서 정답·예측 모두 홀이 있는 샘플 수. z=0이 원래 Si 표면, z>0 산화막·마스크, z<0 리세스.",
                   ["metrics_test.json", "classic_vs_ml.json", "hybrid.json"])

    def ds_strata(self):
        rows = []
        hy = self.hyb()
        hstr = {s: {m: mv for m, mv in v.items() if m in ("hybrid", "hybrid_init")}
                for s, v in (hy.get("stratified") or {}).items()}
        for scope, src in (("test", self.loaded["metrics_test.json"][0] or {}), ("subset", self.loaded["classic_vs_ml.json"][0] or {}),
                           ("subset", {"stratified": hstr})):
            for s, v in (src.get("stratified") or {}).items():
                for m, mv in v.items():
                    if not isinstance(mv, dict):
                        continue
                    rows.append({"key": f"{scope}:{s}:{m}", "scope": scope, "stratum": s, "stratum_ko": STRATA_KO.get(s, s),
                                 "method": m, "method_ko": METHOD_KO.get(m, m), "n": mv.get("n"),
                                 "D_eq_rmse_zpos": num(mv.get("D_eq_rmse_zpos")), "D_eq_bias_zpos": num(mv.get("D_eq_bias_zpos")),
                                 "Dx_rmse_zpos": num(mv.get("Dx_rmse_zpos"))})
        self.strata_rows = {r["key"]: r for r in rows}
        self.write("strata", rows,
                   "보잉 진폭(bow_amp)·자유형 잔차 크기로 나눈 층별 D_eq(z>0) RMSE/편향 [nm]. 고전 사다리꼴 모델의 모델 오차가 보잉이 클수록 커지는지 본다. "
                   "hybrid / hybrid_init 행은 hybrid.json.",
                   ["metrics_test.json", "classic_vs_ml.json", "hybrid.json"])

    # cases ----------------------------------------------------------------------------------
    def ds_cases(self):
        ex = self.loaded["examples.json"][0] or {}
        cases = ex.get("cases") or []
        z = ex.get("z") or []
        coord = ex.get("coord") or []
        chans = ex.get("channels") or list(CHANNELS_DEFAULT)
        wls = ex.get("wavelengths") or []
        mats = ex.get("materials") or list(MATS)
        pnames = ex.get("param_names") or list(PARAM_INFO)
        dx = (coord[1] - coord[0]) if len(coord) > 1 else None
        nz = len(z)
        dz = abs(z[0] - z[1]) if nz > 1 else None
        grid = [{"key": "grid", "nx": len(coord), "dx": num(dx), "px": num(dx * len(coord)) if dx else None,
                 "nz": nz, "dz": num(dz), "z_top": num(z[0] + dz / 2) if dz else None,
                 "z_bot": num(z[-1] - dz / 2) if dz else None, "x0": num(coord[0]) if coord else None,
                 "materials": ",".join(mats), "channels": ",".join(chans)}] if z and coord else []

        # Sections are mirror-symmetric about the hole centre by construction (truth/classic voxelised exactly, ML
        # mirrored from a quadrant). If every stored row is a palindrome we keep only ix < nx/2 (the page mirrors it).
        def palin(a):
            return all(list(r) == list(r)[::-1] for r in a)
        half = bool(cases) and all(
            palin(s.get("labels") or []) and all(palin(f) for f in (s.get("frac") or [])) and
            all(palin(f) for f in (s.get("std_milli") or []))
            for c in cases for k in (c.get("sections") or {}).values() for s in k.values())
        if grid:
            grid[0]["half"] = half
        self.write("grid", grid, "voxel 격자 기하(대시보드 단면 축 계산용). nx·dx·px [nm] 측면, nz·dz [nm] 수직, z_top/z_bot [nm] 격자 경계, "
                   "half = 단면 데이터를 거울 대칭 절반(ix < nx/2)만 저장했는지.", ["examples.json"])

        def enc(row):
            v = [int(x) for x in row]
            v = v[:len(v) // 2] if half else v
            return "" if not any(v) else ",".join(str(x) for x in v)

        crow, prow, profrows, xrows, srows, sprows = [], [], [], [], [], []
        for order, c in enumerate(cases):
            cid = c.get("row")
            lab = c.get("label", "")
            ko, short = CASE_KO.get(lab, (lab, lab))
            met = c.get("metrics", {})
            gof = c.get("gof", {})
            pt = c.get("params_true", {})
            has_cl = "classic" in (c.get("sections") or {}) or "params_classic" in c
            crow.append({
                "case": cid, "order": order, "label": lab, "label_ko": ko, "short_ko": short,
                "db_index": c.get("db_index"), "has_classic": bool(has_cl),
                "ml_rmse": num(met.get("ml_D_eq_rmse_zpos")), "ml_params_rmse": num(met.get("ml_params_D_eq_rmse_zpos")),
                "classic_rmse": num(met.get("classic_D_eq_rmse_zpos")), "oracle_rmse": num(met.get("classic_oracle_D_eq_rmse_zpos")),
                "ml_iou": num(get(met, "ml_iou", "mean")), "classic_iou": num(met.get("classic_iou_mean")),
                "chi2_truth": num(get(gof, "truth", "chi2")), "chi2_ml": num(get(gof, "ml", "chi2")),
                "chi2_ml_params": num(get(gof, "ml_params", "chi2")), "chi2_classic": num(get(gof, "classic", "chi2")),
                "chi2_oracle": num(get(gof, "classic_oracle", "chi2")),
                "gof_ml": num(get(gof, "ml", "gof_r2"), 6), "gof_classic": num(get(gof, "classic", "gof_r2"), 6),
                "hybrid_rmse": num(get(self.hyb_rows(), cid, "D_eq_rmse_zpos")),
                "chi2_hybrid": num(get(self.hyb_rows(), cid, "chi2")),
                "in_hybrid": cid in self.hyb_rows(),
                **{f"true_{p}": num(pt.get(p)) for p in ("t_mask", "t_ox", "d_rec", "cd_top", "taper_r", "bow_amp", "mask_dcd", "ell")},
            })
            # parameters + films
            for p in pnames:
                lab_ko, unit = PARAM_INFO.get(p, (p, ""))
                prow.append({"key": f"{cid}:param:{p}", "case": cid, "group": "param", "name": p, "name_ko": lab_ko, "unit": unit,
                             "true": num(get(c, "params_true", p)), "ml": None, "ml_params": num(get(c, "params_ml", p)),
                             "classic": num(get(c, "params_classic", p)), "oracle": num(get(c, "params_classic_oracle", p))})
            pr = c.get("profiles", {})
            for f_ in FILM_INFO:
                prow.append({"key": f"{cid}:film:{f_}", "case": cid, "group": "film", "name": f_, "name_ko": FILM_INFO[f_], "unit": "nm",
                             "true": num(get(pr, "true", "films", f_)), "ml": num(get(pr, "ml", "films", f_)),
                             "ml_params": num(get(pr, "ml_params", "films", f_)), "classic": num(get(pr, "classic", "films", f_)),
                             "oracle": num(get(pr, "classic_oracle", "films", f_))})
            # sections
            secs = c.get("sections", {})
            band = {}
            for kind in ("true", "ml", "classic"):
                for plane in ("x", "y"):
                    s = get(secs, kind, plane)
                    if not s:
                        continue
                    labels = s.get("labels") or []
                    frac = s.get("frac") or []
                    std = s.get("std_milli")
                    for iz in range(len(labels)):
                        r = {"case": cid, "kind": kind, "plane": plane, "iz": iz,
                             "z": num(z[iz]) if iz < nz else None,
                             "lab": "".join(str(int(v)) for v in (labels[iz][:len(labels[iz]) // 2] if half else labels[iz]))}
                        for m, arr in zip(mats, frac):
                            r["f_" + MAT_COL.get(m, m)] = enc(arr[iz])
                        xrows.append(r)
                        if std is not None:
                            rs = {"case": cid, "plane": plane, "iz": iz,
                                  "z": num(z[iz]) if iz < nz else None}
                            for m, arr in zip(mats, std):
                                rs["s_" + MAT_COL.get(m, m)] = enc(arr[iz])
                            srows.append(rs)
                            # approximate ML hole-chord uncertainty: sum of air-fraction std along the central row
                            # (fully correlated upper bound), in nm
                            if dx and "air" in mats:
                                a = std[mats.index("air")][iz]
                                band[(plane, iz)] = sum(v for v in a) / 1000.0 * dx
            # profiles
            for iz in range(nz):
                r = {"case": cid, "iz": iz, "z": num(z[iz])}
                for kind, col in (("true", "true"), ("ml", "ml"), ("ml_direct", "ml_direct"), ("ml_params", "ml_params"),
                                  ("classic", "classic"), ("classic_oracle", "oracle")):
                    for d in ("Dx", "Dy", "D_eq"):
                        r[f"{col}_{d}"] = num(get(pr, kind, d, iz))
                # hybrid profile: only if hybrid.json provides per-row profiles (current file does not -> null)
                hp = get(self.hyb(), "profiles", str(cid)) or get(self.hyb(), "profiles", cid)
                for d in ("Dx", "Dy", "D_eq"):
                    r[f"hybrid_{d}"] = num(get(hp, d, iz)) if hp else None
                # explicit profile std from the model if a future examples.json provides it, else the chord approximation
                for d, plane in (("Dx", "x"), ("Dy", "y")):
                    explicit = get(pr, "ml", f"{d}_std", iz)
                    val = explicit if explicit is not None else band.get((plane, iz))
                    r[f"ml_{d}_sd"] = num(val) if r.get(f"ml_{d}") is not None else None
                explicit = get(pr, "ml", "D_eq_std", iz)
                if explicit is not None:
                    r["ml_D_eq_sd"] = num(explicit)
                else:
                    a, b = r.get("ml_Dx_sd"), r.get("ml_Dy_sd")
                    r["ml_D_eq_sd"] = num(0.5 * (a + b)) if a is not None and b is not None and r.get("ml_D_eq") is not None else None
                profrows.append(r)
            # spectra
            sp = c.get("spectra", {})
            for ic, ch in enumerate(chans):
                for iw, wl in enumerate(wls):
                    sprows.append({"case": cid, "ch": ch, "wl": num(wl),
                                   "meas": num(get(sp, "measured", ic, iw), 5), "sigma": num(get(sp, "sigma", ic, iw), 3),
                                   "true": num(get(sp, "true", ic, iw), 5), "ml": num(get(sp, "ml_rcwa", ic, iw), 5),
                                   "ml_params": num(get(sp, "ml_params_rcwa", ic, iw), 5),
                                   "classic": num(get(sp, "classic_rcwa", ic, iw), 5),
                                   "oracle": num(get(sp, "classic_oracle_rcwa", ic, iw), 5)})
        self.write("cases", crow,
                   "예제 사례 목록. case = 평가 집합 내 행 번호, label_ko = 선택 이유, *_rmse = 사례별 D_eq(z>0) RMSE [nm] "
                   "(hybrid_rmse/chi2_hybrid는 hybrid.json per_sample, 부분집합에 없으면 null), "
                   "*_iou = 물질 평균 soft IoU, chi2_* = 측정 스펙트럼 대비 백색화 χ² (정답 구조 ≈ 1이 노이즈 바닥), true_* = 정답 파라미터.",
                   ["examples.json"])
        self.write("case_params", prow,
                   "사례별 파라미터(group=param: 정답 / ML 파라미터 회귀 헤드 / 고전 OCD / 고전 OCD 정답 근방 시작)와 "
                   "voxel에서 추출한 막 두께(group=film: 정답 / voxel-ML / ...) [nm 또는 무차원].",
                   ["examples.json"])
        self.write("case_profile", profrows,
                   "사례별 CD 프로파일 [nm]: <방법>_Dx/Dy/D_eq at z (슬라이스 중심 [nm]). 방법: true, ml(잠재 보정), ml_direct, ml_params, classic, oracle. "
                   "ml_*_sd: ML 앙상블 분산(epistemic, 헤드 간 표준편차, examples.json profiles.ml.*_std). 그 값이 없는 옛 파일에서만 "
                   "중심 단면 air 분율 σ의 합×voxel 폭(완전 상관 상한 근사)으로 대신한다. hybrid_*: hybrid.json에 사례별 프로파일이 있을 때만 채움.",
                   ["examples.json", "hybrid.json"],
                   [("ml_*_sd 출처", "examples.json profiles.ml.*_std" if any(
                       get(c, "profiles", "ml", "D_eq_std") is not None for c in cases) else "단면 air σ 근사")])
        self.write("case_xsec", xrows,
                   "사례별 홀 중심 단면(plane x: x–z, y: y–z). kind = true / ml / classic. lab = 슬라이스(iz, 위→아래)별 voxel argmax 물질 문자열 "
                   "(0 air, 1 Si, 2 SiO2, 3 Si3N4), f_* = 물질 분율 [%] 쉼표 구분(ix 순서, 빈 문자열 = 모두 0). "
                   "grid.half가 참이면 ix < nx/2 절반만 저장(거울 대칭).",
                   ["examples.json"])
        self.write("case_xsec_std", srows,
                   "ML 예측 단면의 물질 분율 표준편차(앙상블+aleatoric) ×1000, 쉼표 구분(ix 순서, 빈 문자열 = 모두 0, grid.half면 절반). "
                   "s_air가 홀 경계 불확도를 나타낸다.",
                   ["examples.json"])
        self.write("case_spectra", sprows,
                   "사례별 스펙트럼 (ch: Rxx_0, Ryy_0 = 수직입사 반사율, N/C/S_65 = 65° 엘립소메트리). meas = 측정(노이즈 수준 1), sigma = 장비 노이즈 σ, "
                   "true = 정답(무노이즈), ml = ML 예측 voxel의 RCWA 폐루프, ml_params = 파라미터 회귀의 RCWA, classic = 고전 OCD 적합 스펙트럼. wl [nm].",
                   ["examples.json"])

    # noise ----------------------------------------------------------------------------------
    def ds_noise(self):
        nr = self.loaded["noise_robustness.json"][0] or {}
        sm = self.loaded["summary.json"][0] or {}
        rows = []
        for m, lst in (nr.get("methods") or {}).items():
            for r in lst:
                fr = r.get("films_rmse", {})
                rows.append({"key": f"{m}:{r.get('level')}", "method": m, "method_ko": METHOD_KO.get(m, m), "level": num(r.get("level")),
                             "iou_mean": num(r.get("iou_mean")), "D_eq_rmse_zpos": num(r.get("D_eq_rmse_zpos")),
                             "Dx_rmse": num(r.get("Dx_rmse")), "Dy_rmse": num(r.get("Dy_rmse")),
                             "t_mask_rmse": num(fr.get("t_mask")), "t_ox_rmse": num(fr.get("t_ox")),
                             "d_rec_rmse": num(fr.get("d_rec")), "top_z_rmse": num(fr.get("top_z")),
                             "ps_median": num(r.get("per_sample_median"))})
        crb = get(sm, "sensitivity", "profile_crb3_classic7_D_eq_zpos_median")
        if crb is not None:
            for L in nr.get("levels") or []:
                rows.append({"key": f"crb_classic7_1s:{L}", "method": "crb_classic7_1s", "method_ko": METHOD_KO["crb_classic7_1s"],
                             "level": num(L), "D_eq_rmse_zpos": num(crb / 3.0 * L)})
        self.write("noise", rows,
                   "노이즈 수준(level, 장비 노이즈 모델의 배수)별 ML 지표. 각 수준에서 독립적으로 노이즈를 넣은 스펙트럼으로 다시 예측. "
                   "method=crb_classic7_1s 행은 고전 7-파라미터 모델의 D_eq(z>0) CRB 3σ 중앙값/3 × level (노이즈에 선형 비례하는 정밀도 한계, 정확도 아님).",
                   ["noise_robustness.json", "summary.json"], [("주석", nr.get("note")), ("샘플 수", nr.get("n"))])

    # sensitivity ------------------------------------------------------------------------------
    def ds_sensitivity(self):
        se = self.loaded["sensitivity.json"][0] or {}
        f13 = se.get("full13") or {}
        c7 = se.get("classic7") or {}
        names = f13.get("param_names") or list(PARAM_INFO)
        c7names = c7.get("param_names") or []
        rng = se.get("param_range") or {}
        weak = {w.get("name"): w.get("reason") for w in f13.get("weak") or []}
        weakp = {w.get("name") for w in f13.get("weak_prior") or []}
        rows = []
        for j, p in enumerate(names):
            lab, unit = PARAM_INFO.get(p, (p, ""))
            R = rng.get(p)
            crb_full = get(f13, "crb_3sigma", j)
            crb_prior = get(f13, "crb_3sigma_prior", j)
            crb_single = get(f13, "crb_3sigma_single", j)
            crb_c7 = get(c7, "crb_3sigma", c7names.index(p)) if p in c7names else None

            def rel(v):
                return num(100.0 * v / R) if v is not None and R else None
            rows.append({"param": p, "name_ko": lab, "unit": unit, "nominal": num(get(se, "nominal", p)), "range": num(R),
                         "step": num(get(se, "steps", p)), "sens_total": num(get(f13, "sens_total", j)),
                         "sens_per_range": num(get(f13, "sens_per_range", j)),
                         "crb3_single": num(crb_single), "crb3_full": num(crb_full), "crb3_prior": num(crb_prior),
                         "crb3_classic7": num(crb_c7),
                         "rel_single_pct": rel(crb_single), "rel_full_pct": rel(crb_full), "rel_prior_pct": rel(crb_prior),
                         "rel_classic7_pct": rel(crb_c7),
                         "weak": p in weak, "weak_reason": weak.get(p), "weak_prior": p in weakp, "in_classic7": p in c7names})
        self.sens_rows = rows
        self.write("sensitivity", rows,
                   "명목 구조에서 노이즈 정규화 감도와 CRB 3σ. crb3_single = 다른 파라미터 고정, crb3_full = 13개 동시 부동(사전 없음), "
                   "crb3_prior = 13개 + 생성 범위 사전(Bayesian CRB), crb3_classic7 = 고전 사다리꼴 7-파라미터 모델. rel_*_pct = 3σ / 생성 범위 폭 × 100 [%]. "
                   "단위는 unit 열(nm 또는 무차원).",
                   ["sensitivity.json"],
                   [("Fisher 조건수 (13)", num(f13.get("cond"))), ("비관측 고유방향 수 (13)", f13.get("n_unobservable_dirs")),
                    ("Fisher 조건수 (고전 7)", num(c7.get("cond")))])
        # profile CRB
        prow = []
        zz = get(f13, "profile_crb_3sigma", "z") or []
        for iz, z in enumerate(zz):
            prow.append({"iz": iz, "z": num(z),
                         "deq_full": num(get(f13, "profile_crb_3sigma", "D_eq", iz)),
                         "deq_prior": num(get(f13, "profile_crb_3sigma_prior", "D_eq", iz)),
                         "dx_prior": num(get(f13, "profile_crb_3sigma_prior", "Dx", iz)),
                         "dy_prior": num(get(f13, "profile_crb_3sigma_prior", "Dy", iz)),
                         "deq_classic7": num(get(c7, "profile_crb_3sigma", "D_eq", iz)),
                         "dx_classic7": num(get(c7, "profile_crb_3sigma", "Dx", iz))})
        self.write("sens_profile", prow,
                   "파라미터 CRB 공분산을 프로파일로 전파한 D_eq(z)/Dx/Dy 3σ [nm] (명목 구조). deq_prior = 13-파라미터 + 범위 사전, "
                   "deq_full = 사전 없음, deq_classic7 = 고전 7-파라미터 모델(모델이 맞다는 가정의 정밀도).",
                   ["sensitivity.json"])
        # correlations
        crow = []
        for set_, rep in (("full13", f13), ("classic7", c7)):
            nm = rep.get("param_names") or []
            C, Cp = rep.get("corr") or [], rep.get("corr_prior") or []
            for i, a in enumerate(nm):
                for j, b in enumerate(nm):
                    crow.append({"set": set_, "i": i, "j": j, "p1": a, "p2": b,
                                 "corr": num(get(C, i, j), 3), "corr_prior": num(get(Cp, i, j), 3)})
        self.write("correlation", crow,
                   "CRB 상관행렬. set=full13: 13-파라미터 생성 모델, classic7: 고전 사다리꼴 모델. corr = 사전 없음, corr_prior = 범위 사전 포함.",
                   ["sensitivity.json"])
        # sensitivity spectra and the nominal spectrum
        ss = se.get("sens_spectra") or {}
        chans = ss.get("channels") or list(CHANNELS_DEFAULT)
        wls = ss.get("wavelengths") or []
        srow = []
        for p, arr in (ss.get("values") or {}).items():
            for ic, ch in enumerate(chans):
                for iw, wl in enumerate(wls):
                    srow.append({"param": p, "ch": ch, "wl": num(wl), "value": num(get(arr, ic, iw), 3)})
        self.write("sens_spectra", srow,
                   "감도 스펙트럼: 파라미터를 생성 범위의 10 % 바꿀 때 스펙트럼 변화 / 장비 노이즈 σ (부호 포함, 무차원). wl [nm].",
                   ["sensitivity.json"], [("주석", ss.get("note"))])
        nrow = []
        nom, sig = se.get("nominal_spectrum") or [], se.get("noise_sigma") or []
        for ic, ch in enumerate(chans):
            for iw, wl in enumerate(wls):
                nrow.append({"key": f"{ch}:{iw}", "ch": ch, "wl": num(wl), "value": num(get(nom, ic, iw), 6),
                             "sigma": num(get(sig, ic, iw), 3)})
        self.write("nominal_spectrum", nrow,
                   "명목 구조(감도 분석 기준점)의 5채널 스펙트럼과 장비 노이즈 σ (노이즈 수준 1). wl [nm].",
                   ["sensitivity.json"],
                   [("명목 파라미터", ", ".join(f"{k}={v}" for k, v in (se.get("nominal") or {}).items()))])

    # closure -----------------------------------------------------------------------------------
    def ds_closure(self):
        cl = self.loaded["closure.json"][0] or {}
        rows, srow = [], []
        allrows = cl.get("rows") or []
        for m, v in (cl.get("methods") or {}).items():
            rr = v.get("rows") or allrows
            ch, gr = v.get("chi2") or [], v.get("gof_r2") or []
            for k, r in enumerate(rr):
                rows.append({"key": f"{m}:{r}", "method": m, "method_ko": METHOD_KO.get(m, m), "row": r,
                             "chi2": num(get(ch, k)), "gof_r2": num(get(gr, k), 6)})
            srow.append({"method": m, "method_ko": METHOD_KO.get(m, m), "n": len(ch) or None,
                         "chi2_median": num(v.get("chi2_median")), "chi2_mean": num(v.get("chi2_mean")),
                         "chi2_p90": num(v.get("chi2_p90")),
                         "frac_lt_2_pct": num(100 * v["frac_chi2_lt_2"]) if v.get("frac_chi2_lt_2") is not None else None,
                         "frac_lt_10_pct": num(100 * v["frac_chi2_lt_10"]) if v.get("frac_chi2_lt_10") is not None else None,
                         "gof_r2_median": num(v.get("gof_r2_median"), 6)})
        hy = self.hyb()
        hp = get(hy, "hybrid_fit", "per_sample") or []
        for m, key in (("hybrid", "chi2"), ("hybrid_init", "chi2_init")):
            ch = [r.get(key) for r in hp if r.get(key) is not None]
            if not ch:
                continue
            for r in hp:
                rows.append({"key": f"{m}:{r.get('row')}", "method": m, "method_ko": METHOD_KO[m], "row": r.get("row"),
                             "chi2": num(r.get(key)), "gof_r2": num(r.get("gof_r2"), 6) if m == "hybrid" else None})
            srt = sorted(ch)
            p90 = srt[min(len(srt) - 1, int(math.ceil(0.9 * len(srt))) - 1)]
            srow.append({"method": m, "method_ko": METHOD_KO[m], "n": len(ch),
                         "chi2_median": num(get(hy, "closure", m, "chi2_median") or median(ch)), "chi2_mean": num(sum(ch) / len(ch)),
                         "chi2_p90": num(get(hy, "hybrid_fit", "chi2", "p90") if m == "hybrid" else p90),
                         "frac_lt_2_pct": num(100.0 * sum(1 for c in ch if c < 2) / len(ch)),
                         "frac_lt_10_pct": num(100.0 * sum(1 for c in ch if c < 10) / len(ch)),
                         "gof_r2_median": num(median([r.get("gof_r2") for r in hp if r.get("gof_r2") is not None]), 6) if m == "hybrid" else None})
        tr = cl.get("truth_reference") or {}
        if tr:
            srow.append({"method": "truth", "method_ko": METHOD_KO["truth"], "n": cl.get("n"),
                         "chi2_median": num(tr.get("chi2_median")), "chi2_mean": num(tr.get("chi2_mean")),
                         "chi2_p90": None, "frac_lt_2_pct": None, "frac_lt_10_pct": None, "gof_r2_median": None})
        self.closure_stats = {r["method"]: r for r in srow}
        self.write("closure", rows,
                   "RCWA 폐루프: 예측 구조를 RCWA로 다시 계산한 스펙트럼과 측정 스펙트럼의 백색화 χ² (샘플별). 정답 구조의 χ² ≈ 1 (노이즈 바닥). "
                   "ML 방법은 closure.json 최상위 rows 순서, classic/oracle은 각자의 rows 순서로 χ² 목록과 짝지음. hybrid/hybrid_init은 "
                   "hybrid.json per_sample의 row로 짝지음(초기값 χ² = chi2_init).",
                   ["closure.json", "hybrid.json"], [("정의", cl.get("definition"))])
        self.write("closure_stats", srow,
                   "폐루프 χ² 요약: 중앙값·평균·p90, χ²<2·χ²<10 비율 [%], GOF R² 중앙값. method=truth는 정답 구조(노이즈 바닥) 기준. "
                   "hybrid/hybrid_init은 hybrid.json에서 계산(p90: hybrid는 파일 값, hybrid_init은 최근접 순위).",
                   ["closure.json", "hybrid.json"], [("정의", cl.get("definition"))])

    def ds_classic_vs_ml(self):
        cv = self.loaded["classic_vs_ml.json"][0] or {}
        orc = {r.get("row"): r for r in get(cv, "classic_oracle_fit", "per_sample") or []}
        hyb = self.hyb_rows()
        rows = []
        for r in get(cv, "classic_fit", "per_sample") or []:
            o = orc.get(r.get("row"), {})
            h = hyb.get(r.get("row"), {})
            rows.append({"row": r.get("row"), "bow_amp": num(r.get("bow_amp")), "freeform_abs": num(r.get("freeform_abs")),
                         "classic_chi2": num(r.get("chi2")), "classic_gof_r2": num(r.get("gof_r2"), 6), "lib_chi2": num(r.get("lib_chi2")),
                         "nsim": r.get("nsim"), "classic_rmse": num(r.get("D_eq_rmse_zpos")), "ml_rmse": num(r.get("ml_D_eq_rmse_zpos")),
                         "oracle_chi2": num(o.get("chi2")), "oracle_rmse": num(o.get("D_eq_rmse_zpos")),
                         "search_failure": o.get("search_failure"),
                         "hybrid_rmse": num(h.get("D_eq_rmse_zpos")), "hybrid_chi2": num(h.get("chi2")),
                         "hybrid_init_rmse": num(h.get("init_D_eq_rmse_zpos")), "hybrid_init_chi2": num(h.get("chi2_init"))})
        cf = cv.get("classic_fit") or {}
        self.write("classic_vs_ml", rows,
                   "고전 OCD 부분집합의 샘플별 비교: bow_amp [nm], freeform_abs = Σ|a2..a4| [nm], classic_chi2 = 고전 적합 χ², "
                   "classic_rmse / ml_rmse / oracle_rmse = D_eq(z>0) RMSE [nm], search_failure = 라이브러리 탐색 실패 판정(고전 χ² > 2×oracle χ² + 1). "
                   "hybrid_* = 같은 행의 하이브리드(ML → 투영 → RCWA LM + prior) 결과, hybrid_init_* = 투영 초기값 (hybrid.json, 없으면 null).",
                   ["classic_vs_ml.json", "hybrid.json"],
                   [("고전 모델", cf.get("model")), ("라이브러리 크기", cf.get("lib_size")), ("LM 반복 상한", cf.get("max_nfev")),
                    ("χ²–보잉 상관", num(cf.get("corr_chi2_vs_bow"))), ("oracle 설명", get(cv, "classic_oracle_fit", "note"))])

    def ds_hybrid(self):
        hy = self.hyb()
        sm = self.loaded["summary.json"][0] or {}
        caveat = hy.get("caveat") or get(sm, "hybrid", "caveat")   # fairness caveat written by the metrology expert
        rows = []
        for r in get(hy, "hybrid_fit", "per_sample") or []:
            rows.append({"row": r.get("row"), "bow_amp": num(r.get("bow_amp")), "freeform_abs": num(r.get("freeform_abs")),
                         "chi2_init": num(r.get("chi2_init")), "chi2": num(r.get("chi2")), "gof_r2": num(r.get("gof_r2"), 6),
                         "prior_chi2": num(r.get("prior_chi2")), "nsim": r.get("nsim"), "time_s": num(r.get("time_s")),
                         "rmse": num(r.get("D_eq_rmse_zpos")), "init_rmse": num(r.get("init_D_eq_rmse_zpos")),
                         "ml_rmse": num(r.get("ml_D_eq_rmse_zpos")),
                         "caveat": caveat})
        rec = hy.get("recipe") or {}
        cal = rec.get("calibration") or {}
        ps = rec.get("prior_sigma") or {}
        tm = hy.get("timing") or {}
        self.write("hybrid", rows,
                   "최종 레서피 'ML voxel → 물리 정밀화' 샘플별 결과(고전 OCD와 같은 부분집합 행, 같은 측정 노이즈). "
                   "chi2_init = 투영 초기값의 폐루프 χ², chi2 = RCWA LM 후 χ², prior_chi2 = prior 항 기여, nsim = RCWA 호출 수, "
                   "rmse / init_rmse / ml_rmse = 하이브리드 / 투영 초기값 / voxel-ML의 D_eq(z>0) RMSE [nm]. "
                   "caveat = 공정성 단서 원문(hybrid.json caveat, 없으면 summary.json hybrid.caveat; 모든 행에 같은 값).",
                   ["hybrid.json", "summary.json"],
                   [("공정성 단서", caveat), ("단계", " → ".join(rec.get("steps") or [])), ("prior", rec.get("prior")),
                    ("prior 근거", rec.get("justification")),
                    ("prior σ (nm 또는 무차원)", ", ".join(f"{k}={num(v, 3)}" for k, v in ps.items())),
                    ("prior 보정", f"{cal.get('split')} split {cal.get('n')}개, 바닥 {cal.get('floor')}" if cal else None),
                    ("LM 반복 상한", rec.get("max_nfev")), ("평균 RCWA 호출", num(tm.get("nsim_mean"), 4)),
                    ("총 소요 [s]", num(tm.get("total_s"), 4)), ("χ²–보잉 상관", num(get(hy, "hybrid_fit", "corr_chi2_vs_bow"), 3))])

    # verification --------------------------------------------------------------------------------
    def ds_verification(self):
        v = self.loaded["verification.json"][0]
        items = []
        if isinstance(v, list):
            items = v
        elif isinstance(v, dict):
            for k in ("rows", "checks", "results", "items"):
                if isinstance(v.get(k), list):
                    items = v[k]
                    break
        rows = []
        for i, it in enumerate(items):
            if not isinstance(it, dict):
                continue
            st = str(it.get("status", "")).strip().upper()
            st = {"PASSED": "PASS", "OK": "PASS", "FAILED": "FAIL", "WARNING": "WARN", "SKIPPED": "SKIP"}.get(st, st)

            def txt(x):
                if x is None:
                    return ""
                if isinstance(x, float):
                    return f"{x:.4g}"
                return str(x)
            rid = str(it.get("id") or it.get("check_id") or f"C{i + 1:02d}")
            base, k = rid, 2
            while any(r["id"] == rid for r in rows):      # keep the table key unique if the verifier repeats an id
                rid = f"{base}#{k}"
                k += 1
            rows.append({"id": rid,
                         "check": txt(it.get("check") or it.get("name") or it.get("item")),
                         "module": txt(it.get("module")), "status": st,
                         "value": txt(it.get("value")), "criterion": txt(it.get("criterion")),
                         "note": txt(it.get("note") or it.get("detail") or "")})
        self.ver_rows = rows
        note = v.get("note") if isinstance(v, dict) else None
        self.write("verification", rows,
                   "물리 검증 결과(ocd-physics-verifier). status = PASS / FAIL / WARN / SKIP, value = 측정값, criterion = 합격 기준.",
                   ["verification.json"], [("검증 파일 주석", note)])

    # headline ------------------------------------------------------------------------------------
    def ds_headline(self):
        S = getattr(self, "summary_rows", {})
        C = getattr(self, "closure_stats", {})
        sm = self.loaded["summary.json"][0] or {}
        rows = []

        def add(key, label, value, unit="", ref_key=None, ref_label=None, ref_value=None, better=None, n=None, note=None):
            delta = num(sub(value, ref_value)) if value is not None and ref_value is not None else None
            good = None
            if delta is not None and better:
                good = (delta < 0) if better == "lower" else (delta > 0)
            rows.append({"key": key, "label": label, "value": num(value), "unit": unit, "ref_key": ref_key, "ref_label": ref_label,
                         "ref_value": num(ref_value), "delta": delta, "better": better, "good": good, "n": n, "note": note})

        def s(k, f):
            return (S.get(k) or {}).get(f)
        add("iou", "voxel IoU 물질 평균 (테스트셋, voxel-ML 잠재 보정)", s("test:ml_refined", "iou_mean"), "",
            "test:ml_params", "ML 파라미터 회귀 기준선", s("test:ml_params", "iou_mean"), "higher", s("test:ml_refined", "n"))
        add("cd_test", "산화막 CD(z) RMSE (D_eq, z>0, 테스트셋, voxel-ML)", s("test:ml_refined", "D_eq_rmse_zpos"), "nm",
            "test:ml_params", "ML 파라미터 회귀 기준선", s("test:ml_params", "D_eq_rmse_zpos"), "lower", s("test:ml_refined", "n"))
        add("cd_subset", "산화막 CD(z) RMSE, 고전 비교 부분집합 (voxel-ML)", s("subset:ml_refined", "D_eq_rmse_zpos"), "nm",
            "subset:classic", "고전 OCD (사다리꼴)", s("subset:classic", "D_eq_rmse_zpos"), "lower", s("subset:classic", "n"))
        add("cd_subset_oracle", "산화막 CD(z) RMSE, 고전 OCD 정답 근방 시작 (모델 오차만)", s("subset:classic_oracle", "D_eq_rmse_zpos"), "nm",
            n=s("subset:classic_oracle", "n"))
        for f_ in ("t_mask", "t_ox", "d_rec"):
            add(f"{f_}_test", f"{FILM_INFO[f_]} RMSE (테스트셋, voxel-ML)", s("test:ml_refined", f"{f_}_rmse"), "nm",
                n=s("test:ml_refined", "n"))
            add(f"{f_}_subset", f"{FILM_INFO[f_]} RMSE, 고전 비교 부분집합 (voxel-ML)", s("subset:ml_refined", f"{f_}_rmse"), "nm",
                "subset:classic", "고전 OCD (사다리꼴)", s("subset:classic", f"{f_}_rmse"), "lower", s("subset:classic", "n"))
        add("chi2_ml", "RCWA 폐루프 χ² 중앙값 (voxel-ML 잠재 보정)", (C.get("ml_refined") or {}).get("chi2_median"), "",
            "truth", "정답 구조 (노이즈 바닥)", (C.get("truth") or {}).get("chi2_median"), "lower", (C.get("ml_refined") or {}).get("n"))
        add("chi2_classic", "RCWA 폐루프 χ² 중앙값 (고전 OCD 적합)", (C.get("classic") or {}).get("chi2_median"), "",
            "truth", "정답 구조 (노이즈 바닥)", (C.get("truth") or {}).get("chi2_median"), "lower", (C.get("classic") or {}).get("n"))
        add("chi2_truth", "정답 구조 χ² 중앙값 (노이즈 바닥)", (C.get("truth") or {}).get("chi2_median"), "", n=(C.get("truth") or {}).get("n"))
        # final recipe: ML voxel -> physics refinement (hybrid), all on the classic subset (same rows, same noise)
        add("cd_hybrid", "산화막 CD(z) RMSE, 부분집합 (ML + 물리 정밀화)", s("subset:hybrid", "D_eq_rmse_zpos"), "nm",
            "subset:classic", "고전 OCD (사다리꼴)", s("subset:classic", "D_eq_rmse_zpos"), "lower", s("subset:hybrid", "n"))
        add("cd_hybrid_vs_ml", "산화막 CD(z) RMSE, 부분집합 (ML + 물리 정밀화 vs voxel-ML)", s("subset:hybrid", "D_eq_rmse_zpos"), "nm",
            "subset:ml_refined", "voxel-ML (잠재 보정)", s("subset:ml_refined", "D_eq_rmse_zpos"), "lower", s("subset:hybrid", "n"))
        add("iou_hybrid", "voxel IoU, 부분집합 (ML + 물리 정밀화)", s("subset:hybrid", "iou_mean"), "",
            "subset:classic", "고전 OCD (사다리꼴)", s("subset:classic", "iou_mean"), "higher", s("subset:hybrid", "n"))
        add("t_ox_hybrid", "SiO2 두께 RMSE, 부분집합 (ML + 물리 정밀화)", s("subset:hybrid", "t_ox_rmse"), "nm",
            "subset:classic", "고전 OCD (사다리꼴)", s("subset:classic", "t_ox_rmse"), "lower", s("subset:hybrid", "n"))
        add("chi2_hybrid", "RCWA 폐루프 χ² 중앙값 (ML + 물리 정밀화)", (C.get("hybrid") or {}).get("chi2_median"), "",
            "truth", "정답 구조 (노이즈 바닥)", (C.get("truth") or {}).get("chi2_median"), "lower", (C.get("hybrid") or {}).get("n"))
        add("chi2_hybrid_init", "RCWA 폐루프 χ² 중앙값 (하이브리드 투영 초기값)", (C.get("hybrid_init") or {}).get("chi2_median"), "",
            n=(C.get("hybrid_init") or {}).get("n"))
        add("hybrid_lt2", "χ² < 2인 비율 (ML + 물리 정밀화)", (C.get("hybrid") or {}).get("frac_lt_2_pct"), "%", n=(C.get("hybrid") or {}).get("n"))
        add("classic_lt2", "χ² < 2인 비율 (고전 OCD)", (C.get("classic") or {}).get("frac_lt_2_pct"), "%", n=(C.get("classic") or {}).get("n"))
        T = getattr(self, "strata_rows", {})

        def st(stratum, m):
            r = T.get(f"subset:{stratum}:{m}") or {}
            return r.get("D_eq_rmse_zpos"), r.get("n")
        b8c, n8 = st("bow>=8", "classic")
        b4c, n4 = st("bow<4", "classic")
        add("bow8_classic", "보잉 ≥ 8 nm: 고전 OCD D_eq RMSE (기준: 보잉 < 4 nm의 고전 OCD)", b8c, "nm",
            "subset:bow<4:classic", "보잉 < 4 nm 고전 OCD", b4c, "lower", n8)
        add("bow8_ml", "보잉 ≥ 8 nm: voxel-ML D_eq RMSE", st("bow>=8", "ml_refined")[0], "nm",
            "subset:bow>=8:classic", "고전 OCD", b8c, "lower", n8)
        add("bow8_hybrid", "보잉 ≥ 8 nm: ML + 물리 정밀화 D_eq RMSE", st("bow>=8", "hybrid")[0], "nm",
            "subset:bow>=8:classic", "고전 OCD", b8c, "lower", st("bow>=8", "hybrid")[1])
        tc, tn = st("near_trapezoid(bow<3,|a|sum<2)", "classic")
        add("trap_hybrid", "사다리꼴형 구조: ML + 물리 정밀화 D_eq RMSE", st("near_trapezoid(bow<3,|a|sum<2)", "hybrid")[0], "nm",
            "subset:near_trapezoid:classic", "고전 OCD", tc, "lower", tn)
        sens = sm.get("sensitivity") or {}
        add("crb_profile", "D_eq(z>0) CRB 3σ 중앙값 (13-파라미터 + 범위 사전)", sens.get("profile_crb3_prior_D_eq_zpos_median"), "nm")
        add("crb_profile_classic7", "D_eq(z>0) CRB 3σ 중앙값 (고전 7-파라미터, 모델이 맞을 때)",
            sens.get("profile_crb3_classic7_D_eq_zpos_median"), "nm")
        add("n_unobs", "13-파라미터 Fisher 비관측 고유방향 수", sens.get("n_unobservable_dirs13"), "")
        sr = [r for r in getattr(self, "sens_rows", []) if r.get("rel_prior_pct") is not None]
        worst = max(sr, key=lambda r: r["rel_prior_pct"]) if sr else {}
        add("param_rel_max", "파라미터 CRB 3σ / 범위 최대값 (13 + 사전)", worst.get("rel_prior_pct"), "%", note=worst.get("param"))
        add("n_weak_prior", "범위 사전을 넣어도 약관측인 파라미터 수",
            sum(1 for r in self.sens_rows if r.get("weak_prior")) if sr else None, "")
        add("n_test", "평가 샘플 수 (테스트셋)", s("test:ml_refined", "n") or sm.get("n_eval"), "")
        add("n_subset", "고전 OCD 비교 샘플 수", s("subset:classic", "n"), "")
        vr = getattr(self, "ver_rows", [])
        # always emitted (null without a verification file) so the page's marks always find their row
        for st in ("PASS", "FAIL", "WARN", "SKIP"):
            add(f"ver_{st}", f"검증 {st} 수", sum(1 for r in vr if r["status"] == st) if vr else None, "")
        add("ver_total", "검증 항목 수", len(vr) if vr else None, "")
        self.write("headline", rows,
                   "헤드라인 수치와 비교값. value = 수치, ref_value = 비교 기준(ref_label), delta = value − ref_value, "
                   "better = 낮을수록/높을수록 좋음, good = delta가 좋은 방향인지. 모두 summary / closure_stats / sensitivity에서 계산.",
                   ["summary.json", "metrics_test.json", "classic_vs_ml.json", "closure.json", "sensitivity.json", "hybrid.json",
                    "verification.json"])

    def ds_run_info(self):
        sm = self.loaded["summary.json"][0] or {}
        cv = self.loaded["classic_vs_ml.json"][0] or {}
        tm = sm.get("timing") or {}
        nm = sm.get("noise_model") or {}
        items = [
            ("db", "스펙트럼 DB", shown_path(sm.get("db"))), ("models", "모델 디렉터리", shown_path(sm.get("models"))),
            ("split", "평가 split", sm.get("split")), ("n_eval", "평가 샘플 수", sm.get("n_eval")),
            ("harmonics", "RCWA harmonics", "×".join(str(h) for h in sm.get("harmonics") or []) or None),
            ("factorization", "Fourier 인수분해", sm.get("factorization")), ("layering", "voxel → 광학층 변환", sm.get("layering")),
            ("noise_R", "노이즈 모델 (반사율)", nm.get("R")), ("noise_NCS", "노이즈 모델 (N, C, S)", nm.get("NCS")),
            ("classic_model", "고전 OCD 모델", get(cv, "classic_fit", "model")),
            ("lib_size", "고전 라이브러리 크기", get(cv, "classic_fit", "lib_size")),
            ("seed", "난수 seed", sm.get("seed")), ("workers", "RCWA 워커 수", sm.get("workers")),
            ("total_min", "평가 총 소요 [분]", num(tm["total_s"] / 60, 3) if tm.get("total_s") is not None else None),
            ("classic_fit_s", "고전 적합 1회 평균 [s]", num(tm.get("classic_fit_s_mean"), 3)),
        ]
        hs = sm.get("hybrid") or {}
        hy = self.hyb()
        if hs or hy:
            rec = hy.get("recipe") or {}
            items += [
                ("hybrid", "최종 레서피", hs.get("description") or " → ".join(rec.get("steps") or [])),
                ("hybrid_prior", "하이브리드 prior", (hs.get("prior") or rec.get("prior")) and
                 f"{hs.get('prior') or rec.get('prior')} (σ: {get(rec, 'calibration', 'split')} split {get(rec, 'calibration', 'n')}개에서 보정)"),
                ("hybrid_nfev", "하이브리드 LM 반복 상한", hs.get("max_nfev") or rec.get("max_nfev")),
                ("hybrid_nsim", "하이브리드 평균 RCWA 호출", num(hs.get("nsim_mean"), 4)),
                ("hybrid_min", "하이브리드 총 소요 [분]", num(hs["wall_s"] / 60, 3) if hs.get("wall_s") is not None else None),
            ]
        rows = [{"key": k, "label": lab, "value": str(v)} for k, lab, v in items if v is not None and v != ""]
        self.write("run_info", rows, "평가 실행 설정 (summary.json, classic_vs_ml.json, hybrid.json에서 그대로 복사).",
                   ["summary.json", "classic_vs_ml.json", "hybrid.json"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", default=os.path.join(ROOT, "results"), help="directory with results/*.json")
    ap.add_argument("--out", default=os.path.join(HERE, "datasets"), help="output directory for <id>.json")
    ap.add_argument("--verification", default=None, help="verification JSON (default <results>/verification.json)")
    a = ap.parse_args(argv)
    ver = a.verification or os.path.join(a.results, "verification.json")
    b = Builder(a.results, a.out, ver)
    b.build_all()
    total = 0
    print(f"{'dataset':18s} {'rows':>6s} {'kB':>8s}")
    for k, (n, sz) in b.written.items():
        total += sz
        flag = "  <-- over 1 MB" if sz > 1_000_000 else ""
        print(f"{k:18s} {n:6d} {sz / 1e3:8.1f}{flag}")
    print(f"{'total':18s} {'':6s} {total / 1e3:8.1f}")
    missing = [n for n, (d, _) in b.loaded.items() if d is None]
    if missing:
        print("missing inputs:", ", ".join(missing), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
