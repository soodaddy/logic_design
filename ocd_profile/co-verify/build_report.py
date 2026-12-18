#!/usr/bin/env python3
"""Build co-verify/review_report.html (single file, offline) from the review JSONs.

Inputs (read only):
  co-verify/claude_review.json            manager-merged red-team review
  results/dram/hfin/{solve,final_cases,sdf_checks}.json, results/dram/hfin/cases/*.json
                                          H_fin 해법 page (SPEC D4); NaN -> null, bulk arrays rounded
                                          (contours/CD 3 decimals, spectra 6 decimals, scalars 6 significant digits),
                                          fit/profile parameter vectors dropped
  co-verify/review_data.json              original proposal data
  co-verify/findings/verifier_table.json  233 independent number checks
Template:
  co-verify/report_template.html          placeholders __REVIEW_JSON__, __SOURCE_JSON__,
                                          __VERIFIER_JSON__, __HFIN_JSON__, __BUILD_JSON__
Output:
  co-verify/review_report.html

Standard library only. No numbers are generated here: the review JSONs are inlined verbatim
(re-serialised), the H_fin JSONs are inlined after rounding/thinning only, and all charts/tables/calculators are drawn by vanilla JS in the page.
Run: python3 co-verify/build_report.py
"""
import datetime as _dt
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INPUTS = {
    "__REVIEW_JSON__": HERE / "claude_review.json",
    "__SOURCE_JSON__": HERE / "review_data.json",
    "__VERIFIER_JSON__": HERE / "findings" / "verifier_table.json",
}
TEMPLATE = HERE / "report_template.html"
OUT = HERE / "review_report.html"

# ---- H_fin 해법 page (SPEC D4): results/dram/hfin/*.json only -> placeholder __HFIN_JSON__ ----
HFIN_DIR = ROOT / "results" / "dram" / "hfin"
HFIN_CASES = ["E1", "E2", "E3", "E4", "E5", "T1", "T2", "T3", "T4", "S1", "S2", "S3"]
HFIN_INPUTS = ([HFIN_DIR / "solve.json", HFIN_DIR / "final_cases.json", HFIN_DIR / "sdf_checks.json"] +
               [HFIN_DIR / "cases" / f"{c}.json" for c in HFIN_CASES])
HFIN_VERIF = ROOT / "reports" / "verification_hfin.md"   # physics-verifier verdicts (parsed, numbers quoted verbatim)
HFIN_AOI = HFIN_DIR / "aoi.json"                          # optional: AOI nuisance recipe v2 (M4) linear analysis + runs
HFIN_AOI_CASES = HFIN_DIR / "aoi_cases"                   # optional: per-case v2 runs (same schema as cases/*.json)
HFIN_AOI2 = HFIN_DIR / "aoi2.json"                        # optional hook: full13a2 (two AOIs) direct runs, once D-V2-1 is fixed
HFIN_METRO = ROOT / "reports" / "hfin_metrology.md"       # §7.8 final wording (quoted verbatim), §8 defect responses


def _md_cells(line):
    """Split a markdown table row on unescaped pipes; unescape '\\|'."""
    cells = re.split(r"(?<!\\)\|", line.strip())[1:-1]
    return [c.strip().replace("\\|", "|") for c in cells]


def _md_table(text, heading):
    """Rows (list of cell lists, header excluded) of the first table after `heading`."""
    i = text.find(heading)
    if i < 0:
        raise ValueError(f"verification_hfin.md: heading {heading!r} not found")
    rows, started = [], False
    for line in text[i:].splitlines()[1:]:
        if line.startswith("|"):
            started = True
            if re.match(r"^\|\s*-", line):
                continue
            rows.append(_md_cells(line))
        elif started:
            break
    return rows[1:]


def _need(pattern, text, what):
    m = re.search(pattern, text)
    if not m:
        raise ValueError(f"verification_hfin.md: could not find {what} (pattern {pattern!r})")
    return m


def _num(s):
    return float(s.replace("−", "-").rstrip("."))


def parse_verification(raw):
    """Verdict table (section 1) + the AOI counterexample numbers (defect H1) + S1 base attribution (verdict 4).
    Numbers are read from the report text; nothing is recomputed here."""
    text = raw.decode("utf-8")
    verdicts = []
    for c in _md_table(text, "## 1. 판정표"):
        if len(c) < 4:
            continue
        v = re.findall(r"\b(PASS|WARN|FAIL)\b", c[2])
        verdicts.append({"no": c[0], "item": c[1], "verdict": c[2].replace("**", ""), "verdicts": v, "evidence": c[3]})
    defects = {c[0].replace("*", ""): c for c in _md_table(text, "## 2. 결함표") if len(c) >= 4}
    h1 = defects.get("H1")
    if not h1:
        raise ValueError("verification_hfin.md: defect H1 row missing")
    ev = h1[3]
    m_case = _need(r"\*\*반례\*\*: (E\d)\(정답 ([\d.]+)", ev, "counterexample case")
    m_aoi = _need(r"AOI ([\d.]+)°에서 측정", ev, "counterexample AOI")
    m_h = _need(r"h ([\d.]+)\(오차 ([−+\-][\d.]+) nm", ev, "counterexample h")
    m_ci = _need(r"3σ \[([\d.]+), ([\d.]+)\]로 정답이 밖", ev, "counterexample interval")
    m_chi = _need(r"χ²red ([\d.]+) < ([\d.]+)", ev, "counterexample chi2")
    m_ps = _need(r"P\(인증 ∧ 3σ 밖\)는 (.*?)이다", ev, "P(certified and wrong) sentence")
    probs = [{"eps_deg": _num(a), "p": _num(b)} for a, b in re.findall(r"([\d.]+)°에서 \**([\d.]+)", m_ps.group(1))]
    m_base = _need(r"같은 확률이 ≤ ([\d.]+)", ev, "base probability")
    m_dh = _need(r"ext dh/dAOI = ([−\-][\d.]+) nm/°", ev, "ext dh/dAOI")
    m_abs = _need(r"약 (\d+) %\(ext\)를 흡수", ev, "absorbed fraction")
    v4 = next((v for v in verdicts if v["no"] == "4"), None)
    if not v4:
        raise ValueError("verification_hfin.md: verdict 4 missing")
    m_s1 = _need(r"AOI 기여는 \+([\d.]+) nm이고 나머지 \+([\d.]+) nm는 E3 노이즈", v4["evidence"], "S1 base attribution")
    m_s1p = _need(r"통과 확률 ([\d.]+)", v4["evidence"], "S1 base pass probability")
    v5 = next((v for v in verdicts if v["no"] == "5"), None)
    m_t1 = _need(r"χ²_sum이 ([\d.]+) / N=(\d+), P\(χ²₂₄₅ ≥ [\d.]+\) = ([\d.]+)", v5["evidence"], "T1 truth chi2")
    m_l5 = _need(r"올바른 값은 [\d.]+/\d+ = ([\d.]+)", defects["L5"][3], "T1 truth chi2_red")
    m_w = _need(r"M3c의 폭은 ([\d.]+) nm", defects["L5"][3], "S2 M3c width")
    if len(verdicts) < 10 or len(probs) < 3:
        raise ValueError(f"verification_hfin.md parse looks wrong: {len(verdicts)} verdicts, {len(probs)} probabilities")
    return {
        "verdicts": verdicts,
        "counterexample": {
            "case": m_case.group(1), "truth": _num(m_case.group(2)), "aoi_meas": _num(m_aoi.group(1)),
            "hfin": _num(m_h.group(1)), "err": _num(m_h.group(2)), "ci997": [_num(m_ci.group(1)), _num(m_ci.group(2))],
            "chi2_red": _num(m_chi.group(1)), "gate": _num(m_chi.group(2)),
            "p_cert_wrong": probs, "p_base_max": _num(m_base.group(1)),
            "dh_daoi_ext": _num(m_dh.group(1)), "absorbed_pct": int(m_abs.group(1)),
            "test": "tests/test_hfin_slow.py::test_aoi_blind_zone_E2",
        },
        "s1_base": {"aoi_part": _num(m_s1.group(1)), "noise_part": _num(m_s1.group(2)), "pass_prob": _num(m_s1p.group(1))},
        "t1_truth": {"chi2_sum": _num(m_t1.group(1)), "n": int(m_t1.group(2)), "p": _num(m_t1.group(3)), "chi2_red": _num(m_l5.group(1))},
        "s2_m3c_width": _num(m_w.group(1)),
    }


def _load_nan(raw):
    """Result JSONs may contain NaN (empty voxel CD slices, undefined sigma ratios): map them to null."""
    return json.loads(raw.decode("utf-8"), parse_constant=lambda _c: None)


def _sig(x, n=6):
    """Round a scalar to n significant digits (keeps 3e-5 ratios and 1e-4 spectra residuals)."""
    if isinstance(x, bool) or not isinstance(x, float):
        return x
    if x == 0.0 or not math.isfinite(x):
        return 0.0 if x == 0.0 else None
    return float(f"{x:.{n}g}")


def _rnd(obj, nd=None, sig=6):
    """Recursive rounding: nd decimals if given (bulk arrays), else `sig` significant digits."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        if nd is not None:
            v = round(obj, nd)
            return 0.0 if v == 0 else v
        return _sig(obj, sig)
    if isinstance(obj, dict):
        return {k: _rnd(v, nd, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_rnd(v, nd, sig) for v in obj]
    return obj


_CERT_DROP = {"params", "hfin_metric", "ci68_metric", "ci997_metric", "interval_metric"}


def _thin_cert(cert):
    if not isinstance(cert, dict):
        return cert
    return _rnd({k: v for k, v in cert.items() if k not in _CERT_DROP})


def _thin_method(m):
    out = {}
    for k, v in m.items():
        if k in ("ml_params_hat",):
            continue
        if k == "cert":
            out[k] = _thin_cert(v)
        elif k == "first_pass":   # stage-4 certificate before the polish step (v2): keep the verdict only
            out[k] = _rnd({kk: v.get(kk) for kk in ("certified", "reasons", "hfin", "ci997", "interval_valid", "chi2_red", "gate")}) if isinstance(v, dict) else v
        elif k == "cd_profile":
            out[k] = _rnd(v, 3)
        else:
            out[k] = _rnd(v)
    return out


def _thin_xsec(xs):
    """Contours (already 0.5 nm decimated, 2 decimals) and markers: 3 decimals. M0 keeps its int8 material map."""
    return _rnd(xs, 3)


def _thin_pipeline(p):
    keep_pt = ("h", "dchi2", "chi2", "nsim")
    return _rnd({
        "config": p.get("config"), "model": p.get("model"), "best": p.get("best"),
        "fits": [{k: f.get(k) for k in ("name", "hfin", "chi2", "chi2_init", "obj", "nsim", "time_s")} for f in p.get("fits", [])],
        "profile": [{k: q.get(k) for k in keep_pt} for q in p.get("profile", [])],
        "wide": [{k: q.get(k) for k in keep_pt} for q in p.get("wide", [])],
        "crb_sd": p.get("crb_sd"),
        "profile_kind": (p.get("cert") or {}).get("profile_kind"),
        "hfin_hat": (p.get("cert") or {}).get("hfin"),
        "timing": p.get("timing"),
    })


def _thin_case(c):
    return {
        "id": c["id"], "kind": c["kind"], "aoi_meas": c.get("aoi_meas"), "note": c.get("note"),
        "base_case": c.get("base_case"), "seed": c.get("seed"), "aoi_offset": c.get("aoi_offset"), "aoi_model_nominal": c.get("aoi_model_nominal"),
        "starts_note": c.get("starts_note"),
        "truth": _rnd({k: c["truth"].get(k) for k in ("params", "hfin", "hfin_voxel", "hfin_sdf", "hfin_true_metrics", "aoi")}),
        "methods": {k: _thin_method(v) for k, v in c["methods"].items()},
        "xsec": {k: _thin_xsec(v) for k, v in (c.get("xsec") or {}).items()},
        "cd_truth": _rnd(c.get("cd_truth"), 3),
        "spectra": _rnd(c.get("spectra"), 6),   # stored at 6 decimals; residuals are ~1e-4, keep them
        "pipelines": {k: _thin_pipeline(v) for k, v in (c.get("pipelines") or {}).items()},
    }


def _thin_final_entry(e):
    out = {}
    for k, v in e.items():
        if k == "cert_after":
            out[k] = _thin_cert(v)
        elif k in ("cd_profile", "xsec"):
            out[k] = _rnd(v, 3)
        elif k == "fit_sim":
            out[k] = _rnd(v, 6)
        else:
            out[k] = _rnd(v)
    return out


def parse_verification_v2(raw):
    """verification_hfin.md, section "v2 (AOI 방해모수) 검증": verdict table, defect table and the numbers the
    dashboard must show next to the v2 claims (display rules). Returns None when the section is absent."""
    text = raw.decode("utf-8")
    i = text.find("## v2 (AOI 방해모수) 검증")
    if i < 0:
        return None
    t = text[i:]

    def num(pat, what, n=1):
        m = _need(pat, t, what)
        return [_num(m.group(k)) for k in range(1, n + 1)] if n > 1 else _num(m.group(1))

    verdicts = []
    for c in _md_table(t, "### V2-1. 판정표"):
        if len(c) >= 4:
            vs = re.findall(r"\b(PASS|WARN|FAIL)\b", c[2])
            verdicts.append({"no": c[0], "item": c[1], "verdict": c[2], "verdicts": vs, "evidence": c[3]})
    defects = [{"id": c[0].replace("**", ""), "severity": c[1].replace("**", ""), "file": c[2], "repro": c[3], "detail": c[4], "owner": c[5]}
               for c in _md_table(t, "### V2-3. 결함표") if len(c) >= 6]
    conds = [{"cond": c[0], "needed": c[1], "verdict": c[2]} for c in _md_table(t, "### V2-2.") if len(c) >= 3]
    if len(verdicts) < 6 or len(defects) < 3:
        raise ValueError("verification_hfin.md v2: tables not parsed")
    az = num(r"φ=0°만 오차일 때 최대 \*\*([\d.]+)\*\*, φ=90°만 오차일 때 최대 \*\*([\d.]+)\*\*이고 둘 다 ε ([\d.]+)°", "azimuth-only P", 3)
    w1 = _need(r"φ90 단독 ε ([\d./]+)° → P ([\d./]+)", t, "W-V2-1 azimuth sweep")
    eps_l = [_num(x) for x in w1.group(1).split("/")]
    p_l = [_num(x) for x in w1.group(2).split("/")]
    tight = _need(r"≲ 0\.01°\(([\d.]+)–([\d.]+)\)", t, "<=0.01 deg P range")
    crb = num(r"\*\*([\d.]+) / ([\d.]+)\*\*\(\+([\d.]+) %\)", "independent CRB", 3)
    base_d = num(r"자체 값 \*\*\+([\d.]+)\*\*", "base dh/dAOI (own)")
    base_r = num(r"레서피 값은 \+([\d.]+)/\+([\d.]+)", "base dh/dAOI (recipe)", 2)
    e4 = num(r"E4 −([\d.]+) nm 중 −([\d.]+) nm", "E4 recentring part", 2)
    dsd = _need(r"√\(σ_free²−σ_fixed²\) = ([\d.]+)–([\d.]+) nm", t, "difference sd range")
    a4 = num(r"LM 끝점 스펙트럼\(χ² ([\d.]+)\)이고 인증 χ²\(([\d.]+)\)", "A4 chi2 LM end vs certified", 2)
    n_indep = int(num(r"독립 노이즈 실현은 (\d+)개", "independent noise realisations"))
    return {"verdicts": verdicts, "defects": defects, "conditions": conds,
            "azimuth": {"phi0_max": az[0], "phi90_max": az[1], "eps": az[2], "phi90_sweep": [{"eps": e, "p": q} for e, q in zip(eps_l, p_l)],
                        "tight_p": [_num(tight.group(1)), _num(tight.group(2))]},
            "crb_indep": {"fixed": crb[0], "free": crb[1], "pct": crb[2]},
            "base_dh_daoi": {"own": base_d, "recipe": base_r},
            "e4": {"diff": -e4[0], "recentred": -e4[1], "diff_sd": [_num(dsd.group(1)), _num(dsd.group(2))]},
            "a4_chi2": {"lm_end": a4[0], "certified": a4[1]},
            "n_indep_noise": n_indep}


def parse_verification_v21(raw):
    """verification_hfin.md, section "v2.1 (M5) 검증" -- OPTIONAL and never fatal.
    The verifier is still writing it, so the format is not fixed: take the first markdown table after the
    heading whose header mentions 판정, keep header + rows verbatim, and count PASS/WARN/FAIL tokens.
    Returns {"status": "pending"} when the heading is absent, {"status": "error", ...} when parsing fails."""
    try:
        text = raw.decode("utf-8")
        m = re.search(r"^(#{2,4})[^\n]*v2\.1[^\n]*검증[^\n]*$", text, re.M)
        if not m:
            return {"status": "pending"}
        level = len(m.group(1))
        nxt = re.search(r"^#{2,%d} (?!.*v2\.1)" % level, text[m.end():], re.M)
        sec = text[m.start(): m.end() + (nxt.start() if nxt else len(text) - m.end())]
        title = m.group(0).lstrip("#").strip()
        tables, cur = [], []
        for line in sec.splitlines() + [""]:
            if line.startswith("|"):
                if not re.match(r"^\|\s*:?-", line):
                    cur.append(_md_cells(line))
            elif cur:
                tables.append(cur)
                cur = []
        verdict = next((t for t in tables if t and any("판정" in h for h in t[0])), None)
        out = {"status": "ok" if verdict else "no_table", "title": title}
        if verdict:
            hdr, rows = verdict[0], [r for r in verdict[1:] if any(c for c in r)]
            vcol = next((i for i, h in enumerate(hdr) if "판정" in h), None)
            counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
            for r in rows:
                cell = r[vcol] if vcol is not None and vcol < len(r) else ""
                tok = re.search(r"\b(PASS|WARN|FAIL)\b", re.sub(r"~~.*?~~", "", cell))   # one verdict per row: the first (primary) token
                if tok:
                    counts[tok.group(1)] += 1
            out.update({"header": hdr, "rows": rows, "verdict_col": vcol, "counts": counts})
        summ = re.search(r"^#{3,4}[^\n]*총평[^\n]*\n(.*?)(?=^#{2,4} |\Z)", sec, re.M | re.S)
        if summ:
            out["summary"] = [ln.strip()[2:].strip() for ln in summ.group(1).splitlines() if ln.strip().startswith("- ")]
        return out
    except Exception as exc:   # optional section: report, never stop the build
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def parse_metrology(raw):
    """hfin_metrology.md: §7.8 final wording (blockquote, verbatim) and the §8 defect-response table."""
    text = raw.decode("utf-8")
    i = text.find("### 7.8")
    if i < 0:
        raise ValueError("hfin_metrology.md: section 7.8 not found")
    j = text.find("\n## ", i)
    block = text[i:j if j > 0 else len(text)]
    quote = [ln[1:].strip() for ln in block.splitlines() if ln.startswith(">")]
    paras, cur = [], []
    for ln in quote:
        if ln:
            cur.append(ln)
        elif cur:
            paras.append(" ".join(cur)); cur = []
    if cur:
        paras.append(" ".join(cur))
    if len(paras) < 2:
        raise ValueError("hfin_metrology.md: 7.8 blockquote not found")
    resp = [{"id": c[0], "response": c[1], "where": c[2]} for c in _md_table(text, "## 8. 검증 결함 대응") if len(c) >= 3]
    if len(resp) < 5:
        raise ValueError("hfin_metrology.md: section 8 table not parsed")
    prem = [{"recipe": c[0], "premise": c[1], "basis": c[2]} for c in _md_table(text, "### 7.7 AOI 전제") if len(c) >= 3]
    if len(prem) < 3:
        raise ValueError("hfin_metrology.md: section 7.7 table not parsed")
    try:   # §8.1 (v2 defect responses) is optional
        resp2 = [{"id": c[0], "response": c[1]} for c in _md_table(text, "### 8.1") if len(c) >= 2]
    except ValueError:
        resp2 = []
    return {"final_wording": paras, "responses": resp, "premises": prem, "responses_v2": resp2}


def build_hfin():
    raws = {p: p.read_bytes() for p in HFIN_INPUTS}
    inputs = [{"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)} for p, b in raws.items()]
    solve = _load_nan(raws[HFIN_DIR / "solve.json"])
    final = _load_nan(raws[HFIN_DIR / "final_cases.json"])
    sdf = _load_nan(raws[HFIN_DIR / "sdf_checks.json"])
    cases = {c: _thin_case(_load_nan(raws[HFIN_DIR / "cases" / f"{c}.json"])) for c in HFIN_CASES}
    sdf_spec = dict(sdf.get("spectra", {}))
    sdf_spec.pop("params", None)
    fap = solve["final_after_polish"]
    vraw = HFIN_VERIF.read_bytes()
    inputs.append({"path": str(HFIN_VERIF.relative_to(ROOT)), "sha256": hashlib.sha256(vraw).hexdigest(), "bytes": len(vraw)})
    verification = parse_verification(vraw)
    verification["v2"] = parse_verification_v2(vraw)
    verification["v21"] = parse_verification_v21(vraw)
    mraw = HFIN_METRO.read_bytes()
    inputs.append({"path": str(HFIN_METRO.relative_to(ROOT)), "sha256": hashlib.sha256(mraw).hexdigest(), "bytes": len(mraw)})
    metrology = parse_metrology(mraw)

    def _rel(path):
        return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)

    aoi, aoi_cases = None, {}
    if HFIN_AOI.exists():   # v2 (M4): linear risk analysis + direct runs
        araw = HFIN_AOI.read_bytes()
        inputs.append({"path": _rel(HFIN_AOI), "sha256": hashlib.sha256(araw).hexdigest(), "bytes": len(araw)})
        aoi = _rnd(_load_nan(araw))
        for cfg in (aoi.get("linear") or {}).get("configs", {}).values():   # risk curves: keep eps + P(certified and wrong) only
            cv = cfg.get("curve")
            if cv and "eps" in cv:
                cfg["curve"] = {"eps": cv["eps"], "fixed": [q.get("p_cert_wrong") for q in cv["fixed"]],
                                "free": [q.get("p_cert_wrong") for q in cv["free"]]}
            cfg.pop("blocks", None)
            for sv in (cfg.get("split_aoi") or {}).values():   # per-eps rows: keep eps, bias, P(certified and wrong)
                sv["table"] = {k: {kk: q.get(kk) for kk in ("eps", "bias_h", "p_pass_gate", "p_cert_wrong")} for k, q in (sv.get("table") or {}).items()}
        if HFIN_AOI_CASES.is_dir():
            files = sorted(HFIN_AOI_CASES.glob("*.json"), key=lambda q: (q.stem[0] != "A", q.stem))
            for f in files:
                b = f.read_bytes()
                inputs.append({"path": _rel(f), "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)})
                raw_case = _load_nan(b)
                tc = _thin_case(raw_case)
                cid = tc["id"]
                if cid in cases:
                    # nominal-AOI re-run of an existing case: drop the parts identical to cases/<id>.json
                    orig = _load_nan(raws[HFIN_DIR / "cases" / f"{cid}.json"])
                    same = (raw_case["spectra"]["measured"] == orig["spectra"]["measured"] and
                            raw_case["spectra"].get("true") == orig["spectra"].get("true") and
                            raw_case.get("cd_truth") == orig.get("cd_truth") and
                            (raw_case.get("xsec") or {}).get("truth") == (orig.get("xsec") or {}).get("truth"))
                    tc["shared_with_cases"] = same
                    if same:
                        tc["spectra"] = {k: v for k, v in tc["spectra"].items() if k not in ("measured", "true", "wavelengths")}
                        tc["xsec"].pop("truth", None)
                        tc["cd_truth"] = None
                elif raw_case.get("base_case") in cases:
                    # A/B cases re-measure an existing structure: share its truth section / CD(z) when identical
                    base = _load_nan(raws[HFIN_DIR / "cases" / f"{raw_case['base_case']}.json"])
                    if ((raw_case.get("xsec") or {}).get("truth") == (base.get("xsec") or {}).get("truth")
                            and raw_case.get("cd_truth") == base.get("cd_truth")):
                        tc["truth_from"] = raw_case["base_case"]
                        tc["xsec"].pop("truth", None)
                        tc["cd_truth"] = None
                aoi_cases[cid] = tc
        # A-case M3 rows that point at a stored v1 result (e.g. A2/M3 = S1/M3): validate the alias target exists
        for r in aoi["runs"]["rows"]:
            m3 = r.get("M3") or {}
            src = re.match(r"hfin_01/02 (\w+)/(M\d)$", str(m3.get("source") or ""))
            if src and src.group(1) not in cases:
                raise ValueError(f"aoi.json row {r['id']}: M3 source {m3['source']} not among cases")
    aoi2 = None
    if HFIN_AOI2.exists():   # schema owned by the metrology agent; inlined rounded, rendered generically
        b2 = HFIN_AOI2.read_bytes()
        inputs.append({"path": _rel(HFIN_AOI2), "sha256": hashlib.sha256(b2).hexdigest(), "bytes": len(b2)})
        aoi2 = _rnd(_load_nan(b2))
        if isinstance(aoi2, dict):   # keep it light: drop per-point curves if present
            for cfg in ((aoi2.get("linear") or {}).get("configs") or {}).values():
                if isinstance(cfg, dict):
                    cfg.pop("curve", None); cfg.pop("blocks", None)
    payload = {
        "description": solve.get("description"),
        "truth_definition": solve.get("truth_definition"),
        "settings": _rnd(solve.get("settings")),
        "wall_s": _rnd(solve.get("wall_s")),
        "pre": _rnd({k: solve["summary"][k] for k in ("in_model", "E", "T") if k in solve["summary"]}),
        "final": _rnd({k: fap[k] for k in ("description", "rows", "summary", "bootstrap_in_model", "polish_wall_s") if k in fap}),
        "final_desc": final.get("description"),
        "final_entries": {k: _thin_final_entry(v) for k, v in final["entries"].items()},
        "cases": cases,
        "case_order": HFIN_CASES,
        "sdf": _rnd({"module": sdf.get("module"), "ns": sdf.get("ns"), "sdf": sdf.get("sdf"), "extraction": sdf.get("extraction"),
                     "continuity": sdf.get("continuity"), "spectra": sdf_spec, "noise": sdf.get("noise"), "wall_s": sdf.get("wall_s")}),
        "verification": verification,
        "metrology": metrology,
        "aoi": aoi,
        "aoi_cases": aoi_cases,
        "aoi2": aoi2,
        "inputs": inputs,
    }
    # polished M3 entries carry their own (post-polish) cross sections: drop the superseded pre-polish copy
    for k, e in payload["final_entries"].items():
        cid, meth = k.split("/")
        if meth == "M3" and e.get("xsec"):
            cases[cid]["xsec"].pop("M3", None)
    # sanity: every final row must have a case; every polished entry must name a known case/method
    for r in payload["final"]["rows"]:
        if r["id"] not in cases:
            raise ValueError(f"final row for unknown case {r['id']}")
    for k in payload["final_entries"]:
        cid, meth = k.split("/")
        if cid not in cases or meth not in cases[cid]["methods"]:
            raise ValueError(f"final_cases entry {k} has no matching case/method")
    _check_finite(payload)
    return payload, inputs


def _check_finite(obj, path="$"):
    """JSON.parse in the browser rejects NaN/Infinity: fail loudly instead of emitting them."""
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"non-finite number at {path}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]")


def _embed(obj):
    """Serialise for a <script type="application/json"> block (safe against '</script>')."""
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return s.replace("</", "<\\/").replace("<!--", "<\\!--").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def main():
    html = TEMPLATE.read_text(encoding="utf-8")
    data, build_inputs = {}, []
    for ph, path in INPUTS.items():
        raw = path.read_bytes()
        obj = json.loads(raw.decode("utf-8"))
        _check_finite(obj)
        data[ph] = obj
        build_inputs.append({"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest()})

    review = data["__REVIEW_JSON__"]
    ver = data["__VERIFIER_JSON__"]
    # sanity: the page must be able to render everything
    n_find, n_rows = len(review["findings"]), len(ver["rows"])
    ids = {f["id"] for f in review["findings"]}
    dangling = [i for t in review["top5"] for i in t["ids"] if i not in ids]
    dangling += [i for c in review["claim_rejudgement"] for i in c["ids"] if i not in ids]
    if dangling:
        raise ValueError(f"top5/claim ids not in findings: {dangling}")
    if ver.get("n_checks") not in (None, n_rows):
        raise ValueError(f"verifier n_checks {ver.get('n_checks')} != rows {n_rows}")

    hfin, hfin_inputs = build_hfin()
    data["__HFIN_JSON__"] = hfin

    build = {
        "built_at": _dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "inputs": build_inputs,
        "hfin_inputs": [{"path": i["path"], "sha256": i["sha256"]} for i in hfin_inputs],
    }
    for ph, obj in data.items():
        if html.count(ph) != 1:
            raise ValueError(f"placeholder {ph} must appear exactly once in the template")
        html = html.replace(ph, _embed(obj))
    if html.count("__BUILD_JSON__") != 1:
        raise ValueError("placeholder __BUILD_JSON__ missing")
    html = html.replace("__BUILD_JSON__", _embed(build))

    OUT.write_text(html, encoding="utf-8")
    hfin_kb = len(_embed(hfin).encode("utf-8")) / 1024
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB): "
          f"{n_find} findings, {n_rows} verifier rows, {len(review['calculators'])} calculators; "
          f"H_fin page: {len(hfin['cases'])} cases, {len(hfin['final_entries'])} polished entries, data {hfin_kb:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
