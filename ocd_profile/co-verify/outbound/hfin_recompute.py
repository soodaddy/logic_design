"""Reviewer tool: recompute the headline statistics of hfin_review_dossier.md from hfin_review_data.json.

stdlib only, no project code needed:   python3 hfin_recompute.py [hfin_review_data.json]
Prints, per method: n, RMSE, max |err|, first-pass / final certified, certified-but-wrong (truth outside the
99.7 % interval of a certified value), coverage, refusals with an invalid interval, independent noise draws.
Also re-derives the chi2 gates (Wilson-Hilferty approximation of the 99 % chi2 quantile) for each dof used.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def stats(errs):
    n = len(errs)
    if not n:
        return dict(n=0)
    rmse = math.sqrt(sum(e * e for e in errs) / n)
    return dict(n=n, rmse=round(rmse, 4), three_sigma=round(3 * rmse, 4), max_abs=round(max(abs(e) for e in errs), 4),
                bias=round(sum(errs) / n, 4))


def chi2_q99_over_dof(dof):
    """Wilson-Hilferty: chi2_q / dof = (1 - 2/(9k) + z sqrt(2/(9k)))^3, z(0.99) = 2.326348."""
    z, k = 2.326348, float(dof)
    return (1 - 2 / (9 * k) + z * math.sqrt(2 / (9 * k))) ** 3


def summarise(name, items):
    """items: list of (case_id, seed, truth, method_entry)."""
    errs = [m["err"] for _, _, _, m in items if m.get("err") is not None]
    cert = [(cid, t, m) for cid, _, t, m in items if m.get("certified")]
    wrong = [cid for cid, t, m in cert if not (m["ci997"][0] <= t <= m["ci997"][1])]
    first = [cid for cid, _, _, m in items
             if (m.get("first_pass") or {}).get("certified", m.get("first_pass_certified", m.get("certified")))]
    refused = [(cid, m) for cid, _, _, m in items if m.get("certified") is False]
    invalid = [cid for cid, m in refused if m.get("interval_valid") is False
               or (m.get("chi2_red") is not None and m.get("gate") is not None and m["chi2_red"] > m["gate"])]
    seeds = {tuple(s) if isinstance(s, list) else s for _, s, _, _ in items}
    out = stats(errs)
    out.update(first_pass_certified=len(first), certified=len(cert), certified_but_wrong=wrong,
               refused=[c for c, _ in refused], refused_with_invalid_interval=invalid, independent_noise_draws=len(seeds))
    print(f"{name:28s} {json.dumps(out)}")
    return out


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("hfin_review_data.json")
    d = json.loads(path.read_text())
    in_model = ("E", "T")
    print("== v1 (AOI fixed), in-model cases E1-E5, T1-T4, S3 ==")
    v1 = [c for c in d["cases_v1"] if c["kind"] in in_model or c["id"] == "S3"]
    for m in ("M0", "M1", "M2", "M3"):
        summarise(m, [(c["id"], c["seed"], c["truth_hfin"], c["methods"][m]) for c in v1 if m in c["methods"]])
    print("== v1 systematic-error cases (should be refused) ==")
    for c in d["cases_v1"]:
        if c["kind"] in ("S1", "S2"):
            for m, e in c["methods"].items():
                if "certified" in e:
                    print(f"  {c['id']}/{m}: hfin {e['hfin']:.3f} truth {c['truth_hfin']:.3f} certified {e['certified']} "
                          f"chi2_red {e.get('chi2_red')} gate {e.get('gate')} ci997 {e.get('ci997')}")
    print("== AOI study: v2 (aoi.json) ==")
    rows1 = [q for q in d["cases_aoi"] if q["source"] == "aoi.json"]
    seeds = d["noise_seeds_aoi_cases"]
    for m in ("M3", "M2a", "M4"):
        summarise(m, [(q["id"], seeds.get(q["id"]), q["truth_hfin"], q["methods"][m]) for q in rows1 if m in q["methods"]])
    print("== AOI study: v2.1 (aoi2.json; azimuth-dependent AOI errors B1-B6 + nominal E) ==")
    rows2 = [q for q in d["cases_aoi"] if q["source"] == "aoi2.json"]
    for m in ("M4", "M5"):
        summarise(m, [(q["id"], seeds.get(q["id"]), q["truth_hfin"], q["methods"][m]) for q in rows2 if m in q["methods"]])
    print("== chi2 gates (99 %), Wilson-Hilferty vs stored ==")
    gates = {}
    for c in d["cases_v1"]:
        for e in c["methods"].values():
            if e.get("gate"):
                gates.setdefault(round(e["gate"], 4), 0)
                gates[round(e["gate"], 4)] += 1
    for q in d["cases_aoi"]:
        for e in q["methods"].values():
            if e.get("gate"):
                gates.setdefault(round(e["gate"], 4), 0)
                gates[round(e["gate"], 4)] += 1
    for dof in (232, 236, 245, 379, 378, 377, 383):
        print(f"  dof {dof}: q99/dof = {chi2_q99_over_dof(dof):.4f}")
    print(f"  stored gate values (count): {gates}")


if __name__ == "__main__":
    main()
