"""Merge per-agent findings into co-verify/claude_review.json (ocd-manager).

Usage: python3 co-verify/calc/manager_merge.py
Reads co-verify/findings/{optics,metrology,dram,ml,verifier}.json and the
manager's integration decisions in co-verify/calc/manager_decisions.json
(overall verdicts per dimension, top-5 ranking, node architectures, merges).
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
AGENTS = ["optics", "metrology", "dram", "ml", "verifier"]
AGENT_LABEL = {
    "optics": "ocd-optics-expert", "metrology": "ocd-metrology-expert",
    "dram": "ocd-dram-expert", "ml": "ocd-ml-expert", "verifier": "ocd-physics-verifier",
}


def main():
    agents = {}
    findings = []
    computations = []
    for a in AGENTS:
        p = ROOT / "findings" / f"{a}.json"
        if not p.exists():
            print("missing", p)
            continue
        d = json.loads(p.read_text())
        agents[a] = d
        for f in d.get("findings", []):
            f = dict(f)
            f["agent"] = AGENT_LABEL[a]
            findings.append(f)
        for c in d.get("computations", []):
            c = dict(c)
            c["agent"] = AGENT_LABEL[a]
            computations.append(c)

    dec = json.loads((ROOT / "calc" / "manager_decisions.json").read_text())
    drop = set(dec.get("drop_ids", []))
    overrides = dec.get("overrides", {})
    out_f = []
    for f in findings:
        if f["id"] in drop:
            continue
        f.update(overrides.get(f["id"], {}))
        out_f.append(f)
    sev_rank = {"fatal": 0, "high": 1, "medium": 2, "low": 3}
    out_f.sort(key=lambda f: (sev_rank.get(f.get("severity"), 9), f.get("dim", 9), f["id"]))

    agent_dim = {a: d.get("dimension_verdicts", []) for a, d in agents.items()}
    review = {
        "meta": {
            "title": "BCAT Saddle-Fin OCD + SDF-Voxel 제안 — Claude 레드팀 리뷰",
            "date": "2026-12-19",
            "inputs": ["co-verify/review_dossier.md", "co-verify/review_data.json"],
            "team": [AGENT_LABEL[a] for a in agents] + ["ocd-manager (통합)", "ocd-dashboard-expert (페이지)"],
            "protocol": "co-verify/REVIEW_PROTOCOL.md",
        },
        "overall": dec["overall"],
        "dimensions": dec["dimensions"],
        "agent_dimension_verdicts": agent_dim,
        "top5": dec["top5"],
        "claim_rejudgement": dec.get("claim_rejudgement", []),
        "nodes": dec["nodes"],
        "calculators": dec.get("calculators", []),
        "findings": out_f,
        "computations": computations,
    }
    (ROOT / "claude_review.json").write_text(json.dumps(review, ensure_ascii=False, indent=1))
    print("findings", len(out_f), "computations", len(computations))


if __name__ == "__main__":
    main()
