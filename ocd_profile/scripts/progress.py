#!/usr/bin/env python3
"""GAA 확장 작업 진행 표시 (표준 라이브러리만 사용).

  python3 scripts/progress.py                 # 한 번 출력
  python3 scripts/progress.py --watch         # 2초마다 갱신 (별도 터미널에서)
  python3 scripts/progress.py set db run --frac 0.4 --note "1600/4000"
  python3 scripts/progress.py set db done

상태: todo / run / done / fail.  긴 작업(DB 생성 등)은 --frac 으로 단계 내부 진행률을 기록한다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import unicodedata
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.environ.get("OCD_PROGRESS", "dram")   # dram (기본, v3) | gaa
PATH = os.path.join(ROOT, "progress", f"{PROJECT}_progress.json")

# (key, 이름, 가중치)
STAGES = [
    ("team",   "에이전트 추가·사양 틀",           3),
    ("design", "GAA 구조 설계 (로직 전문가)",      6),
    ("impl",   "구현: voxel·광학·스펙트럼·ML",     18),
    ("check",  "단위 검증·RCWA 수렴/속도",          6),
    ("db",     "스펙트럼 DB 생성 (RCWA)",          20),
    ("train",  "ML 학습",                          10),
    ("eval",   "평가: 고전 OCD vs voxel-ML vs 회귀", 15),
    ("verify", "물리 검증·로직 관점 검토",          10),
    ("fix",    "결함 수정·재검증",                  5),
    ("dash",   "대시보드 업데이트",                  7),
]
DRAM_STAGES = [
    ("team",   "에이전트 업데이트·DRAM 전문가·사양",  3),
    ("design", "DRAM BCAT 구조 설계",              6),
    ("impl",   "구현: voxel·광학·스펙트럼·ML",       16),
    ("check",  "단위 검증·RCWA 수렴/속도",           6),
    ("db",     "스펙트럼 DB 생성 (RCWA)",           18),
    ("train",  "ML 학습",                          9),
    ("eval",   "평가: 고전·ML·A·B 회귀",            14),
    ("select", "GAA·DRAM 알고리즘 선별·공통 코드",    8),
    ("verify", "물리 검증·DRAM 관점 검토",           10),
    ("fix",    "결함 수정·재검증",                   4),
    ("dash",   "대시보드",                          6),
]
if PROJECT == "dram":
    STAGES = DRAM_STAGES
TITLE = {"dram": "DRAM BCAT Voxel-OCD", "gaa": "GAA Gate Voxel-OCD"}.get(PROJECT, PROJECT)
ICON = {"todo": "·", "run": "▶", "done": "✔", "fail": "✘"}
W = 30


def load() -> dict:
    try:
        with open(PATH) as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    for k, _, _ in STAGES:
        d.setdefault(k, {"status": "todo", "frac": 0.0, "note": ""})
    return d


def save(d: dict) -> None:
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    d["_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tmp = PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, PATH)


def bar(frac: float, width: int) -> str:
    frac = min(max(frac, 0.0), 1.0)
    n = frac * width
    full = int(n)
    part = " ▏▎▍▌▋▊▉"[int((n - full) * 8)] if full < width else ""
    return ("█" * full + part).ljust(width)


def pad(text: str, width: int) -> str:
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)
    return text + " " * max(width - w, 0)


def stage_frac(s: dict) -> float:
    if s["status"] == "done":
        return 1.0
    return float(s.get("frac") or 0.0)


def render(d: dict) -> str:
    tot = sum(w for _, _, w in STAGES)
    done = sum(w * stage_frac(d[k]) for k, _, w in STAGES)
    out = [f"{TITLE}  전체 [{bar(done / tot, W)}] {100 * done / tot:5.1f}%"]
    for k, name, _ in STAGES:
        s = d[k]
        f = stage_frac(s)
        note = f"  {s['note']}" if s.get("note") else ""
        out.append(f" {ICON.get(s['status'], '?')} {pad(name, 36)} [{bar(f, 12)}] {100 * f:3.0f}%{note}")
    if d.get("_updated"):
        out.append(f"   (갱신 {d['_updated']})")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("set")
    s.add_argument("stage", choices=[k for k, _, _ in STAGES])
    s.add_argument("status", choices=list(ICON))
    s.add_argument("--frac", type=float)
    s.add_argument("--note")
    a = ap.parse_args(argv)
    if a.cmd == "set":
        d = load()
        st = d[a.stage]
        st["status"] = a.status
        if a.frac is not None:
            st["frac"] = a.frac
        elif a.status == "done":
            st["frac"] = 1.0
        if a.note is not None:
            st["note"] = a.note
        save(d)
        print(render(d))
        return
    if a.watch:
        try:
            while True:
                sys.stdout.write("\033[2J\033[H" + render(load()) + "\n")
                sys.stdout.flush()
                time.sleep(2)
        except KeyboardInterrupt:
            return
    print(render(load()))


if __name__ == "__main__":
    main()
