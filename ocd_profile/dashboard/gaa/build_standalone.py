#!/usr/bin/env python3
"""GAA 대시보드를 공유용 단일 HTML 파일로 묶는다 (인터넷·claude.ai 없이 브라우저에서 바로 열림).

입력 (같은 폴더): index.html, style.css, app.js, app2.js, datasets/*.json, vendor/d3.v7.9.0.min.js
출력: dashboard/gaa_dashboard.html  (기본값, --out으로 변경)

claude.ai 런타임이 제공하던 것을 대신 넣는다.
  - dash shim: dash.data(id) / dash.draw(name[, fn]) / dash.colors / dash.params() / dash.setParams()
  - 호스트 CSS 변수(--color-*, --cds-*, --font-anthropic-*)와 .dash-skeleton
  - 창 크기가 바뀌면 모든 그림을 다시 그린다.
그림 코드(app.js, app2.js)와 본문(index.html)은 고치지 않고 그대로 넣는다.

    python3 dashboard/gaa/build_standalone.py [--out PATH]
"""
import argparse
import datetime as dt
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(os.path.dirname(HERE), "gaa_dashboard.html")
D3 = os.path.join(HERE, "vendor", "d3.v7.9.0.min.js")

# claude.ai 호스트가 주던 테마 변수 (라이트 테마, 인쇄 친화)
HOST_CSS = r"""
:root {
  color-scheme: light;
  --color-bg: #ffffff;
  --color-panel: #fbfbfa;
  --color-fg: #1f1f1d;
  --color-fg-muted: #5f5e5a;
  --color-border-line: #dcdad4;
  --color-ok: #1e8a4c;
  --color-bad: #c8382d;
  --color-warn: #b7791f;
  --cds-border: #dcdad4;
  --cds-chart-axis: #8a8884;
  --cds-chart-grid: #ecebe7;
  --cds-chart-reference: #8a8884;
  --cds-text-secondary: #5f5e5a;
  --cds-surface-popover: #ffffff;
  --cds-shadow-popover: 0 4px 16px rgba(0, 0, 0, .14);
  --cds-font-size-caption: 12.5px;
  --cds-font-size-body: 14.5px;
  --cds-font-size-heading: 17px;
  --cds-font-size-title: 27px;
  --cds-font-weight-medium: 600;
  --cds-gap-xs: 4px;
  --cds-gap-sm: 8px;
  --cds-gap-md: 16px;
  --cds-gap-lg: 24px;
  --cds-gap-xl: 40px;
  --cds-pad-xs: 4px;
  --cds-pad-sm: 8px;
  --cds-pad-md: 12px;
  --cds-pad-lg: 16px;
  --cds-radius: 8px;
  --font-anthropic-sans: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Malgun Gothic",
    "Noto Sans KR", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-anthropic-serif: "Iowan Old Style", "Apple SD Gothic Neo", "Nanum Myeongjo", "Noto Serif KR",
    Georgia, "Times New Roman", serif;
}
html { background: var(--color-bg); }
body { margin: 0; background: var(--color-bg); }
.gx-page { max-width: 1180px; margin: 0 auto; padding: 28px 24px 48px; }
.gx-standalone-note { max-width: 1180px; margin: 0 auto; padding: 8px 24px; font: 12px/1.5 var(--font-anthropic-sans);
  color: var(--color-fg-muted); border-bottom: 1px solid var(--color-border-line); }
.dash-skeleton { min-height: 1em; background: linear-gradient(90deg, #f1f0ec, #e7e5df, #f1f0ec); border-radius: 4px; }
#gx-errors { margin: 16px auto; max-width: 1180px; padding: 8px 24px; color: var(--color-bad); font: 12px/1.5 monospace; }
"""

# 범주형 색 (순서 = app.js의 col(i) 인덱스: 0 ML, 1 범위 prior, 2 고전, 3 A, 4 B, 5 ML+보정, 6 ML 파라미터, 7 고전 정답근처)
COLORS = ["#2f6bd8", "#e0862a", "#7a5a2e", "#8e55c9", "#d2427a", "#25a3b8", "#9aa02c", "#6b6f78"]

SHIM = r"""
(function () {
  'use strict';
  var DATA = window.__GX_DATA__ || {};
  var reg = {}, order = [];
  var errBox = null;
  function report(name, e) {
    if (window.console) console.error('[gx] ' + name, e);
    if (!errBox) { errBox = document.createElement('pre'); errBox.id = 'gx-errors'; document.body.appendChild(errBox); }
    errBox.textContent += name + ': ' + (e && e.message ? e.message : e) + '\n';
  }
  function render(name) {
    var fn = reg[name];
    if (!fn) throw new Error('not registered: ' + name);
    document.querySelectorAll('[data-draw="' + name + '"]').forEach(function (el) {
      try { fn(el); } catch (e) { report(name, e); }
    });
  }
  function readHash() {
    var out = {};
    (location.hash || '').replace(/^#/, '').split('&').forEach(function (p) {
      if (!p) return;
      var i = p.indexOf('=');
      if (i > 0) out[decodeURIComponent(p.slice(0, i))] = decodeURIComponent(p.slice(i + 1));
    });
    return out;
  }
  window.dash = {
    colors: __COLORS__,
    data: function (id) {
      return Object.prototype.hasOwnProperty.call(DATA, id) ? { status: 'ready', data: DATA[id] } : { status: 'error', data: [] };
    },
    draw: function (name, fn) {
      if (typeof fn === 'function') { if (!reg[name]) order.push(name); reg[name] = fn; render(name); }
      else render(name);
    },
    params: readHash,
    setParams: function (p) {
      var cur = readHash();
      Object.keys(p || {}).forEach(function (k) { cur[k] = p[k]; });
      var h = Object.keys(cur).map(function (k) { return encodeURIComponent(k) + '=' + encodeURIComponent(cur[k]); }).join('&');
      try { history.replaceState(null, '', '#' + h); } catch (e) { /* file:// in some browsers */ }
    },
    _redrawAll: function () { order.forEach(function (n) { try { render(n); } catch (e) { report(n, e); } }); }
  };
  var lastW = 0, t = null;
  window.addEventListener('resize', function () {
    var w = document.documentElement.clientWidth;
    if (Math.abs(w - lastW) < 8) return;
    clearTimeout(t);
    t = setTimeout(function () { lastW = w; window.dash._redrawAll(); }, 150);
  });
  window.addEventListener('load', function () { lastW = document.documentElement.clientWidth; window.dash._redrawAll(); });
})();
"""


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def safe_script(s):
    # 인라인 <script> 안에서 문서가 끊기지 않게
    return s.replace("</script", "<\\/script").replace("<!--", "<\\!--")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()

    body = read(os.path.join(HERE, "index.html"))
    # claude.ai 전용 meta, 외부 파일 참조 제거
    body = re.sub(r'<meta name="dash-[^"]*"[^>]*>\s*', "", body)
    body = re.sub(r'<link rel="stylesheet" href="style\.css">\s*', "", body)
    body = re.sub(r'<script src="app2?\.js"></script>\s*', "", body)
    for bad in ("<script", "<link", "<meta"):
        assert bad not in body, "index.html에 예상하지 못한 " + bad + " 태그가 남았다"

    data = {}
    for p in sorted(glob.glob(os.path.join(HERE, "datasets", "*.json"))):
        rows = json.loads(read(p))
        assert isinstance(rows, list), p
        data[os.path.splitext(os.path.basename(p))[0]] = rows
    data_js = "window.__GX_DATA__ = " + json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + ";"

    title = re.search(r'<h1 class="gx-title">(.*?)</h1>', body).group(1)
    stamp = dt.datetime.now().strftime("%Y-%m-%d")
    html = "\n".join([
        "<!DOCTYPE html>",
        '<html lang="ko">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>" + title + "</title>",
        "<style>" + HOST_CSS + "\n" + read(os.path.join(HERE, "style.css")) + "</style>",
        "</head>",
        "<body>",
        '<p class="gx-standalone-note">공유용 단일 파일 (' + stamp + ' 생성, 데이터 내장 · 오프라인 동작). '
        "모든 수치는 results/gaa의 결과이며 측정 스펙트럼은 합성 데이터다. 사례를 고르면 주소 끝(#case=…)에 기록된다.</p>",
        '<main class="gx-page">',
        body.strip(),
        "</main>",
        "<script>/* d3 v7.9.0, ISC License, Copyright 2010-2023 Mike Bostock */\n" + safe_script(read(D3)) + "</script>",
        "<script>" + safe_script(data_js) + "</script>",
        "<script>" + safe_script(SHIM.replace("__COLORS__", json.dumps(COLORS))) + "</script>",
        "<script>" + safe_script(read(os.path.join(HERE, "app.js"))) + "</script>",
        "<script>" + safe_script(read(os.path.join(HERE, "app2.js"))) + "</script>",
        "</body>",
        "</html>",
        "",
    ])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote %s (%.0f KB, %d datasets)" % (a.out, len(html.encode()) / 1024, len(data)))


if __name__ == "__main__":
    main()
