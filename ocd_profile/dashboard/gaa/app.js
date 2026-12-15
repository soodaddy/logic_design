/* GAA 게이트 대시보드 — 공통 도구 + ⓪ 한눈에, ① 구조와 지표, ② 예제 사례.  app2.js가 ③–⑥을 그린다. */
(function () {
  'use strict';
  var GX = window.GX = {};
  var S = GX.S = { case: null, plane: 'xz', ch: 'Rxx_0', pkey: 'lg_c', tset: 'key', dscope: 'refine', cprior: 'noprior', vset: 'issues' };
  var GROUP_DRAWS = GX.GROUP_DRAWS = { plane: ['xs'], ch: ['spec', 'spec-res'], pkey: ['prof'], tset: ['test-body'],
    dscope: ['depth', 'depth-legend'], cprior: ['cfg-heat'], vset: ['ver-body'] };
  var CASE_DRAWS = ['case-chips', 'cv', 'xs', 'spec', 'spec-res', 'prof', 'case-metrics-body'];
  var MATS = ['air', 'Si', 'SiO2', 'Si3N4', 'SiGe'];
  var MAT_VAR = ['--gx-air', '--gx-si', '--gx-sio2', '--gx-sin', '--gx-sige'];

  function col(i) { var c = dash.colors || []; return c.length ? c[i % c.length] : 'var(--color-fg)'; }
  function isNum(v) { return typeof v === 'number' && isFinite(v); }
  function esc(v) { return String(v == null ? '' : v).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function redraw(names) { names.forEach(function (n) { try { dash.draw(n); } catch (e) { /* not registered */ } }); }

  // ---------------------------------------------------------------- data
  function ds(id) {
    var g = dash.data(id) || {};
    var rows = Array.isArray(g.data) ? g.data : (g.data && Array.isArray(g.data.rows) ? g.data.rows : []);
    return { status: g.status || 'loading', rows: rows };
  }
  function parseWhere(w) {
    var out = [];
    (w || '').split('&').forEach(function (p) {
      if (!p) return;
      var i = p.indexOf('=');
      out.push([decodeURIComponent(p.slice(0, i)), decodeURIComponent(p.slice(i + 1))]);
    });
    return out;
  }
  function findRow(rows, where, rowIdx) {
    if (rowIdx != null && rowIdx !== '') return rows[+rowIdx] || null;
    var cond = parseWhere(where);
    for (var i = 0; i < rows.length; i++) {
      if (cond.every(function (c) { return String(rows[i][c[0]]) === c[1]; })) return rows[i];
    }
    return null;
  }
  function hv(key, field) { var r = findRow(ds('gaa_headline').rows, 'key=' + key); return r ? r[field || 'value'] : null; }
  function failNote(el) {
    var host = el.closest('.gx-card') || el.closest('details') || el.parentNode;
    if (!host) return null;
    for (var k = host.children.length - 1; k >= 0; k--) if (host.children[k].classList.contains('gx-fail')) return host.children[k];
    return null;
  }
  function setFail(el, on) { var f = failNote(el); if (f) f.hidden = !on; }
  function clearEl(el) {
    var t = (el.tagName || '').toLowerCase();
    if (t === 'tbody' || t === 'div' || t === 'ul' || t === 'select') el.replaceChildren(); else el.textContent = '—';
  }
  // loading -> skeleton, error -> note, else render(el, rows...)
  function chart(name, ids, render) {
    dash.draw(name, function (el) {
      var gs = ids.map(ds);
      var loading = gs.some(function (g) { return g.status === 'loading' && !g.rows.length; });
      var failed = gs.some(function (g) { return g.status === 'error' && !g.rows.length; });
      if (loading) { el.classList.add('dash-skeleton'); clearEl(el); setFail(el, false); return; }
      el.classList.remove('dash-skeleton');
      setFail(el, failed);
      if (failed) { clearEl(el); return; }
      render.apply(null, [el].concat(gs.map(function (g) { return g.rows; })));
    });
  }

  // ---------------------------------------------------------------- format
  var f0 = d3.format(',.0f'), f1 = d3.format(',.1f'), f2 = d3.format(',.2f');
  function fchi(v) {
    if (!isNum(v)) return '—';
    var a = Math.abs(v);
    return a >= 1e4 ? d3.format('.3~s')(v) : a >= 100 ? f0(v) : a >= 10 ? f1(v) : f2(v);
  }
  function fmtv(v, spec) {
    if (spec === 'text') return (v == null || v === '') ? '—' : String(v);
    if (!isNum(v)) return '—';
    var s = spec || '2', signed = s.charAt(0) === '+';
    if (signed) s = s.slice(1);
    var out = s === 'chi' ? fchi(v) : s === 'pct' ? f1(100 * v) : d3.format(',.' + (+s || 0) + 'f')(v);
    if (signed && v > 0) out = '+' + out;
    return out.replace('-', '−');
  }
  function fsmart(v) {
    if (!isNum(v)) return '—';
    var a = Math.abs(v);
    if (a === 0) return '0';
    var o = a >= 100 ? f1(v) : a >= 1 ? f2(v) : a >= 0.01 ? d3.format('.3f')(v) : d3.format('.2~e')(v);
    return o.replace('-', '−');
  }

  // ---------------------------------------------------------------- svg scaffolding
  function widthOf(el, fb) { var w = el.clientWidth || 0; return w > 40 ? w : (fb || 320); }
  function newSvg(el, w, h, label) {
    el.replaceChildren();
    return d3.select(el).append('svg').attr('width', w).attr('height', h).attr('viewBox', '0 0 ' + w + ' ' + h)
      .attr('role', 'img').attr('aria-label', label);
  }
  function tip(el) {
    var t = document.createElement('div');
    t.className = 'gx-tip';
    t.hidden = true;
    el.appendChild(t);
    return {
      // lines: [[label, value], ...]; written with textContent only
      show: function (lines, x, y) {
        t.replaceChildren();
        lines.forEach(function (ln, i) {
          if (i) t.appendChild(document.createElement('br'));
          var s = document.createElement('span');
          s.textContent = ln[0] + (ln.length > 1 ? ' ' : '');
          t.appendChild(s);
          if (ln.length > 1) { var b = document.createElement('b'); b.textContent = ln[1]; t.appendChild(b); }
        });
        t.hidden = false;
        var W = el.clientWidth || 300, tw = t.offsetWidth || 160;
        t.style.left = Math.min(Math.max(0, x + 12), Math.max(0, W - tw)) + 'px';
        t.style.top = Math.max(0, y + 10) + 'px';
      },
      hide: function () { t.hidden = true; }
    };
  }
  function textW(sel) {
    var n = sel && sel.node && sel.node(), l = 0;
    try { l = n && n.getComputedTextLength ? n.getComputedTextLength() : 0; } catch (e) { l = 0; }
    return l || ((n && n.textContent ? n.textContent.length : 0) * 6.6);
  }
  function maxLabelW(svg, labels) {
    var g = svg.append('g').attr('class', 'gx-ax'), m = 0;
    labels.forEach(function (s) { m = Math.max(m, textW(g.append('text').text(s))); });
    g.remove();
    return m;
  }
  function axisL(g, y, n, fmt) { g.attr('class', 'gx-ax').call(d3.axisLeft(y).ticks(n).tickFormat(fmt || null).tickSizeOuter(0)); }
  function axisB(g, x, n, fmt) { g.attr('class', 'gx-ax').call(d3.axisBottom(x).ticks(n).tickFormat(fmt || null).tickSizeOuter(0)); }
  function gridX(g, x, h, n) { g.attr('class', 'gx-grid').call(d3.axisBottom(x).ticks(n).tickSize(h).tickFormat('')); }
  function gridY(g, y, w, n) { g.attr('class', 'gx-grid').call(d3.axisRight(y).ticks(n).tickSize(w).tickFormat('')); }
  function logTicks(x) {
    var d = x.domain(), out = [];
    [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000].forEach(function (v) { if (v >= d[0] && v <= d[1]) out.push(v); });
    return out;
  }
  function tickFmt(v) { return d3.format('~g')(v); }

  // ---------------------------------------------------------------- generic table body
  // cols from the table's th[data-field]; fmt[field](v, row, td) -> text; th classes are copied to cells
  function tableBody(tb, rows, fmt, keyOf) {
    var table = tb.closest('table');
    var ths = table ? Array.prototype.slice.call(table.querySelectorAll('thead th')) : [];
    var frag = document.createDocumentFragment();
    rows.forEach(function (r) {
      var tr = document.createElement('tr');
      if (keyOf) tr.setAttribute('data-key', keyOf(r));
      ths.forEach(function (th) {
        var f = th.getAttribute('data-field'), td = document.createElement('td');
        td.className = th.className || '';
        var fn = fmt[f], v = r[f];
        var out = fn ? fn(v, r, td) : (typeof v === 'number' ? fsmart(v) : (v == null ? '—' : String(v)));
        if (out != null) td.textContent = out;
        tr.appendChild(td);
      });
      frag.appendChild(tr);
    });
    tb.replaceChildren(frag);
  }
  function passCls(td, v, lim) { if (isNum(v) && isNum(lim)) td.classList.add(v <= lim ? 'gx-ok' : 'gx-bad'); }
  function grpPill(v, r, td) { var s = document.createElement('span'); s.className = 'gx-pill'; s.textContent = v; td.replaceChildren(s); return null; }

  Object.assign(GX, { col: col, isNum: isNum, esc: esc, redraw: redraw, ds: ds, findRow: findRow, hv: hv, chart: chart,
    fmtv: fmtv, fsmart: fsmart, fchi: fchi, widthOf: widthOf, newSvg: newSvg, tip: tip, textW: textW, maxLabelW: maxLabelW,
    axisL: axisL, axisB: axisB, gridX: gridX, gridY: gridY, logTicks: logTicks, tickFmt: tickFmt, tableBody: tableBody,
    passCls: passCls, grpPill: grpPill, setFail: setFail });

  // ---------------------------------------------------------------- page-level listeners (no writes but allowed attrs)
  var root = document.querySelector('.gx');
  if (root) {
    root.querySelectorAll('[data-sw]').forEach(function (s) { s.style.setProperty('--sw', col(+s.getAttribute('data-sw'))); });
    root.querySelectorAll('[data-group] button[data-value]').forEach(function (b) {
      b.addEventListener('click', function () {
        var grp = b.parentNode.getAttribute('data-group');
        S[grp] = b.getAttribute('data-value');
        b.parentNode.querySelectorAll('button').forEach(function (o) { o.setAttribute('aria-pressed', o === b ? 'true' : 'false'); });
        redraw(GROUP_DRAWS[grp] || []);
      });
    });
  }

  // ---------------------------------------------------------------- single marked values
  dash.draw('v', function (el) {
    var g = ds(el.getAttribute('data-source'));
    if (g.status === 'loading' && !g.rows.length) { el.classList.add('dash-skeleton'); el.textContent = '—'; return; }
    el.classList.remove('dash-skeleton');
    var row = findRow(g.rows, el.getAttribute('data-where'), el.getAttribute('data-row'));
    el.textContent = fmtv(row ? row[el.getAttribute('data-field')] : null, el.getAttribute('data-fmt'));
  });

  // ---------------------------------------------------------------- ⓪ pass-count bars
  chart('pass-bars', ['gaa_methods'], function (el, rows) {
    rows = rows.filter(function (r) { return r.in_bar; }).sort(function (a, b) { return a.order - b.order; });
    if (!rows.length) { el.replaceChildren(); return; }
    var W = widthOf(el), bh = 22, gap = 12, H = rows.length * (bh + gap) + 24;
    var svg = newSvg(el, W, H, '방법별 L0 통과 지표 수 막대');
    var lw = Math.min(W * 0.42, maxLabelW(svg, rows.map(function (r) { return r.label; })) + 8);
    var rw = 92, x = d3.scaleLinear().domain([0, d3.max(rows, function (r) { return r.n_limited; })]).range([lw, Math.max(lw + 40, W - rw)]);
    var segs = [['pass_L0_A1', 0], ['pass_L0_A2', 1], ['pass_L0_B', 2], ['pass_L0_other', 3]];
    var t = tip(el);
    rows.forEach(function (r, i) {
      var y = 4 + i * (bh + gap), g = svg.append('g');
      g.append('text').attr('class', 'gx-lab').attr('x', lw - 8).attr('y', y + bh / 2).attr('dy', '0.35em').attr('text-anchor', 'end').text(r.label);
      g.append('rect').attr('x', x(0)).attr('y', y).attr('width', x(r.n_limited) - x(0)).attr('height', bh).style('fill', 'var(--color-border-line)').style('opacity', 0.45);
      var acc = 0;
      segs.forEach(function (s) {
        var v = r[s[0]] || 0;
        if (v > 0) g.append('rect').attr('x', x(acc)).attr('y', y).attr('width', Math.max(0, x(acc + v) - x(acc) - 1)).attr('height', bh).style('fill', col(s[1]));
        acc += v;
      });
      g.append('text').attr('class', 'gx-val').attr('x', x(r.n_limited) + 6).attr('y', y + bh / 2).attr('dy', '0.35em').text(r.n_pass_L0 + '/' + r.n_limited);
      g.append('text').attr('class', 'gx-lab').attr('x', W - 2).attr('y', y + bh / 2).attr('dy', '0.35em').attr('text-anchor', 'end').text(fchi(r.chi2_median));
      g.append('rect').attr('x', 0).attr('y', y - gap / 2).attr('width', W).attr('height', bh + gap).style('fill', 'transparent')
        .on('pointermove', function (ev) {
          var p = d3.pointer(ev, el);
          t.show([[r.label], ['L0 통과', r.n_pass_L0 + '/' + r.n_limited], ['A1', r.pass_L0_A1 + '/' + r.n_A1], ['A2', r.pass_L0_A2 + '/' + r.n_A2],
            ['B', r.pass_L0_B + '/' + r.n_B], ['L1 통과', r.n_pass_L1 + '/' + r.n_limited], ['χ² 중앙값', fchi(r.chi2_median)]], p[0], p[1]);
        }).on('pointerleave', t.hide);
    });
    var ax = svg.append('g').attr('transform', 'translate(0,' + (H - 20) + ')');
    axisB(ax, x, Math.max(2, Math.floor((x.range()[1] - lw) / 50)), d3.format('d'));
  });

  // ---------------------------------------------------------------- ① tables
  chart('params-body', ['gaa_params'], function (tb, rows) {
    tableBody(tb, rows.slice().sort(function (a, b) { return a.idx - b.idx; }), {
      lo: function (v) { return fsmart(v); }, hi: function (v) { return fsmart(v); }, nominal: function (v) { return fsmart(v); },
      classic: function (v, r, td) { if (v !== '자유') td.classList.add('gx-warn'); return v; },
      meaning: function (v, r, td) { td.classList.add('gx-txt'); return v; }
    });
  });
  chart('defs-body', ['gaa_metric_defs'], function (tb, rows) {
    tableBody(tb, rows, {
      group: grpPill, meaning: function (v, r, td) { td.classList.add('gx-txt'); return v; },
      limit_L0: function (v) { return fsmart(v); },
      limit_L1: function (v, r, td) { if (r.l1_changed) td.classList.add('gx-warn'); return fsmart(v); }
    });
  });

  // ---------------------------------------------------------------- ② case selection
  function caseList() { return ds('gaa_cases').rows.slice().sort(function (a, b) { return a.order - b.order; }); }
  function curCase() {
    var rows = caseList();
    if (!rows.length) return null;
    var ids = rows.map(function (r) { return r.case; });
    if (S.case != null && ids.indexOf(S.case) >= 0) return S.case;
    var p = null;
    try { p = dash.params && dash.params().case; } catch (e) { p = null; }
    S.case = (p != null && ids.indexOf(+p) >= 0) ? +p : rows[0].case;
    return S.case;
  }
  GX.curCase = curCase;
  function selectCase(c) {
    S.case = c;
    try { if (dash.setParams) dash.setParams({ case: String(c) }); } catch (e) { /* no params */ }
    redraw(CASE_DRAWS);
  }
  chart('case-chips', ['gaa_cases'], function (el, rows) {
    var c = curCase();
    el.replaceChildren();
    rows.slice().sort(function (a, b) { return a.order - b.order; }).forEach(function (r) {
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'gx-chip';
      b.setAttribute('aria-pressed', r.case === c ? 'true' : 'false');
      b.textContent = r.label;
      b.title = '테스트 행 ' + r.case;
      b.addEventListener('click', function () { selectCase(r.case); });
      el.appendChild(b);
    });
  });
  dash.draw('cv', function (el) {
    var g = ds('gaa_cases');
    if (g.status === 'loading' && !g.rows.length) { el.classList.add('dash-skeleton'); el.textContent = '—'; return; }
    el.classList.remove('dash-skeleton');
    var c = curCase();
    if (c != null) el.setAttribute('data-where', 'case=' + c);
    var row = findRow(g.rows, 'case=' + c);
    el.textContent = fmtv(row ? row[el.getAttribute('data-field')] : null, el.getAttribute('data-fmt'));
  });

  // ---------------------------------------------------------------- ② cross-sections
  function decode(r) {
    var out = [], s = r.labels || '';
    for (var k = 0; k < r.nz; k++) { var line = []; for (var i = 0; i < r.nx; i++) line.push(+s.charAt(k * r.nx + i)); out.push(line); }
    return out;
  }
  chart('xs', ['gaa_case_xsec', 'gaa_headline'], function (el, rows) {
    var c = curCase(), src = el.getAttribute('data-src'), plane = S.plane;
    var pick = function (s) { return rows.filter(function (r) { return r.case === c && r.plane === plane && r.src === s; })[0]; };
    var rT = pick('true'), rS = src === 'err' ? pick('ml') : pick(src);
    if (!rS || (src === 'err' && !rT)) { el.replaceChildren(); return; }
    var L = decode(rS), T = src === 'err' ? decode(rT) : null;
    var ext = plane === 'xz' ? hv('px') : hv('py'), zt = hv('z_top'), zb = hv('z_bot');
    if (!isNum(ext) || !isNum(zt) || !isNum(zb)) { el.replaceChildren(); return; }
    var W = widthOf(el, 150), ml = 40, mb = 22, mt = 9, mr = 12;
    var pw = Math.max(40, W - ml - mr), ph = pw * (zt - zb) / ext;
    if (ph > 340) { ph = 340; pw = ph * ext / (zt - zb); }
    var H = ph + mt + mb;
    var svg = newSvg(el, W, H, (plane === 'xz' ? 'x–z' : 'y–z') + ' 단면, 물질 라벨 지도');
    var x = d3.scaleLinear().domain([0, ext]).range([ml, ml + pw]), y = d3.scaleLinear().domain([zb, zt]).range([mt + ph, mt]);
    var nz = rS.nz, nx = rS.nx, dzv = (zt - zb) / nz, dxv = ext / nx, g = svg.append('g');
    for (var k = 0; k < nz; k++) {
      var i = 0;
      while (i < nx) {
        var key = T ? (L[k][i] !== T[k][i] ? 'x' : 'm' + T[k][i]) : 'm' + L[k][i], j = i + 1;
        while (j < nx && (T ? (L[k][j] !== T[k][j] ? 'x' : 'm' + T[k][j]) : 'm' + L[k][j]) === key) j++;
        var rect = g.append('rect').attr('x', x(i * dxv)).attr('y', y(zt - k * dzv)).attr('width', x(j * dxv) - x(i * dxv) + 0.4).attr('height', y(zt - (k + 1) * dzv) - y(zt - k * dzv) + 0.4);
        if (key === 'x') rect.style('fill', 'var(--color-bad)');
        else { rect.style('fill', 'var(' + MAT_VAR[+key.slice(1)] + ')'); if (T) rect.style('opacity', 0.35); }
        i = j;
      }
    }
    axisL(svg.append('g').attr('transform', 'translate(' + ml + ',0)'), y, 4);
    axisB(svg.append('g').attr('transform', 'translate(0,' + (mt + ph) + ')'), x, 3);
    var t = tip(el);
    svg.append('rect').attr('x', ml).attr('y', mt).attr('width', pw).attr('height', ph).style('fill', 'transparent')
      .on('pointermove', function (ev) {
        var p = d3.pointer(ev, el), xi = Math.floor(x.invert(p[0]) / dxv), zk = Math.floor((zt - y.invert(p[1])) / dzv);
        if (xi < 0 || xi >= nx || zk < 0 || zk >= nz) { t.hide(); return; }
        var lines = [[(plane === 'xz' ? 'x ' : 'y ') + f1((xi + 0.5) * dxv) + ' nm · z ' + f2(zt - (zk + 0.5) * dzv) + ' nm']];
        if (T) { lines.push(['정답', MATS[T[zk][xi]]]); lines.push(['ML', MATS[L[zk][xi]]]); } else lines.push(['물질', MATS[L[zk][xi]]]);
        t.show(lines, p[0], p[1]);
      }).on('pointerleave', t.hide);
  });

  // ---------------------------------------------------------------- ② spectra
  function specRows(rows) {
    var c = curCase();
    return rows.filter(function (r) { return r.case === c && r.ch === S.ch; }).sort(function (a, b) { return a.wl - b.wl; });
  }
  function hoverWl(svg, el, x, y0, y1, rs, lines) {
    var t = tip(el), guide = svg.append('line').attr('class', 'gx-ref').attr('y1', y0).attr('y2', y1).style('opacity', 0);
    svg.append('rect').attr('x', x.range()[0]).attr('y', y0).attr('width', x.range()[1] - x.range()[0]).attr('height', y1 - y0).style('fill', 'transparent')
      .on('pointermove', function (ev) {
        var p = d3.pointer(ev, el), w = x.invert(p[0]), r = rs.reduce(function (a, b) { return Math.abs(b.wl - w) < Math.abs(a.wl - w) ? b : a; });
        guide.attr('x1', x(r.wl)).attr('x2', x(r.wl)).style('opacity', 1);
        t.show([[f1(r.wl) + ' nm']].concat(lines(r)), p[0], p[1]);
      }).on('pointerleave', function () { t.hide(); guide.style('opacity', 0); });
  }
  chart('spec', ['gaa_case_spectra'], function (el, rows) {
    var rs = specRows(rows);
    if (!rs.length) { el.replaceChildren(); return; }
    var W = widthOf(el), H = 210, m = { t: 8, r: 8, b: 22, l: 44 };
    var svg = newSvg(el, W, H, S.ch + ' 측정 스펙트럼과 폐루프 재계산');
    var keys = ['measured', 'true', 'ml_rcwa', 'classic_rcwa'], vals = [];
    rs.forEach(function (r) { keys.forEach(function (k) { if (isNum(r[k])) vals.push(r[k]); }); });
    var x = d3.scaleLinear().domain(d3.extent(rs, function (r) { return r.wl; })).range([m.l, W - m.r]);
    var y = d3.scaleLinear().domain(d3.extent(vals)).nice().range([H - m.b, m.t]);
    gridY(svg.append('g').attr('transform', 'translate(' + m.l + ',0)'), y, W - m.l - m.r, 4);
    axisL(svg.append('g').attr('transform', 'translate(' + m.l + ',0)'), y, 4);
    axisB(svg.append('g').attr('transform', 'translate(0,' + (H - m.b) + ')'), x, Math.max(3, Math.floor(W / 90)));
    var line = function (k) { return d3.line().defined(function (r) { return isNum(r[k]); }).x(function (r) { return x(r.wl); }).y(function (r) { return y(r[k]); }); };
    svg.append('path').attr('d', line('true')(rs)).style('fill', 'none').style('stroke', 'var(--color-fg-muted)').style('stroke-dasharray', '4 3').style('stroke-width', 1.5);
    svg.append('path').attr('d', line('ml_rcwa')(rs)).style('fill', 'none').style('stroke', col(0)).style('stroke-width', 1.6);
    svg.append('path').attr('d', line('classic_rcwa')(rs)).style('fill', 'none').style('stroke', col(2)).style('stroke-width', 1.6);
    svg.append('g').selectAll('circle').data(rs.filter(function (r) { return isNum(r.measured); })).join('circle')
      .attr('cx', function (r) { return x(r.wl); }).attr('cy', function (r) { return y(r.measured); }).attr('r', 2.2).style('fill', 'var(--color-fg)');
    hoverWl(svg, el, x, m.t, H - m.b, rs, function (r) {
      return [['측정', fsmart(r.measured)], ['σ', fsmart(r.sigma)], ['정답', fsmart(r.true)], ['ML voxel', fsmart(r.ml_rcwa)], ['고전', fsmart(r.classic_rcwa)]];
    });
  });
  chart('spec-res', ['gaa_case_spectra'], function (el, rows) {
    var rs = specRows(rows);
    if (!rs.length) { el.replaceChildren(); return; }
    var res = function (r, k) { return isNum(r[k]) && isNum(r.measured) && isNum(r.sigma) && r.sigma > 0 ? (r[k] - r.measured) / r.sigma : null; };
    var mx = 3.5;
    rs.forEach(function (r) { ['ml_rcwa', 'classic_rcwa', 'true'].forEach(function (k) { var v = res(r, k); if (isNum(v)) mx = Math.max(mx, Math.abs(v)); }); });
    var W = widthOf(el), H = 130, m = { t: 6, r: 8, b: 22, l: 44 };
    var svg = newSvg(el, W, H, S.ch + ' 잔차 / σ');
    var x = d3.scaleLinear().domain(d3.extent(rs, function (r) { return r.wl; })).range([m.l, W - m.r]);
    var y = d3.scaleLinear().domain([-mx, mx]).nice().range([H - m.b, m.t]);
    axisL(svg.append('g').attr('transform', 'translate(' + m.l + ',0)'), y, 4);
    axisB(svg.append('g').attr('transform', 'translate(0,' + (H - m.b) + ')'), x, Math.max(3, Math.floor(W / 90)));
    [-3, 3].forEach(function (v) { svg.append('line').attr('class', 'gx-ref').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(v)).attr('y2', y(v)); });
    svg.append('line').attr('x1', m.l).attr('x2', W - m.r).attr('y1', y(0)).attr('y2', y(0)).style('stroke', 'var(--cds-chart-axis, var(--color-border-line))');
    [['true', 'var(--color-fg-muted)', '4 3'], ['ml_rcwa', col(0), null], ['classic_rcwa', col(2), null]].forEach(function (s) {
      var p = svg.append('path').attr('d', d3.line().defined(function (r) { return isNum(res(r, s[0])); }).x(function (r) { return x(r.wl); }).y(function (r) { return y(res(r, s[0])); })(rs))
        .style('fill', 'none').style('stroke', s[1]).style('stroke-width', 1.4);
      if (s[2]) p.style('stroke-dasharray', s[2]);
    });
    hoverWl(svg, el, x, m.t, H - m.b, rs, function (r) {
      return [['정답 − 측정', fsmart(res(r, 'true')) + 'σ'], ['ML voxel − 측정', fsmart(res(r, 'ml_rcwa')) + 'σ'], ['고전 − 측정', fsmart(res(r, 'classic_rcwa')) + 'σ']];
    });
  });

  // ---------------------------------------------------------------- ② profile
  chart('prof', ['gaa_case_profile'], function (el, rows) {
    var c = curCase(), k = S.pkey;
    var rs = rows.filter(function (r) { return r.case === c; }).sort(function (a, b) { return b.z - a.z; });
    var ser = [['true', 'var(--color-fg)', null], ['ml', col(0), null], ['classic', col(2), null], ['A', col(3), '5 3'], ['B', col(4), '2 2']];
    var used = rs.filter(function (r) { return ser.some(function (s) { return isNum(r[s[0] + '_' + k]); }); });
    if (!used.length) { el.replaceChildren(); return; }
    var W = widthOf(el), H = 320, m = { t: 8, r: 10, b: 22, l: 40 };
    var svg = newSvg(el, W, H, k + ' z별 profile, 정답과 예측 비교');
    var xs = [];
    used.forEach(function (r) { ser.forEach(function (s) { var v = r[s[0] + '_' + k]; if (isNum(v)) xs.push(v); }); });
    var x = d3.scaleLinear().domain([Math.min(0, d3.min(xs)), d3.max(xs)]).nice().range([m.l, W - m.r]);
    var y = d3.scaleLinear().domain(d3.extent(used, function (r) { return r.z; })).nice().range([H - m.b, m.t]);
    gridX(svg.append('g').attr('transform', 'translate(0,' + m.t + ')'), x, H - m.t - m.b, 5);
    axisL(svg.append('g').attr('transform', 'translate(' + m.l + ',0)'), y, 6);
    axisB(svg.append('g').attr('transform', 'translate(0,' + (H - m.b) + ')'), x, Math.max(3, Math.floor(W / 80)));
    ser.forEach(function (s) {
      var f = s[0] + '_' + k;
      var p = svg.append('path').attr('d', d3.line().defined(function (r) { return isNum(r[f]); }).x(function (r) { return x(r[f]); }).y(function (r) { return y(r.z); })(rs))
        .style('fill', 'none').style('stroke', s[1]).style('stroke-width', s[0] === 'true' ? 2.2 : 1.5);
      if (s[2]) p.style('stroke-dasharray', s[2]);
    });
    var t = tip(el), guide = svg.append('line').attr('class', 'gx-ref').attr('x1', m.l).attr('x2', W - m.r).style('opacity', 0);
    svg.append('rect').attr('x', m.l).attr('y', m.t).attr('width', W - m.l - m.r).attr('height', H - m.t - m.b).style('fill', 'transparent')
      .on('pointermove', function (ev) {
        var p = d3.pointer(ev, el), z = y.invert(p[1]), r = used.reduce(function (a, b) { return Math.abs(b.z - z) < Math.abs(a.z - z) ? b : a; });
        guide.attr('y1', y(r.z)).attr('y2', y(r.z)).style('opacity', 1);
        t.show([['z ' + f2(r.z) + ' nm'], ['정답', fsmart(r['true_' + k])], ['ML voxel', fsmart(r['ml_' + k])], ['고전', fsmart(r['classic_' + k])],
          ['A', fsmart(r['A_' + k])], ['B', fsmart(r['B_' + k])]], p[0], p[1]);
      }).on('pointerleave', function () { t.hide(); guide.style('opacity', 0); });
  });

  // ---------------------------------------------------------------- ② case metric table
  chart('case-metrics-body', ['gaa_case_metrics'], function (tb, rows) {
    var c = curCase();
    var err = function (v, r, td) { if (isNum(v) && isNum(r.limit_L0) && Math.abs(v) > r.limit_L0) td.classList.add('gx-bad'); return fmtv(v, '+2'); };
    tableBody(tb, rows.filter(function (r) { return r.case === c; }), {
      group: grpPill, limit_L0: function (v) { return fsmart(v); }, 'true': function (v) { return fmtv(v, '2'); },
      ml_err: err, classic_err: err, A_err: err, B_err: err
    }, function (r) { return encodeURIComponent(String(r.case)) + ',' + encodeURIComponent(r.metric); });
  });
})();
