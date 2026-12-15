/* GAA 게이트 대시보드 — ③ 성능, ④ 감도·CRB, ⑤ 물리 검증, ⑥ 학습 로그 표. 도구는 app.js의 window.GX. */
(function () {
  'use strict';
  var GX = window.GX;
  if (!GX) return;
  var S = GX.S, col = GX.col, isNum = GX.isNum, chart = GX.chart, fmtv = GX.fmtv, fsmart = GX.fsmart, fchi = GX.fchi;
  var newSvg = GX.newSvg, widthOf = GX.widthOf, tip = GX.tip, maxLabelW = GX.maxLabelW, tableBody = GX.tableBody;
  var GORD = { A2: 0, A1: 1, B: 2, '기타': 3 };
  function sig1(v) { return +d3.format('.0e')(v).charAt(0); }
  // 1·5 ×10^k ticks when the range is wide, every 1-2-5 tick when it is narrow
  function majorTicks(x) {
    var all = GX.logTicks(x), d = x.domain(), dec = Math.log10(d[1] / d[0]);
    if (all.length <= 6) return all;
    return all.filter(function (v) { return sig1(v) === 1 || (dec <= 2.5 && sig1(v) === 5); });
  }

  // ---------------------------------------------------------------- ③ test-set table
  chart('test-body', ['gaa_test_metrics'], function (tb, rows) {
    var rs = S.tset === 'all' ? rows : rows.filter(function (r) { return r.group !== '기타'; });
    var cell = function (f) { return function (v, r, td) { GX.passCls(td, v, r.limit_L0); return fsmart(v); }; };
    tableBody(tb, rs, { group: GX.grpPill, limit_L0: function (v) { return fsmart(v); }, ml_3s: cell(), mlr_3s: cell(), mlp_3s: cell(),
      crb_prior: function (v, r, td) { td.classList.add('gx-muted'); return fsmart(v); } });
  });

  // ---------------------------------------------------------------- ③ A/B dot + CI chart (ratio to L0, log)
  function sortAB(rows) { return rows.slice().sort(function (a, b) { return (GORD[a.group] - GORD[b.group]) || 0; }); }
  chart('ab-chart', ['gaa_ab'], function (el, rows) {
    var rs = sortAB(rows);
    if (!rs.length) { el.replaceChildren(); return; }
    var W = widthOf(el), rh = 22, H = rs.length * rh + 30, m = { t: 6, r: 10, b: 24 };
    var svg = newSvg(el, W, H, 'A와 B의 지표 3σ를 L0 한계로 나눈 비, 95% 신뢰구간');
    var lw = maxLabelW(svg, rs.map(function (r) { return r.metric; })) + 30;
    var vals = [];
    rs.forEach(function (r) { ['A_lo', 'A_hi', 'B_lo', 'B_hi', 'C_3s'].forEach(function (k) { if (isNum(r[k])) vals.push(r[k] / r.limit_L0); }); });
    var x = d3.scaleLog().domain([Math.min(0.1, d3.min(vals) * 0.9), Math.max(2, d3.max(vals) * 1.1)]).range([lw, W - m.r]).clamp(true);
    var y = function (i) { return m.t + i * rh + rh / 2; };
    svg.append('g').attr('class', 'gx-grid').attr('transform', 'translate(0,' + m.t + ')')
      .call(d3.axisBottom(x).tickValues(GX.logTicks(x)).tickSize(H - m.t - m.b).tickFormat(''));
    svg.append('line').attr('class', 'gx-ref').attr('x1', x(1)).attr('x2', x(1)).attr('y1', m.t).attr('y2', H - m.b);
    var t = tip(el);
    rs.forEach(function (r, i) {
      var g = svg.append('g'), yy = y(i), L = r.limit_L0;
      g.append('text').attr('class', 'gx-lab').attr('x', lw - 26).attr('y', yy).attr('dy', '0.35em').attr('text-anchor', 'end').text(r.metric);
      g.append('text').attr('class', 'gx-lab').attr('x', lw - 22).attr('y', yy).attr('dy', '0.35em').text(r.group);
      if (isNum(r.C_3s)) g.append('circle').attr('cx', x(r.C_3s / L)).attr('cy', yy).attr('r', 3).style('fill', 'var(--color-fg-muted)').style('opacity', 0.7);
      [['A', -4, 3], ['B', 4, 4]].forEach(function (s) {
        var lo = r[s[0] + '_lo'] / L, hi = r[s[0] + '_hi'] / L, v = r[s[0] + '_3s'] / L;
        g.append('line').attr('x1', x(lo)).attr('x2', x(hi)).attr('y1', yy + s[1]).attr('y2', yy + s[1]).style('stroke', col(s[2])).style('stroke-width', 2);
        g.append('circle').attr('cx', x(v)).attr('cy', yy + s[1]).attr('r', 4).style('fill', col(s[2]));
      });
      g.append('rect').attr('x', 0).attr('y', yy - rh / 2).attr('width', W).attr('height', rh).style('fill', 'transparent')
        .on('pointermove', function (ev) {
          var p = d3.pointer(ev, el);
          t.show([[r.metric + ' (' + r.group + ', L0 ' + fsmart(L) + ')'], ['고전 11', fsmart(r.C_3s)],
            ['A', fsmart(r.A_3s) + ' [' + fsmart(r.A_lo) + ', ' + fsmart(r.A_hi) + ']'], ['B', fsmart(r.B_3s) + ' [' + fsmart(r.B_lo) + ', ' + fsmart(r.B_hi) + ']'],
            ['B − A', fmtv(r.diff, '+2') + ' [' + fmtv(r.diff_lo, '+2') + ', ' + fmtv(r.diff_hi, '+2') + ']'], ['판정', r.sig]], p[0], p[1]);
        }).on('pointerleave', t.hide);
    });
    svg.append('g').attr('class', 'gx-ax').attr('transform', 'translate(0,' + (H - m.b) + ')')
      .call(d3.axisBottom(x).tickValues(majorTicks(x)).tickFormat(GX.tickFmt).tickSizeOuter(0));
  });

  // ---------------------------------------------------------------- ③ A/B table + lists
  chart('ab-body', ['gaa_ab'], function (tb, rows) {
    var three = function (pfx) {
      return function (v, r, td) { GX.passCls(td, v, r.limit_L0); if (r[pfx + '_pass_ci']) td.style.fontWeight = 'var(--cds-font-weight-medium)'; return fsmart(v); };
    };
    var hi = function (v, r, td) { GX.passCls(td, v, r.limit_L0); return fsmart(v); };
    tableBody(tb, sortAB(rows), {
      group: GX.grpPill, limit_L0: function (v) { return fsmart(v); }, A_3s: three('A'), B_3s: three('B'), A_hi: hi, B_hi: hi,
      diff: function (v, r, td) { if (r.sig_code === 'b') td.classList.add('gx-ok'); else if (r.sig_code === 'a') td.classList.add('gx-bad'); return fmtv(v, '+2'); },
      diff_lo: function (v) { return fmtv(v, '+2'); }, diff_hi: function (v) { return fmtv(v, '+2'); },
      sig: function (v, r, td) { td.classList.add(r.sig_code === 'b' ? 'gx-ok' : r.sig_code === 'a' ? 'gx-bad' : 'gx-muted'); if (r.borderline) td.classList.add('gx-warn'); return v; }
    });
  });
  chart('ab-sig-list', ['gaa_ab'], function (el, rows) {
    var s = sortAB(rows).filter(function (r) { return r.sig_code === 'b'; }).map(function (r) { return r.metric + (r.borderline ? ' (경계)' : ''); });
    el.textContent = s.length ? s.join(', ') : '—';
  });
  chart('ab-border-list', ['gaa_ab'], function (el, rows) {
    var s = sortAB(rows).filter(function (r) { return r.borderline; }).map(function (r) {
      return r.metric + ' ' + (isNum(r.seed_sig_frac) ? d3.format('.0f')(100 * r.seed_sig_frac) + ' %' : '—');
    });
    el.textContent = s.length ? s.join(', ') : '—';
  });

  // ---------------------------------------------------------------- ③ classic vs ML (24)
  chart('subset-body', ['gaa_subset_metrics'], function (tb, rows) {
    var c = function (v, r, td) { GX.passCls(td, v, r.limit_L0); return fsmart(v); };
    tableBody(tb, sortAB(rows), {
      limit_L0: function (v) { return fsmart(v); }, classic_3s: c, classic_oracle_3s: c, ml_3s: c, ml_refined_3s: c,
      ml_diff: function (v, r, td) { if (isNum(r.ml_diff_hi) && r.ml_diff_hi < 0) td.classList.add('gx-ok'); return fmtv(v, '+2'); },
      ml_diff_hi: function (v) { return fmtv(v, '+2'); }
    });
  });

  // ---------------------------------------------------------------- ③ chi2 strip (log)
  var CHI_ORDER = ['ml', 'ml_refined', 'ml_params', 'classic', 'classic_oracle', 'A_init', 'A', 'B_init', 'B', 'truth'];
  var CHI_COL = { ml: 0, ml_refined: 5, ml_params: 6, classic: 2, classic_oracle: 7, A_init: 3, A: 3, B_init: 4, B: 4 };
  chart('chi2', ['gaa_chi2'], function (el, rows) {
    var groups = CHI_ORDER.map(function (k) { return rows.filter(function (r) { return r.method === k && isNum(r.chi2) && r.chi2 > 0; }); })
      .filter(function (g) { return g.length; });
    if (!groups.length) { el.replaceChildren(); return; }
    var W = widthOf(el), rh = 28, m = { t: 6, r: 10, b: 22 }, H = groups.length * rh + m.t + m.b;
    var svg = newSvg(el, W, H, '방법별 구조별 χ² 분포');
    var labels = groups.map(function (g) { return g[0].label; });
    var lw = Math.min(W * 0.48, maxLabelW(svg, labels) + 10);
    var all = [].concat.apply([], groups).map(function (r) { return r.chi2; });
    var x = d3.scaleLog().domain([Math.min(0.5, d3.min(all)), Math.max(10, d3.max(all))]).range([lw, W - m.r]);
    svg.append('g').attr('class', 'gx-grid').attr('transform', 'translate(0,' + m.t + ')').call(d3.axisBottom(x).tickValues(GX.logTicks(x)).tickSize(H - m.t - m.b).tickFormat(''));
    svg.append('line').attr('class', 'gx-ref').attr('x1', x(1)).attr('x2', x(1)).attr('y1', m.t).attr('y2', H - m.b);
    var t = tip(el);
    groups.forEach(function (g, i) {
      var yy = m.t + i * rh + rh / 2, k = g[0].method, c = k === 'truth' ? 'var(--color-fg)' : col(CHI_COL[k] || 0);
      svg.append('text').attr('class', 'gx-lab').attr('x', lw - 8).attr('y', yy).attr('dy', '0.35em').attr('text-anchor', 'end').text(g[0].label);
      g.forEach(function (r, j) {
        svg.append('circle').attr('cx', x(r.chi2)).attr('cy', yy + ((j % 5) - 2) * 2.2).attr('r', 2.6).style('fill', c).style('opacity', /_init$/.test(k) ? 0.45 : 0.8)
          .on('pointerenter', function (ev) { var p = d3.pointer(ev, el); t.show([[r.label], ['테스트 행', String(r.row)], ['χ²', fchi(r.chi2)]], p[0], p[1]); })
          .on('pointerleave', t.hide);
      });
      var med = d3.median(g, function (r) { return r.chi2; });
      svg.append('line').attr('x1', x(med)).attr('x2', x(med)).attr('y1', yy - 9).attr('y2', yy + 9).style('stroke', 'var(--color-fg)').style('stroke-width', 2);
    });
    svg.append('g').attr('class', 'gx-ax').attr('transform', 'translate(0,' + (H - m.b) + ')')
      .call(d3.axisBottom(x).tickValues(majorTicks(x)).tickFormat(GX.tickFmt).tickSizeOuter(0));
  });

  // ---------------------------------------------------------------- ③ depth-wise lg_c RMSE
  var DEPTH_COL = { classic11: 2, classic_to_15: 3, ml_voxel: 0, ml_to_15: 4, ml: 0, ml_refined: 5, ml_params: 6 };
  function depthSeries(rows) {
    var by = {};
    rows.filter(function (r) { return r.scope === S.dscope; }).forEach(function (r) { (by[r.method] = by[r.method] || []).push(r); });
    return Object.keys(by).map(function (k) { return { k: k, label: by[k][0].label, rows: by[k].sort(function (a, b) { return b.z - a.z; }) }; });
  }
  chart('depth', ['gaa_depth'], function (el, rows) {
    var ser = depthSeries(rows);
    if (!ser.length) { el.replaceChildren(); return; }
    var W = widthOf(el), H = 320, m = { t: 8, r: 10, b: 22, l: 40 };
    var svg = newSvg(el, W, H, '깊이별 게이트 길이 RMSE');
    var all = [].concat.apply([], ser.map(function (s) { return s.rows; })).filter(function (r) { return isNum(r.lg_c); });
    var x = d3.scaleLinear().domain([0, d3.max(all, function (r) { return r.lg_c; })]).nice().range([m.l, W - m.r]);
    var y = d3.scaleLinear().domain(d3.extent(all, function (r) { return r.z; })).nice().range([H - m.b, m.t]);
    GX.gridX(svg.append('g').attr('transform', 'translate(0,' + m.t + ')'), x, H - m.t - m.b, 5);
    GX.axisL(svg.append('g').attr('transform', 'translate(' + m.l + ',0)'), y, 6);
    GX.axisB(svg.append('g').attr('transform', 'translate(0,' + (H - m.b) + ')'), x, Math.max(3, Math.floor(W / 80)));
    ser.forEach(function (s) {
      svg.append('path').attr('d', d3.line().defined(function (r) { return isNum(r.lg_c); }).x(function (r) { return x(r.lg_c); }).y(function (r) { return y(r.z); })(s.rows))
        .style('fill', 'none').style('stroke', col(DEPTH_COL[s.k] || 0)).style('stroke-width', 1.6);
    });
    var t = tip(el), zs = all.map(function (r) { return r.z; });
    svg.append('rect').attr('x', m.l).attr('y', m.t).attr('width', W - m.l - m.r).attr('height', H - m.t - m.b).style('fill', 'transparent')
      .on('pointermove', function (ev) {
        var p = d3.pointer(ev, el), z = y.invert(p[1]), zz = zs.reduce(function (a, b) { return Math.abs(b - z) < Math.abs(a - z) ? b : a; });
        t.show([['z ' + d3.format('.2f')(zz) + ' nm, lg_c RMSE']].concat(ser.map(function (s) {
          var r = s.rows.filter(function (q) { return q.z === zz; })[0]; return [s.label, fsmart(r ? r.lg_c : null)];
        })), p[0], p[1]);
      }).on('pointerleave', t.hide);
  });
  function legend(el, items) {
    el.replaceChildren();
    items.forEach(function (it) {
      var li = document.createElement('li'), sw = document.createElement('span');
      sw.className = 'gx-sw gx-line';
      sw.style.setProperty('--sw', it.c);
      li.appendChild(sw);
      li.appendChild(document.createTextNode(it.label));
      el.appendChild(li);
    });
  }
  chart('depth-legend', ['gaa_depth'], function (el, rows) {
    legend(el, depthSeries(rows).map(function (s) { return { label: s.label, c: col(DEPTH_COL[s.k] || 0) }; }));
  });

  // ---------------------------------------------------------------- ③ noise robustness
  var NOISE_COL = { ml: 0, ml_refined: 5, ml_params: 6 };
  function noiseSeries(rows) {
    var by = {};
    rows.forEach(function (r) { (by[r.method] = by[r.method] || []).push(r); });
    return Object.keys(by).map(function (k) { return { k: k, label: by[k][0].label, rows: by[k].sort(function (a, b) { return a.level - b.level; }) }; });
  }
  chart('noise', ['gaa_noise'], function (el, rows) {
    var ser = noiseSeries(rows);
    if (!ser.length) { el.replaceChildren(); return; }
    var W = widthOf(el), H = 200, m = { t: 10, r: 12, b: 22, l: 36 };
    var svg = newSvg(el, W, H, '노이즈 배율별 L0 통과 수');
    var lv = rows.map(function (r) { return r.level; });
    var x = d3.scalePoint().domain(Array.from(new Set(lv)).sort(d3.ascending)).range([m.l + 10, W - m.r - 10]);
    var y = d3.scaleLinear().domain([0, d3.max(rows, function (r) { return r.n_limited; })]).range([H - m.b, m.t]);
    GX.gridY(svg.append('g').attr('transform', 'translate(' + m.l + ',0)'), y, W - m.l - m.r, 4);
    GX.axisL(svg.append('g').attr('transform', 'translate(' + m.l + ',0)'), y, 4, d3.format('d'));
    svg.append('g').attr('class', 'gx-ax').attr('transform', 'translate(0,' + (H - m.b) + ')').call(d3.axisBottom(x).tickFormat(function (v) { return '×' + v; }).tickSizeOuter(0));
    var t = tip(el);
    ser.forEach(function (s) {
      var c = col(NOISE_COL[s.k] || 0);
      svg.append('path').attr('d', d3.line().x(function (r) { return x(r.level); }).y(function (r) { return y(r.n_pass); })(s.rows)).style('fill', 'none').style('stroke', c).style('stroke-width', 1.6);
      s.rows.forEach(function (r) {
        svg.append('circle').attr('cx', x(r.level)).attr('cy', y(r.n_pass)).attr('r', 4).style('fill', c)
          .on('pointerenter', function (ev) { var p = d3.pointer(ev, el); t.show([[s.label], ['노이즈 ×', String(r.level)], ['L0 통과', r.n_pass + '/' + r.n_limited]], p[0], p[1]); })
          .on('pointerleave', t.hide);
      });
    });
  });
  chart('noise-legend', ['gaa_noise'], function (el, rows) {
    legend(el, noiseSeries(rows).map(function (s) { return { label: s.label, c: col(NOISE_COL[s.k] || 0) }; }));
  });

  // ---------------------------------------------------------------- ③ detection table
  chart('detect-body', ['gaa_detection'], function (tb, rows) {
    var SC = { test: '테스트', subset: '부분', refine: '회귀' };
    var pct = function (v) { return isNum(v) ? d3.format('.1f')(100 * v) : '—'; };
    tableBody(tb, rows, { scope: function (v) { return SC[v] || v; }, foot_accuracy: pct, foot_miss: pct, res_fp: pct, res_fn: pct },
      function (r) { return encodeURIComponent(r.id); });
  });

  // ---------------------------------------------------------------- ④ CRB per metric (ratio, log)
  chart('crb', ['gaa_crb'], function (el, rows) {
    var rs = sortAB(rows);
    if (!rs.length) { el.replaceChildren(); return; }
    var W = widthOf(el), rh = 20, m = { t: 6, r: 10, b: 22 }, H = rs.length * rh + m.t + m.b;
    var svg = newSvg(el, W, H, '지표 CRB 3σ를 L0 한계로 나눈 비');
    var lw = maxLabelW(svg, rs.map(function (r) { return r.metric; })) + 30, vals = [];
    rs.forEach(function (r) { ['crb_noprior', 'crb_prior', 'classic11_total'].forEach(function (k) { if (isNum(r[k])) vals.push(r[k] / r.limit_L0); }); });
    var x = d3.scaleLog().domain([Math.min(0.05, d3.min(vals) * 0.8), Math.max(2, d3.max(vals) * 1.2)]).range([lw, W - m.r]).clamp(true);
    svg.append('g').attr('class', 'gx-grid').attr('transform', 'translate(0,' + m.t + ')').call(d3.axisBottom(x).tickValues(GX.logTicks(x)).tickSize(H - m.t - m.b).tickFormat(''));
    svg.append('line').attr('class', 'gx-ref').attr('x1', x(1)).attr('x2', x(1)).attr('y1', m.t).attr('y2', H - m.b);
    var t = tip(el);
    rs.forEach(function (r, i) {
      var yy = m.t + i * rh + rh / 2, L = r.limit_L0, g = svg.append('g');
      g.append('text').attr('class', 'gx-lab').attr('x', lw - 26).attr('y', yy).attr('dy', '0.35em').attr('text-anchor', 'end').text(r.metric);
      g.append('text').attr('class', 'gx-lab').attr('x', lw - 22).attr('y', yy).attr('dy', '0.35em').text(r.group);
      [['crb_noprior', col(0), -3], ['crb_prior', col(1), 0], ['classic11_total', 'var(--color-bad)', 3]].forEach(function (s) {
        if (isNum(r[s[0]])) g.append('circle').attr('cx', x(r[s[0]] / L)).attr('cy', yy + s[2]).attr('r', 3.6).style('fill', s[1]).style('opacity', 0.9);
      });
      g.append('rect').attr('x', 0).attr('y', yy - rh / 2).attr('width', W).attr('height', rh).style('fill', 'transparent')
        .on('pointermove', function (ev) {
          var p = d3.pointer(ev, el);
          t.show([[r.metric + ' (' + r.group + ', L0 ' + fsmart(L) + ')'], ['prior 없음', fsmart(r.crb_noprior)], ['범위 prior', fsmart(r.crb_prior)],
            ['고전 11 CRB', fsmart(r.crb_classic11)], ['고전 11 편향 RMS', fsmart(r.classic11_bias_rms)], ['고전 11 총 3σ', fsmart(r.classic11_total)]], p[0], p[1]);
        }).on('pointerleave', t.hide);
    });
    svg.append('g').attr('class', 'gx-ax').attr('transform', 'translate(0,' + (H - m.b) + ')')
      .call(d3.axisBottom(x).tickValues(majorTicks(x)).tickFormat(GX.tickFmt).tickSizeOuter(0));
  });

  // ---------------------------------------------------------------- ④ configs: counts + heatmap
  chart('cfg-count', ['gaa_crb_config_counts'], function (el, rows) {
    var rs = rows.slice().sort(function (a, b) { return a.order - b.order; });
    if (!rs.length) { el.replaceChildren(); return; }
    var W = widthOf(el), bh = 9, rh = 28, m = { t: 4, r: 30, b: 22 }, H = rs.length * rh + m.t + m.b;
    var svg = newSvg(el, W, H, '측정 구성별 CRB 한계 이하 지표 수');
    var lw = Math.min(W * 0.5, maxLabelW(svg, rs.map(function (r) { return r.label; })) + 10);
    var x = d3.scaleLinear().domain([0, d3.max(rs, function (r) { return r.n_focus; })]).range([lw, W - m.r]);
    GX.gridX(svg.append('g').attr('transform', 'translate(0,' + m.t + ')'), x, H - m.t - m.b, 6);
    var t = tip(el);
    rs.forEach(function (r, i) {
      var y0 = m.t + i * rh + 4, g = svg.append('g');
      g.append('text').attr('class', 'gx-lab').attr('x', lw - 8).attr('y', y0 + bh).attr('dy', '0.35em').attr('text-anchor', 'end').text(r.label);
      [['n_noprior', 0], ['n_prior', 1]].forEach(function (s, j) {
        var yy = y0 + j * (bh + 2);
        g.append('rect').attr('x', x(0)).attr('y', yy).attr('width', Math.max(0, x(r[s[0]]) - x(0))).attr('height', bh).style('fill', col(s[1]));
        g.append('text').attr('class', 'gx-val').attr('x', x(r[s[0]]) + 4).attr('y', yy + bh / 2).attr('dy', '0.35em').text(String(r[s[0]]));
      });
      g.append('rect').attr('x', 0).attr('y', y0 - 4).attr('width', W).attr('height', rh).style('fill', 'transparent')
        .on('pointermove', function (ev) {
          var p = d3.pointer(ev, el);
          t.show([[r.label], ['prior 없음 (중앙값)', r.n_noprior + '/' + r.n_focus], ['범위 prior (중앙값)', r.n_prior + '/' + r.n_focus],
            ['prior 없음 (구조 최악)', r.n_noprior_worst + '/' + r.n_focus], ['범위 prior (구조 최악)', r.n_prior_worst + '/' + r.n_focus]], p[0], p[1]);
        }).on('pointerleave', t.hide);
    });
    GX.axisB(svg.append('g').attr('transform', 'translate(0,' + (H - m.b) + ')'), x, 6, d3.format('d'));
  });
  chart('cfg-heat', ['gaa_crb_configs'], function (el, rows) {
    if (!rows.length) { el.replaceChildren(); return; }
    var cfgs = [], mets = [];
    rows.slice().sort(function (a, b) { return a.order - b.order; }).forEach(function (r) {
      if (!cfgs.some(function (c) { return c.config === r.config; })) cfgs.push(r);
      if (mets.indexOf(r.metric) < 0) mets.push(r.metric);
    });
    var key = S.cprior === 'prior' ? 'ratio_prior' : 'ratio_noprior';
    var W = widthOf(el), m = { t: 22, r: 2, b: 4 }, ch = 22;
    var svg = newSvg(el, W, mets.length * ch + m.t + m.b, '측정 구성별 지표 CRB 대 한계 비 열지도');
    var lw = maxLabelW(svg, mets) + 8, cw = (W - lw - m.r) / cfgs.length;
    var t = tip(el);
    cfgs.forEach(function (c, j) {
      svg.append('text').attr('class', 'gx-lab').attr('x', lw + (j + 0.5) * cw).attr('y', m.t - 8).attr('text-anchor', 'middle').text(c.short);
    });
    mets.forEach(function (mt, i) {
      var yy = m.t + i * ch;
      svg.append('text').attr('class', 'gx-lab').attr('x', lw - 6).attr('y', yy + ch / 2).attr('dy', '0.35em').attr('text-anchor', 'end').text(mt);
      cfgs.forEach(function (c, j) {
        var r = rows.filter(function (q) { return q.config === c.config && q.metric === mt; })[0];
        if (!r) return;
        var v = r[key], ok = isNum(v) && v <= 1;
        svg.append('rect').attr('x', lw + j * cw + 1).attr('y', yy + 1).attr('width', Math.max(1, cw - 2)).attr('height', ch - 2)
          .style('fill', ok ? 'var(--color-ok)' : 'var(--color-bad)').style('opacity', ok ? 0.28 : Math.min(0.5, 0.12 + 0.08 * Math.log2(Math.max(1, v))))
          .on('pointerenter', function (ev) {
            var p = d3.pointer(ev, el), pr = S.cprior === 'prior';
            t.show([[mt + ' · ' + c.label], ['CRB 3σ 중앙값', fsmart(pr ? r.prior_median : r.noprior_median)], ['구조 최악', fsmart(pr ? r.prior_max : r.noprior_max)],
              ['L1 한계', fsmart(r.limit_L1)], ['비', fsmart(v)]], p[0], p[1]);
          }).on('pointerleave', t.hide);
        if (cw >= 24) svg.append('text').attr('class', 'gx-val').attr('x', lw + (j + 0.5) * cw).attr('y', yy + ch / 2).attr('dy', '0.35em').attr('text-anchor', 'middle')
          .style('pointer-events', 'none').text(isNum(v) ? (v >= 10 ? d3.format('.0f')(v) : d3.format('.1f')(v)) : '—');
      });
    });
  });

  // ---------------------------------------------------------------- ⑤ verification
  dash.draw('r2-pick', function (el) {
    var g = GX.ds('gaa_verification_summary'), host = el.parentNode;
    if (!host) return;
    if (g.status === 'loading' && !g.rows.length) { el.classList.add('dash-skeleton'); return; }
    el.classList.remove('dash-skeleton');
    var r2 = GX.findRow(g.rows, 'set=r2'), has = !!(r2 && r2.present);
    host.querySelectorAll('[data-variant]').forEach(function (s) { s.hidden = s.getAttribute('data-variant') !== (has ? 'r2:yes' : 'r2:no'); });
  });
  chart('ver-body', ['gaa_verification'], function (tb, rows) {
    var rs = S.vset === 'all' ? rows : rows.filter(function (r) { return r.status !== 'PASS'; });
    var ST = { PASS: 'gx-ok', FAIL: 'gx-bad', WARN: 'gx-warn' };
    tableBody(tb, rs, {
      round: function (v) { return String(v); },
      status: function (v, r, td) { td.classList.add(ST[v] || 'gx-muted'); return v; },
      name: function (v, r, td) {
        td.classList.add('gx-txt');
        return v + (r.note ? ' — ' + r.note : '');
      },
      handling: function (v, r, td) {
        td.classList.add('gx-txt');
        if (!v) return '—';
        if (/WARN|FAIL|대기|없음/.test(v)) td.classList.add('gx-warn');
        return v + (r.handling_ref ? ' (' + r.handling_ref + ')' : '') + (r.handling_note ? ': ' + r.handling_note : '');
      }
    }, function (r) { return encodeURIComponent(r.key); });
  });

  // ---------------------------------------------------------------- ⑥ training log (secondary, labelled)
  chart('train-body', ['gaa_train_stages'], function (tb, rows) {
    tableBody(tb, rows, { epochs_run: function (v) { return fmtv(v, '0'); }, best_epoch: function (v) { return fmtv(v, '0'); },
      best_score: function (v) { return fsmart(v); }, minutes: function (v) { return fmtv(v, '1'); } }, function (r) { return encodeURIComponent(r.stage); });
  });
})();
