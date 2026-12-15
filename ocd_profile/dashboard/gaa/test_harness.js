#!/usr/bin/env node
/*
 * Headless check for dashboard/gaa (index.html + app.js + app2.js + style.css, datasets = JSON arrays of rows).
 *
 *   node dashboard/gaa/test_harness.js --deps <node_modules with d3@7 and linkedom> [--widths 1100,400]
 *
 * Stage 1 (no deps): meta lines, no <html>/<head>/<body>, no on…= attributes, scripts/styles only same-folder files,
 *   each file <= 60 KB, JS compiles, no innerHTML/fetch/import, CSS selectors scoped to .gx, manifest <-> dataset files,
 *   datasets are arrays of row objects without NaN.
 * Stage 2 (d3 + linkedom): drawings stored empty; every mark names a dataset, a real column and exactly one row
 *   (data-where) and every marked table has real columns and a unique key; runs both scripts against a stub `dash`
 *   at each width for status ok/loading/error, clicks every case chip and segmented button, fires pointer events,
 *   and reports exceptions, NaN/undefined in output, SVGs wider than their box, marks whose data-where stops matching,
 *   and one-writer violations (static HTML changed outside drawings).
 */
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const HERE = __dirname;
const args = process.argv.slice(2);
const arg = (n, d) => { const i = args.indexOf('--' + n); return i >= 0 ? args[i + 1] : d; };
const DEPS = arg('deps', process.env.GX_HARNESS_DEPS || '');
const WIDTHS = arg('widths', '1100,400').split(',').map(Number);
const DSDIR = path.join(HERE, 'datasets');
const errors = [], warnings = [], info = [];
const err = (m) => errors.push(m), warn = (m) => warnings.push(m);

// ------------------------------------------------------------------ stage 1
const html = fs.readFileSync(path.join(HERE, 'index.html'), 'utf8');
const lines = html.split('\n');
if (lines[0].trim() !== '<meta name="dash-one-writer">') err('line 1 must be <meta name="dash-one-writer">');
if (!/^<meta name="dash-form" content="(freeform|dashboard)">$/.test((lines[1] || '').trim())) err('line 2 must be the dash-form meta');
if (/<\/?(html|head|body)[\s>]/i.test(html)) err('fragment must not contain <html>, <head> or <body>');
const files = ['index.html'];
const scriptFiles = [];
const reScript = /<script([^>]*)>([\s\S]*?)<\/script>/gi;
let mm;
const inline = [];
while ((mm = reScript.exec(html))) {
  const src = /\bsrc\s*=\s*"([^"]+)"/.exec(mm[1]);
  if (src) {
    if (!/^[\w.-]+\.js$/.test(src[1])) err(`script src must be a same-folder file name: ${src[1]}`);
    else { scriptFiles.push(src[1]); files.push(src[1]); }
  } else if (mm[2].trim()) inline.push(mm[2]);
}
const cssFiles = [];
(html.match(/<link[^>]+>/gi) || []).forEach((l) => {
  const h = /href\s*=\s*"([^"]+)"/.exec(l);
  if (h) { if (!/^[\w.-]+\.css$/.test(h[1])) err(`stylesheet must be a same-folder file: ${h[1]}`); else { cssFiles.push(h[1]); files.push(h[1]); } }
});
files.forEach((f) => {
  const p = path.join(HERE, f);
  if (!fs.existsSync(p)) { err(`missing file ${f}`); return; }
  const n = fs.statSync(p).size;
  info.push(`${f}: ${(n / 1024).toFixed(1)} KB`);
  if (n > 60 * 1024) err(`${f} is ${n} bytes (> 60 KB)`);
});
const markup = html.replace(reScript, '');
const onAttr = markup.match(/<[^>]+\son[a-z]+\s*=/gi);
if (onAttr) err('inline on…= attributes: ' + onAttr.slice(0, 3).join(' | '));
const codes = scriptFiles.map((f) => ({ f, code: fs.existsSync(path.join(HERE, f)) ? fs.readFileSync(path.join(HERE, f), 'utf8') : '' }))
  .concat(inline.map((c, i) => ({ f: `inline#${i + 1}`, code: c })));
codes.forEach(({ f, code }) => {
  if (/\bfetch\s*\(|XMLHttpRequest|\bimport\s*\(|^\s*import\s/m.test(code)) err(`${f}: fetch/XHR/import not allowed`);
  if (/\.innerHTML\s*=/.test(code)) err(`${f}: innerHTML assignment (use textContent)`);
  if (/https?:\/\//.test(code)) err(`${f}: external URL in script`);
  try { new vm.Script(code, { filename: f }); } catch (e) { err(`${f} does not compile: ${e.message}`); }
});
cssFiles.forEach((f) => {
  const text = fs.readFileSync(path.join(HERE, f), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
  const re = /([^{}]+)\{/g;
  let m;
  while ((m = re.exec(text))) {
    const sel = m[1].trim();
    if (!sel || sel.startsWith('@') || /^(from|to|\d+%)$/.test(sel)) continue;
    sel.split(',').forEach((s) => {
      s = s.trim();
      if (!/\.gx/.test(s)) err(`${f}: selector not scoped to .gx: "${s}"`);
      if (/(^|\s)(html|body|#dash-root)\b/.test(s)) err(`${f}: selector touches page globals: "${s}"`);
    });
  }
  if (/https?:\/\//.test(text)) err(`${f}: external URL`);
});
// datasets + manifest
const DS = {};
for (const f of fs.existsSync(DSDIR) ? fs.readdirSync(DSDIR) : []) {
  if (!f.endsWith('.json')) continue;
  const txt = fs.readFileSync(path.join(DSDIR, f), 'utf8');
  let j = [];
  try { j = JSON.parse(txt); } catch (e) { err(`dataset ${f}: not strict JSON (NaN/Infinity?): ${e.message}`); }
  if (!Array.isArray(j) || j.some((r) => !r || typeof r !== 'object' || Array.isArray(r))) err(`dataset ${f}: must be an array of row objects`);
  if (txt.length > 1e6) err(`dataset ${f}: > 1 MB`);
  DS[f.replace(/\.json$/, '')] = Array.isArray(j) ? j : [];
}
const man = JSON.parse(fs.readFileSync(path.join(HERE, 'datasets_manifest.json'), 'utf8'));
man.forEach((m) => {
  ['id', 'title', 'description', 'file'].forEach((k) => { if (typeof m[k] !== 'string' || !m[k]) err(`manifest ${m.id}: missing ${k}`); });
  if (!DS[m.id] || m.file !== `datasets/${m.id}.json`) err(`manifest ${m.id}: no matching dataset file`);
});
Object.keys(DS).forEach((id) => { if (!man.some((m) => m.id === id)) err(`dataset ${id} missing from manifest`); });
info.push(`datasets: ${Object.keys(DS).length}, manifest: ${man.length}`);

// ------------------------------------------------------------------ stage 2
function req(name) {
  for (const t of [DEPS && path.join(path.resolve(DEPS), name), name].filter(Boolean)) { try { return require(t); } catch (e) { /* next */ } }
  return null;
}
const linkedom = req('linkedom');
const d3path = DEPS ? path.join(path.resolve(DEPS), 'd3', 'dist', 'd3.js') : null;
function finish() {
  info.forEach((m) => console.log('  ' + m));
  if (warnings.length) { console.log(`\nWARNINGS (${warnings.length})`); [...new Set(warnings)].slice(0, 40).forEach((w) => console.log('  - ' + w)); }
  if (errors.length) { console.log(`\nERRORS (${errors.length})`); [...new Set(errors)].slice(0, 80).forEach((e) => console.log('  - ' + e)); }
  console.log(errors.length ? '\nFAIL' : '\nOK');
  process.exit(errors.length ? 1 : 0);
}
if (!linkedom || !d3path || !fs.existsSync(d3path)) { warn('stage 2 skipped: pass --deps <node_modules with d3 and linkedom>'); finish(); }
const d3src = fs.readFileSync(d3path, 'utf8');
const ALLOWED = /^(class|style|hidden|open|disabled|checked|selected|value|tabindex|aria-.*)$/;

function matchWhere(rows, where) {
  const cond = where.split('&').filter(Boolean).map((p) => { const i = p.indexOf('='); return [decodeURIComponent(p.slice(0, i)), decodeURIComponent(p.slice(i + 1))]; });
  return rows.filter((r) => cond.every(([k, v]) => String(r[k]) === v)).length;
}
function checkMarks(doc, label) {
  doc.querySelectorAll('[data-source][data-field]').forEach((el) => {
    const id = el.getAttribute('data-source'), f = el.getAttribute('data-field'), rows = DS[id];
    if (!rows) { err(`${label}: mark names unknown dataset "${id}"`); return; }
    if (!rows.some((r) => Object.prototype.hasOwnProperty.call(r, f))) err(`${label}: mark ${id}.${f}: no such column`);
    const w = el.getAttribute('data-where');
    if (w != null) { const n = matchWhere(rows, w); if (n !== 1) err(`${label}: mark ${id}.${f} where "${w}" matches ${n} rows`); }
    else if (el.getAttribute('data-row') == null) err(`${label}: mark ${id}.${f} has neither data-where nor data-row`);
  });
  doc.querySelectorAll('table[data-source]').forEach((t) => {
    const id = t.getAttribute('data-source'), key = t.getAttribute('data-row-key'), rows = DS[id];
    if (!rows) { err(`table names unknown dataset "${id}"`); return; }
    if (!key) err(`table ${id}: missing data-row-key`);
    const ks = (key || '').split(',');
    const seen = new Set(rows.map((r) => ks.map((k) => String(r[k])).join('\u0001')));
    if (seen.size !== rows.length) err(`table ${id}: key "${key}" not unique`);
    t.querySelectorAll('thead th').forEach((th) => {
      const f = th.getAttribute('data-field');
      if (!f) err(`table ${id}: <th> without data-field`); else if (!rows.some((r) => f in r)) err(`table ${id}: th "${f}" not a column`);
    });
    // drawn rows: key cell text or data-key must identify exactly one row
    t.querySelectorAll('tbody tr').forEach((tr) => {
      let vals;
      if (tr.getAttribute('data-key')) vals = tr.getAttribute('data-key').split(',').map(decodeURIComponent);
      else vals = [(tr.children[0] && tr.children[0].textContent) || ''];
      if (vals.length !== ks.length) { err(`table ${id}: row key arity mismatch`); return; }
      const n = rows.filter((r) => ks.every((k, i) => String(r[k]) === vals[i])).length;
      if (n !== 1) err(`${label}: table ${id} drawn row "${vals.join(',')}" matches ${n} rows`);
    });
  });
}

function setup(width, statusOf) {
  const page = `<!doctype html><html><head></head><body><div id="dash-root">${markup}</div></body></html>`;
  const { window, document } = linkedom.parseHTML(page);
  const g = globalThis;
  g.window = window; g.document = document;
  g.location = window.location = { hash: '', href: 'https://example.invalid/' };
  g.getComputedStyle = window.getComputedStyle = () => ({ color: 'rgb(120, 130, 140)', getPropertyValue: () => '' });
  g.matchMedia = window.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  const base = window.Element ? window.Element.prototype : Object.getPrototypeOf(Object.getPrototypeOf(document.createElement('div')));
  const widthFor = (el) => {
    let w = width - 32 - 48; // gutter + card padding
    if (el.closest && el.closest('.gx-grid-2') && width >= 900) w = (w - 16) / 2 - 24;
    if (el.closest && el.closest('.gx-xs-grid')) { const cols = Math.max(1, Math.min(4, Math.floor((w + 8) / 148))); w = (w - 8 * (cols - 1)) / cols; }
    return Math.max(0, Math.floor(w));
  };
  Object.defineProperty(base, 'clientWidth', { configurable: true, get() { return widthFor(this); } });
  Object.defineProperty(base, 'offsetWidth', { configurable: true, get() { return 140; } });
  base.getBoundingClientRect = function () { return { top: 0, left: 0, right: widthFor(this), bottom: 0, width: widthFor(this), height: 0, x: 0, y: 0 }; };
  base.getComputedTextLength = function () { return (this.textContent || '').length * 6.4; };
  delete g.d3;
  vm.runInThisContext(d3src, { filename: 'd3.js' });
  window.d3 = g.d3;
  const registry = new Map(), failures = [];
  let params = {}, current = '';
  const dash = {
    colors: ['var(--c0)', 'var(--c1)', 'var(--c2)', 'var(--c3)', 'var(--c4)', 'var(--c5)', 'var(--c6)', 'var(--c7)'],
    data(id) { const st = statusOf(id); if (!DS[id]) return { status: 'error', data: [] }; return st === 'ok' ? { status: 'ok', data: DS[id] } : { status: st, data: [] }; },
    draw(name, fn) { if (fn === undefined) { run(name); return; } registry.set(name, fn); },
    params() { return Object.assign({}, params); }, setParams(p) { params = Object.assign({}, params, p); },
    onData() {}, setLink() {}, calc() { return { status: 'ok', data: [] }; },
  };
  g.dash = window.dash = dash;
  const inHidden = (el) => { for (let n = el; n && n.getAttribute; n = n.parentElement) if (n.hasAttribute('hidden')) return true; return false; };
  const nested = (el) => { for (let n = el.parentElement; n && n.getAttribute; n = n.parentElement) if (n.hasAttribute('data-draw')) return true; return false; };
  function run(name) {
    const fn = registry.get(name);
    if (!fn) { failures.push(`${current}: rerun of unregistered drawing "${name}"`); return; }
    document.querySelectorAll(`[data-draw="${name}"]`).forEach((el) => {
      if (inHidden(el) || nested(el)) return;
      try { fn(el); } catch (e) { failures.push(`${current}: drawing "${name}" threw: ${String(e && e.stack || e).split('\n').slice(0, 3).join(' | ')}`); }
    });
  }
  return { window, document, registry, failures, runAll: () => { for (const n of registry.keys()) run(n); }, setCurrent: (s) => { current = s; } };
}
function snapshot(root) {
  const c = root.cloneNode(true);
  c.querySelectorAll('[data-draw]').forEach((el) => { while (el.firstChild) el.removeChild(el.firstChild); el.removeAttribute('data-where'); });
  const walk = (el) => { if (el.attributes) [...el.attributes].map((a) => a.name).forEach((n) => { if (ALLOWED.test(n)) el.removeAttribute(n); }); [...(el.children || [])].forEach(walk); };
  walk(c);
  return c.outerHTML;
}
function scan(doc, label) {
  const root = doc.getElementById('dash-root');
  const bad = [];
  root.querySelectorAll('svg *').forEach((n) => { for (const a of n.attributes || []) if (/NaN|undefined|Infinity/.test(a.value)) bad.push(`<${n.tagName.toLowerCase()} ${a.name}="${a.value.slice(0, 50)}">`); });
  if (bad.length) err(`${label}: NaN/undefined in SVG (${bad.length}), e.g. ${bad.slice(0, 2).join(' ')}`);
  const sc2 = root.cloneNode(true);
  sc2.querySelectorAll('table[data-source="gaa_verification"]').forEach((t) => t.remove()); // check names contain the word NaN
  const txt = sc2.textContent || '';
  const m = /\bNaN\b|undefined|\[object Object\]/.exec(txt);
  if (m) err(`${label}: bad text "…${txt.slice(Math.max(0, m.index - 40), m.index + 20).replace(/\s+/g, ' ')}…"`);
  root.querySelectorAll('[data-draw]').forEach((el) => {
    const svg = el.querySelector(':scope > svg');
    if (svg && +svg.getAttribute('width') > el.clientWidth + 0.5 && el.clientWidth > 40) err(`${label}: ${el.getAttribute('data-draw')} svg ${svg.getAttribute('width')} > box ${el.clientWidth}`);
  });
  checkMarks(doc, label);
}
const fire = (w, el, type, props) => { const ev = new w.Event(type, { bubbles: true }); Object.assign(ev, props || {}); el.dispatchEvent(ev); };

let first = true;
for (const W of WIDTHS) {
  for (const sc of ['ok', 'loading', 'error']) {
    const env = setup(W, () => sc), label = `w=${W} ${sc}`;
    env.setCurrent(label);
    const doc = env.document, root = doc.getElementById('dash-root');
    if (first) {
      doc.querySelectorAll('[data-draw]').forEach((el) => {
        const t = (el.textContent || '').trim();
        if (el.children.length || (t && t !== '—')) err(`data-draw="${el.getAttribute('data-draw')}" must be stored empty or with a lone "—"`);
      });
      checkMarks(doc, 'static');
      first = false;
    }
    const before = snapshot(root);
    codes.forEach(({ f, code }) => { try { vm.runInThisContext(code, { filename: f }); } catch (e) { err(`${label}: ${f} threw at load: ${e.stack.split('\n').slice(0, 2).join(' | ')}`); } });
    if (snapshot(root) !== before) err(`${label}: scripts changed static HTML outside drawings`);
    env.runAll();
    if (sc === 'ok') {
      scan(doc, label);
      if (W === WIDTHS[0]) {
        const svgs = {};
        doc.querySelectorAll('[data-draw]').forEach((el) => { if (el.querySelector('svg')) svgs[el.getAttribute('data-draw')] = (svgs[el.getAttribute('data-draw')] || 0) + 1; });
        info.push(`drawings registered: ${env.registry.size}; charts: ` + Object.entries(svgs).map(([k, v]) => `${k}×${v}`).join(', '));
        const rowsDrawn = [...doc.querySelectorAll('tbody[data-draw]')].map((tb) => `${tb.getAttribute('data-draw')}:${tb.children.length}`);
        info.push('table rows: ' + rowsDrawn.join(', '));
      }
      const nChips = doc.querySelectorAll('[data-draw="case-chips"] button').length;
      if (!nChips) err(`${label}: no case chips`);
      for (let i = 0; i < nChips; i++) {
        env.setCurrent(`${label} chip#${i}`);
        const b = doc.querySelectorAll('[data-draw="case-chips"] button')[i];
        if (b) fire(env.window, b, 'click');
        scan(doc, `${label} chip#${i}`);
      }
      doc.querySelectorAll('[data-group] button[data-value]').forEach((b) => {
        env.setCurrent(`${label} ${b.parentNode.getAttribute('data-group')}=${b.getAttribute('data-value')}`);
        fire(env.window, b, 'click');
        scan(doc, `${label} ${b.getAttribute('data-value')}`);
      });
      env.setCurrent(`${label} pointer`);
      doc.querySelectorAll('[data-draw] svg').forEach((svg) => {
        try {
          svg.querySelectorAll('rect, circle').forEach((n, i) => {
            if (i % 7) return;
            fire(env.window, n, 'pointermove', { clientX: 60, clientY: 40 });
            fire(env.window, n, 'pointerenter', { clientX: 60, clientY: 40 });
            fire(env.window, n, 'pointerleave');
          });
        } catch (e) { err(`${label}: pointer handler threw: ${String(e.stack || e).split('\n').slice(0, 2).join(' | ')}`); }
      });
      if (doc.querySelectorAll('.gx-tip b').length === 0) warn(`${label}: no tooltip content after pointer events`);
      if (snapshot(root) !== before) err(`${label}: static HTML changed after interactions (one-writer)`);
      const shownFail = [...doc.querySelectorAll('.gx-fail')].filter((p) => !p.hasAttribute('hidden')).length;
      if (shownFail) err(`${label}: ${shownFail} failure notes visible with all data ok`);
    } else if (sc === 'loading') {
      info.push(`w=${W} loading: ${doc.querySelectorAll('.dash-skeleton').length} skeleton elements`);
    } else {
      const fails = [...doc.querySelectorAll('.gx-fail')];
      const shown = fails.filter((p) => !p.hasAttribute('hidden')).length;
      info.push(`w=${W} error: ${shown}/${fails.length} failure notes shown`);
      if (shown < fails.length) warn(`w=${W} error: ${fails.length - shown} failure notes not shown`);
    }
    env.failures.forEach((f) => err(f));
  }
}
finish();
