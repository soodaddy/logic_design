#!/usr/bin/env node
/*
 * Test harness for dashboard/index.html (claude.ai "Data" artifact fragment).
 *
 *   node dashboard/test_harness.js [--datasets DIR] [--html FILE] [--deps NODE_MODULES_DIR] [--widths 1100,400]
 *
 * Stage 1 (always, no dependencies)
 *   - fragment rules: first lines are the one-writer / dash-form metas; no <html>/<head>/<body>; no on…= attributes;
 *     no <script src>, ES modules, fetch/XMLHttpRequest/import(); CSS selectors are scoped to .vx classes
 *   - every inline <script> compiles (same check as `node --check`)
 * Stage 2 (needs `d3` and `linkedom` resolvable from --deps, $VX_HARNESS_DEPS, or normal require paths)
 *   - every data-draw element is stored empty or with a lone "—"
 *   - every mark (data-source + data-field [+ data-where | data-row]) names a dataset, a real column and exactly one row;
 *     every marked table names real columns and a unique data-row-key
 *   - runs the page script against a mock `dash` (datasets from --datasets) and runs every drawing at each width,
 *     for status ok / loading / error, then clicks every case chip, segmented button, checkbox and fires pointer
 *     events on every chart; reports exceptions, NaN/undefined in the output and SVGs wider than their box
 *   - one-writer check: outside drawings, scripts may only change class/style/hidden/open/disabled/checked/
 *     selected/value/tabindex/aria-*; the static HTML is compared before and after
 *
 * Install the optional deps once into any folder (not into the project):
 *   mkdir -p /tmp/vxdeps && cd /tmp/vxdeps && npm init -y && npm i d3@7.9.0 linkedom@0.18.5
 *   node dashboard/test_harness.js --deps /tmp/vxdeps/node_modules
 * Exit code: 0 = no errors, 1 = errors found.
 */
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const HERE = __dirname;
const args = process.argv.slice(2);
function arg(name, def) { const i = args.indexOf('--' + name); return i >= 0 ? args[i + 1] : def; }
const HTML = path.resolve(arg('html', path.join(HERE, 'index.html')));
const DATASETS = path.resolve(arg('datasets', path.join(HERE, 'datasets')));
const DEPS = arg('deps', process.env.VX_HARNESS_DEPS || '');
const WIDTHS = arg('widths', '1100,400').split(',').map(Number);

const errors = [];
const warnings = [];
const info = [];
function err(m) { errors.push(m); }
function warn(m) { warnings.push(m); }

// ------------------------------------------------------------------------------------------- stage 1
const html = fs.readFileSync(HTML, 'utf8');
const lines = html.split('\n');
if (lines[0].trim() !== '<meta name="dash-one-writer">') err('line 1 must be <meta name="dash-one-writer">');
if (!/^<meta name="dash-form" content="(freeform|dashboard)">$/.test((lines[1] || '').trim())) err('line 2 must be the dash-form meta');
if (/<\/?(html|head|body)[\s>]/i.test(html)) err('fragment must not contain <html>, <head> or <body>');
const scripts = [];
const reScript = /<script([^>]*)>([\s\S]*?)<\/script>/gi;
let mm;
while ((mm = reScript.exec(html))) {
  if (/\bsrc\s*=/.test(mm[1])) err('external <script src> is not allowed');
  if (/type\s*=\s*["']module/.test(mm[1])) err('ES module scripts are not allowed');
  scripts.push(mm[2]);
}
const markup = html.replace(reScript, '').replace(/<style[\s\S]*?<\/style>/gi, '');
const onAttr = markup.match(/<[^>]+\son[a-z]+\s*=/gi);
if (onAttr) err('inline on…= attributes found: ' + onAttr.slice(0, 3).join(' | '));
scripts.forEach((code, i) => {
  if (/\bfetch\s*\(|XMLHttpRequest|\bimport\s*\(|^\s*import\s/m.test(code)) err(`script ${i + 1}: fetch/XHR/import is not allowed`);
  try { new vm.Script(code, { filename: `index.html#script${i + 1}` }); } catch (e) { err(`script ${i + 1} does not compile: ${e.message}`); }
});
// CSS scoping: every selector must involve a .vx class (no bare tags/body/html)
const css = (html.match(/<style>([\s\S]*?)<\/style>/i) || [, ''])[1];
(function checkCss(text) {
  const noComments = text.replace(/\/\*[\s\S]*?\*\//g, '');
  const re = /([^{}]+)\{/g;
  let m;
  while ((m = re.exec(noComments))) {
    const sel = m[1].trim();
    if (!sel || sel.startsWith('@')) continue;
    if (/^(from|to|\d+%)$/.test(sel)) continue;
    sel.split(',').forEach((s) => {
      s = s.trim();
      if (!/\.vx/.test(s)) err(`CSS selector not scoped to a .vx class: "${s}"`);
      if (/(^|\s)(html|body|#dash-root)\b/.test(s)) err(`CSS selector touches page globals: "${s}"`);
    });
  }
})(css);
info.push(`stage 1: ${scripts.length} script(s) compiled, ${lines.length} lines`);

// ------------------------------------------------------------------------------------------- stage 2
function tryRequire(name) {
  const tries = [];
  if (DEPS) tries.push(path.join(path.resolve(DEPS), name));
  tries.push(name);
  for (const t of tries) { try { return { mod: require(t), where: require.resolve(t) }; } catch (e) { /* next */ } }
  return null;
}
const linkedom = tryRequire('linkedom');
const d3pkg = (() => {
  const base = DEPS ? path.join(path.resolve(DEPS), 'd3', 'dist', 'd3.js') : null;
  if (base && fs.existsSync(base)) return base;
  try { return path.join(path.dirname(require.resolve('d3/package.json')), 'dist', 'd3.js'); } catch (e) { return null; }
})();

function finish() {
  info.forEach((m) => console.log('  ' + m));
  if (warnings.length) { console.log(`\nWARNINGS (${warnings.length})`); [...new Set(warnings)].slice(0, 60).forEach((w) => console.log('  - ' + w)); }
  if (errors.length) { console.log(`\nERRORS (${errors.length})`); [...new Set(errors)].slice(0, 80).forEach((e) => console.log('  - ' + e)); }
  console.log(errors.length ? '\nFAIL' : '\nOK');
  process.exit(errors.length ? 1 : 0);
}

if (!linkedom || !d3pkg) {
  warn('stage 2 skipped: d3 and/or linkedom not found (pass --deps <node_modules> or set VX_HARNESS_DEPS)');
  finish();
}

// datasets
const DS = {};
if (fs.existsSync(DATASETS)) {
  for (const f of fs.readdirSync(DATASETS)) {
    if (!f.endsWith('.json')) continue;
    const j = JSON.parse(fs.readFileSync(path.join(DATASETS, f), 'utf8'));
    if (!Array.isArray(j.rows) || !Array.isArray(j.meta)) err(`dataset ${f}: must be {rows: [...], meta: [...]}`);
    (j.meta || []).forEach((m) => { if (typeof m.label !== 'string' || typeof m.value !== 'string') err(`dataset ${f}: meta entries need string label and value`); });
    DS[f.replace(/\.json$/, '')] = j;
  }
} else err(`datasets folder not found: ${DATASETS}`);
info.push(`datasets: ${Object.keys(DS).length} from ${DATASETS}`);

const { parseHTML } = linkedom.mod;
const d3src = fs.readFileSync(d3pkg, 'utf8');
const ALLOWED_ATTR = /^(class|style|hidden|open|disabled|checked|selected|value|tabindex|aria-.*)$/;

function setup(width, statusOf) {
  const page = `<!doctype html><html><head></head><body><div id="dash-root">${html.replace(reScript, '')}</div></body></html>`;
  const { window, document } = parseHTML(page);
  const g = globalThis;
  g.window = window; g.document = document;
  g.location = { hash: '', href: 'https://example.invalid/' };
  window.location = g.location;
  g.getComputedStyle = window.getComputedStyle = (el) => ({ color: 'rgb(120, 130, 140)', getPropertyValue: () => '' });
  g.IntersectionObserver = window.IntersectionObserver = class { constructor(cb) { this.cb = cb; } observe() {} unobserve() {} disconnect() {} };
  g.matchMedia = window.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  // layout shims: widths follow the page layout roughly
  const proto = Object.getPrototypeOf(document.createElement('div'));
  const elProto = Object.getPrototypeOf(proto);
  const base = window.Element ? window.Element.prototype : elProto;
  const widthFor = (el) => {
    let w = width - 32;
    if (el.closest && el.closest('.vx-grid-2') && width >= 900) w = w / 2 - 40;
    if (el.closest && el.closest('.vx-xs-grid')) {
      const prof = el.closest('.vx-xs-prof');
      w = width >= 860 ? (prof ? (w - 80) * 1.8 / 5.8 : (w - 80) / 5.8) : (prof ? w - 40 : (w - 60) / 2);
    }
    if (el.closest && el.closest('.vx-mini-grid')) w = width >= 700 ? (w - 60) / 3 : (width >= 420 ? (w - 20) / 2 : w - 30);
    return Math.max(0, Math.floor(w));
  };
  Object.defineProperty(base, 'clientWidth', { configurable: true, get() { return widthFor(this); } });
  Object.defineProperty(base, 'offsetWidth', { configurable: true, get() { return 140; } });
  Object.defineProperty(base, 'clientLeft', { configurable: true, get() { return 0; } });
  Object.defineProperty(base, 'clientTop', { configurable: true, get() { return 0; } });
  base.getBoundingClientRect = function () { return { top: 0, left: 0, right: widthFor(this), bottom: 0, width: widthFor(this), height: 0, x: 0, y: 0 }; };
  base.getComputedTextLength = function () { return (this.textContent || '').length * 6.4; };
  base.scrollIntoView = function () {};
  if (!base.replaceChildren) base.replaceChildren = function (...n) { while (this.firstChild) this.removeChild(this.firstChild); n.forEach((c) => this.appendChild(c)); };
  // d3 (UMD) into this realm
  delete g.d3;
  vm.runInThisContext(d3src, { filename: 'd3.js' });
  window.d3 = g.d3;

  const registry = new Map();
  let params = {};
  const dash = {
    colors: ['var(--c0)', 'var(--c1)', 'var(--c2)', 'var(--c3)', 'var(--c4)', 'var(--c5)', 'var(--c6)', 'var(--c7)'],
    data(id) {
      const st = statusOf(id);
      if (!DS[id]) return { status: st === 'ok' ? 'error' : st, data: [] };
      if (st === 'ok') return { status: 'ok', data: DS[id].rows };
      return { status: st, data: [] };
    },
    draw(name, fn) {
      if (fn === undefined) { runDrawing(name); return; }
      registry.set(name, fn);
    },
    params() { return Object.assign({}, params); },
    setParams(p) { params = Object.assign({}, params, p); },
    resetParams() { params = {}; },
    onData() {},
    setLink() {},
    calc() { return { status: 'ok', data: [] }; },
  };
  g.dash = window.dash = dash;
  const mounted = new Map();
  function inHidden(el) { for (let n = el; n && n.getAttribute; n = n.parentElement) if (n.hasAttribute('hidden')) return true; return false; }
  function nestedInDrawing(el) { for (let n = el.parentElement; n && n.getAttribute; n = n.parentElement) if (n.hasAttribute('data-draw')) return true; return false; }
  const failures = [];
  let current = '';
  function runDrawing(name) {
    const fn = registry.get(name);
    if (!fn) { failures.push(`${current}: dash.draw("${name}") rerun of an unregistered drawing`); return; }
    const els = document.querySelectorAll(`[data-draw="${name}"]`);
    els.forEach((el) => {
      if (inHidden(el) || nestedInDrawing(el)) return;
      try {
        if (typeof fn === 'function') fn(el);
        else {
          let made = mounted.get(el);
          if (!mounted.has(el)) { made = fn.mount ? fn.mount(el) : undefined; mounted.set(el, made); }
          if (fn.update) fn.update(el, made);
        }
      } catch (e) {
        failures.push(`${current}: drawing "${name}" threw: ${(e && e.stack || String(e)).split('\n').slice(0, 3).join(' | ')}`);
      }
    });
  }
  function runAll() { for (const name of registry.keys()) runDrawing(name); }
  return { window, document, dash, registry, runAll, runDrawing, failures, setCurrent: (s) => { current = s; } };
}

function snapshotStatic(root) {
  // static structure with runtime-allowed attributes stripped and drawing contents removed
  const clone = root.cloneNode(true);
  clone.querySelectorAll('[data-draw]').forEach((el) => { while (el.firstChild) el.removeChild(el.firstChild); });
  const walk = (el) => {
    if (el.attributes) [...el.attributes].map((a) => a.name).forEach((n) => { if (ALLOWED_ATTR.test(n)) el.removeAttribute(n); });
    [...(el.children || [])].forEach(walk);
  };
  walk(clone);
  return clone.outerHTML;
}

function checkMarks(document) {
  // initial drawing contents
  document.querySelectorAll('[data-draw]').forEach((el) => {
    const t = (el.textContent || '').trim();
    if (el.children.length || (t && t !== '—')) err(`data-draw="${el.getAttribute('data-draw')}" must be stored empty or with a lone "—"`);
  });
  // single-value marks
  document.querySelectorAll('[data-source][data-field]').forEach((el) => {
    const id = el.getAttribute('data-source'), field = el.getAttribute('data-field');
    const d = DS[id];
    if (!d) { err(`mark names unknown dataset "${id}"`); return; }
    if (!d.rows.length) { warn(`dataset "${id}" has no rows (mark ${field})`); return; }
    if (!d.rows.some((r) => Object.prototype.hasOwnProperty.call(r, field))) err(`mark ${id}.${field}: no such column`);
    const where = el.getAttribute('data-where');
    if (where != null) {
      const cond = where.split('&').filter(Boolean).map((p) => { const i = p.indexOf('='); return [decodeURIComponent(p.slice(0, i)), decodeURIComponent(p.slice(i + 1))]; });
      const n = d.rows.filter((r) => cond.every(([k, v]) => String(r[k]) === v)).length;
      if (n !== 1) err(`mark ${id}.${field} where "${where}" matches ${n} rows (need exactly 1)`);
    } else if (el.getAttribute('data-row') == null) err(`mark ${id}.${field} has neither data-where nor data-row`);
  });
  // tables
  document.querySelectorAll('table[data-source]').forEach((t) => {
    const id = t.getAttribute('data-source'), key = t.getAttribute('data-row-key');
    const d = DS[id];
    if (!d) { err(`table names unknown dataset "${id}"`); return; }
    if (!key) err(`table ${id}: missing data-row-key`);
    if (!d.rows.length) { warn(`table dataset "${id}" has no rows`); return; }
    const keys = (key || '').split(',');
    keys.forEach((k) => { if (!d.rows.some((r) => k in r)) err(`table ${id}: row key column "${k}" missing`); });
    const seen = new Set(d.rows.map((r) => keys.map((k) => String(r[k])).join('\u0001')));
    if (seen.size !== d.rows.length) err(`table ${id}: data-row-key "${key}" is not unique`);
    t.querySelectorAll('th').forEach((th) => {
      const f = th.getAttribute('data-field');
      if (!f) { err(`table ${id}: <th> without data-field`); return; }
      if (!d.rows.some((r) => f in r)) err(`table ${id}: <th data-field="${f}"> is not a column`);
    });
  });
  // data-source on drawings without data-field: dataset must exist
  document.querySelectorAll('[data-draw][data-source]:not([data-field])').forEach((el) => {
    const id = el.getAttribute('data-source');
    if (!DS[id]) err(`drawing "${el.getAttribute('data-draw')}" names unknown dataset "${id}"`);
  });
}

function scanOutput(document, label, width) {
  const root = document.getElementById('dash-root');
  const bad = [];
  root.querySelectorAll('svg *').forEach((n) => {
    for (const a of n.attributes || []) if (/NaN|undefined|Infinity/.test(a.value)) bad.push(`<${n.tagName.toLowerCase()} ${a.name}="${a.value.slice(0, 60)}">`);
  });
  if (bad.length) err(`${label}: NaN/undefined in SVG attributes (${bad.length}), e.g. ${bad.slice(0, 2).join(' ')}`);
  // tables whose own data legitimately contains these words (e.g. a check named "NaN") are skipped
  const scan = root.cloneNode(true);
  scan.querySelectorAll('table[data-source]').forEach((t) => {
    const d = DS[t.getAttribute('data-source')];
    if (d && d.rows.some((r) => Object.values(r).some((v) => typeof v === 'string' && /NaN|undefined|\[object Object\]/.test(v)))) t.remove();
  });
  const txt = scan.textContent || '';
  const bm = /\bNaN\b|undefined|\[object Object\]/.exec(txt);
  if (bm) err(`${label}: NaN/undefined/[object Object] in page text: "…${txt.slice(Math.max(0, bm.index - 50), bm.index + 30).replace(/\s+/g, ' ')}…"`);
  root.querySelectorAll('[data-draw]').forEach((el) => {
    const svg = el.querySelector(':scope > svg');
    if (!svg) return;
    const w = +svg.getAttribute('width');
    if (w > el.clientWidth + 0.5 && el.clientWidth > 40) err(`${label}: ${el.getAttribute('data-draw')} svg width ${w} > box ${el.clientWidth}`);
  });
  const counts = {};
  root.querySelectorAll('[data-draw]').forEach((el) => {
    const n = el.getAttribute('data-draw');
    counts[n] = (counts[n] || 0) + (el.querySelector('svg') ? 1 : 0);
  });
  return counts;
}

function runScripts(env, label) {
  scripts.forEach((code, i) => {
    try { vm.runInThisContext(code, { filename: `index.html#script${i + 1}` }); }
    catch (e) { err(`${label}: script ${i + 1} threw at load: ${e.stack.split('\n').slice(0, 3).join(' | ')}`); }
  });
}

function fire(window, el, type, props) {
  const ev = new window.Event(type, { bubbles: true });
  Object.assign(ev, props || {});
  el.dispatchEvent(ev);
}

let firstMarksDone = false;
for (const W of WIDTHS) {
  for (const scenario of ['ok', 'loading', 'error']) {
    const env = setup(W, () => scenario);
    const label = `w=${W} ${scenario}`;
    env.setCurrent(label);
    const root = env.document.getElementById('dash-root');
    if (!firstMarksDone) { checkMarks(env.document); firstMarksDone = true; }
    const before = snapshotStatic(root);
    runScripts(env, label);
    const afterScripts = snapshotStatic(root);
    if (afterScripts !== before) err(`${label}: script changed static HTML outside drawings (one-writer)`);
    env.runAll();
    if (scenario === 'ok') {
      const counts = scanOutput(env.document, label, W);
      if (W === WIDTHS[0]) info.push(`drawings registered: ${env.registry.size}; charts drawn at ${W}px: ` +
        Object.entries(counts).filter(([, v]) => v).map(([k, v]) => `${k}×${v}`).join(', '));
      // interactions
      const chips = [...env.document.querySelectorAll('[data-draw="case-chips"] button')];
      if (!chips.length && (DS.cases || { rows: [] }).rows.length) err(`${label}: no case chips drawn`);
      chips.forEach((b, i) => {
        env.setCurrent(`${label} chip#${i}`);
        // re-query: chips are redrawn on each click
        const now = env.document.querySelectorAll('[data-draw="case-chips"] button')[i];
        if (now) fire(env.window, now, 'click');
        scanOutput(env.document, `${label} chip#${i}`, W);
      });
      env.document.querySelectorAll('[data-group] button[data-value]').forEach((b) => {
        env.setCurrent(`${label} ${b.parentNode.getAttribute('data-group')}=${b.getAttribute('data-value')}`);
        fire(env.window, b, 'click');
        scanOutput(env.document, `${label} after ${b.getAttribute('data-value')}`, W);
      });
      // back to defaults where it matters for later checks
      ['x', 'D_eq', 'all'].forEach((v) => { const b = env.document.querySelector(`[data-group] button[data-value="${v}"]`); if (b) fire(env.window, b, 'click'); });
      env.document.querySelectorAll('input[data-ctl="showErr"]').forEach((cb) => { cb.checked = false; fire(env.window, cb, 'change'); cb.checked = true; fire(env.window, cb, 'change'); });
      env.document.querySelectorAll('[data-case-row], [data-draw="case-body"] tr').forEach((tr, i) => { if (i < 2) fire(env.window, tr, 'click'); });
      // pointer events on every chart
      env.setCurrent(`${label} pointer`);
      env.document.querySelectorAll('[data-draw] svg').forEach((svg) => {
        try {
          fire(env.window, svg, 'pointermove', { clientX: 60, clientY: 80 });
          fire(env.window, svg, 'pointerleave');
          svg.querySelectorAll('circle').forEach((c, i) => { if (i < 2) { fire(env.window, c, 'pointerenter', { clientX: 10, clientY: 10 }); } });
        } catch (e) { err(`${label}: pointer handler threw: ${String(e.stack || e).split('\n').slice(0, 2).join(' | ')}`); }
      });
      // print hooks
      try { fire(env.window, env.window, 'beforeprint'); fire(env.window, env.window, 'afterprint'); } catch (e) { err(`${label}: print hooks threw: ${e.message}`); }
      const afterAll = snapshotStatic(root);
      if (afterAll !== before) err(`${label}: static HTML outside drawings changed after interactions (one-writer)`);
    } else {
      // loading/error: no exceptions, skeletons stay while loading, failure notes appear on error
      if (scenario === 'loading') {
        const sk = env.document.querySelectorAll('.dash-skeleton').length;
        info.push(`w=${W} loading: ${sk} skeleton elements`);
      } else {
        const shown = [...env.document.querySelectorAll('.vx-fail')].filter((p) => !p.hasAttribute('hidden')).length;
        info.push(`w=${W} error: ${shown} failure notes shown`);
        if (!shown) err(`${label}: no failure notes shown when every source failed`);
      }
    }
    env.failures.forEach((f) => err(f));
  }
}
finish();
