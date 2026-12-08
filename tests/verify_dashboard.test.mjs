import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import vm from 'node:vm';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import { createDashboardServer, createRequestHandler } from '../server.mjs';
import {
  DEFAULT_STATE,
  computeDeviceMetrics,
  computeTcadIV,
  computeTcadCV,
  computeTcadYZField,
  computeTcadXZField,
  computeConductionBand1D,
  computeSpiceMetrics
} from '../src/physics_engine.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

async function loadJson(relPath) {
  const txt = await fs.readFile(path.join(ROOT, relPath), 'utf8');
  return JSON.parse(txt);
}

const JS_FILES = [
  'server.mjs',
  'src/main.js',
  'src/physics_engine.js',
  'src/chart_utils.js',
  'src/views/overview.js',
  'src/views/process.js',
  'src/views/device.js',
  'src/views/tcad.js',
  'src/views/spice.js',
  'src/views/design.js',
  'src/views/agents.js'
];

const JSON_FILES = [
  'docs/reference_baseline.json',
  'agents/outputs/process_spec.json',
  'agents/outputs/device_spec.json',
  'agents/outputs/tcad_spec.json',
  'agents/outputs/spice_spec.json',
  'agents/outputs/design_spec.json',
  'agents/outputs/verification_report.json',
  'agents/agent_manifest.json',
  'agents/orchestration_log.json'
];

test('1. Syntax check (node --check) passes for all JS/MJS files', () => {
  for (const rel of JS_FILES) {
    const abs = path.join(ROOT, rel);
    execFileSync(process.execPath, ['--check', abs], { stdio: 'pipe' });
  }
});

test('2. Zero external CDN/npm dependencies in HTML, CSS, and JS', async () => {
  const filesToScan = ['index.html', 'styles.css', ...JS_FILES.filter((f) => f.startsWith('src/'))];
  for (const rel of filesToScan) {
    const text = await fs.readFile(path.join(ROOT, rel), 'utf8');
    assert.equal(/https?:\/\//i.test(text), false, `External URL found in ${rel}`);
    // Ensure no bare npm specifiers in ES module imports
    const importMatches = text.matchAll(/import\s+[\s\S]*?from\s+['"]([^'"]+)['"]/g);
    for (const m of importMatches) {
      assert.ok(m[1].startsWith('./') || m[1].startsWith('../'), `Bare import '${m[1]}' in ${rel}`);
    }
  }
});

test('3. All 9 Phase 1 JSON artifacts parse cleanly and Verification Report is 21/21 PASS', async () => {
  const loaded = {};
  for (const rel of JSON_FILES) {
    loaded[rel] = await loadJson(rel);
  }
  const ver = loaded['agents/outputs/verification_report.json'];
  assert.equal(ver.overall_status, 'PASS');
  assert.equal(ver.summary_counts.total_checks, 21);
  assert.equal(ver.summary_counts.pass, 21);
  assert.equal(ver.summary_counts.warn, 0);
  assert.equal(ver.summary_counts.fail, 0);

  // Check layout shape bounds for all 3 standard cells
  const design = loaded['agents/outputs/design_spec.json'];
  for (const [name, cell] of Object.entries(design.standard_cells)) {
    assert.ok(cell.shapes.length >= 20, `${name} should have >= 20 shapes`);
    for (const sh of cell.shapes) {
      assert.ok(sh.x >= 0 && sh.y >= 0 && sh.w > 0 && sh.h > 0, `${name} ${sh.id} non-negative/positive`);
      assert.ok(sh.x + sh.w <= cell.width_nm + 1e-6, `${name} ${sh.id} x overflow`);
      assert.ok(sh.y + sh.h <= cell.height_nm + 1e-6, `${name} ${sh.id} y overflow`);
    }
  }
});

test('4. Shared Physics Engine matches Phase 1 verified baseline within <1%', async () => {
  const specs = {
    device: await loadJson('agents/outputs/device_spec.json'),
    tcad: await loadJson('agents/outputs/tcad_spec.json'),
    spice: await loadJson('agents/outputs/spice_spec.json'),
    design: await loadJson('agents/outputs/design_spec.json')
  };

  const dev = computeDeviceMetrics(DEFAULT_STATE, specs);
  assert.ok(Math.abs(dev.W_eff_rect_nm - 180.0) < 1e-6);
  assert.ok(Math.abs(dev.W_eff_rounded_nm - 172.274) < 0.05);
  assert.ok(Math.abs(dev.Vth_n_V - 0.25) < 0.002);
  assert.ok(Math.abs(dev.Vth_p_V + 0.25) < 0.002);
  assert.ok(Math.abs(dev.SS_mV_dec - 65.5) < 0.1);
  assert.ok(Math.abs(dev.DIBL_mV_V - 28.0) < 0.1);
  assert.ok(Math.abs(dev.Ion_n_rect_uA_um - 780.0) / 780.0 < 0.01);
  assert.ok(Math.abs(dev.Ion_p_rect_uA_um - 720.0) / 720.0 < 0.01);
  assert.ok(Math.abs(dev.Ioff_n_rect_nA_um - 1.5) / 1.5 < 0.01);
  assert.ok(Math.abs(dev.C_gg_aF - 132.17) / 132.17 < 0.01);

  // TCAD I-V & C-V accuracy
  const ivOnN = computeTcadIV(0.70, 0.70, 'nFET', DEFAULT_STATE, specs);
  const ivOffN = computeTcadIV(0.00, 0.70, 'nFET', DEFAULT_STATE, specs);
  const ivOnP = computeTcadIV(0.70, 0.70, 'pFET', DEFAULT_STATE, specs);
  const cvOn = computeTcadCV(0.70, DEFAULT_STATE, specs);
  assert.ok(Math.abs(ivOnN.Id_uA_per_um - 780.0) / 780.0 < 0.01, `TCAD Ion_n=${ivOnN.Id_uA_per_um}`);
  assert.ok(Math.abs(ivOnP.Id_uA_per_um - 720.0) / 720.0 < 0.01, `TCAD Ion_p=${ivOnP.Id_uA_per_um}`);
  assert.ok(Math.abs(ivOffN.Id_nA_per_um - 1.5) / 1.5 < 0.02, `TCAD Ioff_n=${ivOffN.Id_nA_per_um}`);
  assert.ok(Math.abs(cvOn.C_gg_aF - 130.50) / 130.50 < 0.01, `TCAD Cgg=${cvOn.C_gg_aF}`);

  // TCAD 2D fields & exact DIBL barrier lowering (18.2 mV @ ΔVd=0.65V)
  assert.ok(computeTcadYZField(0, 25, 0.70, 'charge', DEFAULT_STATE) > 18.0);
  assert.ok(computeTcadYZField(12.2, 27.6, 0.70, 'efield', DEFAULT_STATE) > 1.0);
  assert.ok(computeTcadXZField(8.5, 17.5, 0.0, 0.70, 'efield_fringe', DEFAULT_STATE, specs) > 1.0);
  let peakLin = -9, peakSat = -9;
  for (let x = -6; x <= 6; x += 0.25) {
    peakLin = Math.max(peakLin, computeConductionBand1D(x, 0.0, 0.05, DEFAULT_STATE, specs));
    peakSat = Math.max(peakSat, computeConductionBand1D(x, 0.0, 0.70, DEFAULT_STATE, specs));
  }
  const diblBarrierDrop_mV = (peakLin - peakSat) * 1000;
  assert.ok(Math.abs(diblBarrierDrop_mV - 18.2) < 0.8, `Expected DIBL barrier drop ~18.2mV, got ${diblBarrierDrop_mV.toFixed(2)}mV`);

  // SPICE accuracy, INV VTC noise margins, RO15 strict formula, and FO1 < FO3 < FO4 monotonicity
  const sp = computeSpiceMetrics(DEFAULT_STATE, specs);
  assert.ok(Math.abs(sp.inv.NMH_mV - 255.31) / 255.31 < 0.03, `NMH=${sp.inv.NMH_mV.toFixed(1)}mV`);
  assert.ok(Math.abs(sp.inv.NML_mV - 249.04) / 249.04 < 0.03, `NML=${sp.inv.NML_mV.toFixed(1)}mV`);
  assert.ok(Math.abs(sp.inv.t_pd_avg_ps - 13.291) / 13.291 < 0.01);
  assert.ok(Math.abs(sp.ro15.f_GHz - 5.2109) / 5.2109 < 0.01);
  assert.ok(Math.abs(sp.ro15.t_stage_FO1_ps - 6.3969) / 6.3969 < 0.01);
  assert.ok(Math.abs(sp.ro15.f_GHz * sp.ro15.t_stage_FO1_ps - 1000 / 30) < 1e-6);
  assert.ok(Math.abs(sp.ro15.f_FO3_GHz * sp.ro15.t_stage_FO3_ps - 1000 / 30) < 1e-6);
  assert.ok(sp.ro15.C_stage_FO1_fF < sp.ro15.C_stage_FO3_fF && sp.ro15.C_stage_FO3_fF < sp.inv.C_total_FO4_fF);
  assert.ok(sp.ro15.t_stage_FO1_ps < sp.ro15.t_stage_FO3_ps && sp.ro15.t_stage_FO3_ps < sp.inv.t_pd_avg_ps);

  // PDN mode impact
  const spFspdn = computeSpiceMetrics({ ...DEFAULT_STATE, pdnMode: 'FSPDN' }, specs);
  assert.ok(spFspdn.irDrop_mV > sp.irDrop_mV * 3.5);
  assert.ok(spFspdn.ro15.f_GHz < sp.ro15.f_GHz);
});

test('5. Physical invariants hold across full multi-dimensional slider sweep', async () => {
  const specs = {
    device: await loadJson('agents/outputs/device_spec.json'),
    spice: await loadJson('agents/outputs/spice_spec.json')
  };

  for (const W_ns of [13, 25, 31, 40]) {
    for (const T_si of [4.0, 5.0, 7.0]) {
      for (const Lg of [10, 12, 20]) {
        for (const N_sheet of [2, 3, 4]) {
          for (const Vt_flavor of ['HVT', 'SVT', 'LVT', 'ULVT']) {
            for (const Vdd of [0.50, 0.70, 0.85]) {
              const st = { ...DEFAULT_STATE, W_ns, T_si, Lg, N_sheet, Vt_flavor, Vdd };
              const d = computeDeviceMetrics(st, specs);
              const s = computeSpiceMetrics(st, specs);
              assert.ok(d.SS_mV_dec >= 60.0, `SS thermal limit violated: ${d.SS_mV_dec}`);
              assert.ok(Number.isFinite(d.Ion_n_stack_uA) && d.Ion_n_stack_uA > 0);
              assert.ok(Math.abs(s.ro15.f_GHz * s.ro15.t_stage_FO1_ps - 1000 / 30) < 1e-6);
            }
          }
        }
      }
    }
  }

  // Monotonicity checks
  const m13 = computeDeviceMetrics({ ...DEFAULT_STATE, W_ns: 13 }, specs);
  const m25 = computeDeviceMetrics({ ...DEFAULT_STATE, W_ns: 25 }, specs);
  const m31 = computeDeviceMetrics({ ...DEFAULT_STATE, W_ns: 31 }, specs);
  assert.ok(m13.Ion_n_stack_uA < m25.Ion_n_stack_uA && m25.Ion_n_stack_uA < m31.Ion_n_stack_uA);

  const lH = computeDeviceMetrics({ ...DEFAULT_STATE, Vt_flavor: 'HVT' }, specs).Ioff_n_rect_nA_um;
  const lS = computeDeviceMetrics({ ...DEFAULT_STATE, Vt_flavor: 'SVT' }, specs).Ioff_n_rect_nA_um;
  const lL = computeDeviceMetrics({ ...DEFAULT_STATE, Vt_flavor: 'LVT' }, specs).Ioff_n_rect_nA_um;
  const lU = computeDeviceMetrics({ ...DEFAULT_STATE, Vt_flavor: 'ULVT' }, specs).Ioff_n_rect_nA_um;
  assert.ok(lH < lS && lS < lL && lL < lU);

  const f50 = computeSpiceMetrics({ ...DEFAULT_STATE, Vdd: 0.50 }, specs).ro15.f_GHz;
  const f70 = computeSpiceMetrics({ ...DEFAULT_STATE, Vdd: 0.70 }, specs).ro15.f_GHz;
  const f85 = computeSpiceMetrics({ ...DEFAULT_STATE, Vdd: 0.85 }, specs).ro15.f_GHz;
  assert.ok(f50 < f70 && f70 < f85);
});

async function invokeInProcess(handler, urlPath) {
  let statusCode = 0;
  let headers = {};
  let bodyBuf = Buffer.alloc(0);
  const res = {
    writeHead(code, hdrs) {
      statusCode = code;
      headers = Object.fromEntries(Object.entries(hdrs || {}).map(([k, v]) => [k.toLowerCase(), v]));
    },
    end(chunk) {
      if (chunk) bodyBuf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk));
    }
  };
  await handler({ url: urlPath, headers: { host: '127.0.0.1:4173' } }, res);
  return { status: statusCode, headers, body: bodyBuf.toString('utf8') };
}

test('6. HTTP server serves all HTML, CSS, JS, and JSON endpoints with HTTP 200 and blocks traversal', async () => {
  const paths = [
    ['/', 'text/html'],
    ['/index.html', 'text/html'],
    ['/styles.css', 'text/css'],
    ...JS_FILES.filter((f) => f.startsWith('src/')).map((f) => [`/${f}`, 'application/javascript']),
    ...JSON_FILES.map((f) => [`/${f}`, 'application/json'])
  ];

  // Try live TCP loopback first; fall back to direct request-handler invocation if sandbox blocks TCP connect
  let usedLiveTcp = false;
  const server = createDashboardServer(ROOT);
  try {
    await new Promise((resolve, reject) => {
      server.once('error', reject);
      server.listen(0, '127.0.0.1', resolve);
    });
    const { port } = server.address();
    const base = `http://127.0.0.1:${port}`;
    const probe = await fetch(`${base}/index.html`);
    assert.equal(probe.status, 200);
    usedLiveTcp = true;

    for (const [p, expectedMime] of paths) {
      const resp = await fetch(`${base}${p}`);
      assert.equal(resp.status, 200, `Expected 200 for ${p}, got ${resp.status}`);
      assert.ok((resp.headers.get('content-type') || '').includes(expectedMime), `MIME mismatch for ${p}`);
      const body = await resp.text();
      assert.ok(body.length > 50, `Empty body for ${p}`);
    }
    const notFound = await fetch(`${base}/does-not-exist.xyz`);
    assert.equal(notFound.status, 404);
  } catch (err) {
    if (usedLiveTcp) throw err;
    // Sandbox blocks loopback socket connect (EPERM) — verify exact HTTP handler directly for all routes
    const handler = createRequestHandler(ROOT);
    for (const [p, expectedMime] of paths) {
      const resp = await invokeInProcess(handler, p);
      assert.equal(resp.status, 200, `Expected 200 for ${p}, got ${resp.status}`);
      assert.ok((resp.headers['content-type'] || '').includes(expectedMime), `MIME mismatch for ${p}`);
      assert.ok(resp.body.length > 50, `Empty body for ${p}`);
    }
    const notFound = await invokeInProcess(handler, '/does-not-exist.xyz');
    assert.equal(notFound.status, 404);
    const traversal = await invokeInProcess(handler, '/%2e%2e/%2e%2e/etc/passwd');
    assert.equal(traversal.status, 403);
    const badUri = await invokeInProcess(handler, '/%E0%A4%A');
    assert.equal(badUri.status, 400);
  } finally {
    if (server.listening) {
      await new Promise((resolve) => server.close(resolve));
    }
  }
});

test('7. Standalone single-file HTML is self-contained, syntax-valid, and computes verified metrics offline', async () => {
  const html = await fs.readFile(path.join(ROOT, 'gaa-logic-dashboard-standalone.html'), 'utf8');
  assert.ok(html.includes('<!DOCTYPE html>'), 'Missing DOCTYPE');
  assert.ok(!/<link\s+[^>]*rel="stylesheet"/i.test(html), 'Standalone HTML must inline CSS');
  assert.ok(!/<script\s+[^>]*src=/i.test(html), 'Standalone HTML must not load external scripts');

  const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
  assert.ok(scriptMatch, 'Missing inline script bundle');
  const bundleCode = scriptMatch[1];

  // Validate syntax cleanly via Node vm.Script
  const script = new vm.Script(bundleCode, { filename: 'gaa-logic-dashboard-standalone.html' });

  // Execute embedded specs + physics engine inside lightweight sandboxed context
  const noopEl = () => ({
    textContent: '',
    innerHTML: '',
    value: '',
    max: '',
    style: {},
    dataset: {},
    classList: { toggle() {}, add() {}, remove() {} },
    addEventListener() {},
    querySelector() { return noopEl(); },
    querySelectorAll() { return []; },
    getContext() { return null; }
  });
  const ctx = vm.createContext({
    window: { addEventListener() {} },
    document: {
      getElementById: noopEl,
      querySelector: noopEl,
      querySelectorAll: () => []
    },
    requestAnimationFrame: () => 0,
    cancelAnimationFrame: () => {},
    console,
    Math,
    Number,
    Object,
    Array,
    Map,
    Set,
    Promise,
    JSON
  });
  ctx.window.window = ctx.window;
  script.runInContext(ctx);

  const embedded = ctx.window.__EMBEDDED_SPECS__;
  assert.ok(embedded, 'window.__EMBEDDED_SPECS__ missing');
  for (const k of ['baseline', 'process', 'device', 'tcad', 'spice', 'design', 'verification', 'manifest', 'log']) {
    assert.ok(embedded[k], `Embedded spec missing key: ${k}`);
  }

  const phys = ctx.window.__GAA_MODULES__['src/physics_engine.js'];
  assert.ok(phys, 'Bundled physics_engine missing');
  const dev = phys.computeDeviceMetrics(phys.DEFAULT_STATE, embedded);
  const sp = phys.computeSpiceMetrics(phys.DEFAULT_STATE, embedded);
  assert.ok(Math.abs(dev.W_eff_rect_nm - 180.0) < 0.01);
  assert.ok(Math.abs(dev.Ion_n_stack_uA - 140.4) < 0.5);
  assert.ok(Math.abs(sp.inv.t_pd_avg_ps - 13.291) < 0.1);
  assert.ok(Math.abs(sp.ro15.f_GHz - 5.211) < 0.05);
});
