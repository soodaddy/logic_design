#!/usr/bin/env node
/**
 * Build a 100% self-contained single-file HTML dashboard
 * (`gaa-logic-dashboard-standalone.html`) that works offline via file://
 * without any local HTTP server or external CDN dependencies.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');

const DATA_FILES = {
  baseline: 'docs/reference_baseline.json',
  process: 'agents/outputs/process_spec.json',
  device: 'agents/outputs/device_spec.json',
  tcad: 'agents/outputs/tcad_spec.json',
  spice: 'agents/outputs/spice_spec.json',
  design: 'agents/outputs/design_spec.json',
  verification: 'agents/outputs/verification_report.json',
  manifest: 'agents/agent_manifest.json',
  log: 'agents/orchestration_log.json'
};

const MODULE_ORDER = [
  'src/chart_utils.js',
  'src/physics_engine.js',
  'src/views/overview.js',
  'src/views/process.js',
  'src/views/device.js',
  'src/views/tcad.js',
  'src/views/spice.js',
  'src/views/design.js',
  'src/views/agents.js',
  'src/main.js'
];

function escapeScriptContent(str) {
  return str.replace(/<\/(script)/gi, '<\\/$1');
}

function resolveImportPath(fromRelPath, specifier) {
  const fromDir = path.posix.dirname(fromRelPath);
  return path.posix.normalize(path.posix.join(fromDir, specifier));
}

function transformModuleToIIFE(relPath, code) {
  const exports = [];

  // Replace static ES imports (including multiline destructured imports)
  let body = code.replace(
    /^import\s+\{([\s\S]*?)\}\s+from\s+['"]([^'"]+)['"];?\s*$/gm,
    (_match, names, spec) => {
      const target = resolveImportPath(relPath, spec);
      const cleaned = names
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
        .map((s) => s.replace(/\s+as\s+/, ': '))
        .join(', ');
      return `const { ${cleaned} } = __MODULES__[${JSON.stringify(target)}];`;
    }
  );

  // Replace `export const NAME` / `export let NAME` / `export function NAME`
  body = body.replace(/^export\s+(const|let|var)\s+([A-Za-z_$][\w$]*)/gm, (_m, kw, name) => {
    exports.push(name);
    return `${kw} ${name}`;
  });
  body = body.replace(/^export\s+(async\s+)?function\s+([A-Za-z_$][\w$]*)/gm, (_m, asyncKw, name) => {
    exports.push(name);
    return `${asyncKw || ''}function ${name}`;
  });

  const returnStmt = exports.length > 0 ? `return { ${exports.join(', ')} };` : 'return {};';
  return `  __MODULES__[${JSON.stringify(relPath)}] = (function () {\n${body}\n    ${returnStmt}\n  })();`;
}

function buildStandalone() {
  const htmlTemplate = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  const css = fs.readFileSync(path.join(ROOT, 'styles.css'), 'utf8');

  const embeddedSpecs = {};
  for (const [key, rel] of Object.entries(DATA_FILES)) {
    const raw = fs.readFileSync(path.join(ROOT, rel), 'utf8');
    embeddedSpecs[key] = JSON.parse(raw);
  }

  const moduleChunks = MODULE_ORDER.map((rel) => {
    const src = fs.readFileSync(path.join(ROOT, rel), 'utf8');
    return transformModuleToIIFE(rel, src);
  });

  const bundledScript = [
    '(function () {',
    '  "use strict";',
    `  window.__EMBEDDED_SPECS__ = ${escapeScriptContent(JSON.stringify(embeddedSpecs))};`,
    '  const __MODULES__ = Object.create(null);',
    ...moduleChunks,
    '  window.__GAA_MODULES__ = __MODULES__;',
    '})();'
  ].join('\n\n');

  let outHtml = htmlTemplate
    // Inline stylesheet
    .replace(
      /<link\s+rel="stylesheet"\s+href="\.\/styles\.css"\s*\/?>/,
      `<style>\n${css}\n  </style>`
    )
    // Remove self-download link inside the standalone file itself
    .replace(
      /\s*<a\s+id="btn-download-standalone"[^>]*>.*?<\/a>\n?/,
      '\n        <span class="tag tag-pass" style="padding:6px 10px;">Standalone Offline HTML</span>\n'
    )
    // Replace ES module script with bundled self-contained script
    .replace(
      /<script\s+type="module"\s+src="\.\/src\/main\.js"><\/script>/,
      `<script>\n${escapeScriptContent(bundledScript)}\n  </script>`
    );

  const outPath = path.join(ROOT, 'gaa-logic-dashboard-standalone.html');
  fs.writeFileSync(outPath, outHtml, 'utf8');

  const sizeKB = (Buffer.byteLength(outHtml, 'utf8') / 1024).toFixed(1);
  console.log(`[build_standalone] Generated ${outPath} (${sizeKB} KB)`);
}

buildStandalone();
