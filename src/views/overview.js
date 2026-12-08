import { setupCanvas, PALETTE } from '../chart_utils.js';
import { computeDeviceMetrics, computeTcadIV } from '../physics_engine.js';

export function mountOverview(container, initState, specs, nav) {
  let state = { ...initState };
  let yaw = -0.58;
  let pitch = 0.42;
  let zoom = 1.0;
  let explode = 0.22;
  let cutMode = 'full'; // 'full' | 'xz' | 'yz'
  let showLabels = true;
  let dragging = false;
  let lastX = 0, lastY = 0;
  let rafId = null;
  let phase = 0;

  container.innerHTML = `
    <div class="grid-2-1">
      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">3D GAA Nanosheet 트랜지스터 인터랙티브 뷰어 <span class="tag tag-cyan">드래그 회전 · 휠 확대/축소</span></div>
            <div class="panel-subtitle">마우스 드래그로 3D 각도 회전 · 휠/버튼 확대·축소 · 레이어 분해(Explode) · X-Z/Y-Z 단면 절단 · V<sub>G</sub>/V<sub>D</sub> 비례 실시간 캐리어 흐름</div>
          </div>
          <div class="toolbar">
            <label>분해(Explode) <input id="ov-explode" type="range" min="0" max="1" step="0.02" value="0.22" style="width:84px"/></label>
            <div class="seg-buttons" aria-label="3D 뷰어 확대/축소">
              <button id="ov-zoom-out" class="seg-btn" title="축소 (-)">−</button>
              <button id="ov-zoom-rst" class="seg-btn mono" title="확대 및 시점 초기화">100%</button>
              <button id="ov-zoom-in" class="seg-btn" title="확대 (+)">+</button>
            </div>
            <div class="seg-buttons" id="ov-cut">
              <button class="seg-btn active" data-val="full">Full 3D</button>
              <button class="seg-btn" data-val="xz">X-Z 절단</button>
              <button class="seg-btn" data-val="yz">Y-Z 절단</button>
            </div>
            <button id="ov-labels" class="btn-outline" style="padding:4px 8px;font-size:11px;">라벨 ON</button>
          </div>
        </div>
        <div class="canvas-wrap" style="cursor:grab;">
          <canvas id="ov-3d-canvas" height="400"></canvas>
          <div class="probe-readout" id="ov-3d-readout">3-Stack GAA · Vg=0.70V · Vd=0.70V · Id=140.4 μA</div>
        </div>
        <div class="mini-metrics" id="ov-layer-legend">
          <div class="mini-box"><div class="lbl" style="color:#22d3ee;">■ Si Nanosheet 채널</div><div class="val" id="ov-leg-ns">3×(25×5 nm)</div></div>
          <div class="mini-box"><div class="lbl" style="color:#f59e0b;">■ RMG High-k / WFM</div><div class="val" id="ov-leg-rmg">Lg 12nm · EOT 0.85</div></div>
          <div class="mini-box"><div class="lbl" style="color:#a78bfa;">■ SiOCN Inner Spacer</div><div class="val">L_isp 5.0 nm (k≈4.5)</div></div>
          <div class="mini-box"><div class="lbl" style="color:#38bdf8;">■ S/D Epi + WAC</div><div class="val">Si:P / SiGe:B · Wrap</div></div>
          <div class="mini-box"><div class="lbl" style="color:#10b981;">■ BDI + Ru BPR/BSPDN</div><div class="val" id="ov-leg-pdn">BDI 10nm · BSPDN</div></div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">FinFET (3면) vs GAA Nanosheet (360° 4면)</div>
            <div class="panel-subtitle">동일 6T 셀 풋프린트 내 정전기적 제어 및 유효 폭 비교</div>
          </div>
        </div>
        <div class="canvas-wrap">
          <canvas id="ov-cmp-canvas" height="250"></canvas>
        </div>
        <div class="data-table-wrap">
          <table class="data-table">
            <thead>
              <tr><th>항목</th><th>3nm급 2-Fin FinFET</th><th>2nm급 GAA (현재)</th></tr>
            </thead>
            <tbody id="ov-cmp-tbody"></tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-header">
        <div>
          <div class="panel-title">End-to-End GAA 로직 개발 워크플로우 (클릭하여 각 도메인 탭으로 이동)</div>
          <div class="panel-subtitle">5개 도메인 전문 에이전트 + 검증 에이전트가 21/21 PASS 정합성으로 연결한 데이터 파이프라인</div>
        </div>
      </div>
      <div class="e2e-flow" id="ov-e2e-flow">
        <div class="flow-step" data-go="process">
          <span class="tag tag-warn">STEP 1 · PROCESS</span>
          <h4 style="margin:6px 0 4px;">10단계 공정 통합</h4>
          <p class="panel-subtitle">초격자 Epi → BDI → SiOCN Inner Spacer(5nm) → SiGe 릴리즈 → RMG Multi-Vt → Ru BPR/BSPDN</p>
        </div>
        <div class="flow-step" data-go="device">
          <span class="tag tag-cyan">STEP 2 · DEVICE</span>
          <h4 style="margin:6px 0 4px;">360° 정전기 &amp; 양자구속</h4>
          <p class="panel-subtitle">λ=2.96nm, 연속 W_ns 변조, T_si 양자구속 ΔV_th, La/Al 다이폴 Multi-Vt (eWF 4.38/4.855eV)</p>
        </div>
        <div class="flow-step" data-go="tcad">
          <span class="tag tag-violet">STEP 3 · TCAD 3D</span>
          <h4 style="margin:6px 0 4px;">2D/3D 필드 &amp; SHE</h4>
          <p class="panel-subtitle">코너 전계(K=1.355), 볼륨 반전, DIBL 장벽(18.2mV), Inner Spacer 프린징, R_th=245 K/mW</p>
        </div>
        <div class="flow-step" data-go="spice">
          <span class="tag tag-pass">STEP 4 · SPICE</span>
          <h4 style="margin:6px 0 4px;">BSIM-CMG &amp; 회로 PEX</h4>
          <p class="panel-subtitle">GEOMOD=5 콤팩트 모델, INV FO4(13.29ps), NAND2 Stack Effect(5.7x), RO15(5.21GHz), BSPDN IR(-76%)</p>
        </div>
        <div class="flow-step" data-go="design">
          <span class="tag tag-pink">STEP 5 · DESIGN DTCO</span>
          <h4 style="margin:6px 0 4px;">6T 셀 레이아웃 &amp; PPA</h4>
          <p class="panel-subtitle">GT2N 6T(132nm)·CPP 45nm, INV/NAND2/NOR2 정밀 좌표, 동일 면적 Multi-Width×Vt 파레토 최적화</p>
        </div>
      </div>
    </div>
  `;

  const canvas3d = container.querySelector('#ov-3d-canvas');
  const canvasCmp = container.querySelector('#ov-cmp-canvas');

  // 3D Projection Helper
  function project(x, y, z, cx, cy, scale) {
    const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch), sinP = Math.sin(pitch);
    const x1 = x * cosY - y * sinY;
    const y1 = x * sinY + y * cosY;
    const z2 = z * cosP + y1 * sinP;
    const y2 = -z * sinP + y1 * cosP;
    const persp = 420 / (420 + y2 * 2.2);
    return {
      sx: cx + x1 * scale * persp,
      sy: cy - z2 * scale * persp,
      depth: y2
    };
  }

  function makeBoxFaces(box) {
    const { x0, x1, y0, y1, z0, z1, color, stroke, alpha = 0.9, tag = '' } = box;
    const verts = [
      [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
      [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]
    ];
    const quads = [
      { idx: [4, 5, 6, 7], shade: 1.15 }, // top
      { idx: [0, 1, 2, 3], shade: 0.65 }, // bottom
      { idx: [0, 1, 5, 4], shade: 0.92 }, // front (-y)
      { idx: [2, 3, 7, 6], shade: 0.80 }, // back (+y)
      { idx: [1, 2, 6, 5], shade: 0.98 }, // right (+x)
      { idx: [3, 0, 4, 7], shade: 0.76 }  // left (-x)
    ];
    return quads.map((q) => ({
      pts: q.idx.map((i) => verts[i]),
      color,
      shade: q.shade,
      stroke: stroke || 'rgba(15,23,42,0.55)',
      alpha,
      tag
    }));
  }

  function shadeHex(hex, factor) {
    const n = parseInt(hex.slice(1), 16);
    const r = Math.min(255, Math.round(((n >> 16) & 255) * factor));
    const g = Math.min(255, Math.round(((n >> 8) & 255) * factor));
    const b = Math.min(255, Math.round((n & 255) * factor));
    return `rgb(${r},${g},${b})`;
  }

  function render3D() {
    const { ctx, w, h } = setupCanvas(canvas3d, null, 400);
    ctx.fillStyle = '#070c17';
    ctx.fillRect(0, 0, w, h);

    // Subtle blueprint grid
    ctx.strokeStyle = 'rgba(148,163,184,0.06)';
    ctx.lineWidth = 1;
    for (let gx = 0; gx < w; gx += 32) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke(); }
    for (let gy = 0; gy < h; gy += 32) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke(); }

    const cx = w * 0.50;
    const cy = h * 0.56;
    const scale = Math.min(w / 100, h / 65) * 1.15 * zoom;

    const Lg = state.Lg;
    const Wns = state.W_ns;
    const Tsi = state.T_si;
    const N = state.N_sheet;
    const L_isp = state.L_isp || 5.0;
    const T_sus = 8.0; // visual spacing
    const expZ = explode * 16;
    const expX = explode * 8;

    const halfLg = Lg / 2;
    const halfIsp = halfLg + L_isp;
    const halfSD = 22.5;
    const halfW = Wns / 2;
    const stackH = N * Tsi + (N - 1) * T_sus;

    const boxes = [];
    const yClipMax = cutMode === 'xz' ? 0 : 999;
    const xClipMax = cutMode === 'yz' ? 0 : 999;

    const pushClipped = (b) => {
      const nb = { ...b };
      if (cutMode === 'xz') {
        if (nb.y0 >= 0) return;
        nb.y1 = Math.min(nb.y1, 0);
      }
      if (cutMode === 'yz') {
        if (nb.x0 >= 0) return;
        nb.x1 = Math.min(nb.x1, 0);
      }
      if (nb.x1 > nb.x0 + 0.1 && nb.y1 > nb.y0 + 0.1 && nb.z1 > nb.z0 + 0.1) boxes.push(nb);
    };

    // 1. BSPDN BM1 + Ru BPR (only prominent in BSPDN mode)
    if (state.pdnMode === 'BSPDN') {
      pushClipped({ x0: -25, x1: 25, y0: -halfW - 10, y1: -halfW - 3, z0: -24 - expZ * 1.2, z1: -18 - expZ * 1.2, color: '#10b981', alpha: 0.92, tag: 'BPR' });
      pushClipped({ x0: -25, x1: 25, y0: halfW + 3, y1: halfW + 10, z0: -24 - expZ * 1.2, z1: -18 - expZ * 1.2, color: '#059669', alpha: 0.92 });
    }
    // 2. BDI (Bottom Dielectric Isolation 10nm)
    pushClipped({ x0: -24, x1: 24, y0: -halfW - 6, y1: halfW + 6, z0: -12 - expZ * 0.6, z1: -4 - expZ * 0.6, color: '#475569', alpha: 0.85, tag: 'BDI' });

    // 3. Stacked Si Nanosheets (N_sheet)
    for (let i = 0; i < N; i++) {
      const z0 = i * (Tsi + T_sus);
      const z1 = z0 + Tsi;
      pushClipped({ x0: -halfIsp, x1: halfIsp, y0: -halfW, y1: halfW, z0, z1, color: '#22d3ee', alpha: 0.95, tag: i === N - 1 ? 'NS' : '' });
      // Inner Spacers (SiOCN) between sheets on both sides of gate
      if (i < N - 1) {
        const iz0 = z1;
        const iz1 = z1 + T_sus;
        pushClipped({ x0: -halfIsp - expX * 0.25, x1: -halfLg - expX * 0.25, y0: -halfW, y1: halfW, z0: iz0, z1: iz1, color: '#8b5cf6', alpha: 0.88, tag: i === 0 ? 'ISP' : '' });
        pushClipped({ x0: halfLg + expX * 0.25, x1: halfIsp + expX * 0.25, y0: -halfW, y1: halfW, z0: iz0, z1: iz1, color: '#8b5cf6', alpha: 0.88 });
      }
    }

    // 4. RMG High-k + Multi-Vt WFM Gate (360-deg wrap around sheets)
    const gateZShift = expZ * 0.85;
    // Left/Right side gate pillars + top cap + inter-sheet metal fill
    pushClipped({ x0: -halfLg, x1: halfLg, y0: -halfW - 4.5, y1: -halfW - 0.5, z0: -2 + gateZShift, z1: stackH + 8 + gateZShift, color: '#f59e0b', alpha: 0.72 });
    pushClipped({ x0: -halfLg, x1: halfLg, y0: halfW + 0.5, y1: halfW + 4.5, z0: -2 + gateZShift, z1: stackH + 8 + gateZShift, color: '#f59e0b', alpha: 0.72 });
    pushClipped({ x0: -halfLg, x1: halfLg, y0: -halfW - 4.5, y1: halfW + 4.5, z0: stackH + 1 + gateZShift, z1: stackH + 8 + gateZShift, color: '#f59e0b', alpha: 0.78, tag: 'RMG' });
    for (let i = 0; i < N - 1; i++) {
      pushClipped({ x0: -halfLg, x1: halfLg, y0: -halfW - 0.5, y1: halfW + 0.5, z0: i * (Tsi + T_sus) + Tsi + 0.4, z1: (i + 1) * (Tsi + T_sus) - 0.4, color: '#d97706', alpha: 0.78 });
    }

    // 5. Source & Drain In-situ Doped Epi + Wrap-Around Contact (WAC)
    pushClipped({ x0: -halfSD - expX, x1: -halfIsp - expX, y0: -halfW - 2, y1: halfW + 2, z0: -2, z1: stackH + 3, color: '#0284c7', alpha: 0.85, tag: 'SRC' });
    pushClipped({ x0: halfIsp + expX, x1: halfSD + expX, y0: -halfW - 2, y1: halfW + 2, z0: -2, z1: stackH + 3, color: '#0ea5e9', alpha: 0.85, tag: 'DRN' });
    // WAC top caps
    pushClipped({ x0: -halfSD - expX, x1: -halfIsp - 1 - expX, y0: -halfW - 3, y1: halfW + 3, z0: stackH + 3 + expZ * 0.5, z1: stackH + 7 + expZ * 0.5, color: '#94a3b8', alpha: 0.9, tag: 'WAC' });
    pushClipped({ x0: halfIsp + 1 + expX, x1: halfSD + expX, y0: -halfW - 3, y1: halfW + 3, z0: stackH + 3 + expZ * 0.5, z1: stackH + 7 + expZ * 0.5, color: '#94a3b8', alpha: 0.9 });

    // Collect & depth-sort faces (Painter's Algorithm)
    const faces = [];
    for (const b of boxes) {
      for (const f of makeBoxFaces(b)) {
        const proj = f.pts.map(([x, y, z]) => project(x, y, z, cx, cy, scale));
        const avgDepth = proj.reduce((s, p) => s + p.depth, 0) / 4;
        faces.push({ ...f, proj, avgDepth });
      }
    }
    faces.sort((a, b) => b.avgDepth - a.avgDepth);

    for (const f of faces) {
      ctx.save();
      ctx.globalAlpha = f.alpha;
      ctx.fillStyle = shadeHex(f.color, f.shade);
      ctx.strokeStyle = f.stroke;
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      f.proj.forEach((p, idx) => idx === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // Animated electrons flowing through the N nanosheets proportional to real-time Id!
    const iv = computeTcadIV(state.Vg, state.Vd, 'nFET', state, specs);
    const speed = Math.min(2.8, Math.max(0.0, iv.Id_uA_device / 55));
    const countPerSheet = iv.Id_uA_device > 0.5 ? 7 : 2;
    if (state.Vd > 0.01 && iv.Id_uA_device > 0.05) {
      for (let s = 0; s < N; s++) {
        const cz = s * (Tsi + T_sus) + Tsi / 2;
        for (let k = 0; k < countPerSheet; k++) {
          const t = (phase * speed * 0.25 + k / countPerSheet + s * 0.17) % 1;
          const x = -halfSD + t * (2 * halfSD);
          const y = ((k % 3) - 1) * (halfW * 0.45);
          if (cutMode === 'xz' && y > 0) continue;
          if (cutMode === 'yz' && x > 0) continue;
          const p = project(x, y, cz, cx, cy, scale);
          ctx.fillStyle = '#fef08a';
          ctx.shadowColor = '#facc15';
          ctx.shadowBlur = 7;
          ctx.beginPath();
          ctx.arc(p.sx, p.sy, Math.max(1.8, Math.min(5.0, 2.8 * Math.sqrt(zoom))), 0, Math.PI * 2);
          ctx.fill();
          ctx.shadowBlur = 0;
        }
      }
    }

    // Floating 3D Callout Labels
    if (showLabels) {
      const callouts = [
        { pos: [0, 0, stackH + 10 + gateZShift], text: `RMG Gate (Lg=${Lg}nm, ${state.Vt_flavor})`, color: '#fbbf24' },
        { pos: [0, -halfW - 3, (N - 1) * (Tsi + T_sus) + Tsi / 2], text: `${N}-Stack Si Nanosheet (W=${Wns}nm, T=${Tsi}nm)`, color: '#22d3ee' },
        { pos: [-halfSD - expX, 0, stackH + 9 + expZ * 0.5], text: 'Source + WAC', color: '#38bdf8' },
        { pos: [halfSD + expX, 0, stackH + 9 + expZ * 0.5], text: 'Drain + WAC', color: '#38bdf8' },
        { pos: [halfLg + L_isp / 2, -halfW, Tsi + T_sus / 2], text: 'SiOCN Inner Spacer (5nm)', color: '#c4b5fd' },
        { pos: [0, -halfW - 6, -10 - expZ * 0.6], text: state.pdnMode === 'BSPDN' ? 'BDI (10nm) + Ru BPR/BSPDN' : 'BDI (10nm) · Frontside PDN', color: '#34d399' }
      ];
      ctx.font = 'bold 10.5px -apple-system, sans-serif';
      for (const c of callouts) {
        const p = project(c.pos[0], c.pos[1], c.pos[2], cx, cy, scale);
        ctx.fillStyle = 'rgba(6,10,19,0.82)';
        const tw = ctx.measureText(c.text).width + 10;
        ctx.fillRect(p.sx - tw / 2, p.sy - 10, tw, 17);
        ctx.strokeStyle = c.color;
        ctx.lineWidth = 0.9;
        ctx.strokeRect(p.sx - tw / 2, p.sy - 10, tw, 17);
        ctx.fillStyle = c.color;
        ctx.textAlign = 'center';
        ctx.fillText(c.text, p.sx, p.sy + 2);
      }
    }

    container.querySelector('#ov-3d-readout').textContent =
      `${N}-Stack GAA · W_ns=${Wns}nm · T_si=${Tsi}nm · Lg=${Lg}nm · Vg=${state.Vg.toFixed(2)}V · Vd=${state.Vd.toFixed(2)}V → Id=${iv.Id_uA_device.toFixed(1)} μA (${iv.Id_uA_per_um.toFixed(0)} μA/μm)`;
  }

  function renderComparison() {
    const dev = computeDeviceMetrics(state, specs);
    const { ctx, w, h } = setupCanvas(canvasCmp, null, 250);
    ctx.fillStyle = '#080d1a';
    ctx.fillRect(0, 0, w, h);

    const mid = w / 2;
    ctx.strokeStyle = 'rgba(148,163,184,0.2)';
    ctx.beginPath(); ctx.moveTo(mid, 12); ctx.lineTo(mid, h - 12); ctx.stroke();

    // Left: FinFET 2-Fin (3-side Tri-Gate)
    ctx.fillStyle = '#94a3b8';
    ctx.font = 'bold 11.5px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('FinFET (2-Fin, 3면 Tri-Gate)', mid * 0.5, 22);

    const fx0 = mid * 0.5 - 48;
    // Substrate + STI
    ctx.fillStyle = '#334155'; ctx.fillRect(fx0 - 20, h - 55, 136, 36);
    ctx.fillStyle = '#475569'; ctx.fillRect(fx0 - 20, h - 75, 136, 20);
    // Gate wrapping top + 2 sides only
    ctx.fillStyle = 'rgba(245,158,11,0.35)';
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.6;
    ctx.fillRect(fx0 - 6, 48, 108, h - 123);
    ctx.strokeRect(fx0 - 6, 48, 108, h - 123);
    // 2 vertical Fins
    for (const dx of [18, 66]) {
      ctx.fillStyle = '#38bdf8';
      ctx.fillRect(fx0 + dx, 62, 12, h - 117);
      // Leakage arrow at bottom punchthrough
      ctx.strokeStyle = '#fb7185';
      ctx.setLineDash([3, 2]);
      ctx.beginPath(); ctx.moveTo(fx0 + dx, h - 57); ctx.lineTo(fx0 + dx + 12, h - 57); ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.fillStyle = '#fda4af';
    ctx.font = '10px -apple-system, sans-serif';
    ctx.fillText('하부 게이트 제어 부재 (Sub-fin 누설)', mid * 0.5, h - 8);

    // Right: GAA Nanosheet (360-deg All-Around)
    const gx = mid + mid * 0.5;
    ctx.fillStyle = '#22d3ee';
    ctx.font = 'bold 11.5px -apple-system, sans-serif';
    ctx.fillText(`GAA Nanosheet (${state.N_sheet}-Stack, 360° 4면)`, gx, 22);

    // BDI
    ctx.fillStyle = '#10b981';
    ctx.fillRect(gx - 68, h - 52, 136, 14);
    ctx.fillStyle = '#064e3b';
    ctx.font = 'bold 9.5px ui-monospace, monospace';
    ctx.fillText('BDI 10nm (하부 누설 완전 차단)', gx, h - 42);
    // 360-deg Gate envelope
    const sheetW = Math.min(106, Math.max(46, state.W_ns * 2.8));
    const sheetH = Math.max(9, state.T_si * 2.4);
    const gap = 12;
    const totH = state.N_sheet * sheetH + (state.N_sheet - 1) * gap;
    const topY = Math.max(46, (h - 60 - totH) / 2 + 12);

    ctx.fillStyle = 'rgba(245,158,11,0.34)';
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.6;
    ctx.fillRect(gx - sheetW / 2 - 12, topY - 10, sheetW + 24, totH + 20);
    ctx.strokeRect(gx - sheetW / 2 - 12, topY - 10, sheetW + 24, totH + 20);

    for (let i = 0; i < state.N_sheet; i++) {
      const sy = topY + i * (sheetH + gap);
      ctx.fillStyle = '#22d3ee';
      ctx.beginPath();
      ctx.roundRect(gx - sheetW / 2, sy, sheetW, sheetH, 4);
      ctx.fill();
      ctx.strokeStyle = '#fef08a';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
    ctx.fillStyle = '#6ee7b7';
    ctx.font = '10px -apple-system, sans-serif';
    ctx.fillText(`연속 W_ns=${state.W_ns}nm · W_eff=${dev.W_eff_rect_nm.toFixed(0)}nm (4면 360° 제어)`, gx, h - 8);

    // Comparison Table (sourced directly from device_spec.json finfet_vs_gaa_quantitative_comparison)
    const finRef = specs.device.finfet_vs_gaa_quantitative_comparison.comparison_table[0];
    const rows = [
      ['게이트 제어', '3면 (상/좌/우)', '4면 360° All-Around'],
      ['유효 채널 폭 W_eff', `${finRef.W_eff_rect_nm} nm (이산 2-Fin 고정)`, `${dev.W_eff_rect_nm.toFixed(0)} nm (연속 가변)`],
      ['SS (mV/dec)', `${finRef.SS_mV_dec.toFixed(1)} mV/dec`, `${dev.SS_mV_dec.toFixed(1)} mV/dec`],
      ['DIBL (mV/V)', `${finRef.DIBL_mV_V.toFixed(1)} mV/V`, `${dev.DIBL_mV_V.toFixed(1)} mV/V`],
      ['풋프린트 대비 Ion', `${finRef.Ion_n_per_active_footprint_uA_um.toLocaleString()} μA/μm`, `${dev.Ion_n_Wns_uA_um.toFixed(0)} μA/μm`],
      ['하부 누설 억제', 'PTS 고도핑 (이동도 저하)', '10nm BDI 유전체 완전 절연']
    ];
    container.querySelector('#ov-cmp-tbody').innerHTML = rows.map(
      ([k, v1, v2]) => `<tr><td>${k}</td><td class="mono" style="color:#94a3b8">${v1}</td><td class="mono" style="color:#22d3ee;font-weight:700">${v2}</td></tr>`
    ).join('');

    container.querySelector('#ov-leg-ns').textContent = `${state.N_sheet}×(${state.W_ns}×${state.T_si.toFixed(1)} nm)`;
    container.querySelector('#ov-leg-rmg').textContent = `Lg ${state.Lg}nm · ${state.Vt_flavor}`;
    container.querySelector('#ov-leg-pdn').textContent = `BDI 10nm · ${state.pdnMode}`;
  }

  function animate() {
    phase += 0.016;
    render3D();
    rafId = requestAnimationFrame(animate);
  }

  // Event wiring
  const canvasWrap = canvas3d.parentElement;
  const zoomRstBtn = container.querySelector('#ov-zoom-rst');
  const setZoom = (nextZoom) => {
    zoom = Math.max(0.45, Math.min(3.0, nextZoom));
    if (zoomRstBtn) zoomRstBtn.textContent = `${Math.round(zoom * 100)}%`;
  };
  const resetView = () => {
    yaw = -0.58;
    pitch = 0.42;
    setZoom(1.0);
  };

  canvas3d.addEventListener('pointerdown', (e) => {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    if (canvasWrap) canvasWrap.style.cursor = 'grabbing';
    canvas3d.setPointerCapture(e.pointerId);
  });
  canvas3d.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    yaw += (e.clientX - lastX) * 0.01;
    pitch = Math.max(-0.8, Math.min(1.25, pitch + (e.clientY - lastY) * 0.008));
    lastX = e.clientX;
    lastY = e.clientY;
  });
  const endDrag = () => {
    dragging = false;
    if (canvasWrap) canvasWrap.style.cursor = 'grab';
  };
  canvas3d.addEventListener('pointerup', endDrag);
  canvas3d.addEventListener('pointercancel', endDrag);
  canvas3d.addEventListener('wheel', (e) => {
    e.preventDefault();
    const factor = Math.exp(-e.deltaY * 0.0018);
    setZoom(zoom * factor);
  }, { passive: false });
  canvas3d.addEventListener('dblclick', resetView);

  container.querySelector('#ov-zoom-in').addEventListener('click', () => setZoom(zoom * 1.18));
  container.querySelector('#ov-zoom-out').addEventListener('click', () => setZoom(zoom / 1.18));
  zoomRstBtn.addEventListener('click', resetView);

  container.querySelector('#ov-explode').addEventListener('input', (e) => { explode = Number(e.target.value); });
  container.querySelectorAll('#ov-cut .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      cutMode = b.dataset.val;
      container.querySelectorAll('#ov-cut .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.val === cutMode));
    });
  });
  container.querySelector('#ov-labels').addEventListener('click', (e) => {
    showLabels = !showLabels;
    e.target.textContent = showLabels ? '라벨 ON' : '라벨 OFF';
  });
  container.querySelectorAll('#ov-e2e-flow .flow-step').forEach((card) => {
    card.addEventListener('click', () => nav.switchTab(card.dataset.go));
  });

  renderComparison();
  animate();

  return {
    update(nextState) {
      state = { ...nextState };
      renderComparison();
    },
    cleanup() {
      if (rafId) cancelAnimationFrame(rafId);
    }
  };
}
