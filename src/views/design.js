import { setupCanvas, drawLineChart, PALETTE } from '../chart_utils.js';

export function mountDesign(container, initState, specs) {
  let state = { ...initState };
  const design = specs.design;
  const layerOrder = [...design.layer_stack].sort((a, b) => a.z_order - b.z_order);
  const layerMap = Object.fromEntries(layerOrder.map((l) => [l.id, l]));

  let selectedCell = 'INV_X1';
  let stimA = 1;
  let stimB = 1;
  let stimEnabled = true;
  let zoom = 1.0;
  let panX = 0, panY = 0;
  let dragging = false, lastX = 0, lastY = 0;
  const visibleLayers = new Set(layerOrder.map((l) => l.id));

  container.innerHTML = `
    <div class="grid-2-1">
      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">GT2N 6T 스탠다드 셀 EDA 인터랙티브 레이아웃 뷰어 <span class="tag tag-pink">nm 정밀 좌표</span></div>
            <div class="panel-subtitle">줌(휠/버튼)·팬(드래그)·호버 좌표 탐침 · 입력 A/B 논리 자극 시 실제 M0/Gate/WAC 넷 전압 글로우 하이라이트</div>
          </div>
          <div class="toolbar">
            <div class="seg-buttons" id="ds-cell-sel">
              <button class="seg-btn active" data-val="INV_X1">INV_X1 (2 CPP)</button>
              <button class="seg-btn" data-val="NAND2_X1">NAND2_X1 (3 CPP)</button>
              <button class="seg-btn" data-val="NOR2_X1">NOR2_X1 (3 CPP)</button>
            </div>
            <button id="ds-zoom-in" class="btn-outline" style="padding:4px 8px;">+</button>
            <button id="ds-zoom-out" class="btn-outline" style="padding:4px 8px;">-</button>
            <button id="ds-zoom-rst" class="btn-outline" style="padding:4px 8px;">Reset</button>
          </div>
        </div>

        <div class="toolbar" style="justify-content:space-between;">
          <div class="toolbar">
            <button id="ds-stim-toggle" class="btn-primary" style="padding:4px 10px;font-size:11.5px;">논리 자극 ON</button>
            <button id="ds-stim-a" class="btn-outline" style="padding:4px 10px;font-size:11.5px;">A = 1 (HIGH)</button>
            <button id="ds-stim-b" class="btn-outline" style="padding:4px 10px;font-size:11.5px;display:none;">B = 1 (HIGH)</button>
            <span class="tag tag-cyan" id="ds-logic-out">Y = 0 (LOW)</span>
          </div>
          <span class="mono" style="font-size:11px;color:#94a3b8" id="ds-cell-dim">90 × 132 nm (0.01188 μm²) · 6T · CPP 45nm</span>
        </div>

        <div class="canvas-wrap" style="cursor:move;">
          <canvas id="ds-layout-canvas" height="400"></canvas>
          <div class="probe-readout" id="ds-hover-probe">레이아웃 위 도형에 마우스를 올리면 레이어 · 넷 · nm 좌표 표시</div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">13개 레이어 스택 제어 (Z-Order)</div>
            <div class="panel-subtitle">BSPDN · FEOL · MOL · BEOL 개별 On/Off</div>
          </div>
          <div class="toolbar">
            <button id="ds-all-on" class="btn-outline" style="padding:3px 7px;font-size:10.5px;">전체 ON</button>
            <button id="ds-all-off" class="btn-outline" style="padding:3px 7px;font-size:10.5px;">최소화</button>
          </div>
        </div>
        <div class="layer-grid" id="ds-layer-toggles"></div>
        <div class="callout" id="ds-net-summary" style="font-size:11.5px;"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">Multi-Width × Multi-V<sub>t</sub> 12코너 DTCO PPA 파레토 곡선</div>
            <div class="panel-subtitle">동일 6T 셀 면적(면적 증가 0%) 내 나노시트 폭(13/25/31nm) × V<sub>t</sub> 조합 지연-전력 트레이드오프</div>
          </div>
          <span class="tag tag-pass">SPICE FO4 0.06% 동기화</span>
        </div>
        <div class="canvas-wrap"><canvas id="ds-pareto-chart" height="270"></canvas></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">7.5T FinFET vs 6T GAA (GT2N) vs 5T GAA (IMEC) 트랙 스케일링</div>
            <div class="panel-subtitle">Ru BPR + BSPDN 도입에 따른 전면 M0 트랙 해방 및 블록 면적·IR-Drop 개선</div>
          </div>
        </div>
        <div class="data-table-wrap">
          <table class="data-table" id="ds-track-table"></table>
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">12코너 Multi-Width × Multi-V<sub>t</sub> DTCO PPA 상세 테이블 (V<sub>DD</sub>=0.70V, INV_X1 FO4 기준)</div>
      </div>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>폭 Flavor</th><th>V<sub>t</sub></th><th>W<sub>eff,rect</sub></th><th>셀 면적 (증가%)</th><th>FO4 지연 (ps)</th><th>지연비</th><th>동적전력비</th><th>누설전력비</th><th>EDP비</th><th>권장 적용처</th></tr>
          </thead>
          <tbody id="ds-ppa-tbody"></tbody>
        </table>
      </div>
    </div>
  `;

  const layoutCanvas = container.querySelector('#ds-layout-canvas');

  // Build layer toggles
  const togglesEl = container.querySelector('#ds-layer-toggles');
  togglesEl.innerHTML = layerOrder.map((l) => `
    <label class="layer-toggle">
      <input type="checkbox" data-layer="${l.id}" checked />
      <span class="layer-swatch" style="background:${l.color};"></span>
      <span><b>${l.id}</b> <span style="color:#8b9bb4;font-size:10px;">${l.category}</span></span>
    </label>
  `).join('');

  togglesEl.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
    cb.addEventListener('change', () => {
      if (cb.checked) visibleLayers.add(cb.dataset.layer);
      else visibleLayers.delete(cb.dataset.layer);
      renderLayout();
    });
  });

  function evaluateCellNets() {
    let Y = 0;
    let INT = 0;
    if (selectedCell === 'INV_X1') {
      Y = stimA ? 0 : 1;
    } else if (selectedCell === 'NAND2_X1') {
      // Layout topology: nFET_A (VSS-INT), nFET_B (INT-Y); pFET_A/B parallel (VDD-Y)
      Y = (stimA && stimB) ? 0 : 1;
      INT = (!stimA && stimB) ? 1 : 0;
    } else {
      // NOR2_X1 topology: pFET_A (VDD-INT), pFET_B (INT-Y); nFET_A/B parallel (VSS-Y)
      Y = (stimA || stimB) ? 0 : 1;
      INT = (!stimA) ? 1 : 0;
    }
    return { VDD: 1, VSS: 0, A: stimA, B: stimB, Y, INT };
  }

  let viewTransform = null;

  function renderLayout() {
    const cell = design.standard_cells[selectedCell];
    const nets = evaluateCellNets();

    container.querySelector('#ds-stim-b').style.display = selectedCell === 'INV_X1' ? 'none' : 'inline-block';
    container.querySelector('#ds-stim-a').textContent = `A = ${stimA} (${stimA ? 'HIGH' : 'LOW'})`;
    container.querySelector('#ds-stim-b').textContent = `B = ${stimB} (${stimB ? 'HIGH' : 'LOW'})`;
    container.querySelector('#ds-logic-out').textContent = `${cell.function_expr} → Y = ${nets.Y} (${nets.Y ? 'HIGH' : 'LOW'})`;
    container.querySelector('#ds-cell-dim').textContent =
      `${cell.width_nm} × ${cell.height_nm} nm (${cell.area_um2} μm²) · ${cell.cpp_count} CPP · 6T · W_ns=${state.W_ns}nm`;

    const { ctx, w, h } = setupCanvas(layoutCanvas, null, 400);
    ctx.fillStyle = '#070c17';
    ctx.fillRect(0, 0, w, h);

    const pad = 42;
    const baseScale = Math.min((w - pad * 2) / cell.width_nm, (h - pad * 2) / cell.height_nm);
    const scale = baseScale * zoom;
    const ox = (w - cell.width_nm * scale) / 2 + panX;
    const oy = (h - cell.height_nm * scale) / 2 + panY;
    viewTransform = { ox, oy, scale, cell };

    const sx = (x) => ox + x * scale;
    const sy = (y) => oy + y * scale;

    // 6T M0 Track guides & CPP vertical grid
    ctx.strokeStyle = 'rgba(148,163,184,0.12)';
    ctx.lineWidth = 1;
    for (let x = 0; x <= cell.width_nm; x += 22.5) {
      ctx.beginPath(); ctx.moveTo(sx(x), sy(0)); ctx.lineTo(sx(x), sy(cell.height_nm)); ctx.stroke();
    }
    const tracks = design.design_rules_nm.M0_track_centers_y;
    tracks.forEach((ty, idx) => {
      ctx.strokeStyle = 'rgba(56,189,248,0.12)';
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(sx(0), sy(ty)); ctx.lineTo(sx(cell.width_nm), sy(ty)); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#64748b';
      ctx.font = '9.5px ui-monospace, monospace';
      ctx.textAlign = 'right';
      ctx.fillText(`T${idx}`, sx(0) - 6, sy(ty) + 3);
    });

    // Cell PR boundary
    ctx.strokeStyle = 'rgba(226,232,240,0.45)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(sx(0), sy(0), cell.width_nm * scale, cell.height_nm * scale);

    // Draw shapes sorted by layer z_order
    const shapesSorted = [...cell.shapes].sort((a, b) => (layerMap[a.layer]?.z_order || 0) - (layerMap[b.layer]?.z_order || 0));
    const widthDelta = (state.W_ns - 25.0); // visualize active nanosheet width modulation inside 6T cell!

    for (const sh of shapesSorted) {
      if (!visibleLayers.has(sh.layer)) continue;
      const lyr = layerMap[sh.layer] || { color: '#94a3b8', opacity: 0.8 };
      let drawY = sh.y;
      let drawH = sh.h;
      if (sh.layer === 'ACT_P' || sh.layer === 'ACT_N') {
        const clampedH = Math.max(13, Math.min(34, state.W_ns));
        drawY = sh.y + (sh.h - clampedH) / 2;
        drawH = clampedH;
      }

      const isSignalNet = ['A', 'B', 'Y', 'VDD', 'INT'].includes(sh.net);
      const isHigh = stimEnabled && isSignalNet && nets[sh.net] === 1;
      const isLowSig = stimEnabled && ['A', 'B', 'Y'].includes(sh.net) && nets[sh.net] === 0;

      ctx.save();
      ctx.globalAlpha = isHigh ? Math.min(1, lyr.opacity + 0.18) : (isLowSig ? lyr.opacity * 0.6 : lyr.opacity);
      ctx.fillStyle = lyr.color;
      if (isHigh && ['M0', 'GATE', 'MOL_SD', 'VG', 'VD', 'V0', 'PIN'].includes(sh.layer)) {
        ctx.shadowColor = '#fef08a';
        ctx.shadowBlur = 11;
      }
      ctx.fillRect(sx(sh.x), sy(drawY), sh.w * scale, drawH * scale);
      ctx.shadowBlur = 0;

      ctx.strokeStyle = isHigh ? '#fef08a' : 'rgba(15,23,42,0.7)';
      ctx.lineWidth = isHigh ? 1.8 : 0.8;
      ctx.strokeRect(sx(sh.x), sy(drawY), sh.w * scale, drawH * scale);
      ctx.restore();

      // Compact labels for Pins & Gates
      if (sh.layer === 'PIN' || sh.layer === 'GATE') {
        ctx.fillStyle = sh.layer === 'PIN' ? '#fff' : '#0f172a';
        ctx.font = 'bold 10px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(sh.net, sx(sh.x + sh.w / 2), sy(drawY + drawH / 2) + 3.5);
      }
    }

    // Net connectivity summary
    const conn = Object.entries(cell.net_connectivity_summary)
      .map(([n, desc]) => `<div><b class="mono" style="color:${nets[n] ? '#fde047' : '#38bdf8'}">${n}${stimEnabled && nets[n] !== undefined ? `=${nets[n]}` : ''}</b>: ${desc}</div>`)
      .join('');
    container.querySelector('#ds-net-summary').innerHTML = `<b>${cell.name} 넷 연결 구조 (LVS 100% 검증):</b>${conn}`;
  }

  function renderDTCO() {
    const tbl = design.dtco_ppa_tradeoff.multi_width_multi_vt_table;
    const widthColors = { Narrow: PALETTE.emerald, Nominal: PALETTE.cyan, Wide: PALETTE.pink };
    const series = ['Narrow', 'Nominal', 'Wide'].map((wf) => ({
      label: `${wf} (${wf === 'Narrow' ? 13 : wf === 'Nominal' ? 25 : 31}nm)`,
      color: widthColors[wf],
      width: 2.2,
      markers: true,
      markerRadius: 4.5,
      points: tbl.filter((r) => r.width_flavor === wf).map((r) => [r.inv_fo4_delay_ps, r.dynamic_power_norm, r.vt_flavor])
    }));

    // Closest corner to current global state
    const closestW = [13, 25, 31].reduce((a, b) => Math.abs(b - state.W_ns) < Math.abs(a - state.W_ns) ? b : a);
    const activeRow = tbl.find((r) => r.w_ns_nm === closestW && r.vt_flavor === state.Vt_flavor) || tbl[5];

    drawLineChart(container.querySelector('#ds-pareto-chart'), {
      xMin: 8.5, xMax: 21.5, yMin: 0.55, yMax: 1.30,
      xLabel: 'INV_X1 FO4 지연 (ps) ← 빠를수록 좌측',
      yLabel: '정규화 동적 전력 (Nominal SVT = 1.0)',
      xFormat: (v) => `${v.toFixed(1)}`, yFormat: (v) => `${v.toFixed(2)}`,
      series,
      markers: [{ x: activeRow.inv_fo4_delay_ps, y: activeRow.dynamic_power_norm, color: PALETTE.amber, r: 7, label: `선택: ${activeRow.width_flavor} ${activeRow.vt_flavor}` }]
    });

    container.querySelector('#ds-ppa-tbody').innerHTML = tbl.map((r) => `
      <tr class="${r === activeRow ? 'row-highlight' : ''}">
        <td class="mono"><b>${r.width_flavor}</b> (${r.w_ns_nm}nm)</td>
        <td class="mono">${r.vt_flavor}</td>
        <td class="mono">${r.weff_rect_nm} nm</td>
        <td class="mono">${r.cell_area_um2} μm² (+${r.area_overhead_pct}%)</td>
        <td class="mono" style="color:#22d3ee">${r.inv_fo4_delay_ps.toFixed(2)} ps</td>
        <td class="mono">${r.delay_norm.toFixed(3)}×</td>
        <td class="mono">${r.dynamic_power_norm.toFixed(3)}×</td>
        <td class="mono" style="color:#fbbf24">${r.leakage_power_norm.toFixed(3)}×</td>
        <td class="mono" style="color:#34d399">${r.edp_norm.toFixed(3)}×</td>
        <td style="font-size:11.5px">${r.recommended_use_case_ko}</td>
      </tr>
    `).join('');

    const tracks = design.dtco_ppa_tradeoff.track_scaling_comparison;
    container.querySelector('#ds-track-table').innerHTML = `
      <thead><tr><th>아키텍처</th><th>셀 높이 (CPP)</th><th>가용 M0 트랙</th><th>W<sub>eff,max</sub></th><th>블록 면적비</th><th>IR-Drop</th></tr></thead>
      <tbody>
        ${tracks.map((t) => `
          <tr class="${t.architecture_id === 'GAA_6T_BPR_BSPDN' ? 'row-highlight' : ''}">
            <td><b>${t.label_ko}</b><div style="font-size:10.5px;color:#94a3b8">${t.reference}</div></td>
            <td class="mono">${t.cell_height_nm}nm (${t.cpp_nm}nm)</td>
            <td class="mono">${t.usable_signal_m0_tracks} / ${t.total_m0_tracks}T</td>
            <td class="mono">${t.w_eff_max_nm} nm</td>
            <td class="mono" style="color:#34d399">${t.block_area_norm.toFixed(2)}×</td>
            <td class="mono" style="color:#22d3ee">${t.ir_drop_mv} mV (${t.ir_drop_pct_vdd}%)</td>
          </tr>
        `).join('')}
      </tbody>
    `;
  }

  // Layout hover probe & pan/zoom
  layoutCanvas.addEventListener('pointerdown', (e) => {
    dragging = true; lastX = e.clientX; lastY = e.clientY;
    layoutCanvas.setPointerCapture(e.pointerId);
  });
  layoutCanvas.addEventListener('pointerup', () => { dragging = false; });
  layoutCanvas.addEventListener('pointermove', (e) => {
    if (dragging) {
      panX += e.clientX - lastX;
      panY += e.clientY - lastY;
      lastX = e.clientX; lastY = e.clientY;
      renderLayout();
      return;
    }
    if (!viewTransform) return;
    const rect = layoutCanvas.getBoundingClientRect();
    const lx = (e.clientX - rect.left - viewTransform.ox) / viewTransform.scale;
    const ly = (e.clientY - rect.top - viewTransform.oy) / viewTransform.scale;
    const cell = viewTransform.cell;
    // Hit test top-most visible shape
    const sorted = [...cell.shapes].sort((a, b) => (layerMap[b.layer]?.z_order || 0) - (layerMap[a.layer]?.z_order || 0));
    const hit = sorted.find((sh) => visibleLayers.has(sh.layer) && lx >= sh.x && lx <= sh.x + sh.w && ly >= sh.y && ly <= sh.y + sh.h);
    container.querySelector('#ds-hover-probe').textContent = hit
      ? `(${lx.toFixed(1)}, ${ly.toFixed(1)}) nm · Layer: ${hit.layer} · Net: ${hit.net} · [${hit.x}, ${hit.y}] ${hit.w}×${hit.h} nm (${hit.label})`
      : `커서: (${lx.toFixed(1)}, ${ly.toFixed(1)}) nm · 셀 경계 [0..${cell.width_nm}] × [0..${cell.height_nm}] nm`;
  });
  layoutCanvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    zoom = Math.max(0.6, Math.min(3.5, zoom * (e.deltaY < 0 ? 1.12 : 0.89)));
    renderLayout();
  }, { passive: false });

  // Button wiring
  container.querySelectorAll('#ds-cell-sel .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      selectedCell = b.dataset.val;
      zoom = 1.0; panX = 0; panY = 0;
      container.querySelectorAll('#ds-cell-sel .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.val === selectedCell));
      renderLayout();
    });
  });
  container.querySelector('#ds-zoom-in').addEventListener('click', () => { zoom = Math.min(3.5, zoom * 1.2); renderLayout(); });
  container.querySelector('#ds-zoom-out').addEventListener('click', () => { zoom = Math.max(0.6, zoom / 1.2); renderLayout(); });
  container.querySelector('#ds-zoom-rst').addEventListener('click', () => { zoom = 1.0; panX = 0; panY = 0; renderLayout(); });
  container.querySelector('#ds-stim-toggle').addEventListener('click', (e) => {
    stimEnabled = !stimEnabled;
    e.target.textContent = stimEnabled ? '논리 자극 ON' : '논리 자극 OFF';
    renderLayout();
  });
  container.querySelector('#ds-stim-a').addEventListener('click', () => { stimA = 1 - stimA; renderLayout(); });
  container.querySelector('#ds-stim-b').addEventListener('click', () => { stimB = 1 - stimB; renderLayout(); });
  container.querySelector('#ds-all-on').addEventListener('click', () => {
    layerOrder.forEach((l) => visibleLayers.add(l.id));
    togglesEl.querySelectorAll('input').forEach((cb) => { cb.checked = true; });
    renderLayout();
  });
  container.querySelector('#ds-all-off').addEventListener('click', () => {
    visibleLayers.clear();
    ['ACT_P', 'ACT_N', 'GATE', 'M0', 'PIN'].forEach((id) => visibleLayers.add(id));
    togglesEl.querySelectorAll('input').forEach((cb) => { cb.checked = visibleLayers.has(cb.dataset.layer); });
    renderLayout();
  });

  renderLayout();
  renderDTCO();
  return {
    update(nextState) {
      state = { ...nextState };
      renderLayout();
      renderDTCO();
    }
  };
}
