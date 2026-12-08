import { setupCanvas, drawLineChart, sampleColormap, PALETTE } from '../chart_utils.js';
import {
  computeTcadIV,
  computeTcadCV,
  computeTcadYZField,
  computeTcadXZField,
  computeConductionBand1D,
  computeDeviceMetrics
} from '../physics_engine.js';

export function mountTcad(container, initState, specs) {
  let state = { ...initState };
  let yzMode = 'charge'; // 'charge' | 'efield' | 'potential'
  let xzMode = 'efield_fringe'; // 'efield_fringe' | 'current_density' | 'conduction_band'
  let idvgLog = true;

  container.innerHTML = `
    <div class="grid-2">
      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">Y-Z 게이트 단면 2D TCAD 필드 (3단 나노시트) <span class="tag tag-violet">Hover 탐침</span></div>
            <div class="panel-subtitle">Density-Gradient 양자구속 볼륨 반전 · 코너 전계 집중(K=1.355) · 마우스 호버로 (y, z) 수치 계측</div>
          </div>
          <div class="seg-buttons" id="tc-yz-mode">
            <button class="seg-btn active" data-val="charge">반전전하 n</button>
            <button class="seg-btn" data-val="efield">전계 |E|</button>
            <button class="seg-btn" data-val="potential">정전위 Φ</button>
          </div>
        </div>
        <div class="canvas-wrap">
          <canvas id="tc-yz-canvas" height="295"></canvas>
          <div class="probe-readout" id="tc-yz-probe">캔버스 위에 마우스를 올리면 실시간 물리량 탐침</div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">X-Z 채널 단면 2D TCAD 필드 (Source–ISP–Channel–Drain) <span class="tag tag-cyan">Hover 탐침</span></div>
            <div class="panel-subtitle">SiOCN Inner Spacer(5nm) 프린징 전계 · 채널 전류밀도 J<sub>x</sub> · 전도대 포텐셜 분포</div>
          </div>
          <div class="seg-buttons" id="tc-xz-mode">
            <button class="seg-btn active" data-val="efield_fringe">프린징 |E|</button>
            <button class="seg-btn" data-val="current_density">전류밀도 Jx</button>
            <button class="seg-btn" data-val="conduction_band">전도대 Ec</button>
          </div>
        </div>
        <div class="canvas-wrap">
          <canvas id="tc-xz-canvas" height="295"></canvas>
          <div class="probe-readout" id="tc-xz-probe">캔버스 위에 마우스를 올리면 실시간 물리량 탐침</div>
        </div>
      </div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">전도대 에너지 장벽 E<sub>c</sub>(x) &amp; 실시간 DIBL 장벽 하강</div>
            <div class="panel-subtitle">V<sub>D</sub> 증가 시 소스-채널 에너지 장벽이 ΔΦ<sub>B</sub> = DIBL × ΔV<sub>D</sub> 만큼 하강하는 물리 현상</div>
          </div>
          <span class="tag tag-warn" id="tc-dibl-badge">ΔΦ_B = 18.2 mV</span>
        </div>
        <div class="canvas-wrap"><canvas id="tc-ec-chart" height="240"></canvas></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">I<sub>d</sub>–V<sub>g</sub> 전달 특성 (선형 V<sub>D</sub>=0.05V &amp; 포화 V<sub>D</sub>=V<sub>DD</sub>)</div>
            <div class="panel-subtitle">W<sub>eff,rect</sub> 정규화 (μA/μm) · TCAD 실시간 근사 모델 최대 오차 &lt; 0.95%</div>
          </div>
          <div class="seg-buttons" id="tc-idvg-scale">
            <button class="seg-btn active" data-val="log">Log 스케일</button>
            <button class="seg-btn" data-val="lin">Linear 스케일</button>
          </div>
        </div>
        <div class="canvas-wrap"><canvas id="tc-idvg-chart" height="240"></canvas></div>
      </div>
    </div>

    <div class="grid-3">
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">I<sub>d</sub>–V<sub>d</sub> 출력 특성 곡선군</div>
          <span class="tag tag-cyan">V<sub>G</sub> = 0.2~V<sub>DD</sub></span>
        </div>
        <div class="canvas-wrap"><canvas id="tc-idvd-chart" height="235"></canvas></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">C<sub>gg</sub>–V<sub>g</sub> 분해 (C<sub>gc</sub> vs C<sub>para</sub>)</div>
          <span class="tag tag-violet" id="tc-cgg-badge">C_gg = 130.5 aF</span>
        </div>
        <div class="canvas-wrap"><canvas id="tc-cgg-chart" height="235"></canvas></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">GAA Self-Heating (SHE) &amp; 열 방출 경로</div>
          <span class="tag tag-fail">R<sub>th</sub> = 245 K/mW</span>
        </div>
        <div class="canvas-wrap"><canvas id="tc-she-canvas" height="235"></canvas></div>
      </div>
    </div>
  `;

  const yzCanvas = container.querySelector('#tc-yz-canvas');
  const xzCanvas = container.querySelector('#tc-xz-canvas');

  // Helper to paint an analytical 2D field into a crisp Canvas heatmap + colorbar
  function renderHeatmap(canvas, cfg) {
    const { ctx, w, h } = setupCanvas(canvas, null, 295);
    ctx.fillStyle = '#070c17';
    ctx.fillRect(0, 0, w, h);

    const pad = { left: 46, right: 64, top: 20, bottom: 32 };
    const pw = Math.max(80, w - pad.left - pad.right);
    const ph = Math.max(80, h - pad.top - pad.bottom);

    const cols = 96;
    const rows = 72;
    const off = document.createElement('canvas');
    off.width = cols;
    off.height = rows;
    const octx = off.getContext('2d');
    const img = octx.createImageData(cols, rows);

    for (let r = 0; r < rows; r++) {
      // z runs from zMax (top) down to zMin (bottom)
      const z = cfg.zMax - (r / (rows - 1)) * (cfg.zMax - cfg.zMin);
      for (let c = 0; c < cols; c++) {
        const u = cfg.uMin + (c / (cols - 1)) * (cfg.uMax - cfg.uMin);
        const val = cfg.evalFn(u, z);
        const t = (val - cfg.vMin) / (cfg.vMax - cfg.vMin || 1);
        const [R, G, B] = sampleColormap(t, cfg.scheme);
        const idx = (r * cols + c) * 4;
        img.data[idx] = R;
        img.data[idx + 1] = G;
        img.data[idx + 2] = B;
        img.data[idx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, pad.left, pad.top, pw, ph);

    // Structural overlay (nanosheet outlines, inner spacer borders)
    const mapU = (u) => pad.left + ((u - cfg.uMin) / (cfg.uMax - cfg.uMin)) * pw;
    const mapZ = (z) => pad.top + ((cfg.zMax - z) / (cfg.zMax - cfg.zMin)) * ph;
    if (cfg.overlay) cfg.overlay(ctx, mapU, mapZ);

    // Frame & axis ticks
    ctx.strokeStyle = 'rgba(226,232,240,0.45)';
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.left, pad.top, pw, ph);

    ctx.fillStyle = '#cbd5e1';
    ctx.font = '10px ui-monospace, monospace';
    ctx.textAlign = 'center';
    for (let i = 0; i <= 4; i++) {
      const u = cfg.uMin + ((cfg.uMax - cfg.uMin) * i) / 4;
      ctx.fillText(`${u.toFixed(0)}`, mapU(u), pad.top + ph + 14);
    }
    ctx.fillStyle = '#94a3b8';
    ctx.fillText(cfg.uLabel, pad.left + pw / 2, h - 4);

    ctx.textAlign = 'right';
    ctx.fillStyle = '#cbd5e1';
    for (let i = 0; i <= 4; i++) {
      const z = cfg.zMin + ((cfg.zMax - cfg.zMin) * i) / 4;
      ctx.fillText(`${z.toFixed(0)}`, pad.left - 6, mapZ(z) + 3);
    }

    // Colorbar
    const cbX = pad.left + pw + 12;
    const cbW = 12;
    for (let py = 0; py < ph; py++) {
      const t = 1 - py / ph;
      const [R, G, B] = sampleColormap(t, cfg.scheme);
      ctx.fillStyle = `rgb(${R},${G},${B})`;
      ctx.fillRect(cbX, pad.top + py, cbW, 1.5);
    }
    ctx.strokeStyle = 'rgba(226,232,240,0.4)';
    ctx.strokeRect(cbX, pad.top, cbW, ph);
    ctx.fillStyle = '#cbd5e1';
    ctx.textAlign = 'left';
    ctx.fillText(cfg.vMaxLabel, cbX + 16, pad.top + 8);
    ctx.fillText(cfg.vMidLabel, cbX + 16, pad.top + ph / 2 + 3);
    ctx.fillText(cfg.vMinLabel, cbX + 16, pad.top + ph);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '9.5px ui-monospace, monospace';
    ctx.fillText(cfg.unit, cbX - 2, pad.top - 6);

    return { pad, pw, ph, uMin: cfg.uMin, uMax: cfg.uMax, zMin: cfg.zMin, zMax: cfg.zMax };
  }

  let yzMeta = null;
  let xzMeta = null;

  function renderYZ() {
    const N = state.N_sheet;
    const T_si = state.T_si;
    const W_ns = state.W_ns;
    const T_sus = 10.0;
    const pitch = T_si + T_sus;
    const totalH = N * T_si + (N - 1) * T_sus;
    const zStart = 25 - totalH / 2 + T_si / 2;

    const cfg = yzMode === 'charge'
      ? { vMin: 13.5, vMax: 19.8, vMinLabel: '1e14', vMidLabel: '1e17', vMaxLabel: '6e19', unit: 'cm⁻³', scheme: 'inferno' }
      : yzMode === 'efield'
      ? { vMin: 0.0, vMax: 4.8, vMinLabel: '0.0', vMidLabel: '2.4', vMaxLabel: '4.8', unit: 'MV/cm', scheme: 'viridis' }
      : { vMin: 0.0, vMax: Math.max(0.70, state.Vdd), vMinLabel: '0.0', vMidLabel: (Math.max(0.70, state.Vdd) / 2).toFixed(2), vMaxLabel: Math.max(0.70, state.Vdd).toFixed(2), unit: 'V', scheme: 'coolwarm' };

    yzMeta = renderHeatmap(yzCanvas, {
      ...cfg,
      uMin: -22.5, uMax: 22.5, zMin: -5, zMax: 55,
      uLabel: 'Y (시트 폭 방향, nm) · W_ns=' + W_ns + 'nm',
      evalFn: (y, z) => computeTcadYZField(y, z, state.Vg, yzMode, state),
      overlay: (ctx, mapU, mapZ) => {
        ctx.strokeStyle = 'rgba(255,255,255,0.85)';
        ctx.lineWidth = 1.4;
        for (let i = 0; i < N; i++) {
          const cz = zStart + i * pitch;
          const x0 = mapU(-W_ns / 2), x1 = mapU(W_ns / 2);
          const y0 = mapZ(cz + T_si / 2), y1 = mapZ(cz - T_si / 2);
          ctx.beginPath();
          ctx.roundRect(x0, y0, x1 - x0, y1 - y0, 5);
          ctx.stroke();
        }
        // BDI dashed line
        const yBdi = mapZ(zStart - T_si / 2 - 4.0);
        ctx.strokeStyle = 'rgba(52,211,153,0.8)';
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(mapU(-22.5), yBdi); ctx.lineTo(mapU(22.5), yBdi); ctx.stroke();
        ctx.setLineDash([]);
      }
    });
  }

  function renderXZ() {
    const N = state.N_sheet;
    const T_si = state.T_si;
    const Lg = state.Lg;
    const L_isp = state.L_isp || 5.0;
    const T_sus = 10.0;
    const pitch = T_si + T_sus;
    const totalH = N * T_si + (N - 1) * T_sus;
    const zStart = 25 - totalH / 2 + T_si / 2;

    const cfg = xzMode === 'efield_fringe'
      ? { vMin: 0.0, vMax: 3.2, vMinLabel: '0.0', vMidLabel: '1.6', vMaxLabel: '3.2', unit: 'MV/cm', scheme: 'inferno' }
      : xzMode === 'current_density'
      ? { vMin: 0.0, vMax: 55.0, vMinLabel: '0', vMidLabel: '27', vMaxLabel: '55', unit: 'MA/cm²', scheme: 'viridis' }
      : { vMin: -0.75, vMax: 1.5, vMinLabel: '-0.75', vMidLabel: '0.35', vMaxLabel: '1.5', unit: 'eV', scheme: 'coolwarm' };

    xzMeta = renderHeatmap(xzCanvas, {
      ...cfg,
      uMin: -22.5, uMax: 22.5, zMin: -5, zMax: 55,
      uLabel: `X (채널 방향, nm) · Source | ISP(${L_isp}nm) | Lg(${Lg}nm) | ISP | Drain`,
      evalFn: (x, z) => computeTcadXZField(x, z, state.Vg, state.Vd, xzMode, state, specs),
      overlay: (ctx, mapU, mapZ) => {
        ctx.strokeStyle = 'rgba(255,255,255,0.8)';
        ctx.lineWidth = 1.2;
        for (let i = 0; i < N; i++) {
          const cz = zStart + i * pitch;
          const x0 = mapU(-(Lg / 2 + L_isp)), x1 = mapU(Lg / 2 + L_isp);
          const y0 = mapZ(cz + T_si / 2), y1 = mapZ(cz - T_si / 2);
          ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        }
        // Vertical region boundaries: Gate & Inner Spacer
        ctx.strokeStyle = 'rgba(251,191,36,0.75)';
        ctx.setLineDash([4, 3]);
        for (const xb of [-Lg / 2, Lg / 2]) {
          ctx.beginPath(); ctx.moveTo(mapU(xb), mapZ(55)); ctx.lineTo(mapU(xb), mapZ(-5)); ctx.stroke();
        }
        ctx.strokeStyle = 'rgba(167,139,250,0.75)';
        for (const xb of [-(Lg / 2 + L_isp), Lg / 2 + L_isp]) {
          ctx.beginPath(); ctx.moveTo(mapU(xb), mapZ(55)); ctx.lineTo(mapU(xb), mapZ(-5)); ctx.stroke();
        }
        ctx.setLineDash([]);
      }
    });
  }

  function renderCurvesAndSHE() {
    const dev = computeDeviceMetrics(state, specs);

    // 1. Conduction Band E_c(x) DIBL Barrier Chart
    const ecLin = [], ecCur = [];
    let peakLin = -9, peakCur = -9;
    for (let x = -22.5; x <= 22.5; x += 0.9) {
      const yLin = computeConductionBand1D(x, state.Vg, 0.05, state, specs);
      const yCur = computeConductionBand1D(x, state.Vg, state.Vd, state, specs);
      ecLin.push([x, yLin]);
      ecCur.push([x, yCur]);
      if (Math.abs(x) <= state.Lg / 2) {
        if (yLin > peakLin) peakLin = yLin;
        if (yCur > peakCur) peakCur = yCur;
      }
    }
    const diblDrop_mV = Math.max(0, (peakLin - peakCur) * 1000);
    container.querySelector('#tc-dibl-badge').textContent = `ΔΦ_B = ${diblDrop_mV.toFixed(1)} mV (DIBL ${dev.DIBL_mV_V.toFixed(1)} mV/V)`;

    drawLineChart(container.querySelector('#tc-ec-chart'), {
      xMin: -22.5, xMax: 22.5, yMin: -0.95, yMax: 0.65,
      xLabel: '채널 축 X (nm) · Source(-22.5) → Channel(0) → Drain(+22.5)',
      yLabel: '전도대 에너지 E_c (eV)',
      xFormat: (v) => `${v.toFixed(0)}`, yFormat: (v) => `${v.toFixed(2)}`,
      refLines: [
        { x: -state.Lg / 2, color: PALETTE.amber, label: 'Ch Start' },
        { x: state.Lg / 2, color: PALETTE.amber, label: 'Ch End' }
      ],
      series: [
        { label: `Vd=0.05V (선형)`, color: PALETTE.muted, points: ecLin, width: 1.9, dash: [5, 3] },
        { label: `Vd=${state.Vd.toFixed(2)}V (현재 Vg=${state.Vg.toFixed(2)}V)`, color: PALETTE.cyan, points: ecCur, width: 2.5 }
      ]
    });

    // 2. Id-Vg Curves (Linear & Saturation)
    const idLin = [], idSat = [];
    for (let vg = 0; vg <= state.Vdd + 0.001; vg += state.Vdd / 28) {
      const ivL = computeTcadIV(vg, 0.05, 'nFET', state, specs);
      const ivS = computeTcadIV(vg, state.Vdd, 'nFET', state, specs);
      idLin.push([vg, Math.max(ivL.Id_uA_per_um, 1e-5)]);
      idSat.push([vg, Math.max(ivS.Id_uA_per_um, 1e-5)]);
    }
    const curIV = computeTcadIV(state.Vg, state.Vd, 'nFET', state, specs);
    drawLineChart(container.querySelector('#tc-idvg-chart'), {
      xMin: 0, xMax: state.Vdd,
      yMin: idvgLog ? 1e-4 : 0,
      yMax: idvgLog ? 2e3 : Math.max(950, idSat[idSat.length - 1][1] * 1.15),
      yLog: idvgLog,
      xLabel: '게이트 전압 V_G (V)',
      yLabel: idvgLog ? 'I_d (μA/μm, log)' : 'I_d (μA/μm)',
      series: [
        { label: `포화 Vd=${state.Vdd.toFixed(2)}V`, color: PALETTE.cyan, points: idSat, width: 2.5 },
        { label: '선형 Vd=0.05V', color: PALETTE.amber, points: idLin, width: 2, dash: [5, 3] }
      ],
      markers: [{ x: state.Vg, y: Math.max(curIV.Id_uA_per_um, 1e-4), color: PALETTE.rose, label: `현재 ${curIV.Id_uA_per_um.toFixed(1)} μA/μm` }]
    });

    // 3. Id-Vd Family
    const vgSteps = [0.20, 0.30, 0.40, 0.50, 0.60, state.Vdd];
    const colors = ['#64748b', '#818cf8', '#a78bfa', '#38bdf8', '#22d3ee', '#34d399'];
    let maxIdVd = 100;
    const idvdSeries = vgSteps.map((vgVal, idx) => {
      const pts = [];
      for (let vd = 0; vd <= state.Vdd + 0.001; vd += state.Vdd / 20) {
        const y = computeTcadIV(vgVal, vd, 'nFET', state, specs).Id_uA_per_um;
        if (y > maxIdVd) maxIdVd = y;
        pts.push([vd, y]);
      }
      return { label: idx === 5 ? `Vg=${vgVal.toFixed(2)}V` : (idx === 2 ? 'Vg=0.4V' : ''), color: colors[idx], points: pts, width: idx === 5 ? 2.4 : 1.5 };
    });
    drawLineChart(container.querySelector('#tc-idvd-chart'), {
      xMin: 0, xMax: state.Vdd, yMin: 0, yMax: maxIdVd * 1.14,
      xLabel: '드레인 전압 V_D (V)', yLabel: 'I_d (μA/μm)',
      series: idvdSeries,
      markers: [{ x: state.Vd, y: curIV.Id_uA_per_um, color: PALETTE.amber, label: `${curIV.Id_uA_per_um.toFixed(0)}` }]
    });

    // 4. Cgg-Vg Decomposition
    const cggPts = [], cgcPts = [], cparaPts = [];
    for (let vg = -0.20; vg <= state.Vdd + 0.001; vg += 0.045) {
      const cv = computeTcadCV(vg, state, specs);
      cggPts.push([vg, cv.C_gg_aF]);
      cgcPts.push([vg, cv.C_gc_aF]);
      cparaPts.push([vg, cv.C_para_aF]);
    }
    const curCV = computeTcadCV(state.Vg, state, specs);
    container.querySelector('#tc-cgg-badge').textContent = `C_gg=${curCV.C_gg_aF.toFixed(1)} aF (${curCV.C_gg_fF_per_um.toFixed(3)} fF/μm)`;
    drawLineChart(container.querySelector('#tc-cgg-chart'), {
      xMin: -0.20, xMax: state.Vdd, yMin: 0, yMax: Math.max(165, curCV.C_gg_aF * 1.28),
      xLabel: '게이트 전압 V_G (V)', yLabel: '정전용량 (aF/device)',
      series: [
        { label: 'C_gg (총합)', color: PALETTE.cyan, points: cggPts, width: 2.5 },
        { label: 'C_para (OV+ISP+MOL)', color: PALETTE.violet, points: cparaPts, width: 2, dash: [5, 3] },
        { label: 'C_gc (채널 고유)', color: PALETTE.emerald, points: cgcPts, width: 2 }
      ],
      markers: [{ x: state.Vg, y: curCV.C_gg_aF, color: PALETTE.amber, label: `${curCV.C_gg_aF.toFixed(1)} aF` }]
    });

    // 5. Self-Heating Sheet-by-Sheet ΔT & Dissipation Path Canvas
    const { ctx, w, h } = setupCanvas(container.querySelector('#tc-she-canvas'), null, 235);
    ctx.fillStyle = '#070c17';
    ctx.fillRect(0, 0, w, h);

    const she = specs.tcad.self_heating_analysis;
    const dc = she.sheet_by_sheet_temperature_rise_K.DC_steady_state_Vg0p70_Vd0p70;
    const ac = she.sheet_by_sheet_temperature_rise_K.AC_logic_switching_4GHz_alpha0p15;
    const pdnScale = state.pdnMode === 'FSPDN' ? (320 / 245) : 1.0;
    const powerScale = Math.max(0.2, (curIV.Id_uA_device * state.Vd) / (140.4 * 0.70));

    const sheets = [
      { name: 'Sheet 3 (Top)', dcT: dc.Sheet_3_Top_K * pdnScale * powerScale, acT: ac.Sheet_3_Top_K * pdnScale },
      { name: 'Sheet 2 (Mid)', dcT: dc.Sheet_2_Middle_K * pdnScale * powerScale, acT: ac.Sheet_2_Middle_K * pdnScale },
      { name: 'Sheet 1 (Bot)', dcT: dc.Sheet_1_Bottom_K * pdnScale * powerScale, acT: ac.Sheet_1_Bottom_K * pdnScale }
    ];

    ctx.fillStyle = '#cbd5e1';
    ctx.font = 'bold 11px -apple-system, sans-serif';
    ctx.fillText(`시트별 온도 상승 ΔT (R_th=${state.pdnMode === 'FSPDN' ? 320 : 245} K/mW)`, 12, 20);

    const barX = 96, barMaxW = w - 155;
    sheets.forEach((s, idx) => {
      const y = 38 + idx * 42;
      ctx.fillStyle = '#94a3b8';
      ctx.font = '10.5px ui-monospace, monospace';
      ctx.textAlign = 'left';
      ctx.fillText(s.name, 12, y + 14);

      const wDC = Math.min(barMaxW, (s.dcT / 45) * barMaxW);
      const grad = ctx.createLinearGradient(barX, 0, barX + Math.max(20, wDC), 0);
      grad.addColorStop(0, '#f59e0b');
      grad.addColorStop(1, '#ef4444');
      ctx.fillStyle = grad;
      ctx.beginPath(); ctx.roundRect(barX, y, Math.max(4, wDC), 14, 3); ctx.fill();
      ctx.fillStyle = '#fef3c7';
      ctx.fillText(`DC +${s.dcT.toFixed(1)}K`, barX + wDC + 6, y + 11);

      const wAC = Math.min(barMaxW, (s.acT / 45) * barMaxW);
      ctx.fillStyle = '#22d3ee';
      ctx.beginPath(); ctx.roundRect(barX, y + 17, Math.max(3, wAC), 7, 2); ctx.fill();
      ctx.fillStyle = '#67e8f9';
      ctx.font = '9.5px ui-monospace, monospace';
      ctx.fillText(`AC +${s.acT.toFixed(1)}K`, barX + wAC + 6, y + 23);
    });

    // Heat dissipation path stacked bar at bottom (sourced directly from tcad_spec.json)
    const hp = she.heat_dissipation_path_breakdown_pct;
    const paths = state.pdnMode === 'BSPDN'
      ? [
          [`WAC→Ru BPR ${hp.canonical_BDI_WAC_RuBPR.Lateral_SD_Epi_to_WAC_to_RuBPR_BSPDN}%`, hp.canonical_BDI_WAC_RuBPR.Lateral_SD_Epi_to_WAC_to_RuBPR_BSPDN, '#10b981'],
          [`Gate→M0 ${hp.canonical_BDI_WAC_RuBPR.Gate_WFM_W_Cap_to_Frontside_M0_BEOL}%`, hp.canonical_BDI_WAC_RuBPR.Gate_WFM_W_Cap_to_Frontside_M0_BEOL, '#f59e0b'],
          [`BDI ${hp.canonical_BDI_WAC_RuBPR.Vertical_through_BDI_10nm_to_Si_Substrate}%`, hp.canonical_BDI_WAC_RuBPR.Vertical_through_BDI_10nm_to_Si_Substrate, '#64748b'],
          [`ILD ${hp.canonical_BDI_WAC_RuBPR.Outer_Spacer_and_ILD_Lateral_Diffusion}%`, hp.canonical_BDI_WAC_RuBPR.Outer_Spacer_and_ILD_Lateral_Diffusion, '#475569']
        ]
      : [
          [`Gate→M0 ${hp.comparison_BDI_FSPDN_only.Gate_WFM_W_Cap_to_Frontside_M0_BEOL}%`, hp.comparison_BDI_FSPDN_only.Gate_WFM_W_Cap_to_Frontside_M0_BEOL, '#f59e0b'],
          [`S/D→M0 ${hp.comparison_BDI_FSPDN_only.Lateral_SD_Epi_to_Frontside_M0}%`, hp.comparison_BDI_FSPDN_only.Lateral_SD_Epi_to_Frontside_M0, '#38bdf8'],
          [`BDI ${hp.comparison_BDI_FSPDN_only.Vertical_through_BDI_10nm_to_Si_Substrate}%`, hp.comparison_BDI_FSPDN_only.Vertical_through_BDI_10nm_to_Si_Substrate, '#64748b'],
          [`ILD ${hp.comparison_BDI_FSPDN_only.Outer_Spacer_and_ILD_Lateral_Diffusion}%`, hp.comparison_BDI_FSPDN_only.Outer_Spacer_and_ILD_Lateral_Diffusion, '#475569']
        ];
    ctx.fillStyle = '#cbd5e1';
    ctx.font = 'bold 10.5px -apple-system, sans-serif';
    ctx.fillText(`열 방출 경로 비중 (${state.pdnMode})`, 12, h - 46);
    let px = 12;
    const totalBarW = w - 24;
    for (const [lbl, pct, col] of paths) {
      const segW = (pct / 100) * totalBarW;
      ctx.fillStyle = col;
      ctx.fillRect(px, h - 36, segW - 1, 18);
      if (segW > 46) {
        ctx.fillStyle = '#0f172a';
        ctx.font = 'bold 9px ui-monospace, monospace';
        ctx.fillText(lbl, px + 4, h - 24);
      }
      px += segW;
    }
    ctx.fillStyle = '#94a3b8';
    ctx.font = '9.5px -apple-system, sans-serif';
    ctx.fillText('Middle Sheet(Sheet 2)가 상·하 열 크로스토크로 최고 온도 · Ru BPR 도입 시 R_th -23.4% 저감', 12, h - 6);
  }

  // Hover probes
  yzCanvas.addEventListener('pointermove', (e) => {
    if (!yzMeta) return;
    const rect = yzCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const { pad, pw, ph, uMin, uMax, zMin, zMax } = yzMeta;
    if (mx < pad.left || mx > pad.left + pw || my < pad.top || my > pad.top + ph) return;
    const yNm = uMin + ((mx - pad.left) / pw) * (uMax - uMin);
    const zNm = zMax - ((my - pad.top) / ph) * (zMax - zMin);
    const v = computeTcadYZField(yNm, zNm, state.Vg, yzMode, state);
    const valStr = yzMode === 'charge'
      ? `n = ${(Math.pow(10, v)).toExponential(2)} cm⁻³`
      : yzMode === 'efield'
      ? `|E| = ${v.toFixed(2)} MV/cm`
      : `Φ = ${v.toFixed(3)} V`;
    container.querySelector('#tc-yz-probe').textContent = `Probe (y=${yNm.toFixed(1)}nm, z=${zNm.toFixed(1)}nm) → ${valStr}`;
  });

  xzCanvas.addEventListener('pointermove', (e) => {
    if (!xzMeta) return;
    const rect = xzCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const { pad, pw, ph, uMin, uMax, zMin, zMax } = xzMeta;
    if (mx < pad.left || mx > pad.left + pw || my < pad.top || my > pad.top + ph) return;
    const xNm = uMin + ((mx - pad.left) / pw) * (uMax - uMin);
    const zNm = zMax - ((my - pad.top) / ph) * (zMax - zMin);
    const v = computeTcadXZField(xNm, zNm, state.Vg, state.Vd, xzMode, state, specs);
    const valStr = xzMode === 'efield_fringe'
      ? `|E| = ${v.toFixed(2)} MV/cm`
      : xzMode === 'current_density'
      ? `Jx = ${v.toFixed(1)} MA/cm²`
      : `Ec = ${v.toFixed(3)} eV`;
    container.querySelector('#tc-xz-probe').textContent = `Probe (x=${xNm.toFixed(1)}nm, z=${zNm.toFixed(1)}nm) → ${valStr}`;
  });

  // Mode toggles
  container.querySelectorAll('#tc-yz-mode .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      yzMode = b.dataset.val;
      container.querySelectorAll('#tc-yz-mode .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.val === yzMode));
      renderYZ();
    });
  });
  container.querySelectorAll('#tc-xz-mode .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      xzMode = b.dataset.val;
      container.querySelectorAll('#tc-xz-mode .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.val === xzMode));
      renderXZ();
    });
  });
  container.querySelectorAll('#tc-idvg-scale .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      idvgLog = b.dataset.val === 'log';
      container.querySelectorAll('#tc-idvg-scale .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.val === b.dataset.val));
      renderCurvesAndSHE();
    });
  });

  function renderAll() {
    renderYZ();
    renderXZ();
    renderCurvesAndSHE();
  }

  renderAll();
  return {
    update(nextState) {
      state = { ...nextState };
      renderAll();
    }
  };
}
