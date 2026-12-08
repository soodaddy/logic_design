import { setupCanvas, drawLineChart, PALETTE } from '../chart_utils.js';
import { computeSpiceMetrics } from '../physics_engine.js';

export function mountSpice(container, initState, specs) {
  let state = { ...initState };
  let vinFrac = 0.50; // V_in as fraction of Vdd
  let nandA = 0;
  let nandB = 0;
  let cardType = 'nfet';
  let roPhase = 0;
  let rafId = null;

  container.innerHTML = `
    <!-- Section 1: INV_X1 Interactive Sandbox -->
    <div class="panel">
      <div class="panel-header">
        <div>
          <div class="panel-title">CMOS Inverter (INV_X1, FO4) 인터랙티브 샌드박스 <span class="tag tag-cyan">실시간 VTC + 과도응답</span></div>
          <div class="panel-subtitle">V<sub>in</sub> 슬라이더로 PMOS/NMOS 도통 상태, 단락전류 I<sub>sc</sub>, VTC 동작점 및 노이즈 마진(NMH/NML)을 탐색합니다.</div>
        </div>
        <div class="toolbar">
          <label><b>V<sub>in</sub></b> <input id="sp-vin" type="range" min="0" max="1" step="0.01" value="0.50" style="width:150px"/> <span class="mono" id="sp-vin-val" style="color:#22d3ee">0.35 V</span></label>
          <span class="tag tag-pass" id="sp-nm-tag">NMH 255mV · NML 249mV</span>
        </div>
      </div>
      <div class="grid-3">
        <div class="canvas-wrap"><canvas id="sp-inv-schem" height="230"></canvas></div>
        <div class="canvas-wrap"><canvas id="sp-inv-vtc" height="230"></canvas></div>
        <div class="canvas-wrap"><canvas id="sp-inv-tran" height="230"></canvas></div>
      </div>
    </div>

    <!-- Section 2: NAND2_X1 & RO15 -->
    <div class="grid-2">
      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">2-Input NAND (NAND2_X1) &amp; Stack Effect 샌드박스</div>
            <div class="panel-subtitle">입력 A/B 논리 토글로 4-TR GAA 회로 도통 경로 및 '00' 상태 5.74× 누설 저감 확인</div>
          </div>
          <div class="toolbar">
            <button id="sp-nand-a" class="btn-outline">A = 0 (LOW)</button>
            <button id="sp-nand-b" class="btn-outline">B = 0 (LOW)</button>
          </div>
        </div>
        <div class="canvas-wrap"><canvas id="sp-nand-schem" height="225"></canvas></div>
        <div class="callout" id="sp-nand-info"></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">15-Stage Ring Oscillator (RO15) 실시간 발진 시뮬레이터</div>
            <div class="panel-subtitle">엄격 공식 t<sub>stage</sub> = 1 / (2·N·f) 준수 · V<sub>DD</sub> / W<sub>ns</sub> / V<sub>t</sub> / PDN 실시간 연동</div>
          </div>
          <span class="tag tag-pink" id="sp-ro-tag">5.21 GHz · 6.40 ps</span>
        </div>
        <div class="grid-2">
          <div class="canvas-wrap"><canvas id="sp-ro-ring" height="225"></canvas></div>
          <div class="canvas-wrap"><canvas id="sp-ro-sweep" height="225"></canvas></div>
        </div>
        <div class="mini-metrics" id="sp-ro-metrics"></div>
      </div>
    </div>

    <!-- Section 3: Frontside PDN vs BSPDN PEX & BSIM-CMG Compact Model Card -->
    <div class="grid-2">
      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">PEX 비교: Frontside PDN vs BSPDN (PowerVia + Ru BPR)</div>
            <div class="panel-subtitle">IR-Drop -76.0% · 파워레일 저항 -87.4% · M0/M1 RC -20.2% · RO15 실효 주파수 +13.07%</div>
          </div>
          <span class="tag tag-pass" id="sp-pdn-badge">현재: BSPDN</span>
        </div>
        <div class="data-table-wrap">
          <table class="data-table" id="sp-pex-table"></table>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">BSIM-CMG 111.2.1 (GEOMOD=5) GAA 콤팩트 모델 카드</div>
            <div class="panel-subtitle">TCAD/소자 물리에서 추출된 23개 핵심 파라미터 (CGSL=CGDL=0.190 fF/μm, PHIG 정렬)</div>
          </div>
          <div class="seg-buttons" id="sp-card-sel">
            <button class="seg-btn active" data-val="nfet">nFET SVT</button>
            <button class="seg-btn" data-val="pfet">pFET SVT</button>
          </div>
        </div>
        <div class="data-table-wrap" style="max-height:260px;overflow-y:auto;">
          <table class="data-table">
            <thead><tr><th>파라미터</th><th>값</th><th>단위</th><th>물리적 의미 / 연계</th></tr></thead>
            <tbody id="sp-card-tbody"></tbody>
          </table>
        </div>
      </div>
    </div>
  `;

  function drawInvSchematic(sp, vin) {
    const { ctx, w, h } = setupCanvas(container.querySelector('#sp-inv-schem'), null, 230);
    ctx.fillStyle = '#070c17'; ctx.fillRect(0, 0, w, h);

    const { Vout, Isc } = sp.inv.evalVTC(vin);
    const pmosOn = (state.Vdd - vin) > 0.22;
    const nmosOn = vin > 0.22;
    const cx = w * 0.52;

    // Rails
    ctx.strokeStyle = '#10b981'; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(cx - 55, 22); ctx.lineTo(cx + 55, 22); ctx.stroke();
    ctx.fillStyle = '#6ee7b7'; ctx.font = 'bold 10.5px ui-monospace, monospace'; ctx.textAlign = 'center';
    ctx.fillText(`VDD = ${state.Vdd.toFixed(2)}V (${state.pdnMode})`, cx, 14);

    ctx.strokeStyle = '#64748b'; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(cx - 55, h - 22); ctx.lineTo(cx + 55, h - 22); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.fillText('VSS (0.00V)', cx, h - 8);

    // PMOS box (top) & NMOS box (bottom)
    const drawFET = (yMid, label, isOn, col) => {
      ctx.fillStyle = isOn ? `${col}30` : 'rgba(30,41,59,0.5)';
      ctx.strokeStyle = isOn ? col : '#475569';
      ctx.lineWidth = isOn ? 2.2 : 1.2;
      ctx.beginPath(); ctx.roundRect(cx - 32, yMid - 24, 64, 48, 7); ctx.fill(); ctx.stroke();
      ctx.fillStyle = isOn ? '#fff' : '#94a3b8';
      ctx.font = 'bold 10.5px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(label, cx, yMid - 4);
      ctx.fillStyle = isOn ? col : '#64748b';
      ctx.fillText(isOn ? 'ON' : 'OFF', cx, yMid + 12);
    };

    // Wires
    ctx.strokeStyle = pmosOn ? '#f472b6' : '#475569'; ctx.lineWidth = pmosOn ? 2.4 : 1.5;
    ctx.beginPath(); ctx.moveTo(cx, 22); ctx.lineTo(cx, 44); ctx.moveTo(cx, 92); ctx.lineTo(cx, 114); ctx.stroke();

    ctx.strokeStyle = nmosOn ? '#22d3ee' : '#475569'; ctx.lineWidth = nmosOn ? 2.4 : 1.5;
    ctx.beginPath(); ctx.moveTo(cx, 114); ctx.lineTo(cx, 136); ctx.moveTo(cx, 184); ctx.lineTo(cx, h - 22); ctx.stroke();

    drawFET(68, 'pFET GAA', pmosOn, '#f472b6');
    drawFET(160, 'nFET GAA', nmosOn, '#22d3ee');

    // Input gate wire
    ctx.strokeStyle = '#fbbf24'; ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(22, 114); ctx.lineTo(cx - 50, 114);
    ctx.moveTo(cx - 50, 68); ctx.lineTo(cx - 50, 160);
    ctx.moveTo(cx - 50, 68); ctx.lineTo(cx - 32, 68);
    ctx.moveTo(cx - 50, 160); ctx.lineTo(cx - 32, 160);
    ctx.stroke();
    ctx.fillStyle = '#fbbf24'; ctx.textAlign = 'left';
    ctx.fillText(`Vin=${vin.toFixed(2)}V`, 10, 106);

    // Output wire
    const outCol = Vout > state.Vdd * 0.5 ? '#34d399' : '#38bdf8';
    ctx.strokeStyle = outCol; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(cx, 114); ctx.lineTo(w - 18, 114); ctx.stroke();
    ctx.fillStyle = outCol; ctx.textAlign = 'right';
    ctx.fillText(`Vout=${Vout.toFixed(2)}V`, w - 10, 104);
    ctx.fillStyle = '#fda4af';
    ctx.fillText(`Isc=${Isc.toFixed(1)}μA`, w - 10, 132);
  }

  function renderInvAndNand() {
    const sp = computeSpiceMetrics(state, specs);
    const vin = vinFrac * state.Vdd;
    container.querySelector('#sp-vin-val').textContent = `${vin.toFixed(2)} V`;
    container.querySelector('#sp-nm-tag').textContent = `NMH ${sp.inv.NMH_mV.toFixed(0)}mV · NML ${sp.inv.NML_mV.toFixed(0)}mV · FO4 ${sp.inv.t_pd_avg_ps.toFixed(2)}ps`;

    drawInvSchematic(sp, vin);

    // VTC Chart
    const vtcPts = [], iscPts = [];
    const curPt = sp.inv.evalVTC(vin);
    for (let i = 0; i <= 60; i++) {
      const v = (state.Vdd * i) / 60;
      const r = sp.inv.evalVTC(v);
      vtcPts.push([v, r.Vout]);
      iscPts.push([v, (r.Isc / Math.max(sp.inv.I_sc_peak_uA, 1)) * state.Vdd * 0.55]);
    }
    drawLineChart(container.querySelector('#sp-inv-vtc'), {
      xMin: 0, xMax: state.Vdd, yMin: 0, yMax: state.Vdd,
      title: 'VTC & 단락전류 I_sc',
      xLabel: 'V_in (V)', yLabel: 'V_out (V)',
      refLines: [{ x: sp.inv.V_M, color: PALETTE.muted, label: `VM=${sp.inv.V_M.toFixed(2)}V` }],
      series: [
        { label: 'V_out(V_in)', color: PALETTE.cyan, points: vtcPts, width: 2.5 },
        { label: 'I_sc (scaled)', color: PALETTE.rose, points: iscPts, width: 1.8, fill: 'rgba(251,113,133,0.16)' }
      ],
      markers: [{ x: vin, y: curPt.Vout, color: PALETTE.amber, label: `(${vin.toFixed(2)}, ${curPt.Vout.toFixed(2)})` }]
    });

    // Transient Switching Waveform (0 -> 80 ps)
    const vinW = [], voutW = [], iscW = [];
    const tFall = sp.inv.t_pHL_ps;
    const tRise = sp.inv.t_pLH_ps;
    for (let t = 0; t <= 80; t += 1) {
      let vi = 0;
      if (t < 15) vi = 0;
      else if (t < 20) vi = state.Vdd * ((t - 15) / 5);
      else if (t < 50) vi = state.Vdd;
      else if (t < 55) vi = state.Vdd * (1 - (t - 50) / 5);
      else vi = 0;

      // Smooth RC-like inverter response delayed by t_pHL / t_pLH
      const voFall = state.Vdd / (1 + Math.exp((t - (17.5 + tFall)) / (tFall * 0.22)));
      const voRise = state.Vdd / (1 + Math.exp(-(t - (52.5 + tRise)) / (tRise * 0.22)));
      const vo = t < 40 ? voFall : voRise;
      const isc = sp.inv.evalVTC(vi).Isc / Math.max(sp.inv.I_sc_peak_uA, 1) * state.Vdd * 0.45;
      vinW.push([t, vi]);
      voutW.push([t, vo]);
      iscW.push([t, isc]);
    }
    drawLineChart(container.querySelector('#sp-inv-tran'), {
      xMin: 0, xMax: 80, yMin: 0, yMax: state.Vdd * 1.08,
      title: `과도 응답 (t_pHL=${tFall.toFixed(1)}ps, t_pLH=${tRise.toFixed(1)}ps)`,
      xLabel: '시간 t (ps)', yLabel: '전압 (V)',
      xFormat: (v) => `${v.toFixed(0)}`,
      series: [
        { label: 'V_in', color: PALETTE.amber, points: vinW, width: 1.8, dash: [5, 3] },
        { label: 'V_out', color: PALETTE.emerald, points: voutW, width: 2.5 },
        { label: 'I_sc', color: PALETTE.rose, points: iscW, width: 1.5 }
      ]
    });

    // NAND2_X1 Schematic & Stack Effect
    const key = `${nandA}${nandB}`;
    const stInfo = specs.spice.circuit_simulations.nand2_x1.input_states[key];
    const yHigh = !(nandA && nandB);
    const { ctx, w, h } = setupCanvas(container.querySelector('#sp-nand-schem'), null, 225);
    ctx.fillStyle = '#070c17'; ctx.fillRect(0, 0, w, h);

    const cx = w * 0.5;
    // VDD & VSS
    ctx.strokeStyle = '#10b981'; ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(cx - 110, 20); ctx.lineTo(cx + 110, 20); ctx.stroke();
    ctx.fillStyle = '#6ee7b7'; ctx.font = 'bold 10px ui-monospace, monospace'; ctx.textAlign = 'center';
    ctx.fillText('VDD (Ru BPR)', cx, 13);

    ctx.strokeStyle = '#64748b'; ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.moveTo(cx - 110, h - 18); ctx.lineTo(cx + 110, h - 18); ctx.stroke();
    ctx.fillStyle = '#94a3b8'; ctx.fillText('VSS (Ru BPR)', cx, h - 5);

    const boxFET = (x, y, lbl, on, col) => {
      ctx.fillStyle = on ? `${col}32` : 'rgba(30,41,59,0.55)';
      ctx.strokeStyle = on ? col : '#475569';
      ctx.lineWidth = on ? 2.2 : 1.2;
      ctx.beginPath(); ctx.roundRect(x - 36, y - 17, 72, 34, 6); ctx.fill(); ctx.stroke();
      ctx.fillStyle = on ? '#fff' : '#94a3b8'; ctx.font = 'bold 10px ui-monospace, monospace';
      ctx.fillText(`${lbl} ${on ? 'ON' : 'OFF'}`, x, y + 4);
    };

    // Parallel PMOS A & B
    const pA = nandA === 0, pB = nandB === 0, nA = nandA === 1, nB = nandB === 1;
    ctx.strokeStyle = pA ? '#f472b6' : '#475569'; ctx.lineWidth = pA ? 2.2 : 1.3;
    ctx.beginPath(); ctx.moveTo(cx - 56, 20); ctx.lineTo(cx - 56, 94); ctx.stroke();
    ctx.strokeStyle = pB ? '#f472b6' : '#475569'; ctx.lineWidth = pB ? 2.2 : 1.3;
    ctx.beginPath(); ctx.moveTo(cx + 56, 20); ctx.lineTo(cx + 56, 94); ctx.stroke();
    // Output bus
    ctx.strokeStyle = yHigh ? '#34d399' : '#38bdf8'; ctx.lineWidth = 2.6;
    ctx.beginPath(); ctx.moveTo(cx - 56, 94); ctx.lineTo(cx + 115, 94); ctx.stroke();
    ctx.fillStyle = yHigh ? '#34d399' : '#38bdf8'; ctx.font = 'bold 11.5px ui-monospace, monospace'; ctx.textAlign = 'right';
    ctx.fillText(`Y = ${yHigh ? '1 (' + state.Vdd.toFixed(2) + 'V)' : '0 (0.00V)'}`, w - 12, 88);

    // Series NMOS A & B
    ctx.strokeStyle = (nA && nB) ? '#22d3ee' : '#475569'; ctx.lineWidth = (nA && nB) ? 2.4 : 1.4;
    ctx.beginPath(); ctx.moveTo(cx, 94); ctx.lineTo(cx, h - 18); ctx.stroke();

    boxFET(cx - 56, 56, 'pFET A', pA, '#f472b6');
    boxFET(cx + 56, 56, 'pFET B', pB, '#f472b6');
    boxFET(cx, 128, 'nFET A', nA, '#22d3ee');
    boxFET(cx, 174, 'nFET B', nB, '#22d3ee');

    // Internal node Vx label
    ctx.fillStyle = '#fbbf24'; ctx.font = 'bold 10px ui-monospace, monospace'; ctx.textAlign = 'left';
    ctx.fillText(`INT Node Vx = ${(stInfo.internal_node_V * (state.Vdd / 0.70) * 1000).toFixed(1)} mV`, cx + 44, 155);

    const curLeak = key === '00' ? sp.nand2.leakage_00_nW : key === '01' ? sp.nand2.leakage_01_nW : key === '10' ? sp.nand2.leakage_10_nW : sp.nand2.leakage_11_nW;
    container.querySelector('#sp-nand-info').innerHTML = `
      <b>상태 (${key}) → 출력 Y = ${yHigh ? '1' : '0'} · 정적 누설전력: <span class="mono" style="color:#fbbf24">${curLeak.toFixed(4)} nW</span></b>
      ${key === '00' ? ' <span class="tag tag-pass">Stack Effect 5.74× 저감 (vs 01) · 11.48× (vs 11)</span>' : ''}<br/>
      <span style="font-size:11.5px;color:#cbd5e1">${stInfo.note_ko}</span>
    `;
    container.querySelector('#sp-nand-a').textContent = `A = ${nandA} (${nandA ? 'HIGH' : 'LOW'})`;
    container.querySelector('#sp-nand-b').textContent = `B = ${nandB} (${nandB ? 'HIGH' : 'LOW'})`;

    // RO15 Sweep Chart (Vdd sweep)
    const vddPts = [];
    for (let v = 0.50; v <= 0.851; v += 0.05) {
      const m = computeSpiceMetrics({ ...state, Vdd: v }, specs);
      vddPts.push([v, m.ro15.f_GHz]);
    }
    drawLineChart(container.querySelector('#sp-ro-sweep'), {
      xMin: 0.50, xMax: 0.85, yMin: 0, yMax: Math.max(9.5, vddPts[vddPts.length - 1][1] * 1.15),
      title: 'RO15 발진 주파수 vs V_DD',
      xLabel: 'V_DD (V)', yLabel: '주파수 f (GHz)',
      series: [{ label: `${state.W_ns}nm ${state.Vt_flavor}`, color: PALETTE.pink, points: vddPts, width: 2.5, markers: true }],
      markers: [{ x: state.Vdd, y: sp.ro15.f_GHz, color: PALETTE.amber, label: `${sp.ro15.f_GHz.toFixed(2)} GHz` }]
    });

    container.querySelector('#sp-ro-tag').textContent = `${sp.ro15.f_GHz.toFixed(2)} GHz · t_stage ${sp.ro15.t_stage_FO1_ps.toFixed(2)} ps`;
    container.querySelector('#sp-ro-metrics').innerHTML = `
      <div class="mini-box"><div class="lbl">FO1 주파수 / 지연</div><div class="val" style="color:#f472b6">${sp.ro15.f_GHz.toFixed(2)} GHz / ${sp.ro15.t_stage_FO1_ps.toFixed(2)} ps</div></div>
      <div class="mini-box"><div class="lbl">FO3 주파수 / 지연</div><div class="val">${sp.ro15.f_FO3_GHz.toFixed(2)} GHz / ${sp.ro15.t_stage_FO3_ps.toFixed(2)} ps</div></div>
      <div class="mini-box"><div class="lbl">스위칭 에너지</div><div class="val" style="color:#22d3ee">${sp.ro15.energy_per_switch_fJ.toFixed(3)} fJ</div></div>
      <div class="mini-box"><div class="lbl">누설 / 동적 전력</div><div class="val" style="color:#fbbf24">${sp.ro15.leakage_power_nW.toFixed(2)} nW / ${sp.ro15.active_power_uW.toFixed(1)} μW</div></div>
    `;

    // PEX Table
    const pex = specs.spice.pex_pdn_comparison;
    const f = pex.frontside_pdn, b = pex.bspdn_powervia_ru_bpr, g = pex.quantified_gains;
    container.querySelector('#sp-pdn-badge').textContent = `현재 선택: ${state.pdnMode} (IR ${sp.irDrop_mV.toFixed(1)} mV)`;
    container.querySelector('#sp-pex-table').innerHTML = `
      <thead><tr><th>PEX / PDN 지표</th><th>Frontside PDN</th><th>BSPDN (PowerVia+Ru BPR)</th><th>개선율</th></tr></thead>
      <tbody>
        <tr class="${state.pdnMode === 'BSPDN' ? 'row-highlight' : ''}"><td>IR-Drop (mV / %V<sub>DD</sub>)</td><td class="mono">${f.ir_drop_mV} mV (${f.ir_drop_pct_of_Vdd}%)</td><td class="mono" style="color:#34d399">${b.ir_drop_mV} mV (${b.ir_drop_pct_of_Vdd}%)</td><td class="mono" style="color:#34d399">-${g.ir_drop_reduction_pct}%</td></tr>
        <tr><td>파워 레일 저항 (Ω/μm)</td><td class="mono">${f.power_rail_resistance_Ohm_per_um}</td><td class="mono" style="color:#34d399">${b.power_rail_resistance_Ohm_per_um}</td><td class="mono" style="color:#34d399">-${g.power_rail_resistance_reduction_pct}%</td></tr>
        <tr><td>M0/M1 RC 지연 (ps/μm)</td><td class="mono">${f.m0_m1_rc_delay_ps_per_um}</td><td class="mono" style="color:#34d399">${b.m0_m1_rc_delay_ps_per_um}</td><td class="mono" style="color:#34d399">-${g.m0_m1_rc_delay_reduction_pct}%</td></tr>
        <tr><td>6T 가용 M0 신호 트랙</td><td class="mono">4 Tracks</td><td class="mono" style="color:#34d399">6 Tracks (전면 100%)</td><td class="mono" style="color:#34d399">+${g.signal_track_availability_gain_pct_at_6T}%</td></tr>
        <tr><td>RO15 실효 주파수</td><td class="mono">${f.ro15_effective_f_GHz.toFixed(2)} GHz</td><td class="mono" style="color:#34d399">${b.ro15_effective_f_GHz.toFixed(2)} GHz</td><td class="mono" style="color:#34d399">+${g.ro15_effective_frequency_improvement_pct}%</td></tr>
      </tbody>
    `;

    // BSIM-CMG Card
    const cardList = cardType === 'nfet' ? specs.spice.bsim_cmg_compact_model.nfet_svt : specs.spice.bsim_cmg_compact_model.pfet_svt;
    container.querySelector('#sp-card-tbody').innerHTML = cardList.map((p) => `
      <tr>
        <td class="mono" style="color:#22d3ee;font-weight:700">${p.name}</td>
        <td class="mono">${p.value}</td>
        <td class="mono" style="color:#94a3b8">${p.unit}</td>
        <td style="font-size:11.5px">${p.description_ko}</td>
      </tr>
    `).join('');
  }

  function animateRing() {
    const sp = computeSpiceMetrics(state, specs);
    roPhase = (roPhase + 0.015 * (sp.ro15.f_GHz / 5.2)) % 15;
    const { ctx, w, h } = setupCanvas(container.querySelector('#sp-ro-ring'), null, 225);
    ctx.fillStyle = '#070c17'; ctx.fillRect(0, 0, w, h);

    const cx = w / 2, cy = h / 2, R = Math.min(w, h) * 0.36;
    ctx.strokeStyle = 'rgba(148,163,184,0.28)';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();

    for (let i = 0; i < 15; i++) {
      const ang = (i / 15) * Math.PI * 2 - Math.PI / 2;
      const x = cx + Math.cos(ang) * R;
      const y = cy + Math.sin(ang) * R;
      const dist = Math.min(Math.abs(i - roPhase), 15 - Math.abs(i - roPhase));
      const glow = Math.max(0, 1 - dist / 2.2);

      ctx.fillStyle = glow > 0.2 ? `rgba(244,114,182,${0.35 + 0.65 * glow})` : '#1e293b';
      ctx.strokeStyle = glow > 0.2 ? '#f472b6' : '#475569';
      ctx.lineWidth = 1.6;
      if (glow > 0.4) { ctx.shadowColor = '#f472b6'; ctx.shadowBlur = 10; }
      ctx.beginPath(); ctx.arc(x, y, 8.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.shadowBlur = 0;

      ctx.fillStyle = glow > 0.4 ? '#fff' : '#94a3b8';
      ctx.font = 'bold 8.5px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(String(i + 1), x, y + 3);
    }

    ctx.fillStyle = '#f1f5f9'; ctx.font = 'bold 14px ui-monospace, monospace'; ctx.textAlign = 'center';
    ctx.fillText(`${sp.ro15.f_GHz.toFixed(2)} GHz`, cx, cy - 2);
    ctx.fillStyle = '#94a3b8'; ctx.font = '10px ui-monospace, monospace';
    ctx.fillText(`15-Stage FO1`, cx, cy + 14);

    rafId = requestAnimationFrame(animateRing);
  }

  // Wiring
  container.querySelector('#sp-vin').addEventListener('input', (e) => {
    vinFrac = Number(e.target.value);
    renderInvAndNand();
  });
  container.querySelector('#sp-nand-a').addEventListener('click', () => {
    nandA = 1 - nandA;
    renderInvAndNand();
  });
  container.querySelector('#sp-nand-b').addEventListener('click', () => {
    nandB = 1 - nandB;
    renderInvAndNand();
  });
  container.querySelectorAll('#sp-card-sel .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      cardType = b.dataset.val;
      container.querySelectorAll('#sp-card-sel .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.val === cardType));
      renderInvAndNand();
    });
  });

  renderInvAndNand();
  animateRing();

  return {
    update(nextState) {
      state = { ...nextState };
      renderInvAndNand();
    },
    cleanup() {
      if (rafId) cancelAnimationFrame(rafId);
    }
  };
}
