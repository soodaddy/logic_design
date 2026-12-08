import { drawLineChart, setupCanvas, PALETTE } from '../chart_utils.js';
import { computeDeviceMetrics, computeWavefunction1D } from '../physics_engine.js';

export function mountDevice(container, initState, specs) {
  let state = { ...initState };

  container.innerHTML = `
    <div class="grid-2">
      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">GAA 연속 폭(W<sub>ns</sub>) 변조 vs FinFET 이산 Fin 양자화</div>
            <div class="panel-subtitle">동일 6T 셀 내 FinFET의 계단식(1/2/3-Fin) 한계 대비 GAA 나노시트의 연속 W<sub>eff</sub> 조절</div>
          </div>
          <span class="tag tag-cyan" id="dv-weff-tag">W_eff = 180 nm</span>
        </div>
        <div class="canvas-wrap"><canvas id="dv-weff-chart" height="250"></canvas></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">양자 구속(Quantum Confinement) 파동함수 |ψ(z)|² &amp; ΔV<sub>th,QM</sub></div>
            <div class="panel-subtitle">T<sub>si</sub>(4~7nm) 박막화 시 바닥 서브밴드 에너지 상승 및 반전 전하 중심(z<sub>cent</sub>) 이동</div>
          </div>
          <span class="tag tag-violet" id="dv-qm-tag">z_cent = 0.95 nm</span>
        </div>
        <div class="canvas-wrap"><canvas id="dv-qm-chart" height="250"></canvas></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">게이트 길이(L<sub>g</sub>) 스케일링에 따른 SS &amp; DIBL (단채널 효과)</div>
            <div class="panel-subtitle">300K 열역학 볼츠만 한계(60 mV/dec) 준수 및 Natural Length λ<sub>GAA</sub> 제어력</div>
          </div>
          <span class="tag tag-pass" id="dv-lam-tag">λ = 2.96 nm · Lg/λ = 4.06</span>
        </div>
        <div class="canvas-wrap"><canvas id="dv-sce-chart" height="250"></canvas></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">Multi-V<sub>t</sub> 유효 일함수(eWF) &amp; La/Al 다이폴 밴드 정렬</div>
            <div class="panel-subtitle">시트 간 6.0nm 협소 공간(T<sub>sus</sub>=10nm − 유전체 4nm) 극복을 위한 체적 비점유형 다이폴</div>
          </div>
          <span class="tag tag-warn" id="dv-vt-tag">SVT</span>
        </div>
        <div class="canvas-wrap"><canvas id="dv-band-canvas" height="250"></canvas></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">3중 정규화(Total / W<sub>eff</sub> / W<sub>ns</sub>) 정밀 소자 계측표</div>
          <span class="tag tag-cyan">실시간 물리 엔진 동기화</span>
        </div>
        <div class="data-table-wrap">
          <table class="data-table">
            <thead>
              <tr><th>지표</th><th>절대 (Stack)</th><th>W<sub>eff,rect</sub> 기준</th><th>W<sub>eff,round</sub> 기준</th><th>Footprint W<sub>ns</sub></th></tr>
            </thead>
            <tbody id="dv-norm-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">채널 결정면 (100)/(110) 비율 &amp; Multi-V<sub>t</sub> 특성 비교</div>
          <span class="tag tag-pink">nFET Si:P Tensile / pFET SiGe:B Compressive</span>
        </div>
        <div id="dv-orient-bar" class="callout"></div>
        <div class="data-table-wrap">
          <table class="data-table">
            <thead>
              <tr><th>Flavor</th><th>ΔV<sub>t</sub></th><th>V<sub>th,n</sub> / V<sub>th,p</sub></th><th>eWF<sub>n</sub> / eWF<sub>p</sub></th><th>I<sub>on,n</sub> (μA/μm)</th><th>I<sub>off,n</sub> (nA/μm)</th></tr>
            </thead>
            <tbody id="dv-vt-tbody"></tbody>
          </table>
        </div>
      </div>
    </div>
  `;

  function render() {
    const dev = computeDeviceMetrics(state, specs);
    container.querySelector('#dv-weff-tag').textContent = `W_eff = ${dev.W_eff_rect_nm.toFixed(0)} nm (둥근 ${dev.W_eff_rounded_nm.toFixed(1)} nm)`;
    container.querySelector('#dv-qm-tag').textContent = `ΔE₀=${dev.deltaE0_meV.toFixed(1)}meV · z_cent=${dev.z_cent_nm.toFixed(2)}nm`;
    container.querySelector('#dv-lam-tag').textContent = `λ=${dev.lambda_nm.toFixed(2)}nm · Lg/λ=${dev.Lg_over_lambda.toFixed(2)}`;
    container.querySelector('#dv-vt-tag').textContent = `${state.Vt_flavor} (eWF ${dev.eWF_n_eV.toFixed(3)} / ${dev.eWF_p_eV.toFixed(3)} eV)`;

    // 1. GAA continuous W_ns vs FinFET discrete Fin staircase
    const gaaPts = [];
    const finPts = [];
    for (let w = 10; w <= 42; w += 1) {
      gaaPts.push([w, state.N_sheet * 2 * (w + state.T_si)]);
      // FinFET discrete quantization: 1-Fin (<20nm footprint), 2-Fin (20~36nm), 3-Fin (>36nm), each fin ~92nm perimeter
      const fins = w < 20 ? 1 : (w < 36 ? 2 : 3);
      finPts.push([w, fins * 92]);
    }
    drawLineChart(container.querySelector('#dv-weff-chart'), {
      xMin: 10, xMax: 42, yMin: 60, yMax: 360,
      xLabel: 'Active Footprint 폭 W_ns (nm)', yLabel: '유효 채널 폭 W_eff (nm)',
      xFormat: (v) => `${v.toFixed(0)}`, yFormat: (v) => `${v.toFixed(0)}`,
      series: [
        { label: `GAA ${state.N_sheet}-Stack (연속)`, color: PALETTE.cyan, points: gaaPts, width: 2.5 },
        { label: 'FinFET 1/2/3-Fin (이산 계단)', color: PALETTE.amber, points: finPts, width: 2, dash: [6, 3] }
      ],
      markers: [{ x: state.W_ns, y: dev.W_eff_rect_nm, color: PALETTE.cyan, label: `현재 (${state.W_ns}nm → ${dev.W_eff_rect_nm.toFixed(0)}nm)` }]
    });

    // 2. Quantum Wavefunction |ψ(z)|² across T_si (compare low Vg vs current Vg)
    const psiLow = [], psiCur = [];
    const steps = 60;
    for (let i = 0; i <= steps; i++) {
      const z = (state.T_si * i) / steps;
      psiLow.push([z, computeWavefunction1D(z, state.T_si, 0.0)]);
      psiCur.push([z, computeWavefunction1D(z, state.T_si, state.Vg)]);
    }
    drawLineChart(container.querySelector('#dv-qm-chart'), {
      xMin: 0, xMax: state.T_si, yMin: 0, yMax: 1.55,
      xLabel: `나노시트 두께 방향 위치 z (0 ~ ${state.T_si.toFixed(1)} nm, Si/SiO2 계면)`,
      yLabel: '양자 전하 확률 밀도 |ψ(z)|² (a.u.)',
      xFormat: (v) => `${v.toFixed(1)}`, yFormat: (v) => `${v.toFixed(1)}`,
      refLines: [
        { x: dev.z_cent_nm, color: PALETTE.violet, label: `z_cent=${dev.z_cent_nm.toFixed(2)}nm` },
        { x: state.T_si - dev.z_cent_nm, color: PALETTE.violet }
      ],
      series: [
        { label: `Vg=${state.Vg.toFixed(2)}V (현재 반전)`, color: PALETTE.cyan, points: psiCur, width: 2.4, fill: 'rgba(34,211,238,0.16)' },
        { label: 'Vg=0.00V (볼륨 중심 피크)', color: PALETTE.muted, points: psiLow, width: 1.8, dash: [5, 3] }
      ]
    });

    // 3. SS & DIBL vs Lg
    const ssPts = [], diblPts = [];
    for (let lg = 10; lg <= 20; lg += 0.5) {
      const m = computeDeviceMetrics({ ...state, Lg: lg }, specs);
      ssPts.push([lg, m.SS_mV_dec]);
      diblPts.push([lg, m.DIBL_mV_V]);
    }
    drawLineChart(container.querySelector('#dv-sce-chart'), {
      xMin: 10, xMax: 20, yMin: 0, yMax: 95,
      xLabel: '게이트 길이 L_g (nm)', yLabel: 'SS (mV/dec) · DIBL (mV/V)',
      xFormat: (v) => `${v.toFixed(0)}`, yFormat: (v) => `${v.toFixed(0)}`,
      refLines: [{ y: 60.0, color: PALETTE.rose, label: '60 mV/dec 열역학 한계 @300K' }],
      series: [
        { label: 'SS (mV/dec)', color: PALETTE.cyan, points: ssPts, width: 2.4 },
        { label: 'DIBL (mV/V)', color: PALETTE.amber, points: diblPts, width: 2.2 }
      ],
      markers: [
        { x: state.Lg, y: dev.SS_mV_dec, color: PALETTE.cyan, label: `SS ${dev.SS_mV_dec.toFixed(1)}` },
        { x: state.Lg, y: dev.DIBL_mV_V, color: PALETTE.amber, label: `DIBL ${dev.DIBL_mV_V.toFixed(1)}` }
      ]
    });

    // 4. Multi-Vt Energy Band Diagram Canvas
    const { ctx, w, h } = setupCanvas(container.querySelector('#dv-band-canvas'), null, 250);
    ctx.fillStyle = '#070c17';
    ctx.fillRect(0, 0, w, h);

    // Energy axis: 4.05 eV (Ec) to 5.17 eV (Ev), mapped top->bottom
    const eTop = 3.95, eBot = 5.30;
    const ey = (ev) => 28 + ((ev - eTop) / (eBot - eTop)) * (h - 56);

    // Silicon Conduction & Valence bands
    ctx.fillStyle = 'rgba(34,211,238,0.12)';
    ctx.fillRect(46, 12, w - 66, ey(4.05) - 12);
    ctx.fillStyle = 'rgba(244,114,182,0.12)';
    ctx.fillRect(46, ey(5.17), w - 66, h - 14 - ey(5.17));

    ctx.strokeStyle = '#22d3ee'; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(46, ey(4.05)); ctx.lineTo(w - 20, ey(4.05)); ctx.stroke();
    ctx.strokeStyle = '#f472b6';
    ctx.beginPath(); ctx.moveTo(46, ey(5.17)); ctx.lineTo(w - 20, ey(5.17)); ctx.stroke();
    ctx.strokeStyle = 'rgba(148,163,184,0.35)'; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(46, ey(4.61)); ctx.lineTo(w - 20, ey(4.61)); ctx.stroke();
    ctx.setLineDash([]);

    ctx.font = '10px ui-monospace, monospace';
    ctx.fillStyle = '#67e8f9'; ctx.textAlign = 'left'; ctx.fillText('Si Ec (4.05 eV)', 50, ey(4.05) - 4);
    ctx.fillStyle = '#94a3b8'; ctx.fillText('Midgap (4.61 eV)', 50, ey(4.61) - 4);
    ctx.fillStyle = '#f9a8d4'; ctx.fillText('Si Ev (5.17 eV)', 50, ey(5.17) + 12);

    const flavors = ['HVT', 'SVT', 'LVT', 'ULVT'];
    const ewfN = [4.460, 4.380, 4.325, 4.275];
    const ewfP = [4.775, 4.855, 4.910, 4.960];
    const colW = (w - 130) / 4;

    flavors.forEach((fl, idx) => {
      const cx = 105 + idx * colW + colW / 2;
      const isSel = fl === state.Vt_flavor;
      if (isSel) {
        ctx.fillStyle = 'rgba(34,211,238,0.10)';
        ctx.fillRect(cx - colW * 0.42, 22, colW * 0.84, h - 40);
        ctx.strokeStyle = 'rgba(34,211,238,0.45)';
        ctx.strokeRect(cx - colW * 0.42, 22, colW * 0.84, h - 40);
      }
      // nFET eWF marker
      const yn = ey(ewfN[idx]);
      ctx.fillStyle = '#22d3ee';
      ctx.fillRect(cx - 22, yn - 3, 44, 6);
      ctx.fillStyle = '#e0f2fe'; ctx.textAlign = 'center';
      ctx.fillText(`${ewfN[idx].toFixed(3)}`, cx, yn - 7);

      // pFET eWF marker
      const yp = ey(ewfP[idx]);
      ctx.fillStyle = '#f472b6';
      ctx.fillRect(cx - 22, yp - 3, 44, 6);
      ctx.fillStyle = '#fce7f3';
      ctx.fillText(`${ewfP[idx].toFixed(3)}`, cx, yp + 15);

      ctx.fillStyle = isSel ? '#fbbf24' : '#cbd5e1';
      ctx.font = isSel ? 'bold 11px ui-monospace, monospace' : '10.5px ui-monospace, monospace';
      ctx.fillText(fl, cx, h - 6);
      ctx.font = '10px ui-monospace, monospace';
    });

    // 5. Triple-Normalized Precision Table
    container.querySelector('#dv-norm-tbody').innerHTML = `
      <tr><td><b>I<sub>on,n</sub> (nFET)</b></td><td class="mono">${dev.Ion_n_stack_uA.toFixed(2)} μA</td><td class="mono" style="color:#22d3ee">${dev.Ion_n_rect_uA_um.toFixed(1)} μA/μm</td><td class="mono">${dev.Ion_n_rounded_uA_um.toFixed(1)} μA/μm</td><td class="mono">${dev.Ion_n_Wns_uA_um.toFixed(0)} μA/μm</td></tr>
      <tr><td><b>I<sub>on,p</sub> (pFET)</b></td><td class="mono">${dev.Ion_p_stack_uA.toFixed(2)} μA</td><td class="mono" style="color:#f472b6">${dev.Ion_p_rect_uA_um.toFixed(1)} μA/μm</td><td class="mono">${dev.Ion_p_rounded_uA_um.toFixed(1)} μA/μm</td><td class="mono">${dev.Ion_p_Wns_uA_um.toFixed(0)} μA/μm</td></tr>
      <tr><td><b>I<sub>off,n</sub> (누설)</b></td><td class="mono">${dev.Ioff_n_stack_nA.toFixed(3)} nA</td><td class="mono" style="color:#fbbf24">${dev.Ioff_n_rect_nA_um.toFixed(2)} nA/μm</td><td class="mono">${dev.Ioff_n_rounded_nA_um.toFixed(2)} nA/μm</td><td class="mono">${dev.Ioff_n_Wns_nA_um.toFixed(2)} nA/μm</td></tr>
      <tr><td><b>C<sub>gg</sub> (총 게이트)</b></td><td class="mono">${dev.C_gg_aF.toFixed(2)} aF</td><td class="mono" style="color:#a78bfa">${dev.C_gg_per_Weff_rect_fF_um.toFixed(3)} fF/μm</td><td class="mono">${dev.C_gg_per_Weff_rounded_fF_um.toFixed(3)} fF/μm</td><td class="mono">${dev.C_gg_per_Wns_fF_um.toFixed(2)} fF/μm</td></tr>
      <tr><td><b>C<sub>ox</sub> / C<sub>para</sub></b></td><td class="mono">${dev.C_ox_aF.toFixed(1)} / ${dev.C_para_aF.toFixed(1)} aF</td><td class="mono" colspan="3">C<sub>ov</sub>=${dev.C_ov_aF.toFixed(1)} + C<sub>isp</sub>=${dev.C_isp_aF.toFixed(1)} + C<sub>fringe</sub>=${dev.C_fringe_aF.toFixed(1)} aF · R<sub>sd</sub>=${dev.Rsd_n_ohm_um.toFixed(0)}/${dev.Rsd_p_ohm_um.toFixed(0)} Ω·μm</td></tr>
    `;

    // 6. Orientation & Multi-Vt table
    container.querySelector('#dv-orient-bar').innerHTML = `
      <b>채널 결정면 비율 (W<sub>ns</sub>=${state.W_ns}nm, T<sub>si</sub>=${state.T_si.toFixed(1)}nm):</b>
      상·하면 <code>(100)</code> <b>${(dev.f100 * 100).toFixed(1)}%</b> (nFET 전자 이동도 우세 + Si:P 인장응력) ·
      측면 <code>(110)</code> <b>${(dev.f110 * 100).toFixed(1)}%</b> (pFET 정공 이동도 보강 + SiGe:B 압축응력) ·
      P/N 구동비 <b>${(dev.Ion_p_rect_uA_um / dev.Ion_n_rect_uA_um).toFixed(3)}</b>
    `;

    const vtMap = { HVT: '+80 mV', SVT: '0 mV', LVT: '-55 mV', ULVT: '-105 mV' };
    container.querySelector('#dv-vt-tbody').innerHTML = flavors.map((fl) => {
      const m = computeDeviceMetrics({ ...state, Vt_flavor: fl }, specs);
      return `<tr class="${fl === state.Vt_flavor ? 'row-highlight' : ''}">
        <td class="mono"><b>${fl}</b></td>
        <td class="mono">${vtMap[fl]}</td>
        <td class="mono">${m.Vth_n_V.toFixed(3)} / ${m.Vth_p_V.toFixed(3)} V</td>
        <td class="mono">${m.eWF_n_eV.toFixed(3)} / ${m.eWF_p_eV.toFixed(3)}</td>
        <td class="mono" style="color:#22d3ee">${m.Ion_n_rect_uA_um.toFixed(1)}</td>
        <td class="mono" style="color:#fbbf24">${m.Ioff_n_rect_nA_um >= 10 ? m.Ioff_n_rect_nA_um.toFixed(1) : m.Ioff_n_rect_nA_um.toFixed(3)}</td>
      </tr>`;
    }).join('');
  }

  render();
  return {
    update(nextState) {
      state = { ...nextState };
      render();
    }
  };
}
