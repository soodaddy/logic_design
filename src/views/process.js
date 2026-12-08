import { setupCanvas } from '../chart_utils.js';

export function mountProcess(container, initState, specs) {
  let state = { ...initState };
  const steps = specs.process.process_flow;
  const comparisons = specs.process.finfet_vs_gaa_process_comparison.comparison_items;
  let currentIdx = 9; // default to complete step 10 so full GAA is visible immediately, user can play from 1
  let playTimer = null;

  container.innerHTML = `
    <div class="panel">
      <div class="panel-header">
        <div>
          <div class="panel-title">10단계 2nm GAA Nanosheet 공정 플로우 시뮬레이터 <span class="tag tag-warn">FEOL → MOL → BSPDN</span></div>
          <div class="panel-subtitle">단계를 클릭하거나 자동 재생하면 X-Z(채널 방향) 및 Y-Z(시트 적층 방향) 이중 단면이 실시간 적층·식각·릴리즈됩니다.</div>
        </div>
        <div class="toolbar">
          <button id="pr-prev" class="btn-outline">◀ 이전 단계</button>
          <button id="pr-play" class="btn-primary">▶ 1→10 자동 재생</button>
          <button id="pr-next" class="btn-outline">다음 단계 ▶</button>
        </div>
      </div>
      <div class="step-timeline" id="pr-timeline"></div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">X-Z 단면 (Source – Inner Spacer – Channel – Drain)</div>
          <span class="tag tag-cyan" id="pr-step-badge">STEP 10</span>
        </div>
        <div class="canvas-wrap"><canvas id="pr-xz-canvas" height="290"></canvas></div>
      </div>
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">Y-Z 단면 (3단 나노시트 적층 &amp; 360° 게이트 감쌈)</div>
          <span class="tag tag-violet" id="pr-mod-badge">MOL/BSPDN</span>
        </div>
        <div class="canvas-wrap"><canvas id="pr-yz-canvas" height="290"></canvas></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="panel" id="pr-detail-panel"></div>
      <div class="panel" id="pr-risk-panel"></div>
    </div>

    <div class="panel">
      <div class="panel-header">
        <div>
          <div class="panel-title">FinFET (5nm/3nm급) vs GAA Nanosheet (2nm급) 공정 난이도 및 차별점 비교</div>
          <div class="panel-subtitle">평균 공정 난이도: FinFET ${specs.process.finfet_vs_gaa_process_comparison.summary_metrics.avg_difficulty_finfet_1_to_10}/10 → GAA ${specs.process.finfet_vs_gaa_process_comparison.summary_metrics.avg_difficulty_gaa_1_to_10}/10</div>
        </div>
      </div>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>공정 영역</th>
              <th>FinFET (난이도)</th>
              <th>GAA Nanosheet 2nm (난이도)</th>
              <th>핵심 수율 리스크</th>
              <th>소자 / PPA 이점</th>
            </tr>
          </thead>
          <tbody>
            ${comparisons.map((c) => `
              <tr>
                <td><b>${c.category_ko}</b></td>
                <td><span class="tag">${c.finfet_5nm_3nm.difficulty_score_1_to_10}/10</span> ${c.finfet_5nm_3nm.method_ko}</td>
                <td><span class="tag tag-warn">${c.gaa_nanosheet_2nm.difficulty_score_1_to_10}/10</span> ${c.gaa_nanosheet_2nm.method_ko}</td>
                <td style="color:#fda4af">${c.yield_risk_ko}</td>
                <td style="color:#6ee7b7">${c.device_and_ppa_advantage_ko}</td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    </div>
  `;

  const tl = container.querySelector('#pr-timeline');
  tl.innerHTML = steps.map((s, idx) => `
    <button class="step-card" data-idx="${idx}">
      <div class="s-code">${s.code}</div>
      <div class="s-title">${s.step_id}. ${s.title_ko.split('(')[0].trim()}</div>
    </button>
  `).join('');

  function drawXZCrossSection(step) {
    const L = step.cross_section_layers;
    const { ctx, w, h } = setupCanvas(container.querySelector('#pr-xz-canvas'), null, 290);
    ctx.fillStyle = '#070c17';
    ctx.fillRect(0, 0, w, h);

    const mx = w * 0.5;
    const baseSubY = h - 55;
    const N = state.N_sheet;
    const sheetH = 14;
    const gapH = 18;
    const stackBotY = baseSubY - 18;
    const stackTopY = stackBotY - (N * sheetH + (N - 1) * gapH);
    const chHalfW = Math.max(44, state.Lg * 3.8);
    const ispW = 24;
    const sdW = 92;
    const activeLeft = mx - chHalfW - ispW - sdW;
    const activeW = 2 * (chHalfW + ispW + sdW);

    // Substrate or BSPDN
    if (L.bspdn_bm1 && L.bspdn_bm1 !== 'none') {
      ctx.fillStyle = '#065f46';
      ctx.fillRect(24, h - 28, w - 48, 18);
      ctx.fillStyle = '#6ee7b7';
      ctx.font = 'bold 10px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText('BSPDN Backside Metal (BM1 / PowerVia)', mx, h - 16);
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(24, baseSubY, w - 48, 26);
    } else {
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(24, baseSubY, w - 48, 44);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText('Si Wafer Substrate (100)', mx, baseSubY + 26);
    }

    // BDI layer
    if (L.bdi_layer === 'sacrificial_high_ge') {
      ctx.fillStyle = '#7c2d12';
      ctx.fillRect(activeLeft, stackBotY, activeW, 18);
      ctx.fillStyle = '#fdba74'; ctx.font = '9.5px ui-monospace, monospace'; ctx.textAlign = 'center';
      ctx.fillText('Sacrificial Si0.45Ge0.55 (BDI 전구층)', mx, stackBotY + 12);
    } else if (L.bdi_layer && L.bdi_layer !== 'none') {
      ctx.fillStyle = '#475569';
      ctx.fillRect(activeLeft, stackBotY, activeW, 18);
      ctx.fillStyle = '#e2e8f0'; ctx.font = '9.5px ui-monospace, monospace'; ctx.textAlign = 'center';
      ctx.fillText('Bottom Dielectric Isolation (BDI 10nm SiN/SiO2)', mx, stackBotY + 12);
    }

    // Channel & Superlattice region
    const hasRecess = L.sd_recess && L.sd_recess !== 'none';
    const hasEpi = L.sd_epi && L.sd_epi !== 'none';
    const hasIsp = L.inner_spacer_siocn && L.inner_spacer_siocn !== 'none';
    const released = Boolean(L.channel_released);
    const hasRMG = L.wfm_rmg_metal && L.wfm_rmg_metal !== 'none';

    const spanX0 = hasRecess ? mx - chHalfW - ispW : activeLeft;
    const spanW = hasRecess ? 2 * (chHalfW + ispW) : activeW;

    // Inter-sheet sacrificial SiGe or Cavity or RMG Metal
    for (let i = 0; i < N - 1; i++) {
      const gy = stackBotY - (i + 1) * sheetH - (i + 1) * gapH;
      if (hasRMG) {
        ctx.fillStyle = '#d97706';
        ctx.fillRect(mx - chHalfW, gy, 2 * chHalfW, gapH);
        // High-k + IL border
        ctx.strokeStyle = '#fde047';
        ctx.lineWidth = 2;
        ctx.strokeRect(mx - chHalfW + 1, gy + 1, 2 * chHalfW - 2, gapH - 2);
      } else if (!released) {
        ctx.fillStyle = '#b45309';
        const sigeX0 = hasIsp ? mx - chHalfW : spanX0;
        const sigeW = hasIsp ? 2 * chHalfW : spanW;
        ctx.fillRect(sigeX0, gy, sigeW, gapH);
      } else {
        // Released empty cavity before RMG
        ctx.strokeStyle = 'rgba(251,191,36,0.45)';
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(mx - chHalfW, gy, 2 * chHalfW, gapH);
        ctx.setLineDash([]);
      }

      // Inner Spacer SiOCN
      if (hasIsp) {
        ctx.fillStyle = '#8b5cf6';
        ctx.fillRect(mx - chHalfW - ispW, gy, ispW, gapH);
        ctx.fillRect(mx + chHalfW, gy, ispW, gapH);
      }
    }

    // Si Nanosheets
    for (let i = 0; i < N; i++) {
      const sy = stackBotY - (i + 1) * sheetH - i * gapH;
      ctx.fillStyle = '#22d3ee';
      ctx.beginPath();
      ctx.roundRect(spanX0, sy, spanW, sheetH, released ? 4 : 0);
      ctx.fill();
    }

    // S/D Epi
    if (hasEpi) {
      ctx.fillStyle = '#0284c7';
      ctx.fillRect(activeLeft, stackTopY - 4, sdW, stackBotY - stackTopY + 4);
      ctx.fillRect(mx + chHalfW + ispW, stackTopY - 4, sdW, stackBotY - stackTopY + 4);
      ctx.fillStyle = '#e0f2fe'; ctx.font = 'bold 10px ui-monospace, monospace'; ctx.textAlign = 'center';
      ctx.fillText('S/D Epi', activeLeft + sdW / 2, (stackTopY + stackBotY) / 2);
      ctx.fillText('S/D Epi', mx + chHalfW + ispW + sdW / 2, (stackTopY + stackBotY) / 2);
    } else if (hasRecess) {
      ctx.strokeStyle = 'rgba(56,189,248,0.4)';
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(activeLeft, stackTopY, sdW, stackBotY - stackTopY);
      ctx.strokeRect(mx + chHalfW + ispW, stackTopY, sdW, stackBotY - stackTopY);
      ctx.setLineDash([]);
    }

    // Outer Spacer + Dummy Gate OR RMG Gate Cap
    if (L.outer_spacer && L.outer_spacer !== 'none') {
      ctx.fillStyle = '#64748b';
      ctx.fillRect(mx - chHalfW - ispW, stackTopY - 52, ispW, 52);
      ctx.fillRect(mx + chHalfW, stackTopY - 52, ispW, 52);
    }
    if (hasRMG) {
      ctx.fillStyle = '#f59e0b';
      ctx.fillRect(mx - chHalfW, stackTopY - 52, 2 * chHalfW, 52);
      ctx.strokeStyle = '#fde047';
      ctx.lineWidth = 2;
      ctx.strokeRect(mx - chHalfW + 1, stackTopY - 51, 2 * chHalfW - 2, 50);
      ctx.fillStyle = '#0f172a'; ctx.font = 'bold 10px ui-monospace, monospace'; ctx.textAlign = 'center';
      ctx.fillText(`RMG (Lg=${state.Lg}nm)`, mx, stackTopY - 24);
    } else if (L.dummy_gate && L.dummy_gate !== 'none' && !String(L.dummy_gate).startsWith('removed')) {
      ctx.fillStyle = '#92400e';
      ctx.fillRect(mx - chHalfW, stackTopY - 52, 2 * chHalfW, 52);
      ctx.fillStyle = '#fef3c7'; ctx.font = 'bold 10px ui-monospace, monospace'; ctx.textAlign = 'center';
      ctx.fillText('Dummy Poly Gate', mx, stackTopY - 24);
    }

    // MOL Wrap-Around Contact (WAC) & Ru BPR nTSV
    if (L.mol_wac && L.mol_wac !== 'none') {
      ctx.fillStyle = '#cbd5e1';
      ctx.fillRect(activeLeft + 14, stackTopY - 46, sdW - 28, 42);
      ctx.fillRect(mx + chHalfW + ispW + 14, stackTopY - 46, sdW - 28, 42);
      ctx.fillStyle = '#0f172a'; ctx.font = 'bold 9.5px ui-monospace, monospace'; ctx.textAlign = 'center';
      ctx.fillText('WAC', activeLeft + sdW / 2, stackTopY - 22);
      ctx.fillText('WAC', mx + chHalfW + ispW + sdW / 2, stackTopY - 22);
    }
    if (L.ru_bpr && L.ru_bpr !== 'none') {
      ctx.fillStyle = '#10b981';
      ctx.fillRect(activeLeft - 18, baseSubY - 12, 14, 42);
      ctx.fillStyle = '#6ee7b7'; ctx.font = '9px ui-monospace, monospace'; ctx.textAlign = 'left';
      ctx.fillText('Ru BPR', activeLeft - 24, baseSubY - 16);
    }

    // Dimension callout
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '10.5px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`Step ${step.step_id}/10 · CPP=45nm · Lg=${state.Lg}nm · L_isp=5nm`, 12, 18);
  }

  function drawYZCrossSection(step) {
    const L = step.cross_section_layers;
    const { ctx, w, h } = setupCanvas(container.querySelector('#pr-yz-canvas'), null, 290);
    ctx.fillStyle = '#070c17';
    ctx.fillRect(0, 0, w, h);

    const mx = w * 0.5;
    const baseSubY = h - 55;
    const N = state.N_sheet;
    const sheetW = Math.min(180, Math.max(70, state.W_ns * 4.4));
    const sheetH = 14;
    const gapH = 18;
    const stackBotY = baseSubY - 18;
    const stackTopY = stackBotY - (N * sheetH + (N - 1) * gapH);

    // Substrate + STI + BPR
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(24, baseSubY, w - 48, 44);
    if (L.sti_oxide && L.sti_oxide !== 'none') {
      ctx.fillStyle = '#334155';
      ctx.fillRect(24, stackBotY + 4, mx - sheetW / 2 - 32, 32);
      ctx.fillRect(mx + sheetW / 2 + 8, stackBotY + 4, w - 24 - (mx + sheetW / 2 + 8), 32);
    }
    if (L.ru_bpr && L.ru_bpr !== 'none') {
      ctx.fillStyle = '#10b981';
      ctx.fillRect(36, baseSubY - 16, 26, 36);
      ctx.fillRect(w - 62, baseSubY - 16, 26, 36);
      ctx.fillStyle = '#064e3b'; ctx.font = 'bold 9px ui-monospace, monospace'; ctx.textAlign = 'center';
      ctx.fillText('BPR', 49, baseSubY + 5);
      ctx.fillText('BPR', w - 49, baseSubY + 5);
    }
    if (L.bspdn_bm1 && L.bspdn_bm1 !== 'none') {
      ctx.fillStyle = '#065f46';
      ctx.fillRect(24, h - 24, w - 48, 16);
      ctx.fillStyle = '#6ee7b7'; ctx.font = 'bold 9.5px ui-monospace, monospace'; ctx.textAlign = 'center';
      ctx.fillText('BSPDN BM1 (PowerVia)', mx, h - 13);
    }

    const isBlanket = L.si_nanosheets === 'blanket';
    const activeW = isBlanket ? w - 64 : sheetW;
    const activeX = mx - activeW / 2;

    // BDI
    if (L.bdi_layer === 'sacrificial_high_ge') {
      ctx.fillStyle = '#7c2d12';
      ctx.fillRect(activeX, stackBotY, activeW, 18);
    } else if (L.bdi_layer && L.bdi_layer !== 'none') {
      ctx.fillStyle = '#475569';
      ctx.fillRect(activeX, stackBotY, activeW, 18);
    }

    const hasRMG = L.wfm_rmg_metal && L.wfm_rmg_metal !== 'none';
    const released = Boolean(L.channel_released);

    // Gate metal or Dummy gate surround
    if (hasRMG) {
      ctx.fillStyle = '#f59e0b';
      ctx.fillRect(activeX - 24, stackTopY - 38, activeW + 48, (stackBotY - stackTopY) + 38);
      ctx.fillStyle = '#0f172a'; ctx.font = 'bold 10px ui-monospace, monospace'; ctx.textAlign = 'center';
      ctx.fillText('RMG WFM + Metal Fill (360°)', mx, stackTopY - 16);
    } else if (L.dummy_gate && L.dummy_gate !== 'none' && !String(L.dummy_gate).startsWith('removed')) {
      ctx.fillStyle = 'rgba(146,64,14,0.85)';
      ctx.fillRect(activeX - 20, stackTopY - 34, activeW + 40, (stackBotY - stackTopY) + 34);
    }

    // Inter-sheet SiGe (if not released)
    if (!released) {
      for (let i = 0; i < N - 1; i++) {
        const gy = stackBotY - (i + 1) * sheetH - (i + 1) * gapH;
        ctx.fillStyle = '#b45309';
        ctx.fillRect(activeX, gy, activeW, gapH);
      }
    }

    // Si Nanosheets (+ conformal High-k/IL ring when RMG formed)
    for (let i = 0; i < N; i++) {
      const sy = stackBotY - (i + 1) * sheetH - i * gapH;
      if (L.highk_il && L.highk_il !== 'none') {
        ctx.fillStyle = '#fef08a';
        ctx.beginPath();
        ctx.roundRect(activeX - 4, sy - 4, activeW + 8, sheetH + 8, 6);
        ctx.fill();
      }
      ctx.fillStyle = '#22d3ee';
      ctx.beginPath();
      ctx.roundRect(activeX, sy, activeW, sheetH, released ? 5 : 0);
      ctx.fill();
      ctx.fillStyle = '#083344';
      ctx.font = 'bold 9.5px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`Si #${i + 1} (${state.T_si.toFixed(1)}nm)`, mx, sy + 10.5);
    }

    ctx.fillStyle = '#cbd5e1';
    ctx.font = '10.5px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`Y-Z 게이트 단면 · W_ns=${state.W_ns}nm · T_si=${state.T_si}nm · T_sus=10nm`, 12, 18);
  }

  function renderStep() {
    const step = steps[currentIdx];
    tl.querySelectorAll('.step-card').forEach((c, idx) => c.classList.toggle('active', idx === currentIdx));
    container.querySelector('#pr-step-badge').textContent = `${step.code} (Step ${step.step_id}/10)`;
    container.querySelector('#pr-mod-badge').textContent = step.module;

    drawXZCrossSection(step);
    drawYZCrossSection(step);

    const dims = Object.entries(step.target_dimensions_nm || {})
      .map(([k, v]) => `<tr><td class="mono">${k}</td><td class="mono" style="color:#22d3ee">${v}</td></tr>`).join('');

    const materialsHtml = (step.key_materials || []).map((m) =>
      typeof m === 'string'
        ? m
        : `<span class="tag" style="margin:2px 4px 2px 0;">${m.name_ko} (${m.formula})</span>`
    ).join('');
    const eq = step.process_equipment_and_method;
    const equipHtml = typeof eq === 'string'
      ? eq
      : `<div><b>장비:</b> ${eq?.equipment_ko || '-'}</div>` +
        `<div><b>공정 방식:</b> ${eq?.method_ko || '-'}</div>` +
        (eq?.temperature_C ? `<div><b>온도 조건:</b> ${eq.temperature_C}°C</div>` : '') +
        (eq?.metrology_ko ? `<div><b>계측/관리:</b> ${eq.metrology_ko}</div>` : '');

    container.querySelector('#pr-detail-panel').innerHTML = `
      <div class="panel-header">
        <div class="panel-title">${step.step_id}. ${step.title_ko}</div>
        <span class="tag tag-cyan">${step.module}</span>
      </div>
      <p style="color:#cbd5e1;font-size:12.5px;">${step.summary_ko}</p>
      <div class="callout" style="display:flex;flex-direction:column;gap:5px;">
        <div><b>핵심 소재:</b><div style="margin-top:4px;">${materialsHtml}</div></div>
        ${equipHtml}
      </div>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>목표 공정 치수 파라미터</th><th>기준값</th></tr></thead>
          <tbody>${dims}</tbody>
        </table>
      </div>
      <div class="mini-metrics">
        <div class="mini-box"><div class="lbl">소자 물리 영향</div><div style="font-size:11.5px;margin-top:3px;color:#e2e8f0">${step.impact_on_device_and_ppa?.device_physics || '-'}</div></div>
        <div class="mini-box"><div class="lbl">SPICE 기생 / PPA</div><div style="font-size:11.5px;margin-top:3px;color:#6ee7b7">${step.impact_on_device_and_ppa?.ppa_effect || '-'}</div></div>
      </div>
    `;

    container.querySelector('#pr-risk-panel').innerHTML = `
      <div class="panel-header">
        <div class="panel-title">공정 리스크 &amp; 완화 전략 (${step.process_risks.length}건)</div>
        <span class="tag tag-fail">Yield &amp; Reliability</span>
      </div>
      <div class="risk-list">
        ${step.process_risks.map((r) => `
          <div class="risk-item sev-${(r.severity || 'high').toLowerCase()}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
              <b>${r.name_ko}</b>
              <span class="tag ${r.severity === 'Critical' ? 'tag-fail' : 'tag-warn'}">${r.severity}</span>
            </div>
            <p style="font-size:11.5px;color:#cbd5e1;margin-top:4px;"><b>메커니즘:</b> ${r.mechanism_ko}</p>
            <p style="font-size:11.5px;color:#6ee7b7;margin-top:3px;"><b>완화책:</b> ${r.mitigation_ko}</p>
          </div>
        `).join('')}
      </div>
    `;
  }

  tl.querySelectorAll('.step-card').forEach((card) => {
    card.addEventListener('click', () => {
      currentIdx = Number(card.dataset.idx);
      renderStep();
    });
  });

  container.querySelector('#pr-prev').addEventListener('click', () => {
    currentIdx = (currentIdx - 1 + steps.length) % steps.length;
    renderStep();
  });
  container.querySelector('#pr-next').addEventListener('click', () => {
    currentIdx = (currentIdx + 1) % steps.length;
    renderStep();
  });

  const playBtn = container.querySelector('#pr-play');
  playBtn.addEventListener('click', () => {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
      playBtn.textContent = '▶ 1→10 자동 재생';
      return;
    }
    currentIdx = 0;
    renderStep();
    playBtn.textContent = '⏸ 일시정지';
    playTimer = setInterval(() => {
      currentIdx = (currentIdx + 1) % steps.length;
      renderStep();
      if (currentIdx === steps.length - 1) {
        clearInterval(playTimer);
        playTimer = null;
        playBtn.textContent = '▶ 1→10 자동 재생';
      }
    }, 1450);
  });

  renderStep();

  return {
    update(nextState) {
      state = { ...nextState };
      renderStep();
    },
    cleanup() {
      if (playTimer) clearInterval(playTimer);
    }
  };
}
