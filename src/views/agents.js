import { setupCanvas } from '../chart_utils.js';

export function mountAgents(container, _initState, specs) {
  const manifest = specs.manifest;
  const ver = specs.verification;
  const log = specs.log;

  const nodes = [
    { id: 'orchestrator-pm-agent', label: 'Orchestrator\nPM Agent', color: '#38bdf8', rx: 0.50, ry: 0.50, data: manifest.orchestrator },
    { id: 'logic-process-agent', label: 'Process\nAgent', color: '#f59e0b', rx: 0.16, ry: 0.22, data: manifest.subagents[0] },
    { id: 'logic-device-agent', label: 'Device\nAgent', color: '#22d3ee', rx: 0.50, ry: 0.14, data: manifest.subagents[1] },
    { id: 'logic-tcad-agent', label: 'TCAD 3D\nAgent', color: '#a78bfa', rx: 0.84, ry: 0.22, data: manifest.subagents[2] },
    { id: 'logic-spice-agent', label: 'SPICE\nAgent', color: '#10b981', rx: 0.84, ry: 0.78, data: manifest.subagents[3] },
    { id: 'logic-design-agent', label: 'Design 6T\nAgent', color: '#f472b6', rx: 0.16, ry: 0.78, data: manifest.subagents[4] },
    { id: 'verification-agent', label: 'Verification\nQA Agent', color: '#3b82f6', rx: 0.50, ry: 0.88, data: manifest.subagents[5] }
  ];

  let selectedAgentId = 'orchestrator-pm-agent';
  let activeEventIdx = log.events.length - 1;
  let replayTimer = null;
  let catFilter = 'ALL';

  const allChecks = Object.values(ver.categories).flat();

  container.innerHTML = `
    <div class="grid-2">
      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">7-에이전트 멀티도메인 협업 아키텍처 <span class="tag tag-cyan">노드 클릭 탐색</span></div>
            <div class="panel-subtitle">Orchestrator 중심 허브 + 5개 도메인 전문 에이전트 + 독립 교차 검증 에이전트</div>
          </div>
          <span class="tag tag-pass">${ver.summary_counts.pass}/${ver.summary_counts.total_checks} PASS (Round ${ver.verification_round})</span>
        </div>
        <div class="canvas-wrap" style="cursor:pointer;">
          <canvas id="ag-arch-canvas" height="330"></canvas>
        </div>
        <div class="callout" id="ag-node-detail"></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <div>
            <div class="panel-title">실제 에이전트 간 협업·중재 타임라인 리플레이어 (${log.events.length}건)</div>
            <div class="panel-subtitle">orchestration_log.json 기반 실제 실행·검증·수정·재검증 이벤트</div>
          </div>
          <div class="toolbar">
            <button id="ag-replay" class="btn-primary" style="padding:4px 10px;font-size:11.5px;">▶ 타임라인 리플레이</button>
          </div>
        </div>
        <div class="timeline-list" id="ag-timeline"></div>
      </div>
    </div>

    <!-- Round 1 -> Round 2 Resolution Banner -->
    <div class="panel">
      <div class="panel-header">
        <div>
          <div class="panel-title">Round 1 (FAIL: 12 PASS / 7 WARN / 2 FAIL) → Orchestrator 중재 수정 → Round 2 (21/21 PASS) 해소 이력</div>
          <div class="panel-subtitle">실제 교차 검증에서 적발되어 도메인 간 합의로 해결된 9건의 정량 불일치 추적</div>
        </div>
      </div>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>Check ID</th><th>Round 1</th><th>Round 2</th><th>관련 에이전트</th><th>중재 및 해결 요약</th></tr></thead>
          <tbody>
            ${ver.round1_summary.resolved_issues_from_round1.map((r) => `
              <tr>
                <td class="mono"><b>${r.check_id}</b></td>
                <td><span class="tag ${r.round1_status === 'FAIL' ? 'tag-fail' : 'tag-warn'}">${r.round1_status}</span></td>
                <td><span class="tag tag-pass">${r.round2_status}</span></td>
                <td class="mono" style="font-size:11px">${r.agents.join(', ')}</td>
                <td style="font-size:12px">${r.resolution_summary_ko}</td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    </div>

    <!-- Full 21-Check Verification Inspector -->
    <div class="panel">
      <div class="panel-header">
        <div>
          <div class="panel-title">전체 21개 교차 검증 항목 인스펙터 (verification_report.json)</div>
          <div class="panel-subtitle">기하학 · 물리/단위 · 도메인 연계 · 공개 레퍼런스 · 레이아웃 DRC/LVS</div>
        </div>
        <div class="seg-buttons" id="ag-cat-filter">
          <button class="seg-btn active" data-val="ALL">전체 (21)</button>
          <button class="seg-btn" data-val="geometry_consistency">기하 (3)</button>
          <button class="seg-btn" data-val="physics_and_units">물리 (9)</button>
          <button class="seg-btn" data-val="cross_domain_linkages">연계 (4)</button>
          <button class="seg-btn" data-val="reference_accuracy">레퍼런스 (2)</button>
          <button class="seg-btn" data-val="layout_geometry_validity">레이아웃 (3)</button>
        </div>
      </div>
      <div class="data-table-wrap">
        <table class="data-table">
          <thead><tr><th>ID</th><th>상태</th><th>검증 항목</th><th>대상 에이전트</th><th>검증 관측 결과</th></tr></thead>
          <tbody id="ag-checks-tbody"></tbody>
        </table>
      </div>
    </div>
  `;

  const archCanvas = container.querySelector('#ag-arch-canvas');
  let nodeCoords = [];

  function renderArch() {
    const { ctx, w, h } = setupCanvas(archCanvas, null, 330);
    ctx.fillStyle = '#070c17';
    ctx.fillRect(0, 0, w, h);

    nodeCoords = nodes.map((n) => ({ ...n, x: n.rx * w, y: n.ry * h }));
    const byId = Object.fromEntries(nodeCoords.map((n) => [n.id, n]));
    const evt = log.events[activeEventIdx];

    // Domain pipeline ring edges (Process -> Device -> TCAD -> SPICE -> Design)
    const pipePairs = [
      ['logic-process-agent', 'logic-device-agent'],
      ['logic-device-agent', 'logic-tcad-agent'],
      ['logic-tcad-agent', 'logic-spice-agent'],
      ['logic-spice-agent', 'logic-design-agent']
    ];
    ctx.strokeStyle = 'rgba(148,163,184,0.22)';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.5;
    for (const [a, b] of pipePairs) {
      ctx.beginPath(); ctx.moveTo(byId[a].x, byId[a].y); ctx.lineTo(byId[b].x, byId[b].y); ctx.stroke();
    }
    ctx.setLineDash([]);

    // Hub edges from Orchestrator to all 6 subagents
    const hub = byId['orchestrator-pm-agent'];
    for (const n of nodeCoords) {
      if (n.id === hub.id) continue;
      const isHot = evt && (
        (evt.from_agent === n.id || evt.to_agent === n.id) ||
        (evt.to_agent === '5-domain-specialists' && n.id !== 'verification-agent') ||
        (evt.to_agent === 'all')
      );
      ctx.strokeStyle = isHot ? n.color : 'rgba(148,163,184,0.25)';
      ctx.lineWidth = isHot ? 2.6 : 1.2;
      ctx.beginPath(); ctx.moveTo(hub.x, hub.y); ctx.lineTo(n.x, n.y); ctx.stroke();
    }

    // Draw nodes
    for (const n of nodeCoords) {
      const isSel = n.id === selectedAgentId;
      const r = n.id === hub.id ? 34 : 28;
      ctx.fillStyle = isSel ? `${n.color}36` : '#111a2e';
      ctx.strokeStyle = n.color;
      ctx.lineWidth = isSel ? 3 : 1.8;
      if (isSel) { ctx.shadowColor = n.color; ctx.shadowBlur = 14; }
      ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.shadowBlur = 0;

      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 10px -apple-system, sans-serif';
      ctx.textAlign = 'center';
      const lines = n.label.split('\n');
      lines.forEach((ln, idx) => ctx.fillText(ln, n.x, n.y - (lines.length - 1) * 5 + idx * 12 + 3));
    }

    if (evt) {
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '10.5px ui-monospace, monospace';
      ctx.textAlign = 'left';
      ctx.fillText(`Active Event [${evt.event_id}]: ${evt.from_agent} → ${evt.to_agent} (${evt.action})`, 10, h - 8);
    }

    // Selected node details
    const sel = byId[selectedAgentId];
    const d = sel.data;
    const delivs = d.key_deliverables_ko || d.responsibilities_ko || [];
    container.querySelector('#ag-node-detail').innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <b>${d.name_ko} (${d.name_en || d.role})</b>
        <span class="tag tag-pass">${d.verification_status || 'ACTIVE HUB'}</span>
      </div>
      <div class="mono" style="font-size:10.5px;color:#94a3b8;margin:4px 0;">ID: ${d.agent_id} · Conv: ${d.conversation_id}</div>
      <ul style="margin:4px 0 0 16px;font-size:11.5px;color:#cbd5e1;">
        ${delivs.map((x) => `<li>${x}</li>`).join('')}
      </ul>
    `;
  }

  function renderTimeline() {
    const tl = container.querySelector('#ag-timeline');
    tl.innerHTML = log.events.map((e, idx) => {
      const cls = e.action.includes('FINAL_PASS') ? 'evt-pass'
        : e.action.includes('ROUND_1_REPORT') ? 'evt-fail'
        : e.stage === 'MEDIATION_AND_FIX' ? 'evt-fix' : '';
      return `
        <div class="timeline-evt ${cls} ${idx === activeEventIdx ? 'active' : ''}" data-idx="${idx}">
          <div style="display:flex;justify-content:space-between;font-size:10.5px;">
            <span class="mono" style="color:#22d3ee;font-weight:700">${e.event_id} · ${e.stage}</span>
            <span class="mono" style="color:#94a3b8">${e.timestamp.slice(11, 19)}Z</span>
          </div>
          <div class="mono" style="font-size:11px;color:#fbbf24;margin-top:2px;">${e.from_agent} → ${e.to_agent}</div>
          <div style="font-size:11.5px;color:#e2e8f0;margin-top:2px;">${e.summary_ko}</div>
        </div>
      `;
    }).join('');

    tl.querySelectorAll('.timeline-evt').forEach((el) => {
      el.addEventListener('click', () => {
        activeEventIdx = Number(el.dataset.idx);
        renderTimeline();
        renderArch();
      });
    });
  }

  function formatObserved(obs) {
    if (obs === null || obs === undefined) return '-';
    if (typeof obs === 'string') return obs;
    if (typeof obs === 'object') {
      return Object.entries(obs).slice(0, 4).map(([k, v]) => {
        const val = typeof v === 'object' ? JSON.stringify(v) : String(v);
        return `<span class="mono" style="color:#67e8f9">${k}</span>: ${val.length > 56 ? val.slice(0, 56) + '…' : val}`;
      }).join(' · ');
    }
    return String(obs);
  }

  function renderChecks() {
    const filtered = catFilter === 'ALL' ? allChecks : (ver.categories[catFilter] || []);
    container.querySelector('#ag-checks-tbody').innerHTML = filtered.map((c) => {
      const tagCls = c.status === 'PASS' ? 'tag-pass' : c.status === 'WARN' ? 'tag-warn' : 'tag-fail';
      const detail = c.discrepancy_detail_ko && c.discrepancy_detail_ko !== '불일치 없음.'
        ? `<div style="margin-top:3px;color:#94a3b8">${c.discrepancy_detail_ko}</div>` : '';
      return `
      <tr>
        <td class="mono"><b>${c.check_id}</b></td>
        <td><span class="tag ${tagCls}">${c.status}</span></td>
        <td><b>${c.title_ko}</b></td>
        <td class="mono" style="font-size:11px">${(c.agents_involved || []).join(', ')}</td>
        <td style="font-size:11.5px;color:#cbd5e1">${formatObserved(c.observed)}${detail}</td>
      </tr>
    `;
    }).join('');
  }

  archCanvas.addEventListener('click', (e) => {
    const rect = archCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const hit = nodeCoords.find((n) => Math.hypot(mx - n.x, my - n.y) <= 34);
    if (hit) {
      selectedAgentId = hit.id;
      renderArch();
    }
  });

  const replayBtn = container.querySelector('#ag-replay');
  replayBtn.addEventListener('click', () => {
    if (replayTimer) {
      clearInterval(replayTimer);
      replayTimer = null;
      replayBtn.textContent = '▶ 타임라인 리플레이';
      return;
    }
    activeEventIdx = 0;
    renderTimeline();
    renderArch();
    replayBtn.textContent = '⏸ 정지';
    replayTimer = setInterval(() => {
      activeEventIdx = (activeEventIdx + 1) % log.events.length;
      renderTimeline();
      renderArch();
      const activeEl = container.querySelector('.timeline-evt.active');
      if (activeEl) activeEl.scrollIntoView({ block: 'nearest' });
      if (activeEventIdx === log.events.length - 1) {
        clearInterval(replayTimer);
        replayTimer = null;
        replayBtn.textContent = '▶ 타임라인 리플레이';
      }
    }, 900);
  });

  container.querySelectorAll('#ag-cat-filter .seg-btn').forEach((b) => {
    b.addEventListener('click', () => {
      catFilter = b.dataset.val;
      container.querySelectorAll('#ag-cat-filter .seg-btn').forEach((x) => x.classList.toggle('active', x.dataset.val === catFilter));
      renderChecks();
    });
  });

  renderArch();
  renderTimeline();
  renderChecks();

  return {
    update() { renderArch(); },
    cleanup() { if (replayTimer) clearInterval(replayTimer); }
  };
}
