import { DEFAULT_STATE, computeDeviceMetrics, computeSpiceMetrics } from './physics_engine.js';
import { mountOverview } from './views/overview.js';
import { mountProcess } from './views/process.js';
import { mountDevice } from './views/device.js';
import { mountTcad } from './views/tcad.js';
import { mountSpice } from './views/spice.js';
import { mountDesign } from './views/design.js';
import { mountAgents } from './views/agents.js';

const DATA_URLS = {
  baseline: './docs/reference_baseline.json',
  process: './agents/outputs/process_spec.json',
  device: './agents/outputs/device_spec.json',
  tcad: './agents/outputs/tcad_spec.json',
  spice: './agents/outputs/spice_spec.json',
  design: './agents/outputs/design_spec.json',
  verification: './agents/outputs/verification_report.json',
  manifest: './agents/agent_manifest.json',
  log: './agents/orchestration_log.json'
};

const VIEW_MOUNT = {
  overview: mountOverview,
  process: mountProcess,
  device: mountDevice,
  tcad: mountTcad,
  spice: mountSpice,
  design: mountDesign,
  agents: mountAgents
};

const app = {
  specs: null,
  state: { ...DEFAULT_STATE },
  activeTab: 'overview',
  currentCleanup: null,
  currentUpdate: null
};

async function loadAllSpecs() {
  if (typeof window !== 'undefined' && window.__EMBEDDED_SPECS__) {
    return window.__EMBEDDED_SPECS__;
  }
  const entries = await Promise.all(
    Object.entries(DATA_URLS).map(async ([key, url]) => {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
      return [key, await resp.json()];
    })
  );
  return Object.fromEntries(entries);
}

function updateKPIs() {
  if (!app.specs) return;
  const dev = computeDeviceMetrics(app.state, app.specs);
  const sp = computeSpiceMetrics(app.state, app.specs);

  const el = (id) => document.getElementById(id);
  el('kpi-weff').textContent = `${dev.W_eff_rounded_nm.toFixed(1)} / ${dev.W_eff_rect_nm.toFixed(0)} nm`;
  el('kpi-weff-sub').textContent = `${app.state.N_sheet}-Stack · Wns ${app.state.W_ns}nm · Tsi ${app.state.T_si.toFixed(1)}nm`;

  el('kpi-vth').textContent = `${dev.Vth_n_V.toFixed(3)} V`;
  el('kpi-vth-sub').textContent = `${app.state.Vt_flavor} · eWF ${dev.eWF_n_eV.toFixed(3)} eV`;

  el('kpi-ssdibl').textContent = `${dev.SS_mV_dec.toFixed(1)} / ${dev.DIBL_mV_V.toFixed(1)}`;
  el('kpi-ion').textContent = `${dev.Ion_n_stack_uA.toFixed(1)} μA`;
  el('kpi-ion-sub').textContent = `${dev.Ion_n_rect_uA_um.toFixed(1)} μA/μm (W_eff)`;

  const ioffStr = dev.Ioff_n_rect_nA_um >= 100
    ? `${dev.Ioff_n_rect_nA_um.toFixed(0)} nA/μm`
    : dev.Ioff_n_rect_nA_um >= 1
    ? `${dev.Ioff_n_rect_nA_um.toFixed(2)} nA/μm`
    : `${dev.Ioff_n_rect_nA_um.toFixed(3)} nA/μm`;
  el('kpi-ioff').textContent = ioffStr;
  el('kpi-ioff-sub').textContent = `${dev.Ioff_n_stack_nA.toFixed(3)} nA/stack`;

  el('kpi-cgg').textContent = `${dev.C_gg_aF.toFixed(1)} aF`;
  el('kpi-cgg-sub').textContent = `${dev.C_gg_per_Weff_rect_fF_um.toFixed(3)} fF/μm · CVI ${dev.CVI_n_ps.toFixed(2)}ps`;

  el('kpi-fo4').textContent = `${sp.inv.t_pd_avg_ps.toFixed(2)} ps`;
  el('kpi-fo4-sub').textContent = `C_tot ${sp.inv.C_total_FO4_fF.toFixed(2)} fF · ${app.state.pdnMode}`;

  el('kpi-ro15').textContent = `${sp.ro15.f_GHz.toFixed(2)} GHz`;
  el('kpi-ro15-sub').textContent = `t_stg ${sp.ro15.t_stage_FO1_ps.toFixed(2)}ps · IR ${sp.irDrop_mV.toFixed(1)}mV`;
}

function syncControlUI() {
  const s = app.state;
  document.getElementById('ctrl-W_ns').value = s.W_ns;
  document.getElementById('val-W_ns').textContent = `${s.W_ns.toFixed(1)} nm`;

  document.getElementById('ctrl-T_si').value = s.T_si;
  document.getElementById('val-T_si').textContent = `${s.T_si.toFixed(1)} nm`;

  document.getElementById('ctrl-Lg').value = s.Lg;
  document.getElementById('val-Lg').textContent = `${s.Lg.toFixed(1)} nm`;

  document.getElementById('val-N_sheet').textContent = `${s.N_sheet}단`;
  document.querySelectorAll('#ctrl-N_sheet .seg-btn').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.val) === s.N_sheet);
  });

  document.getElementById('val-Vt_flavor').textContent = s.Vt_flavor;
  document.querySelectorAll('#ctrl-Vt_flavor .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.val === s.Vt_flavor);
  });

  document.getElementById('ctrl-Vdd').value = s.Vdd;
  document.getElementById('val-Vdd').textContent = `${s.Vdd.toFixed(2)} V`;

  const vgInput = document.getElementById('ctrl-Vg');
  const vdInput = document.getElementById('ctrl-Vd');
  vgInput.max = s.Vdd.toFixed(2);
  vdInput.max = s.Vdd.toFixed(2);
  if (s.Vg > s.Vdd) s.Vg = s.Vdd;
  if (s.Vd > s.Vdd) s.Vd = s.Vdd;
  vgInput.value = s.Vg;
  vdInput.value = s.Vd;
  document.getElementById('val-VgVd').textContent = `${s.Vg.toFixed(2)} / ${s.Vd.toFixed(2)} V`;

  document.getElementById('val-pdnMode').textContent = s.pdnMode;
  document.querySelectorAll('#ctrl-pdnMode .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.val === s.pdnMode);
  });

  document.querySelectorAll('.preset-pills .pill').forEach((p) => {
    p.classList.toggle('active', Number(p.dataset.wns) === s.W_ns);
  });
}

function broadcastState() {
  syncControlUI();
  updateKPIs();
  if (typeof app.currentUpdate === 'function') {
    app.currentUpdate(app.state, app.specs);
  }
}

export function switchTab(tabId) {
  if (!VIEW_MOUNT[tabId]) return;
  if (typeof app.currentCleanup === 'function') {
    app.currentCleanup();
    app.currentCleanup = null;
    app.currentUpdate = null;
  }

  app.activeTab = tabId;
  document.querySelectorAll('.tab-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.tab === tabId);
  });

  const container = document.getElementById('view-container');
  container.innerHTML = '';
  const api = VIEW_MOUNT[tabId](container, app.state, app.specs, {
    switchTab,
    setState: (patch) => {
      Object.assign(app.state, patch);
      broadcastState();
    }
  });
  if (api) {
    app.currentUpdate = api.update || null;
    app.currentCleanup = api.cleanup || null;
  }
}

function wireControls() {
  document.getElementById('ctrl-W_ns').addEventListener('input', (e) => {
    app.state.W_ns = Number(e.target.value);
    broadcastState();
  });
  document.querySelectorAll('.preset-pills .pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      app.state.W_ns = Number(btn.dataset.wns);
      broadcastState();
    });
  });

  document.getElementById('ctrl-T_si').addEventListener('input', (e) => {
    app.state.T_si = Number(e.target.value);
    broadcastState();
  });
  document.getElementById('ctrl-Lg').addEventListener('input', (e) => {
    app.state.Lg = Number(e.target.value);
    broadcastState();
  });

  document.querySelectorAll('#ctrl-N_sheet .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      app.state.N_sheet = Number(btn.dataset.val);
      broadcastState();
    });
  });
  document.querySelectorAll('#ctrl-Vt_flavor .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      app.state.Vt_flavor = btn.dataset.val;
      broadcastState();
    });
  });

  document.getElementById('ctrl-Vdd').addEventListener('input', (e) => {
    const prevVdd = app.state.Vdd;
    const nextVdd = Number(e.target.value);
    app.state.Vdd = nextVdd;
    // Track Vdd smoothly when Vg/Vd were pinned at rail
    if (Math.abs(app.state.Vg - prevVdd) < 0.001) app.state.Vg = nextVdd;
    if (Math.abs(app.state.Vd - prevVdd) < 0.001) app.state.Vd = nextVdd;
    broadcastState();
  });
  document.getElementById('ctrl-Vg').addEventListener('input', (e) => {
    app.state.Vg = Number(e.target.value);
    broadcastState();
  });
  document.getElementById('ctrl-Vd').addEventListener('input', (e) => {
    app.state.Vd = Number(e.target.value);
    broadcastState();
  });
  document.querySelectorAll('#ctrl-pdnMode .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      app.state.pdnMode = btn.dataset.val;
      broadcastState();
    });
  });

  document.getElementById('btn-reset-nominal').addEventListener('click', () => {
    Object.assign(app.state, DEFAULT_STATE);
    broadcastState();
  });

  document.getElementById('badge-verify-status').addEventListener('click', () => {
    switchTab('agents');
  });

  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  window.addEventListener('resize', () => {
    if (typeof app.currentUpdate === 'function') {
      app.currentUpdate(app.state, app.specs);
    }
  });
}

async function init() {
  try {
    app.specs = await loadAllSpecs();
    const ver = app.specs.verification;
    const counts = ver.summary_counts;
    document.getElementById('verify-badge-text').textContent =
      `검증 ${counts.pass}/${counts.total_checks} ${ver.overall_status} (R${ver.verification_round})`;

    wireControls();
    syncControlUI();
    updateKPIs();
    switchTab('overview');
  } catch (err) {
    document.getElementById('view-container').innerHTML = `
      <div class="panel">
        <h2 style="color:#fb7185;">데이터 로드 오류</h2>
        <p class="mono">${err.message}</p>
        <p>로컬 서버(<code>node server.mjs</code>, 기본 포트 4173)를 통해 접속해 주십시오.</p>
      </div>
    `;
  }
}

init();
