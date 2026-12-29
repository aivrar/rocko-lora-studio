import { connect } from './bridge.js';

const APP_ID = 'rocko-lora-studio';
const POLL_MS = 1500;
const $ = (id) => document.getElementById(id);

const ARCH_LABELS = {
  flux2: 'FLUX.2 / FLUX.1-dev',
  wan22: 'Wan 2.2 Video',
  qwen_image: 'Qwen-Image',
  ltx_video: 'LTX-Video',
  hunyuan_video: 'HunyuanVideo',
  z_image: 'Z-Image Turbo',
  flux: 'Flux',
  wan21: 'Wan 2.1',
  sdxl: 'SDXL',
};

const DEFAULT_MODELS = {
  flux2: 'data/models/flux2-dev',
  wan22: 'data/models/wan22-t2v-14b',
  qwen_image: 'data/models/qwen-image',
  ltx_video: 'data/models/ltx-video',
  hunyuan_video: 'data/models/hunyuan-video',
  z_image: 'data/models/z-image-turbo',
  flux: 'data/models/flux-dev',
  wan21: 'data/models/wan21-t2v',
  sdxl: 'data/models/sdxl-base-1.0',
};
const DEFAULT_MODEL_SET = new Set(Object.values(DEFAULT_MODELS));

let host = null;
let datasets = [];
let plans = [];
let runs = [];
let selectedDs = null;
let selectedPlan = null;
let lastInstallStatus = null;
let pollTimer = null;
let logsPinnedOpen = false;

function banner(msg, danger = false) {
  const el = $('banner');
  el.textContent = msg;
  el.dataset.tone = danger ? 'danger' : 'info';
  el.hidden = !msg;
}

async function api(tool, args = {}) {
  const raw = await host.invoke(tool, args);
  const res =
    raw && typeof raw === 'object' && raw.result && typeof raw.result === 'object' && !Array.isArray(raw.result)
      ? raw.result
      : raw;
  if (res && res.ok === false) {
    const err = new Error(res.error?.message || res.error?.code || 'Error');
    err.code = res.error?.code || 'error';
    err.details = res.error || {};
    throw err;
  }
  return res;
}

function stopInstallPolling() {
  if (pollTimer !== null) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

function ensureInstallPolling() {
  if (pollTimer !== null) return;
  pollTimer = setInterval(() => {
    pollInstallStatus().catch(() => {});
  }, POLL_MS);
}

async function pollInstallStatus() {
  const prevState = lastInstallStatus?.state;
  const st = await api('runtime_install_status');
  renderRuntimeBanner(st);
  if (st.state === 'installing') {
    ensureInstallPolling();
  } else {
    stopInstallPolling();
    if (prevState === 'installing') {
      if (st.state === 'ready') {
        banner('ostris/ai-toolkit runtime is ready.');
      } else if (st.state === 'failed') {
        banner(st.error_message || 'ai-toolkit runtime installation failed.', true);
      }
      await refresh();
    }
  }
}

async function refresh() {
  const [dsR, plR, rnR, rtR] = await Promise.all([
    api('dataset_list'),
    api('plan_list'),
    api('run_list'),
    api('runtime_status'),
  ]);
  datasets = dsR.datasets || [];
  plans = plR.plans || [];
  runs = rnR.runs || [];

  const installStatus = rtR.install_status || {
    state: rtR.ready ? 'ready' : 'not_installed',
    phase: rtR.ready ? 'complete' : 'idle',
    progress_pct: rtR.ready ? 100 : 0,
    pid: 0,
    pid_alive: false,
    installed_commit: '',
    installed_path: rtR.ready ? 'data/runtime/ai-toolkit' : '',
    log_tail: [],
    error_message: '',
  };
  renderRuntimeBanner(installStatus, rtR);
  if (installStatus.state === 'installing') {
    ensureInstallPolling();
  } else {
    stopInstallPolling();
  }

  renderDatasets();
  renderPlans();
  renderRuns();
}

function renderRuntimeBanner(st, rtStatus = null) {
  lastInstallStatus = st;
  const state = st.state || 'not_installed';
  const phase = st.phase || 'idle';
  const pct = Number.isFinite(st.progress_pct) ? Math.max(0, Math.min(100, st.progress_pct)) : 0;

  const headerPill = $('rt-pill');
  const statePill = $('rt-state-pill');
  const meta = $('rt-meta');
  const btnInstall = $('btn-install-rt');
  const btnRemove = $('btn-remove-rt');
  const progWrap = $('rt-progress-wrap');
  const progBar = $('rt-progress-bar');
  const errEl = $('rt-error');
  const logEl = $('rt-log');

  if (state === 'ready') {
    headerPill.textContent = 'ai-toolkit: Ready';
    headerPill.dataset.tone = 'ok';
    statePill.textContent = 'Ready';
    statePill.dataset.tone = 'ok';
    const shortCommit = st.installed_commit ? st.installed_commit.slice(0, 10) : '';
    meta.textContent = shortCommit
      ? `Installed at ${st.installed_path || 'data/runtime/ai-toolkit'} (${shortCommit})`
      : `Installed at ${st.installed_path || 'data/runtime/ai-toolkit'}`;
    btnInstall.textContent = 'Reinstall ai-toolkit';
    btnInstall.disabled = false;
    btnRemove.disabled = false;
    progWrap.hidden = true;
    errEl.hidden = true;
  } else if (state === 'installing') {
    headerPill.textContent = `ai-toolkit: Installing (${pct}%)`;
    headerPill.dataset.tone = 'warn';
    statePill.textContent = `Installing · ${phase} (${pct}%)`;
    statePill.dataset.tone = 'warn';
    const pidTag = st.pid ? `PID ${st.pid}${st.pid_alive ? ' (running)' : ''}` : 'starting';
    meta.textContent = `Background installer active · ${pidTag}`;
    btnInstall.textContent = 'Installing…';
    btnInstall.disabled = true;
    btnRemove.disabled = true;
    progWrap.hidden = false;
    progBar.style.width = `${Math.max(4, pct)}%`;
    errEl.hidden = true;
  } else if (state === 'failed') {
    headerPill.textContent = 'ai-toolkit: Failed';
    headerPill.dataset.tone = 'danger';
    statePill.textContent = `Failed (${phase})`;
    statePill.dataset.tone = 'danger';
    meta.textContent = 'Inspect logs below, then retry Install ai-toolkit or Remove.';
    btnInstall.textContent = 'Retry Install';
    btnInstall.disabled = false;
    btnRemove.disabled = false;
    progWrap.hidden = true;
    errEl.textContent = st.error_message || 'Installation failed. Check logs for details.';
    errEl.hidden = false;
  } else {
    const missCount = rtStatus?.missing?.length ?? 2;
    headerPill.textContent = `ai-toolkit: Not installed (${missCount} missing)`;
    headerPill.dataset.tone = '';
    statePill.textContent = 'Not Installed';
    statePill.dataset.tone = '';
    meta.textContent = 'Accept MIT license and click Install ai-toolkit to set up data/runtime/.';
    btnInstall.textContent = 'Install ai-toolkit';
    btnInstall.disabled = false;
    btnRemove.disabled = true;
    progWrap.hidden = true;
    errEl.hidden = true;
  }

  const lines = Array.isArray(st.log_tail) ? st.log_tail : [];
  const shouldShowLogs = logsPinnedOpen || state === 'installing' || state === 'failed';
  if (shouldShowLogs && (lines.length > 0 || state === 'installing')) {
    logEl.hidden = false;
    logEl.textContent = lines.length ? lines.join('\n') : 'Waiting for installer output…';
    logEl.scrollTop = logEl.scrollHeight;
  } else if (!logsPinnedOpen) {
    logEl.hidden = true;
  } else {
    logEl.hidden = false;
    logEl.textContent = lines.length ? lines.join('\n') : 'No installer logs yet.';
  }
}

function renderDatasets() {
  const list = $('ds-list');
  const sel = $('pl-ds');
  list.innerHTML = '';
  sel.innerHTML = '';
  for (const ds of datasets) {
    const opt = document.createElement('option');
    opt.value = ds.id;
    opt.textContent = `${ds.name} (${ds.trigger_word})`;
    sel.appendChild(opt);

    const row = document.createElement('div');
    row.className = 'list-item' + (selectedDs?.id === ds.id ? ' selected' : '');
    const left = document.createElement('div');
    left.textContent = `${ds.name} · trigger "${ds.trigger_word}"`;
    const badge = document.createElement('span');
    badge.className = 'pill';
    badge.textContent = `${ds.item_count} items · r${ds.revision}`;
    row.append(left, badge);
    row.addEventListener('click', async () => {
      const full = (await api('dataset_get', { dataset_id: ds.id })).dataset;
      selectedDs = full;
      $('ds-name').value = full.name;
      $('ds-trigger').value = full.trigger_word;
      $('ds-folder').value = full.folder;
      $('ds-items').value = (full.items || []).map((i) => `${i.filename} | ${i.caption}`).join('\n');
      renderDatasets();
    });
    list.appendChild(row);
  }
  if (selectedPlan?.dataset_id) sel.value = selectedPlan.dataset_id;
}

function renderPlans() {
  const list = $('plan-list');
  list.innerHTML = '';
  for (const pl of plans) {
    const row = document.createElement('div');
    row.className = 'list-item' + (selectedPlan?.id === pl.id ? ' selected' : '');
    const left = document.createElement('div');
    left.textContent = `${pl.name} (${ARCH_LABELS[pl.arch] || pl.arch}, r=${pl.rank}, ${pl.steps} steps)`;
    const badge = document.createElement('span');
    badge.className = 'pill';
    badge.textContent = `${pl.resolution}px`;
    row.append(left, badge);
    row.addEventListener('click', () => {
      selectedPlan = pl;
      $('pl-name').value = pl.name;
      $('pl-ds').value = pl.dataset_id;
      $('pl-arch').value = pl.arch;
      $('pl-model').value = pl.base_model;
      $('pl-rank').value = String(pl.rank);
      $('pl-steps').value = String(pl.steps);
      $('pl-lr').value = String(pl.learning_rate);
      $('pl-res').value = String(pl.resolution);
      renderPlans();
    });
    list.appendChild(row);
  }
}

function renderRuns() {
  const box = $('run-list');
  box.innerHTML = '';
  if (!runs.length) {
    const p = document.createElement('div');
    p.style.color = 'var(--muted)';
    p.textContent = 'No LoRA runs yet. Install ai-toolkit, run preflight, then launch train_lora as a GPU job.';
    box.appendChild(p);
    return;
  }
  for (const r of runs) {
    const row = document.createElement('div');
    row.className = 'list-item';
    row.textContent = `${r.id} · ${r.status} · ${r.relative_path || 'pending'}`;
    box.appendChild(row);
  }
}

$('btn-refresh').addEventListener('click', () => refresh().catch((e) => banner(e.message, true)));
$('btn-toggle-logs').addEventListener('click', () => {
  logsPinnedOpen = !logsPinnedOpen;
  if (lastInstallStatus) renderRuntimeBanner(lastInstallStatus);
});

$('btn-install-rt').addEventListener('click', async () => {
  const accepted = $('rt-accept-license').checked;
  if (!accepted) {
    banner('Check the MIT License confirmation box for ostris/ai-toolkit before installing.', true);
    $('rt-accept-license').focus();
    return;
  }
  try {
    banner('');
    logsPinnedOpen = true;
    const reuseTorch = $('rt-reuse-torch').checked;
    const res = await api('runtime_install', {
      accept_license: true,
      reuse_system_torch: reuseTorch,
    });
    banner(`Started ostris/ai-toolkit installation (PID ${res.pid || 'pending'}).`);
    await pollInstallStatus();
    ensureInstallPolling();
  } catch (e) {
    banner(e.message, true);
  }
});

$('btn-remove-rt').addEventListener('click', async () => {
  try {
    const res = await api('runtime_remove');
    stopInstallPolling();
    logsPinnedOpen = false;
    banner(res.message || 'Removed isolated ai-toolkit runtime.');
    await refresh();
  } catch (e) {
    banner(e.message, true);
  }
});

$('btn-new-ds').addEventListener('click', () => {
  selectedDs = null;
  $('ds-name').value = '';
  $('ds-trigger').value = '';
  $('ds-folder').value = '';
  $('ds-items').value = '';
});
$('btn-save-ds').addEventListener('click', async () => {
  try {
    const items = $('ds-items').value.split('\n').map((l) => l.trim()).filter(Boolean).map((l) => {
      const [fn, ...rest] = l.split('|');
      return { filename: (fn || '').trim(), caption: rest.join('|').trim() };
    });
    const payload = {
      name: $('ds-name').value.trim(),
      trigger_word: $('ds-trigger').value.trim(),
      folder: $('ds-folder').value.trim(),
      items,
    };
    if (selectedDs) {
      payload.dataset_id = selectedDs.id;
      payload.expected_revision = selectedDs.revision;
    }
    const r = await api('dataset_save', payload);
    banner(`Saved dataset ${r.dataset_id} (rev ${r.revision}).`);
    await refresh();
  } catch (e) {
    banner(e.message, true);
  }
});
$('pl-arch').addEventListener('change', () => {
  const cur = $('pl-model').value.trim();
  const next = DEFAULT_MODELS[$('pl-arch').value];
  if (next && (!cur || DEFAULT_MODEL_SET.has(cur))) {
    $('pl-model').value = next;
  }
});
$('btn-new-plan').addEventListener('click', () => {
  selectedPlan = null;
  $('pl-name').value = '';
  const def = DEFAULT_MODELS[$('pl-arch').value];
  if (def) $('pl-model').value = def;
});
$('btn-save-plan').addEventListener('click', async () => {
  try {
    const payload = {
      name: $('pl-name').value.trim(),
      dataset_id: $('pl-ds').value,
      arch: $('pl-arch').value,
      base_model: $('pl-model').value.trim(),
      rank: Number($('pl-rank').value),
      steps: Number($('pl-steps').value),
      learning_rate: Number($('pl-lr').value),
      resolution: Number($('pl-res').value),
    };
    if (selectedPlan) {
      payload.plan_id = selectedPlan.id;
      payload.expected_revision = selectedPlan.revision;
    }
    const r = await api('plan_save', payload);
    banner(`Saved training plan ${r.plan_id} (rev ${r.revision}).`);
    await refresh();
  } catch (e) {
    banner(e.message, true);
  }
});
$('btn-preflight').addEventListener('click', async () => {
  if (!selectedPlan) return banner('Select a saved plan first.', true);
  try {
    const r = await api('preflight', { plan_id: selectedPlan.id });
    if (r.install_status) renderRuntimeBanner(r.install_status);
    const box = $('preflight-box');
    box.innerHTML = '';
    for (const iss of r.issues || []) {
      const n = document.createElement('div');
      n.className = 'notice';
      if (iss.level === 'error') n.dataset.tone = 'danger';
      n.textContent = `[${iss.level.toUpperCase()}] ${iss.message}`;
      box.appendChild(n);
    }
  } catch (e) {
    banner(e.message, true);
  }
});
$('btn-train-plan').addEventListener('click', async () => {
  if (!selectedPlan) return banner('Select a saved plan first.', true);
  try {
    banner('Launching train_lora GPU job…');
    const r = await api('train_lora', { plan_id: selectedPlan.id });
    banner(`Training finished: ${r.relative_path || r.run_id || 'completed'}.`);
    await refresh();
  } catch (e) {
    banner(e.message, true);
  }
});

window.addEventListener('beforeunload', () => stopInstallPolling());

host = connect(APP_ID, {
  onInit: () => refresh().catch((e) => banner(e.message, true)),
  onState: () => refresh().catch(() => {}),
});
