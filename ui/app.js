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

const GPU_TIERS = [8, 12, 24, 48];

let host = null;
let datasets = [];
let plans = [];
let runs = [];
let selectedDs = null;
let selectedPlan = null;
let lastInstallStatus = null;
let lastAudit = null;
let pollTimer = null;
let logsPinnedOpen = false;

function el(tag, className = '', text = '') {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== '') node.textContent = String(text);
  return node;
}

function banner(msg, danger = false) {
  const node = $('banner');
  node.textContent = msg;
  node.dataset.tone = danger ? 'danger' : 'info';
  node.hidden = !msg;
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
    progBar.value = Math.max(4, pct);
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
  const auditSel = $('audit-ds');
  const prevAuditDs = auditSel.value;

  list.replaceChildren();
  sel.replaceChildren();
  auditSel.replaceChildren();

  for (const ds of datasets) {
    const opt = document.createElement('option');
    opt.value = ds.id;
    opt.textContent = `${ds.name} (${ds.trigger_word})`;
    sel.appendChild(opt);

    const auditOpt = document.createElement('option');
    auditOpt.value = ds.id;
    auditOpt.textContent = `${ds.name} (${ds.item_count} items)`;
    auditSel.appendChild(auditOpt);

    const row = el('div', 'list-item' + (selectedDs?.id === ds.id ? ' selected' : ''));
    const left = el('div', '', `${ds.name} · trigger "${ds.trigger_word}"`);
    const badge = el('span', 'pill tabular', `${ds.item_count} items · r${ds.revision}`);
    row.append(left, badge);
    row.addEventListener('click', async () => {
      const full = (await api('dataset_get', { dataset_id: ds.id })).dataset;
      selectedDs = full;
      $('ds-name').value = full.name;
      $('ds-trigger').value = full.trigger_word;
      $('ds-folder').value = full.folder;
      $('ds-items').value = (full.items || []).map((i) => `${i.filename} | ${i.caption}`).join('\n');
      auditSel.value = full.id;
      renderDatasets();
    });
    list.appendChild(row);
  }

  if (selectedPlan?.dataset_id) sel.value = selectedPlan.dataset_id;
  if (selectedDs?.id) {
    auditSel.value = selectedDs.id;
  } else if (prevAuditDs && datasets.some((d) => d.id === prevAuditDs)) {
    auditSel.value = prevAuditDs;
  }
}

function renderPlans() {
  const list = $('plan-list');
  list.replaceChildren();
  for (const pl of plans) {
    const row = el('div', 'list-item' + (selectedPlan?.id === pl.id ? ' selected' : ''));
    const left = el('div', 'tabular', `${pl.name} (${ARCH_LABELS[pl.arch] || pl.arch}, r=${pl.rank}, ${pl.steps} steps)`);
    const badge = el('span', 'pill tabular', `${pl.resolution}px`);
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
  box.replaceChildren();
  if (!runs.length) {
    box.appendChild(
      el('div', 'rt-meta', 'No LoRA runs yet. Install ai-toolkit, run preflight, then launch train_lora as a GPU job.'),
    );
    return;
  }
  for (const r of runs) {
    const row = el('div', 'list-item mono', `${r.id} · ${r.status} · ${r.relative_path || 'pending'}`);
    box.appendChild(row);
  }
}

function kpiTile(label, value, sub = '') {
  const tile = el('div', 'audit-kpi');
  tile.append(
    el('span', 'audit-kpi-label', label),
    el('span', 'audit-kpi-value tabular', value),
  );
  if (sub) tile.appendChild(el('span', 'audit-kpi-sub tabular', sub));
  return tile;
}

function statusTone(status) {
  if (status === 'ready' || status === 'fit') return 'ok';
  if (['warnings', 'tight', 'low_res_only', 'rank_only'].includes(status)) return 'warn';
  if (status === 'issues' || status === 'oom') return 'danger';
  return '';
}

function statusLabel(status) {
  const map = {
    ready: 'Ready',
    warnings: 'Warnings',
    issues: 'Needs Fixes',
    fit: 'Fits',
    tight: 'Tight',
    low_res_only: 'Low-Res Only',
    rank_only: 'Lower Rank',
    oom: 'OOM',
  };
  return map[status] || status;
}

function renderAuditReport(report) {
  lastAudit = report;
  const pill = $('audit-status-pill');
  const hostBox = $('audit-results');
  if (!report) {
    pill.textContent = 'Idle';
    pill.dataset.tone = '';
    hostBox.replaceChildren(
      el('div', 'rt-meta', 'Select a saved dataset and click Run Dataset Audit to inspect image headers, aspect buckets, captions, duplicates, and GPU budgets.'),
    );
    return;
  }

  pill.textContent = `${statusLabel(report.status)} · ${report.dataset_name}`;
  pill.dataset.tone = statusTone(report.status);

  const cap = report.caption_audit || {};
  const res = report.resolution_summary || {};
  const dup = report.duplicate_summary || {};

  // 1. KPI strip
  const kpis = el('div', 'audit-kpis');
  const resRange = res.max_width > 0
    ? `${res.min_width}×${res.min_height} – ${res.max_width}×${res.max_height}`
    : 'No valid headers';
  const fmtStr = (report.format_counts || []).map((f) => `${f.format.toUpperCase()} ${f.count}`).join(' · ') || 'none';
  kpis.append(
    kpiTile('Valid Images', `${report.valid_images ?? 0} / ${report.total_images ?? 0}`, fmtStr),
    kpiTile(
      'Trigger Coverage',
      `${Number(cap.trigger_coverage_pct ?? 0).toFixed(1)}%`,
      report.trigger_word ? `"${report.trigger_word}" (${cap.trigger_hits ?? 0}/${cap.total_checked ?? 0})` : 'No trigger set',
    ),
    kpiTile(
      'Caption Health',
      `${cap.valid_captions ?? 0} valid`,
      `${cap.missing_captions ?? 0} missing · ${cap.empty_captions ?? 0} empty · ${cap.short_captions ?? 0} short`,
    ),
    kpiTile(
      'Exact Duplicates',
      String(dup.duplicate_file_count ?? 0),
      `${dup.duplicate_groups_count ?? 0} group(s) · ${dup.unique_hashes ?? 0} unique SHA-256`,
    ),
    kpiTile(
      'Dimensions',
      resRange,
      `${res.low_res_count ?? 0} below ${res.target_resolution ?? 1024}px`,
    ),
  );

  // 2. Two-column findings: Aspect-ratio histogram + Caption/Duplicate issues
  const cols = el('div', 'audit-columns');

  const bucketCard = el('div', 'audit-subcard');
  bucketCard.appendChild(el('strong', '', 'Aspect-Ratio Bucket Histogram'));
  const buckets = report.aspect_buckets || [];
  if (!buckets.length) {
    bucketCard.appendChild(el('div', 'rt-meta', 'No readable PNG/JPEG/WebP/BMP headers found in folder.'));
  } else {
    for (const b of buckets) {
      const brow = el('div', 'bucket-row');
      const prog = document.createElement('progress');
      prog.className = 'bucket-meter';
      prog.max = 100;
      prog.value = Math.max(0, Math.min(100, Number(b.pct) || 0));
      brow.append(
        el('span', 'mono tabular', b.bucket),
        prog,
        el('span', 'tabular', `${b.count} (${Number(b.pct).toFixed(1)}%)`),
      );
      bucketCard.appendChild(brow);
    }
  }

  const findingsCard = el('div', 'audit-subcard');
  findingsCard.appendChild(el('strong', '', 'Caption, Duplicate & Quality Findings'));
  const ul = el('ul', 'audit-list');
  for (const rec of report.recommendations || []) {
    ul.appendChild(el('li', '', rec));
  }
  findingsCard.appendChild(ul);

  const dupGroups = report.duplicate_groups || [];
  if (dupGroups.length) {
    findingsCard.appendChild(el('div', 'rt-meta', 'Duplicate SHA-256 groups:'));
    for (const g of dupGroups.slice(0, 6)) {
      findingsCard.appendChild(
        el('div', 'rt-meta mono tabular', `${g.sha256} (${g.count}×): ${(g.files || []).join(', ')}`),
      );
    }
  }
  if ((cap.missing_trigger_files || []).length) {
    findingsCard.appendChild(
      el('div', 'rt-meta mono', `Missing trigger: ${cap.missing_trigger_files.slice(0, 8).join(', ')}`),
    );
  }
  cols.append(bucketCard, findingsCard);

  // 3. Deterministic GPU VRAM + Step/ETA Budget Matrix (8/12/24/48 GB)
  const matrixWrap = el('div', 'audit-table-wrap');
  const table = el('table', 'audit-table');
  const thead = document.createElement('thead');
  const hrow = document.createElement('tr');
  hrow.append(
    el('th', '', 'Preset'),
    el('th', '', 'Steps'),
    ...GPU_TIERS.map((gb) => el('th', 'tabular', `${gb} GB GPU`)),
  );
  thead.appendChild(hrow);
  table.appendChild(thead);

  const tbody = document.createElement('tbody');
  const byArch = new Map();
  for (const cell of report.gpu_budget_matrix || []) {
    if (!byArch.has(cell.arch)) {
      byArch.set(cell.arch, { label: cell.label || cell.arch, steps: cell.recommended_steps, tiers: new Map() });
    }
    byArch.get(cell.arch).tiers.set(cell.gpu_vram_gb, cell);
  }

  for (const [archKey, info] of byArch.entries()) {
    const tr = document.createElement('tr');
    tr.append(
      el('td', '', `${info.label} (${archKey})`),
      el('td', 'tabular mono', String(info.steps ?? '—')),
    );
    for (const gb of GPU_TIERS) {
      const td = document.createElement('td');
      const cell = info.tiers.get(gb);
      if (!cell) {
        td.textContent = '—';
      } else {
        const box = el('div', 'gpu-cell');
        const badge = el('span', 'pill tabular', `${statusLabel(cell.status)} · ${(cell.estimated_vram_mb / 1024).toFixed(1)} GB`);
        badge.dataset.tone = statusTone(cell.status);
        const detail = el(
          'span',
          'gpu-cell-meta tabular',
          cell.status === 'oom' ? cell.note :
            `${cell.recommended_resolution}px r=${cell.recommended_rank} · ${cell.est_sec_per_step.toFixed(2)}s/st · ~${cell.eta_minutes.toFixed(1)}m`,
        );
        box.append(badge, detail);
        td.appendChild(box);
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  matrixWrap.appendChild(table);

  hostBox.replaceChildren(kpis, cols, matrixWrap);
}

async function runDatasetAudit(datasetIdOverride = null) {
  const dsId = datasetIdOverride || $('audit-ds').value || selectedDs?.id;
  if (!dsId) {
    banner('Save or select a dataset before running Dataset Audit.', true);
    return;
  }
  const btn = $('btn-run-audit');
  btn.disabled = true;
  try {
    banner('');
    const payload = {
      dataset_id: dsId,
      resolution: Number($('audit-res').value) || 1024,
      rank: Math.max(4, Math.min(128, Number($('audit-rank').value) || 16)),
      min_caption_chars: Math.max(1, Math.min(500, Number($('audit-min-chars').value) || 20)),
    };
    const report = await api('dataset_audit', payload);
    renderAuditReport(report);
    banner(`Audited dataset "${report.dataset_name}": ${report.valid_images}/${report.total_images} valid images.`);
  } catch (e) {
    banner(e.message, true);
  } finally {
    btn.disabled = false;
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
$('btn-audit-selected').addEventListener('click', () => {
  runDatasetAudit(selectedDs?.id || $('audit-ds').value).catch((e) => banner(e.message, true));
});
$('btn-run-audit').addEventListener('click', () => {
  runDatasetAudit().catch((e) => banner(e.message, true));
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
    box.replaceChildren();
    for (const iss of r.issues || []) {
      const n = el('div', 'notice', `[${iss.level.toUpperCase()}] ${iss.message}`);
      if (iss.level === 'error') n.dataset.tone = 'danger';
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
