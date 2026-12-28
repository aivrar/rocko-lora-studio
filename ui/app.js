import { connect } from './bridge.js';

const APP_ID = 'rocko-lora-studio';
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
  if (res && res.ok === false) throw new Error(res.error?.message || res.error?.code || 'Error');
  return res;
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

  $('rt-pill').textContent = rtR.ready ? 'ai-toolkit: Ready' : `ai-toolkit: Optional (${(rtR.missing || []).length} missing)`;
  renderRuntimeDrawer(rtR);
  renderDatasets();
  renderPlans();
  renderRuns();
}

function renderRuntimeDrawer(rt) {
  const box = $('rt-details');
  box.innerHTML = '';
  const n = document.createElement('div');
  n.className = 'notice';
  n.textContent = rt.ready ? 'Isolated ai-toolkit runtime is ready.' : 'Optional GPU runtime not installed yet. Nothing downloads automatically.';
  box.appendChild(n);
  if ((rt.missing || []).length) {
    const ul = document.createElement('ul');
    for (const m of rt.missing) {
      const li = document.createElement('li');
      li.textContent = `Missing: ${m}`;
      ul.appendChild(li);
    }
    box.appendChild(ul);
  }
  const ol = document.createElement('ol');
  for (const s of rt.steps || []) {
    const li = document.createElement('li');
    li.textContent = s;
    ol.appendChild(li);
  }
  box.appendChild(ol);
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
    p.textContent = 'No LoRA runs yet. Run preflight then launch train_lora as a GPU job.';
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
$('btn-runtime').addEventListener('click', () => { $('drawer-rt').hidden = false; });
$('close-rt').addEventListener('click', () => { $('drawer-rt').hidden = true; });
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

host = connect(APP_ID, {
  onInit: () => refresh().catch((e) => banner(e.message, true)),
  onState: () => refresh().catch(() => {}),
});
