const PROTOCOL = 'rocko-app-bridge';
const VERSION = 1;
const MAX_BYTES = 262144;
const MAX_IN_FLIGHT = 4;
const MAX_RATE_RETRIES = 2;
const MAX_READY_RETRIES = 10;
const INVOKE_TIMEOUT_MS = 75000;
const encoder = typeof TextEncoder === 'function' ? new TextEncoder() : null;

function byteLength(obj) {
  const json = JSON.stringify(obj);
  return encoder ? encoder.encode(json).length : json.length;
}

function makeError(code, message, retryable = false, currentRevision) {
  const err = new Error(message || code);
  err.code = code;
  err.retryable = Boolean(retryable);
  if (currentRevision !== undefined) err.current_revision = currentRevision;
  return err;
}

function computeMode(width, height) {
  if (height < 480) return 'short';
  if (width < 760) return 'compact';
  return 'wide';
}

export function connect(
  appId,
  { onInit, onState } = {},
  { win = globalThis.window, readyIntervalMs = 1000, retryDelayMs = 250 } = {},
) {
  const doc = win?.document;
  let sessionNonce = null;
  let disposed = false;
  let seq = 0;
  let readyRetries = 0;
  let readyTimer = null;
  let statusShown = false;
  let ro = null;

  const queue = [];
  const inFlight = new Map();
  const retrying = new Map();

  function post(msg) {
    win.parent.postMessage(msg, '*');
  }

  function setStatus(text) {
    const el = doc?.getElementById?.('shell-status');
    if (!el) return;
    el.textContent = text;
    if ('hidden' in el) el.hidden = !text;
    statusShown = Boolean(text);
  }

  function applyMode(w, h) {
    if (!doc?.body?.dataset) return;
    const width = Number.isFinite(w) ? w : (doc.documentElement?.clientWidth || win.innerWidth || 0);
    const height = Number.isFinite(h) ? h : (doc.documentElement?.clientHeight || win.innerHeight || 0);
    doc.body.dataset.mode = computeMode(width, height);
  }

  function nextRequestId() {
    seq += 1;
    return `r${seq}_${Math.random().toString(36).slice(2, 8)}`;
  }

  function sendReady() {
    post({ protocol: PROTOCOL, version: VERSION, type: 'app.ready', app_id: appId });
  }

  function scheduleReady() {
    readyTimer = setTimeout(() => {
      readyTimer = null;
      if (disposed || sessionNonce !== null) return;
      if (readyRetries >= MAX_READY_RETRIES) {
        setStatus('Unable to connect to host. Reopen this app to retry.');
        return;
      }
      readyRetries += 1;
      sendReady();
      scheduleReady();
    }, readyIntervalMs);
    readyTimer.unref?.();
  }

  function pump() {
    if (disposed || sessionNonce === null) return;
    while (inFlight.size < MAX_IN_FLIGHT && queue.length > 0) {
      const entry = queue.shift();
      const requestId = nextRequestId();
      const msg = {
        protocol: PROTOCOL,
        version: VERSION,
        type: 'app.invoke',
        app_id: appId,
        session_nonce: sessionNonce,
        request_id: requestId,
        tool: entry.tool,
        arguments: entry.args,
      };
      let size;
      try {
        size = byteLength(msg);
      } catch (err) {
        entry.reject(makeError('bridge.serialize_error', err.message, false));
        continue;
      }
      if (size > MAX_BYTES) {
        entry.reject(makeError('bridge.too_large', `Message exceeds ${MAX_BYTES} bytes`, false));
        continue;
      }
      const timer = setTimeout(() => {
        const active = inFlight.get(requestId);
        if (!active) return;
        inFlight.delete(requestId);
        active.entry.reject(makeError('bridge.timeout', 'Host invoke timed out', false));
        pump();
      }, INVOKE_TIMEOUT_MS);
      timer.unref?.();
      inFlight.set(requestId, { entry, timer });
      post(msg);
    }
  }

  function onMessage(event) {
    if (disposed || !event || event.source !== win.parent) return;
    const msg = event.data;
    if (!msg || typeof msg !== 'object') return;
    if (msg.protocol !== PROTOCOL || msg.version !== VERSION || msg.app_id !== appId) return;

    if (msg.type === 'host.init') {
      if (typeof msg.session_nonce !== 'string' || !msg.session_nonce) return;
      if (sessionNonce === null) {
        sessionNonce = msg.session_nonce;
        if (readyTimer !== null) {
          clearTimeout(readyTimer);
          readyTimer = null;
        }
        if (statusShown) setStatus('');
      } else if (msg.session_nonce !== sessionNonce) {
        return;
      }
      if (doc?.documentElement?.dataset) {
        doc.documentElement.dataset.theme = msg.theme ? String(msg.theme) : 'dark';
        doc.documentElement.dataset.density = msg.density ? String(msg.density) : 'normal';
      }
      applyMode();
      onInit?.({
        state: msg.initial_state !== undefined ? msg.initial_state : msg.state,
        tools: msg.tools ?? [],
        theme: msg.theme,
        density: msg.density,
        state_revision: msg.state_revision,
        dashboard_level: msg.dashboard_level,
        recent_activity: msg.recent_activity,
        host_origin: msg.host_origin,
      });
      pump();
      return;
    }

    if (sessionNonce === null || msg.session_nonce !== sessionNonce) return;

    if (msg.type === 'host.state.changed') {
      onState?.({
        state: msg.state,
        state_revision: msg.state_revision,
        actor: msg.actor,
        tool: msg.tool,
      });
      return;
    }

    if (msg.type === 'host.invoke.result' || msg.type === 'host.invoke.error') {
      const active = inFlight.get(msg.request_id);
      if (!active) return;
      inFlight.delete(msg.request_id);
      clearTimeout(active.timer);
      const { entry } = active;

      if (msg.type === 'host.invoke.result') {
        const res = msg.result;
        const out =
          res && typeof res === 'object' && !Array.isArray(res) && !('ok' in res) && typeof msg.ok === 'boolean'
            ? { ok: msg.ok, ...res }
            : res !== undefined
              ? res
              : { ok: Boolean(msg.ok) };
        entry.resolve(out);
        pump();
        return;
      }

      if (msg.code === 'bridge.rate_limited' && entry.retries < MAX_RATE_RETRIES) {
        entry.retries += 1;
        const t = setTimeout(() => {
          retrying.delete(t);
          if (disposed) return;
          queue.unshift(entry);
          pump();
        }, retryDelayMs * entry.retries);
        t.unref?.();
        retrying.set(t, entry);
        pump();
        return;
      }

      entry.reject(
        makeError(
          msg.code || 'bridge.error',
          msg.message || 'Invoke failed',
          Boolean(msg.retryable),
          msg.current_revision,
        ),
      );
      pump();
    }
  }

  function onResize() {
    applyMode();
  }

  function invoke(tool, args = {}) {
    if (disposed) {
      return Promise.reject(makeError('bridge.disposed', 'Bridge has been disposed', false));
    }
    let preSize;
    try {
      preSize = byteLength({
        protocol: PROTOCOL,
        version: VERSION,
        type: 'app.invoke',
        app_id: appId,
        session_nonce: sessionNonce || '',
        request_id: 'r0_000000',
        tool,
        arguments: args,
      });
    } catch (err) {
      return Promise.reject(makeError('bridge.serialize_error', err.message, false));
    }
    if (preSize > MAX_BYTES) {
      return Promise.reject(makeError('bridge.too_large', `Message exceeds ${MAX_BYTES} bytes`, false));
    }
    return new Promise((resolve, reject) => {
      queue.push({ tool, args, resolve, reject, retries: 0 });
      pump();
    });
  }

  function requestState() {
    if (disposed || sessionNonce === null) return false;
    post({
      protocol: PROTOCOL,
      version: VERSION,
      type: 'app.state.request',
      app_id: appId,
      session_nonce: sessionNonce,
    });
    return true;
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    if (readyTimer !== null) {
      clearTimeout(readyTimer);
      readyTimer = null;
    }
    win.removeEventListener?.('message', onMessage);
    if (ro) {
      ro.disconnect();
      ro = null;
    } else {
      win.removeEventListener?.('resize', onResize);
    }
    const err = makeError('bridge.disposed', 'Bridge disposed', false);
    for (const { entry, timer } of inFlight.values()) {
      clearTimeout(timer);
      entry.reject(err);
    }
    inFlight.clear();
    for (const [timer, entry] of retrying.entries()) {
      clearTimeout(timer);
      entry.reject(err);
    }
    retrying.clear();
    while (queue.length > 0) queue.shift().reject(err);
  }

  win.addEventListener?.('message', onMessage);
  applyMode();
  if (typeof win.ResizeObserver === 'function' && doc?.documentElement) {
    ro = new win.ResizeObserver((entries) => {
      const rect = entries?.[entries.length - 1]?.contentRect;
      if (rect) applyMode(rect.width, rect.height);
      else applyMode();
    });
    ro.observe(doc.documentElement);
  } else {
    win.addEventListener?.('resize', onResize);
  }

  sendReady();
  scheduleReady();

  return { invoke, dispose, requestState };
}
