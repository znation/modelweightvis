// The live session in the page: the model runs here, on WebGPU, instead of on
// a modelweightvis server. A live bundle (`modelweightvis --live MODEL --out
// DIR`) loads this module from its index.html. It reads live/meta.json,
// streams the checkpoint from the Hugging Face Hub into the engine (cached in
// the browser after the first visit), then plays the server's part for the
// overlay through window.liveTransport: the same events (token, frame,
// status, prompt, pace) and requests (prompt, pace), and the same token loop
// as src/live/session.rs.

import init, { LiveEngine } from './pkg/live_engine.js';

const here = new URL('.', import.meta.url);
const CACHE = 'modelweightvis-live';
/// Slowest and fastest pace, in steps per second (as the server's).
const MIN_RATE = 0.1, MAX_RATE = 1000;
/// `?profile` in the page URL logs each prompt's mean step phases.
const PROFILE = new URLSearchParams(location.search).has('profile');

// ---------- events ----------
const handlers = {};
const replay = {};  // latest status and pace, for a late subscriber
function emit(ev, data) {
  if (ev === 'status' || ev === 'pace') replay[ev] = data;
  (handlers[ev] || []).forEach((h) => h(data));
}
// `progress` in [0, 1], when the step has a known size.
const status = (state, detail, progress) =>
  emit('status', progress == null ? { state, detail } : { state, detail, progress });

// ---------- pace and prompts ----------
// A prompt runs until it ends or a newer one replaces it (its epoch then is
// no longer current); pacing waits between steps.
const pace = { rate: 0, paused: false, steps: 0 };
let epoch = 0, queued = null, running = false;
let wake = () => {};
let changed = new Promise((r) => { wake = r; });
function notify() {
  const w = wake;
  changed = new Promise((r) => { wake = r; });
  w();
}

// Wait until the next step of prompt `ep` may start (`clock.last`: when the
// previous one did); false once a newer prompt has arrived.
async function waitPace(ep, clock) {
  for (;;) {
    if (epoch !== ep) return false;
    if (pace.paused) {
      if (pace.steps === 0) { await changed; continue; }
      pace.steps--;
    } else if (pace.rate > 0 && clock.last != null) {
      const wait = clock.last + 1000 / pace.rate - performance.now();
      if (wait > 0) {
        await Promise.race([changed, new Promise((r) => setTimeout(r, wait))]);
        continue;
      }
    }
    // Let the page paint between steps even at full speed.
    await new Promise((r) => setTimeout(r, 0));
    if (epoch !== ep) return false;
    clock.last = performance.now();
    return true;
  }
}

function applyPace(req) {
  if (req.rate !== undefined) {
    const r = Number(req.rate);
    pace.rate = r > 0 && Number.isFinite(r) ? Math.min(Math.max(r, MIN_RATE), MAX_RATE) : 0;
  }
  if (req.paused !== undefined) { pace.paused = !!req.paused; pace.steps = 0; }
  if (req.step && pace.paused) pace.steps++;
  notify();
  emit('pace', { rate: pace.rate, paused: pace.paused });
}

// ---------- loading ----------
// The bytes of `url`, streamed: from this site's private file system (the
// browser's own storage, kept across visits), or from the network while a copy
// is written there. A copy is committed only when complete, and Hub URLs at a
// pinned revision never change. `size`, when known, double-checks a copy.
async function folder() {
  try {
    return await (await navigator.storage.getDirectory()).getDirectoryHandle(CACHE, { create: true });
  } catch {
    return null;  // no OPFS (or no storage): download every visit
  }
}
const fileName = (url) => url.replace(/^https:\/\//, '').replace(/[^A-Za-z0-9._-]/g, '_');

let downloads = 0;  // files fetched from the network so far

async function open(dir, url, size) {
  const name = fileName(url);
  if (dir) {
    try {
      const file = await (await dir.getFileHandle(name)).getFile();
      if (size == null || file.size === size) return file.stream();
    } catch {}
  }
  downloads++;
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  let w = null;
  try {
    if (dir) w = await (await dir.getFileHandle(name, { create: true })).createWritable();
  } catch (e) {
    console.warn('[live] not caching', url, e);
  }
  if (!w) return r.body;
  const reader = r.body.getReader();
  const drop = (e) => {
    console.warn('[live] not caching', url, e);
    w.abort().catch(() => {});
    w = null;
  };
  return new ReadableStream({
    async pull(out) {
      const { value, done } = await reader.read();
      if (done) {
        if (w) await w.close().catch(drop);
        out.close();
        return;
      }
      if (w) await w.write(value).catch(drop);
      out.enqueue(value);
    },
    cancel(reason) {
      if (w) w.abort().catch(() => {});
      return reader.cancel(reason);
    },
  });
}

// Drop copies of this repo's other revisions.
async function prune(dir, meta) {
  const repo = fileName(`https://huggingface.co/${meta.repo}/resolve/`);
  const keep = fileName(`https://huggingface.co/${meta.repo}/resolve/${meta.revision}/`);
  try {
    for await (const name of dir.keys()) {
      if (name.startsWith(repo) && !name.startsWith(keep)) await dir.removeEntry(name);
    }
  } catch {}
}

async function bytes(dir, url) {
  return new Uint8Array(await new Response(await open(dir, url)).arrayBuffer());
}

async function load(meta) {
  const hub = `https://huggingface.co/${meta.repo}/resolve/${meta.revision}/`;
  status('loading', 'starting WebGPU', 0);
  const dir = await folder();
  if (dir) await prune(dir, meta);
  await init({ module_or_path: new URL('pkg/live_engine_bg.wasm', here) });
  status('loading', 'fetching the tokenizer', 0);
  const [config, tokenizer] = await Promise.all([bytes(dir, hub + 'config.json'), bytes(dir, hub + 'tokenizer.json')]);
  const engine = await LiveEngine.create(config, tokenizer, JSON.stringify(meta.tensors));
  // The overlay reads the frame by meta.json's tensor order.
  const key = (ts) => ts.map((t) => `${t.name} ${t.rb}x${t.cb}`).join('\n');
  if (key(JSON.parse(engine.specs_json())) !== key(meta.tensors)) {
    throw new Error('the engine and live/meta.json disagree on the tensors; rewrite the bundle');
  }
  const total = meta.sizes.reduce((a, b) => a + b, 0);
  const mb = (n) => (n / 1e6).toFixed(0);
  let done = 0, shown = 0;
  for (const [i, name] of meta.files.entries()) {
    const before = downloads;
    const reader = (await open(dir, hub + name, meta.sizes[i])).getReader();
    const how = downloads > before
      ? 'downloading the weights from the Hugging Face Hub (first visit only)'
      : "reading the weights from this browser's storage";
    for (;;) {
      const { value, done: end } = await reader.read();
      if (end) break;
      engine.feed(i, value);
      done += value.length;
      if (performance.now() - shown > 250) {
        shown = performance.now();
        status('loading', `${how}: ${mb(done)} / ${mb(total)} MB`, done / total);
      }
    }
  }
  engine.finish_load();
  // One throwaway step, so the browser compiles every kernel now rather than
  // stalling the first prompt.
  status('loading', 'preparing the GPU kernels', 1);
  const [a, b] = engine.encode('Hello world');
  (await engine.step(a, b ?? a, 0)).free();
  engine.reset();
  return engine;
}

let lastPhases = null;
function logPhases() {
  const p = lastPhases;
  if (!PROFILE || !p || !p.steps) return;
  const ms = p.sum.map((s) => (s / p.steps).toFixed(1));
  console.log(`[live] ${p.steps} steps; mean forward ${ms[0]} ms, backward ${ms[1]} ms, bins ${ms[2]} ms`);
}

// ---------- the token loop (src/live/session.rs: step_prompt) ----------
async function runPrompt(engine, stop, meta, p) {
  engine.reset();
  const limit = engine.max_positions();
  let ids;
  if (p.mode === 'read') {
    ids = Array.from(engine.encode(p.text)).slice(0, limit);
  } else {
    ids = Array.from(engine.chat_prompt(p.text, !!p.thinking));
    if (ids.length + meta.max_tokens > limit) {
      throw new Error(`a prompt of ${ids.length} tokens plus ${meta.max_tokens} to generate exceeds the ${limit}-position limit`);
    }
  }
  emit('prompt', {
    mode: p.mode,
    tokens: ids.map((id) => engine.detok_push(id)),
    markers: ids.flatMap((id, i) => (engine.is_marker(id) ? [i] : [])),
  });
  const clock = { last: null }, rate = { last: null, tps: 0 };
  const phases = { sum: [0, 0, 0], steps: 0 };
  lastPhases = phases;
  const frame = (pos, f, generated) => {
    if (PROFILE) {
      engine.phase_ms().forEach((ms, i) => { phases.sum[i] += ms; });
      phases.steps++;
    }
    const now = performance.now();
    if (rate.last != null) {
      const inst = 1000 / Math.max(now - rate.last, 1e-3);
      rate.tps = rate.tps === 0 ? inst : 0.9 * rate.tps + 0.1 * inst;
    }
    rate.last = now;
    const m = f.margin;
    emit('token', {
      pos,
      token: generated ? engine.detok_push(f.next) : null,
      marker: engine.is_marker(f.next),
      chose: engine.token_text(f.next),
      runner_up: engine.token_text(f.runner_up),
      margin: Number.isFinite(m) ? Math.round(m * 100) / 100 : null,
      tps: Math.round(rate.tps * 10) / 10,
    });
    emit('frame', { pos, scales: f.scales, codes: f.codes });
    f.free();
  };
  for (let pos = 0; pos + 1 < ids.length; pos++) {
    if (!(await waitPace(p.epoch, clock))) return false;
    frame(pos, await engine.step(ids[pos], ids[pos + 1], 0), false);
  }
  if (p.mode === 'read' || !ids.length) return true;
  let cur = ids[ids.length - 1];
  for (let pos = ids.length - 1; pos < ids.length - 1 + meta.max_tokens; pos++) {
    if (!(await waitPace(p.epoch, clock))) return false;
    const f = await engine.step(cur, undefined, meta.temp);
    if (stop.has(f.next)) { f.free(); break; }
    cur = f.next;
    frame(pos, f, true);
  }
  return true;
}

async function serve(engine, meta) {
  const stop = new Set(engine.stop_ids());
  running = true;
  while (queued) {
    const p = queued;
    queued = null;
    if (p.epoch !== epoch) continue;
    status('running', p.mode);
    let detail;
    try {
      detail = (await runPrompt(engine, stop, meta, p)) ? 'done' : 'stopped';
    } catch (e) {
      console.warn('[live] prompt failed:', e);
      detail = `error: ${e.message || e}`;
    }
    logPhases();
    status('ready', detail);
  }
  running = false;
}

// ---------- start ----------
let resolveMeta;
const ready = new Promise((r) => { resolveMeta = r; });
let session = null;  // { engine, meta } once loaded

window.liveTransport = {
  meta: () => ready,
  subscribe(on) {
    for (const [ev, h] of Object.entries(on)) (handlers[ev] = handlers[ev] || []).push(h);
    for (const ev of ['status', 'pace']) if (replay[ev] && on[ev]) on[ev](replay[ev]);
  },
  async prompt(text, mode, thinking) {
    if (!session) throw new Error('the model is still loading');
    if (!String(text).trim()) throw new Error('empty prompt');
    queued = { text, mode: mode === 'read' ? 'read' : 'generate', thinking: !!thinking, epoch: ++epoch };
    pace.steps = 0;
    notify();
    if (!running) serve(session.engine, session.meta);
  },
  async pace(body) { applyPace(body); },
};

const overlay = document.createElement('script');
overlay.src = new URL('overlay.js', here).href;
document.body.appendChild(overlay);

(async () => {
  emit('pace', { rate: pace.rate, paused: pace.paused });
  const meta = await (await fetch(new URL('meta.json', here))).json();
  if (!navigator.gpu) {
    status('error', 'this browser has no WebGPU (try a recent Chrome, Edge or Safari)');
    return;
  }
  try {
    const t0 = performance.now();
    const engine = await load(meta);
    console.log(`[live] ${meta.model} on ${engine.adapter()} in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    engine.set_profile(PROFILE);
    meta.thinking = engine.has_thinking();
    session = { engine, meta };
    resolveMeta(meta);
    status('ready', `type a prompt (${engine.adapter()})`);
  } catch (e) {
    console.error('[live] loading failed:', e);
    status('error', String(e.message || e));
  }
})();
