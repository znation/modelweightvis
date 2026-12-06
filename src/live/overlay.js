// Live importance overlay for a modelweightvis viewer.
//
// Injected into the rendered index.html by the live server (src/live/server.rs),
// or loaded by live-engine/web/live.js when the model runs in this page.
// Subscribes to the session's events through a transport (below), keeps a smoothed per-bin importance
// state for every tensor, and paints it over the Leaflet tile map:
//   brightness = how far the smoothed |importance| sits above that bin's
//                baseline (calibration mean), on a log scale;
//   hue        = net sign: green pushed toward the chosen token, red against.
// The HUD shows the text as tokens. Each step scores the choice of one token
// (over the runner-up). Its text arrives as a `token` event (never dropped) and
// its bins as a `frame` event (dropped for a viewer that falls behind). The
// token of the latest frame on the map is outlined, and every scored token
// glows with the share its frame still has in the map's smoothed picture.
// Two viewers (see "views"): the 2D one, through its globals (`map` plus
// either WIDTH/HEIGHT/WORLD_W/WORLD_H or `activeScene`), and the 3D (`--3d`)
// one, through arbvis's window.arbvisVolume glow API.
(function () {
  'use strict';

  // ---------- transport ----------
  // How the overlay talks to the session: meta() resolves with the session
  // metadata once the model is ready; subscribe() takes a handler per event
  // (token, frame, status, prompt, pace); prompt() and pace() send requests.
  // live.js sets window.liveTransport when the model runs in this page;
  // otherwise it is the live server, over HTTP and Server-Sent Events.
  function serverTransport() {
    // Resolves to the JSON answer; rejects with the server's error.
    function post(path, body) {
      return fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body) }).then(function (r) {
        return r.text().then(function (t) {
          var j = null;
          try { j = JSON.parse(t); } catch (e) { /* plain text */ }
          if (!r.ok) throw new Error((j && j.error) || t || 'HTTP ' + r.status);
          return j;
        });
      });
    }
    return {
      // The server answers meta only after loading + calibrating; poll until then.
      meta: function () {
        return new Promise(function (resolve) {
          (function poll() {
            fetch('live/meta').then(function (r) { if (!r.ok) throw new Error(); return r.json(); })
              .then(resolve, function () { setTimeout(poll, 1500); });
          })();
        });
      },
      subscribe: function (on) {
        var es = new EventSource('live/stream');
        Object.keys(on).forEach(function (ev) {
          es.addEventListener(ev, function (e) { on[ev](JSON.parse(e.data)); });
        });
        es.onerror = function () { setStat('disconnected (retrying)'); };
      },
      prompt: function (text, mode, thinking) {
        return post('live/prompt', { text: text, mode: mode, thinking: !!thinking });
      },
      pace: function (body) { return post('live/pace', body); },
    };
  }
  var transport = window.liveTransport || serverTransport();

  var CODES_PER_OCTAVE = 8;
  var POW = new Float32Array(128);
  for (var c = 1; c < 128; c++) POW[c] = Math.pow(2, (c - 127) / CODES_PER_OCTAVE);
  var GREEN = [70, 255, 130], RED = [255, 70, 70];

  // litPct: auto-contrast target, the share of bins (furthest above their own
  // baseline) that glow. Importance is heavy-tailed, so a fixed ratio threshold
  // leaves almost everything dark; adapting to the current distribution keeps a
  // steady amount of light while the *pattern* moves with the text.
  // dim: brightness (%) of the base tiles underneath, so the glow reads
  // against the weight map instead of competing with its colours.
  var cfg = { tau: 8, litPct: 4, idleFadeMs: 2000, dim: 35 };
  var HB = 512, HLO = -6, HHI = 6;  // histogram of ln(ratio to baseline)
  var hist = new Uint32Array(HB);
  var thr = { lo: Math.log(2), hi: Math.log(4), init: false };
  var tensors = [];
  // The active set: tensors lit by a recent frame, or still easing out. Only
  // these hold arrays, are eased and are painted, so a mixture-of-experts
  // model's thousands of idle experts cost nothing.
  var act = [];
  var needsDraw = true, lastFrameAt = 0, frames = 0, matched = 0, moe = false, queueNote = '';

  // ---------- views ----------
  // Where the bins are drawn. Each view: boxes() resolves each tensor's box
  // by name; dim(pct) sets the brightness of the weights underneath;
  // guard(hud) keeps HUD input off the viewer; render() draws the tensors'
  // current state (lr: ln ratio to baseline, dSig: sign) at the contrast thr.
  function leafletView() {
    // geometry
    function geom() {
      if (typeof activeScene !== 'undefined' && activeScene) {
        return { W: activeScene.width, H: activeScene.height, WW: activeScene.world_w, WH: activeScene.world_h };
      }
      return { W: WIDTH, H: HEIGHT, WW: WORLD_W, WH: WORLD_H };
    }
    function toPoint(g, x, y) {
      return map.latLngToContainerPoint([-(y / g.H) * g.WH, (x / g.W) * g.WW]);
    }

    // overlay canvas
    var cvs = document.createElement('canvas');
    cvs.style.cssText = 'position:absolute;left:0;top:0;pointer-events:none;z-index:450;';
    map.getContainer().appendChild(cvs);
    var ctx = cvs.getContext('2d');
    var dpr = 1;
    function resize() {
      var s = map.getSize();
      dpr = window.devicePixelRatio || 1;
      cvs.width = Math.round(s.x * dpr);
      cvs.height = Math.round(s.y * dpr);
      cvs.style.width = s.x + 'px';
      cvs.style.height = s.y + 'px';
      needsDraw = true;
    }
    resize();
    map.on('resize', resize);
    map.on('move zoomend viewreset', function () { needsDraw = true; });
    map.on('zoomstart', function () { cvs.style.opacity = 0; });
    map.on('zoomend', function () { cvs.style.opacity = 1; });
    // The name of the tensor under the pointer, to the routing line.
    map.on('mousemove', function (e) {
      if (!moe) return;
      var g = geom(), x = e.latlng.lng / g.WW * g.W, y = -e.latlng.lat / g.WH * g.H;
      for (var i = 0; i < tensors.length; i++) {
        var b = tensors[i].bbox;
        if (b && x >= b[0] && x < b[2] && y >= b[1] && y < b[3]) { hoverTensor(tensors[i].name); return; }
      }
    });

    function paint(t) {
      var fx = t.fx, fy = t.fy, pw = Math.ceil(t.cb / fx), ph = Math.ceil(t.rb / fy);
      if (!t.cvs) { t.cvs = document.createElement('canvas'); t.ctx = t.cvs.getContext('2d'); }
      if (!t.img || t.cvs.width !== pw || t.cvs.height !== ph) {
        t.cvs.width = pw; t.cvs.height = ph;
        t.img = t.ctx.createImageData(pw, ph);
      }
      var d = t.img.data, lo = thr.lo, span = thr.hi - thr.lo;
      d.fill(0);
      for (var r = 0; r < t.rb; r++) {
        var row = ((r / fy) | 0) * pw, i = r * t.cb;
        for (var c = 0; c < t.cb; c++, i++) {
          var a = (t.lr[i] - lo) / span;
          if (a <= 0) continue;
          var A = a >= 1 ? 255 : Math.round(a * 255), p = (row + ((c / fx) | 0)) * 4;
          if (A <= d[p + 3]) continue;  // keep the brightest bin in each pooled pixel
          var col = t.dSig[i] >= 0 ? GREEN : RED;
          d[p] = col[0]; d[p + 1] = col[1]; d[p + 2] = col[2]; d[p + 3] = A;
        }
      }
      t.ctx.putImageData(t.img, 0, 0);
      t.dirty = false;
    }

    return {
      is3d: false,
      // labels.json: a list of files, {files}, or {scenes: [{files}]}.
      boxes: function () {
        return fetch('labels.json').then(function (r) { return r.json(); }).then(function (labels) {
          var files = Array.isArray(labels) ? labels : (labels.files || []);
          if (!files.length && labels.scenes) {
            labels.scenes.forEach(function (s) { files = files.concat(s.files || []); });
          }
          var bbox = {};
          files.forEach(function (f) { bbox[f.name] = f.bbox; });
          return bbox;
        });
      },
      dim: function (pct) {
        var pane = map.getPane('tilePane');
        if (pane) pane.style.filter = pct >= 100 ? '' : 'brightness(' + pct / 100 + ') saturate(0.4)';
      },
      guard: function (hud) {
        L.DomEvent.disableClickPropagation(hud);
        L.DomEvent.disableScrollPropagation(hud);
      },
      render: function () {
        var g = geom(), size = map.getSize();
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, size.x, size.y);
        ctx.imageSmoothingEnabled = false;
        for (var ti = 0; ti < act.length; ti++) {
          var t = act[ti];
          if (!t.bbox) continue;
          var p0 = toPoint(g, t.bbox[0], t.bbox[1]), p1 = toPoint(g, t.bbox[2], t.bbox[3]);
          var w = p1.x - p0.x, h = p1.y - p0.y;
          if (p0.x > size.x || p0.y > size.y || p0.x + w < 0 || p0.y + h < 0) continue;
          var fx = Math.ceil(t.cb / Math.max(w * dpr, 1)), fy = Math.ceil(t.rb / Math.max(h * dpr, 1));
          if (fx !== t.fx || fy !== t.fy) { t.fx = fx; t.fy = fy; t.dirty = true; }
          if (t.dirty) paint(t);
          ctx.drawImage(t.cvs, p0.x, p0.y, Math.max(w, 1), Math.max(h, 1));
        }
      },
    };
  }

  // The 3D viewer: tensors are boxes in a volume, each its 2D face extruded
  // through its layer's depth, so the bins light a glow plane per layer
  // (window.arbvisVolume.setGlow). Planes are at most GLOW_MAX texels a side
  // (as live-engine's labels::GLOW_MAX, which sized the bins to match).
  var GLOW_MAX = 256;
  // Each glow update uploads every plane (~4 MB for Qwen3-0.6B), GPU work
  // that competes with the engine's (in a browser session, the WebGPU one in
  // the same GPU process), so the glow updates at most every GLOW_MIN_MS.
  var GLOW_MIN_MS = 33;
  // The viewer's render pixel ratio. At 2 (its default), a browser session
  // ran at ~6 tok/s: the viewer's brick streaming never settled, and its
  // uploads starved the engine; at 1, ~18 (the engine alone: ~22).
  var GLOW_PIXEL_RATIO = 1;
  function volumeView() {
    var api = new Promise(function (resolve) {
      if (window.arbvisVolume) return resolve(window.arbvisVolume);
      window.addEventListener('arbvis-volume', function () { resolve(window.arbvisVolume); }, { once: true });
    });
    // The viewer's module has run by 'load'; one from before the glow API never will.
    window.addEventListener('load', function () {
      if (!window.arbvisVolume) console.error('[live] this 3D viewer has no glow API (window.arbvisVolume); render it with a newer modelweightvis');
    });
    var glow = null, dimPct = null, uploadedAt = -Infinity;
    return {
      is3d: true,
      boxes: function () {
        return api.then(function (v) { return v.ready; }).then(function (r) {
          var vd = r.volDim, s = Math.min(GLOW_MAX / Math.max(vd[0], vd[1], 1), 1);
          var W = Math.max(1, Math.ceil(vd[0] * s)), H = Math.max(1, Math.ceil(vd[1] * s));
          var planes = [], plane = {}, bbox = {};
          r.manifest.forEach(function (e) {
            var b = e.bbox, k = b.z0 + ',' + b.z1;
            if (!(k in plane)) { plane[k] = planes.length; planes.push([b.z0, b.z1]); }
            bbox[e.name] = { x0: b.x0 * s, y0: b.y0 * s, x1: b.x1 * s, y1: b.y1 * s, k: plane[k] };
          });
          glow = { W: W, H: H, data: window.arbvisVolume.setGlow(W, H, planes) };
          window.arbvisVolume.setPixelRatio(GLOW_PIXEL_RATIO);
          if (dimPct != null) window.arbvisVolume.setBaseGain(dimPct / 100);
          return bbox;
        });
      },
      dim: function (pct) {
        dimPct = pct;
        api.then(function (v) { v.setBaseGain(pct / 100); });
      },
      guard: function () {},
      // Splat each lit bin over the texels it covers, keeping the brightest.
      render: function () {
        if (!glow) return;
        var now = performance.now();
        if (now - uploadedAt < GLOW_MIN_MS) { needsDraw = true; return; }
        uploadedAt = now;
        var d = glow.data, W = glow.W, H = glow.H, lo = thr.lo, span = thr.hi - thr.lo;
        d.fill(0);
        for (var ti = 0; ti < act.length; ti++) {
          var t = act[ti], b = t.bbox;
          if (!b) continue;
          var bw = (b.x1 - b.x0) / t.cb, bh = (b.y1 - b.y0) / t.rb, base = b.k * W * H;
          for (var r = 0; r < t.rb; r++) {
            var y0 = Math.max(0, Math.floor(b.y0 + r * bh));
            var y1 = Math.min(H, Math.max(y0 + 1, Math.ceil(b.y0 + (r + 1) * bh)));
            for (var c = 0, i = r * t.cb; c < t.cb; c++, i++) {
              var a = (t.lr[i] - lo) / span;
              if (a <= 0) continue;
              var A = a >= 1 ? 255 : Math.round(a * 255), sg = t.dSig[i] >= 0 ? 255 : 0;
              var x0 = Math.max(0, Math.floor(b.x0 + c * bw));
              var x1 = Math.min(W, Math.max(x0 + 1, Math.ceil(b.x0 + (c + 1) * bw)));
              for (var y = y0; y < y1; y++) {
                for (var x = x0, p = 2 * (base + y * W + x0); x < x1; x++, p += 2) {
                  if (A > d[p]) { d[p] = A; d[p + 1] = sg; }
                }
              }
            }
          }
        }
        window.arbvisVolume.updateGlow();
      },
    };
  }
  var view = (typeof map !== 'undefined' && typeof L !== 'undefined') ? leafletView() : volumeView();

  // ---------- HUD ----------
  var style = document.createElement('style');
  style.textContent =
    '#live-hud{position:absolute;left:10px;bottom:24px;z-index:1100;width:400px;background:rgba(0,0,0,.78);' +
    'color:#ddd;font:12px/1.45 monospace;border-radius:4px;padding:8px 10px;box-sizing:border-box}' +
    '#live-hud.v3d{left:auto;right:10px}' +
    '#live-hud textarea{width:100%;height:54px;box-sizing:border-box;background:#111;color:#eee;border:1px solid #444;' +
    'border-radius:3px;font:12px monospace;padding:4px;resize:vertical}' +
    '#live-hud button{margin:4px 6px 4px 0;background:#2a2a2a;color:#eee;border:1px solid #555;border-radius:3px;' +
    'font:12px monospace;padding:3px 8px;cursor:pointer}#live-hud button:hover{background:#3a3a3a}' +
    '#live-hud button:disabled{opacity:.4;cursor:default}' +
    '#live-text{position:relative;max-height:200px;overflow-y:auto;white-space:pre-wrap;word-break:break-word;' +
    'color:#fff;margin:4px 0;border-top:1px solid #333;padding-top:4px}' +
    '#live-text span{border-radius:2px}#live-text span.mk{color:#777}' +
    '#live-text span.cur{outline:1px solid rgb(255,200,60)}' +
    '#live-text span.miss{text-decoration:underline dotted rgba(255,110,110,.5)}' +
    '#live-hud label{display:flex;align-items:center;gap:6px;color:#aaa}#live-hud input[type=range]{flex:1}' +
    '#live-route{color:#ccc;white-space:normal}#live-hud input[type=number]{background:#111;color:#eee;border:1px solid #444}' +
    '#live-stat{color:#888;margin-top:2px}#live-now{color:#aaa;min-height:1.45em}' +
    '#live-now b.g{color:rgb(70,255,130)}#live-now b.r{color:rgb(255,70,70)}' +
    '#live-load{background:#3a2c08;border:1px solid #b8860b;color:#ffd77a;border-radius:3px;padding:6px 8px;' +
    'margin-bottom:6px;font-weight:bold}#live-load.err{background:#3a0d0d;border-color:#c0392b;color:#ff9b8f}' +
    '#live-load .bar{height:6px;background:#1a1405;border-radius:3px;margin-top:5px;overflow:hidden}' +
    '#live-load .fill{height:100%;width:0;background:#ffb84d;transition:width .25s}' +
    '#live-load.err .bar{display:none}' +
    '#live-load .bar.spin .fill{width:30%;animation:live-spin 1.2s ease-in-out infinite}' +
    '@keyframes live-spin{0%{margin-left:-30%}100%{margin-left:100%}}';
  document.head.appendChild(style);

  var hud = document.createElement('div');
  hud.id = 'live-hud';
  function el(tag, attrs, text) {
    var e = document.createElement(tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text) e.textContent = text;
    return e;
  }
  // The colour key; once frames arrive, the decision the latest one scores.
  var decision = el('div', { id: 'live-now' });
  function showKey() {
    decision.textContent = '';
    decision.removeAttribute('title');
    decision.appendChild(el('b', { class: 'g' }, '■ pushed toward'));
    decision.appendChild(document.createTextNode(' / '));
    decision.appendChild(el('b', { class: 'r' }, '■ against'));
    decision.appendChild(document.createTextNode(' the chosen token'));
  }
  showKey();
  // Until the model is ready: what it is doing, with a progress bar, and
  // the prompt buttons disabled.
  var loadBox = el('div', { id: 'live-load' });
  var loadMsg = el('div', {}, 'Connecting…');
  var loadBar = el('div', { class: 'bar spin' });
  var loadFill = el('div', { class: 'fill' });
  loadBar.appendChild(loadFill);
  loadBox.appendChild(loadMsg);
  loadBox.appendChild(loadBar);
  var PROMPT_HINT = 'Prompt to generate from, or text to read…';
  var ta = el('textarea', { placeholder: PROMPT_HINT });
  var bGen = el('button', {}, 'Generate');
  var bRead = el('button', {}, 'Read as text');
  // Shown once meta says the model has a thinking switch (off by default).
  var thinkLbl = el('label', { title: 'Let the model think before it answers' }, 'think');
  var thinkIn = el('input', { type: 'checkbox' });
  thinkLbl.appendChild(thinkIn);
  thinkLbl.style.display = 'none';
  var text = el('div', { id: 'live-text' });
  // Playback: steps per second (0 = as fast as the model runs), pause, step.
  var RATES = [1, 2, 4, 8, 16, 32, 0];
  var paceLbl = el('label', {}, 'speed');
  var paceIn = el('input', { type: 'range', min: '0', max: String(RATES.length - 1), step: '1',
    value: String(RATES.length - 1) });
  var paceVal = el('span', {}, 'max');
  var bPause = el('button', {}, 'Pause');
  var bStep = el('button', {}, 'Step');
  bStep.disabled = true;
  [paceIn, paceVal, bPause, bStep].forEach(function (n) { paceLbl.appendChild(n); });
  var tauLbl = el('label', {}, 'smooth');
  var tauIn = el('input', { type: 'range', min: '1', max: '64', value: String(cfg.tau) });
  var tauVal = el('span', {}, cfg.tau + ' tok');
  tauLbl.appendChild(tauIn); tauLbl.appendChild(tauVal);
  var gainLbl = el('label', {}, 'lit');
  var gainIn = el('input', { type: 'range', min: '0.5', max: '20', step: '0.5', value: String(cfg.litPct) });
  var gainVal = el('span', {}, cfg.litPct + '% of bins');
  gainLbl.appendChild(gainIn); gainLbl.appendChild(gainVal);
  var dimLbl = el('label', {}, 'map');
  var dimIn = el('input', { type: 'range', min: '0', max: '100', step: '5', value: String(cfg.dim) });
  var dimVal = el('span', {}, cfg.dim + '% bright');
  dimLbl.appendChild(dimIn); dimLbl.appendChild(dimVal);
  // Routing (mixture-of-experts models): a layer's routed experts on the
  // latest token, with router weights and how many of the last `smooth`
  // tokens each was routed. The layer follows the pointer on the 2D map.
  var routeLbl = el('label', {}, 'layer');
  var routeIn = el('input', { type: 'number', min: '0', value: '0', style: 'width:4em' });
  var routeTxt = el('span', { id: 'live-route' }, '');
  routeLbl.appendChild(routeIn); routeLbl.appendChild(routeTxt);
  routeLbl.style.display = 'none';
  routeLbl.title = 'experts routed on the latest token: router weight (routed in the last smooth tokens)';
  routeIn.addEventListener('input', showRoutes);
  var stat = el('div', { id: 'live-stat' }, 'connecting…');
  [loadBox, decision, ta, bGen, bRead, thinkLbl, text, routeLbl, paceLbl, tauLbl, gainLbl, dimLbl, stat].forEach(function (n) { hud.appendChild(n); });
  document.body.appendChild(hud);
  view.guard(hud);
  if (view.is3d) hud.className = 'v3d';

  tauIn.addEventListener('input', function () {
    cfg.tau = +tauIn.value; tauVal.textContent = cfg.tau + ' tok';
  });
  gainIn.addEventListener('input', function () {
    cfg.litPct = +gainIn.value; gainVal.textContent = cfg.litPct + '% of bins';
    updateContrast(true);
    tensors.forEach(function (t) { t.dirty = true; }); needsDraw = true;
  });
  view.dim(cfg.dim);
  dimIn.addEventListener('input', function () {
    cfg.dim = +dimIn.value; dimVal.textContent = cfg.dim + '% bright'; view.dim(cfg.dim);
  });
  function send(mode) {
    var v = ta.value;
    if (!v.trim()) return;
    transport.prompt(v, mode, thinkIn.checked).then(function (r) {
      if (r && r.id) { myPrompt = r.id; showQueue(); }
    }).catch(function (e) { setStat('prompt rejected: ' + e.message); });
  }

  // ---------- a public server ----------
  // Every visitor watches one stream: prompts wait in a queue, and pacing is
  // this viewer's own, over the frames it buffers (at most LOCAL_BUF).
  var publicMode = false, myPrompt = 0, waiting = [];
  var LOCAL_BUF = 64, local = { rate: 0, paused: false, steps: 0, buf: [], at: 0 };
  function onQueue(q) { waiting = q.waiting || []; showQueue(); }
  function showQueue() {
    var i = waiting.indexOf(myPrompt);
    queueNote = i < 0 ? '' : i === 0 ? 'your prompt is next' : 'your prompt is ' + (i + 1) + ' in line';
    refreshStat();
  }
  function frameIn(fr) {
    if (!publicMode) return onFrame(fr);
    local.buf.push(fr);
    if (local.buf.length > LOCAL_BUF) local.buf.shift();
  }
  // From draw(): apply the buffered frames this viewer's pace allows.
  function playLocal(now) {
    if (!local.buf.length) return;
    if (local.paused) {
      while (local.steps > 0 && local.buf.length) { local.steps--; onFrame(local.buf.shift()); }
      return;
    }
    if (local.rate <= 0) { while (local.buf.length) onFrame(local.buf.shift()); return; }
    if (now - local.at >= 1000 / local.rate) { local.at = now; onFrame(local.buf.shift()); }
  }
  function paceLocal(body) {
    if (body.rate != null) local.rate = body.rate;
    if (body.paused != null) { local.paused = body.paused; local.steps = 0; }
    if (body.step && local.paused) local.steps++;
    onPace({ rate: local.rate, paused: local.paused });
  }
  bGen.addEventListener('click', function () { send('generate'); });
  bRead.addEventListener('click', function () { send('read'); });

  var paused = false;
  function rateLabel(r) { return r > 0 ? r + ' tok/s' : 'max'; }
  function pace(body) {
    if (publicMode) return paceLocal(body);
    transport.pace(body).catch(function (e) { setStat('pace failed: ' + e.message); });
  }
  paceIn.addEventListener('input', function () { paceVal.textContent = rateLabel(RATES[+paceIn.value]); });
  paceIn.addEventListener('change', function () { pace({ rate: RATES[+paceIn.value] }); });
  bPause.addEventListener('click', function () { pace({ paused: !paused }); });
  bStep.addEventListener('click', function () { pace({ step: true }); });
  // The server's settings, shared by every open viewer.
  function onPace(p) {
    paused = !!p.paused;
    bPause.textContent = paused ? 'Resume' : 'Pause';
    bStep.disabled = !paused;
    var i = RATES.indexOf(p.rate);
    if (i < 0) i = RATES.length - 1;
    paceIn.value = String(i);
    paceVal.textContent = rateLabel(p.rate);
    refreshStat();
  }

  // The latest status: loading (detail, and progress in [0, 1] when known),
  // calibrating, ready, running or error.
  var lastStatus = { state: 'loading' };
  function onStatus(s) {
    lastStatus = s;
    setStat(s.state + (s.detail ? ': ' + s.detail : ''));
    showLoad();
  }
  function showLoad() {
    var s = lastStatus;
    var up = (s.state === 'ready' || s.state === 'running') && tensors.length > 0;
    bGen.disabled = bRead.disabled = !up;
    loadBox.style.display = up ? 'none' : '';
    ta.placeholder = up ? PROMPT_HINT : 'You can type while the model loads…';
    if (up) return;
    var err = s.state === 'error';
    loadBox.className = err ? 'err' : '';
    var what = { loading: 'Loading the model', calibrating: 'Calibrating', error: 'The model could not load' }[s.state] ||
      'Getting ready';
    loadMsg.textContent = what + (s.detail ? ': ' + s.detail : '…');
    var known = typeof s.progress === 'number';
    loadBar.className = known ? 'bar' : 'bar spin';
    loadFill.style.width = known ? Math.round(100 * Math.min(Math.max(s.progress, 0), 1)) + '%' : '';
  }
  var statState = 'connecting';
  function setStat(s) { statState = s; refreshStat(); }
  function refreshStat() {
    stat.textContent = statState + (queueNote ? ' · ' + queueNote : '') + (paused ? ' · paused' : '') + ' · ' + matched + '/' + tensors.length +
      ' tensors on map · ' + (moe ? act.length + ' active · ' : '') + frames + ' frames' + (tps && !paused ? ' · ' + tps + ' tok/s' : '');
  }

  // ---------- data ----------
  function b64bytes(s) {
    var bin = atob(s), u = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    return u;
  }

  // `bbox`: each tensor's box in the view (see views).
  function init(meta, bbox) {
    if (meta.thinking) thinkLbl.style.display = '';
    publicMode = !!meta.public;
    var base = meta.baseline ? new Float32Array(b64bytes(meta.baseline).buffer) : null;
    var off = 0;
    moe = meta.tensors.some(function (m) { return /^Expert/.test(m.kind || ''); });
    tensors = meta.tensors.map(function (m) {
      var n = m.rb * m.cb;
      var bb = bbox[m.name];
      if (!bb && m.name === 'lm_head.weight') {
        for (var k in bbox) if (/embed_tokens\.weight$/.test(k)) { bb = bbox[k]; break; }
      }
      var t = {
        name: m.name, rb: m.rb, cb: m.cb, n: n, off: off, bbox: bb || null,
        // While active (see activate): abs / sig, the smoothed per-token
        // targets; dAbs / dSig, what is drawn, eased toward the targets every
        // animation frame for 60 fps motion; lr, ln(dAbs / base).
        abs: null, sig: null, dAbs: null, dSig: null, lr: null, on: false, stamp: -1, hits: 0,
        base: base ? base.subarray(off, off + n) : null,
        learnBase: !base, seen: 0, eps: 1e-12,
        // fx / fy: bins per painted pixel when the tensor is drawn smaller than
        // its bin grid (max-pooled, so a lit bin never vanishes when zoomed out).
        cvs: null, ctx: null, img: null, fx: 1, fy: 1, dirty: true,
      };
      if (base) {
        var s = 0;
        for (var i = 0; i < n; i++) s += t.base[i];
        t.eps = Math.max(1e-3 * s / n, 1e-12);
      }
      off += n;
      return t;
    });
    window.__live = { tensors: tensors, act: function () { return act; }, cfg: cfg };  // debugging handle
    matched = tensors.filter(function (t) { return t.bbox; }).length;
    var missing = tensors.filter(function (t) { return !t.bbox; }).map(function (t) { return t.name; });
    if (missing.length) console.warn('[live] tensors with no box in the viewer:', missing);
    refreshStat();
  }

  function activate(t) {
    if (t.on) return;
    t.on = true; t.hits = 0; t.dirty = true;
    act.push(t);
    t.abs = new Float32Array(t.n); t.sig = new Float32Array(t.n);
    t.dAbs = new Float32Array(t.n); t.dSig = new Float32Array(t.n); t.lr = new Float32Array(t.n);
    if (!t.base) t.base = new Float32Array(t.n);
  }
  // Drop a tensor that shows nothing and has no target left (a learned
  // baseline is kept).
  function release(t) {
    t.on = false;
    t.abs = t.sig = t.dAbs = t.dSig = t.lr = null;
    t.cvs = t.ctx = t.img = null;
  }

  // Fold one frame's codes q (m: the tensor's scale) into t's averages, with
  // step a. A tensor's own first frames take larger steps (1/n for its n-th),
  // so an expert routed one token shows that token, not a fraction of it.
  function fold(t, q, m, a, aBase) {
    activate(t);
    t.stamp = frames;
    t.seen++; t.hits++;
    var at = Math.max(a, 1 / t.hits);
    for (var i = 0; i < t.n; i++) {
      var code = q[i], v = 0;
      if (code > 0) v = m * POW[code];
      else if (code < 0) v = -m * POW[-code];
      var av = v < 0 ? -v : v;
      t.abs[i] += at * (av - t.abs[i]);
      t.sig[i] += at * (v - t.sig[i]);
      if (t.learnBase) t.base[i] += (t.seen === 1 ? 1 : aBase) * (av - t.base[i]);
    }
    if (t.learnBase) {
      var s = 0;
      for (var j = 0; j < t.n; j++) s += t.base[j];
      t.eps = Math.max(1e-3 * s / t.n, 1e-12);
    }
    t.dirty = true;
  }

  // One step's importance bins: fold them into the moving averages. A new
  // text restarts the averages; the first frames get larger steps (1/n for
  // the n-th) so its first picture is not drowned in zeros. Frames from the
  // server list only their nonzero tensors (live-engine's SparseFrame);
  // active tensors a frame leaves out fade as if it were zero.
  function onFrame(fr) {
    if (!tensors.length) return;  // before init
    since++;
    var a = Math.max(1 / cfg.tau, 1 / since), aBase = 1 / 400;
    if (fr.t != null) {
      var ids = new Uint32Array(b64bytes(fr.t).buffer), sc = new Float32Array(b64bytes(fr.s).buffer);
      var dense = new Int8Array(b64bytes(fr.d).buffer), ix = new Uint32Array(b64bytes(fr.i).buffer);
      var sv = new Int8Array(b64bytes(fr.v).buffer), d = 0, x = 0, v = 0;
      for (var k = 0; k < ids.length; k++) {
        var t = tensors[ids[k] & 0x7fffffff];
        if (!t) continue;
        var q;
        if (ids[k] >>> 31) {
          q = new Int8Array(t.n);
          for (var e = 0, cnt = ix[x++]; e < cnt; e++) q[ix[x++]] = sv[v++];
        } else {
          q = dense.subarray(d, d + t.n);
          d += t.n;
        }
        fold(t, q, sc[k], a, aBase);
      }
    } else {
      // In this page the codes come as an Int8Array; from the server, as base64.
      var all = fr.codes || new Int8Array(b64bytes(fr.data).buffer);
      for (var ti = 0; ti < tensors.length; ti++) {
        var u = tensors[ti];
        fold(u, all.subarray(u.off, u.off + u.n), fr.scales[ti], a, aBase);
      }
    }
    for (var n = 0; n < act.length; n++) {
      var w = act[n];
      if (w.stamp === frames) continue;
      for (var i = 0; i < w.n; i++) { w.abs[i] *= 1 - a; w.sig[i] *= 1 - a; }
      w.dirty = true;
    }
    frames++;
    lastFrameAt = performance.now();
    needsDraw = true;
    textFrame(fr.pos + 1, a);
    refreshStat();
  }

  // ---------- routing ----------
  var routeHist = [];  // the routes of the last `smooth` tokens, oldest first
  function onRoutes(r) {
    routeHist.push(r);
    while (routeHist.length > cfg.tau) routeHist.shift();
    if (routeLbl.style.display) { routeLbl.style.display = ''; routeIn.max = String(r.length - 1); }
    showRoutes();
  }
  function hoverTensor(name) {
    var m = /layers\.(\d+)\./.exec(name);
    if (m && routeIn.value !== m[1]) { routeIn.value = m[1]; showRoutes(); }
  }
  function showRoutes() {
    var last = routeHist[routeHist.length - 1], l = +routeIn.value;
    if (!last || !last[l]) { routeTxt.textContent = ''; return; }
    routeTxt.textContent = last[l].map(function (p) {
      var n = 0;
      routeHist.forEach(function (r) { if (r[l] && r[l].some(function (q) { return q[0] === p[0]; })) n++; });
      return 'e' + p[0] + ' ' + p[1].toFixed(2) + ' (' + n + ')';
    }).join(' · ');
  }

  // ---------- text ----------
  // Each scored token's glow is its frame's share of the map's moving average,
  // kept the same way: every frame scales the old shares by (1 - a) and adds a
  // to its own token; the idle fade and the per-animation-frame easing match
  // the map's too. A share of aRef (the latest frame's step) glows fully.
  var toks = [];         // one span per token of the current text
  var tw = [], sw = [];  // per span: target share, and the eased share drawn
  var live = [], inLive = [];  // spans with any glow
  var aRef = 1, since = 0, cur = -1, tps = 0;

  function quote(s) { return '‹' + String(s).replace(/\n/g, '⏎').replace(/\t/g, '⇥') + '›'; }
  function fmtMargin(m) { return typeof m === 'number' ? (m >= 0 ? '+' : '') + m.toFixed(2) : '?'; }

  function markLive(k) {
    if (inLive[k]) return;
    inLive[k] = true; live.push(k);
    tw[k] = tw[k] || 0; sw[k] = sw[k] || 0;
  }
  function setCur(k) {
    if (cur >= 0 && toks[cur]) toks[cur].classList.remove('cur');
    cur = k;
    if (k >= 0) toks[k].classList.add('cur');
  }
  // A token that ends mid-character has no text of its own; the next one
  // shows the character. Score it on that span.
  function spanOf(j) {
    while (j + 1 < toks.length && !toks[j].textContent) j++;
    return j;
  }

  function addToken(s, marker, parent) {
    var sp = document.createElement('span');
    sp.textContent = s;
    if (marker) sp.className = 'mk';
    (parent || text).appendChild(sp);
    toks.push(sp);
    if (s) absorbEmpty(toks.length - 1);
  }
  // Hand the glow, outline, tooltip and miss mark of the empty spans just
  // before span k (bytes of the character it completes) over to it.
  function absorbEmpty(k) {
    var to = toks[k];
    for (var e = k - 1; e >= 0 && !toks[e].textContent; e--) {
      var from = toks[e];
      if (inLive[e]) { markLive(k); tw[k] += tw[e]; sw[k] += sw[e]; tw[e] = sw[e] = 0; }
      if (from.title) { to.title = from.title + (to.title ? '\n' + to.title : ''); from.removeAttribute('title'); }
      if (from.classList.contains('miss')) to.classList.add('miss');
      if (cur === e) setCur(k);
    }
  }

  function onPrompt(p) {
    if (!tensors.length) return;
    toks = []; tw = []; sw = []; live = []; inLive = []; aRef = 1; since = 0; cur = -1;
    text.textContent = '';
    var marks = {};
    (p.markers || []).forEach(function (i) { marks[i] = true; });
    var frag = document.createDocumentFragment();
    (p.tokens || []).forEach(function (s, i) { addToken(s, marks[i], frag); });
    text.appendChild(frag);
    text.scrollTop = 0;
    showKey();
    // Restart the map's averages too: the old text eases out as the new one
    // arrives, instead of lingering for `smooth` tokens.
    act.forEach(function (t) { t.abs.fill(0); t.sig.fill(0); t.hits = 0; });
    if (frames > 0) lastFrameAt = performance.now();
  }

  // A step read the token at tk.pos and chose the one after it (token j).
  function onToken(tk) {
    if (!tensors.length) return;
    var j = tk.pos + 1;
    if (tk.token != null && j === toks.length) addToken(tk.token, tk.marker);
    showDecision(tk);
    if (tk.routes) onRoutes(tk.routes);
    tps = tk.tps || 0;
    refreshStat();
    if (j >= toks.length) return;  // joined mid-run: this text's start is missing
    var sp = toks[spanOf(j)];
    var line = 'token ' + j + ': ' + quote(tk.chose) + ' over ' + quote(tk.runner_up) + ', margin ' + fmtMargin(tk.margin);
    sp.title = sp.title ? sp.title + '\n' + line : line;
    if (typeof tk.margin === 'number' && tk.margin < 0) sp.classList.add('miss');
    var top = sp.offsetTop, h = text.clientHeight;
    if (top < text.scrollTop || top + sp.offsetHeight > text.scrollTop + h) text.scrollTop = top - h / 3;
  }

  // The map took a frame scoring token j with step a.
  function textFrame(j, a) {
    for (var n = 0; n < live.length; n++) tw[live[n]] *= 1 - a;
    aRef = a;
    if (j >= toks.length) return;
    var k = spanOf(j);
    markLive(k);
    tw[k] += a;
    setCur(k);
  }

  // Ease every glowing span toward its share, like the map's bins.
  function easeText(idle) {
    var keep = [];
    for (var n = 0; n < live.length; n++) {
      var k = live[n];
      if (idle) tw[k] *= 0.95;
      sw[k] += EASE * (tw[k] - sw[k]);
      var v = Math.min(sw[k] / aRef, 1);
      toks[k].style.background = v > 0.01 ? 'rgba(255,200,60,' + (0.55 * v).toFixed(3) + ')' : '';
      if (v > 0.01 || tw[k] / aRef > 0.01) keep.push(k);
      else { tw[k] = sw[k] = 0; inLive[k] = false; }
    }
    live = keep;
  }

  function showDecision(tk) {
    decision.textContent = '';
    decision.appendChild(el('b', { class: 'g' }, '■ toward ' + quote(tk.chose)));
    decision.appendChild(document.createTextNode('  '));
    decision.appendChild(el('b', { class: 'r' }, '■ toward ' + quote(tk.runner_up)));
    decision.appendChild(document.createTextNode('  margin ' + fmtMargin(tk.margin)));
    decision.title = 'This step explains choosing ' + quote(tk.chose) + ' over the runner-up ' + quote(tk.runner_up) +
      ': green weights raised logit(chosen) - logit(runner-up), red lowered it. The margin is that difference; ' +
      'it is negative when the model preferred the runner-up.';
  }

  // Recompute every bin's ln(ratio to baseline) and the auto-contrast window:
  // lo = the (100 - litPct) percentile, hi = 8x rarer. lo never drops below 0,
  // so a bin is only ever lit when it is above its own baseline.
  function updateContrast(snap, freeze) {
    hist.fill(0);
    var total = 0, scale = HB / (HHI - HLO);
    for (var ti = 0; ti < act.length; ti++) {
      var t = act[ti];
      for (var i = 0; i < t.n; i++) {
        var v = Math.log((t.dAbs[i] + t.eps) / (t.base[i] + t.eps));
        t.lr[i] = v;
        var b = Math.floor((v - HLO) * scale);
        hist[b < 0 ? 0 : (b >= HB ? HB - 1 : b)]++;
        total++;
      }
    }
    if (!total || freeze) return;  // frozen during the idle fade so it fades
    function quantile(q) {
      var want = q * total, acc = 0;
      for (var k = 0; k < HB; k++) { acc += hist[k]; if (acc >= want) return HLO + (k + 1) / scale; }
      return HHI;
    }
    var p = cfg.litPct / 100;
    var lo = Math.max(0, quantile(1 - p)), hi = Math.max(lo + 0.1, quantile(1 - p / 8));
    if (snap || !thr.init) { thr.lo = lo; thr.hi = hi; thr.init = true; }
    else { thr.lo += 0.1 * (lo - thr.lo); thr.hi += 0.1 * (hi - thr.hi); }
  }

  var EASE = 0.3;      // per animation frame: ~90% of the way to a new token in ~6 frames
  var fading = false;  // decaying targets after generation stops
  function draw() {
    requestAnimationFrame(draw);
    var now = performance.now();
    if (publicMode) playLocal(now);
    var idle = frames > 0 && !paused && now - lastFrameAt > cfg.idleFadeMs;
    if (!idle) fading = true;  // re-arm the fade for the next pause
    var animate = frames > 0 && (now - lastFrameAt < 600 || (idle && fading));
    if (animate) {
      var lit = false, keep = [];
      for (var ti = 0; ti < act.length; ti++) {
        var t = act[ti], shows = false;
        for (var i = 0; i < t.n; i++) {
          if (idle) t.abs[i] *= 0.95;  // fade out once tokens stop arriving
          t.dAbs[i] += EASE * (t.abs[i] - t.dAbs[i]);
          t.dSig[i] += EASE * (t.sig[i] - t.dSig[i]);
          if (t.dAbs[i] > t.base[i] || t.abs[i] > t.base[i]) shows = true;
        }
        t.dirty = true;
        // A bin is lit only above its baseline, and absent frames only lower
        // the targets, so a tensor left out of the last frame with nothing
        // above its baseline stays dark until a frame lists it again.
        if (shows || t.stamp === frames - 1) { keep.push(t); lit = lit || shows; }
        else release(t);
      }
      act = keep;
      if (idle && !lit) fading = false;
      updateContrast(false, idle);
      needsDraw = true;
    }
    if (live.length && (animate || idle)) easeText(idle);
    if (!needsDraw) return;
    needsDraw = false;
    view.render();
  }

  function start() {
    // Status first, so loading progress shows while the model gets ready.
    setStat('waiting for the model (loading / calibrating)…');
    showLoad();
    transport.subscribe({
      token: onToken,
      frame: frameIn,
      queue: onQueue,
      status: onStatus,
      prompt: onPrompt,
      pace: onPace,
    });
    Promise.all([transport.meta(), view.boxes()])
      .then(function (res) {
        init(res[0], res[1]);
        showLoad();
        requestAnimationFrame(draw);
      })
      .catch(function (e) { onStatus({ state: 'error', detail: e.message }); });
  }
  start();
})();
