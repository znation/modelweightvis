//! The live session: start the server, load and calibrate the model, then run
//! each prompt token by token, publishing one frame per token at the pace the
//! viewer sets.

use std::collections::HashMap;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context};
use candle_core::Device;
use serde_json::json;

use super::bins::{choose_bins, Kind, TensorBins};
use super::codec::{base64, encode_sparse, le_bytes};
use super::engine::{self, Engine};
use super::server::{serve, Hub, Mode, Pace, Prompt, Public, Shared};
use super::step::{Choice, Rng, StepOut};
use super::text::{Detok, TextCodec};
use super::viewer;
use live_engine::labels;

/// Text the default calibration baseline is measured on (shared with `--probe`).
const DEFAULT_CALIBRATION: &str = include_str!("../probe/probe_default.txt");
const CALIBRATION_TOKENS: usize = 400;
/// Mixture-of-experts models read more: 1,000 tokens route about 31 to each
/// of 256 experts per layer, and each expert is calibrated on its own.
const MOE_CALIBRATION: &str = include_str!("../probe/probe_moe.txt");
const MOE_CALIBRATION_TOKENS: usize = 1000;
/// A public server's shortest gap between frames (see [`run_prompt`]).
const PUBLIC_FRAME_GAP: Duration = Duration::from_millis(250);
/// A public server's longest prompt, in characters, and most waiting prompts.
const PUBLIC_MAX_CHARS: usize = 4000;
const PUBLIC_MAX_QUEUE: usize = 16;
/// Weight, in tokens, of the layer's pooled expert baseline in each
/// expert's own (see [`conditional_baseline`]).
const EXPERT_PRIOR_TOKENS: f64 = 8.0;

#[derive(Debug, Clone)]
pub enum Calibration {
    /// The bundled probe text.
    Default,
    File(PathBuf),
    /// No baseline: the viewer learns a running one.
    Off,
}

#[derive(Debug, Clone)]
pub struct LiveOpts {
    /// Local checkpoint directory (config.json, tokenizer.json, safetensors).
    pub model: PathBuf,
    /// MODEL as given, for display.
    pub name: String,
    /// A `modelweightvis --out` directory rendered from the same checkpoint;
    /// `None` renders one into the temp dir (see [`super::viewer::cached`]).
    pub viewer: Option<PathBuf>,
    pub port: u16,
    pub bin_px: usize,
    pub max_tokens: usize,
    pub temp: f32,
    pub calibration: Calibration,
    pub cpu: bool,
    /// Open the viewer in the default browser once it is served.
    pub open: bool,
    /// Write a browser live view here instead of serving (see [`super::bundle`]).
    pub out: Option<PathBuf>,
    /// Deploy the browser live view to this Space.
    pub space: Option<String>,
    /// Light the 3D (`--3d`) viewer instead of the 2D one.
    pub three_d: bool,
    /// Serve on every interface for a hosted Space: prompts queue, and every
    /// viewer paces its own view (see [`Public`]).
    pub public: bool,
}

/// `rt` runs the viewer render when `opts.viewer` is `None`.
pub fn run(opts: LiveOpts, rt: &tokio::runtime::Runtime) -> anyhow::Result<()> {
    // Canonical: the server serves only files under it (see server::static_path).
    let viewer = match &opts.viewer {
        Some(dir) => dir.clone(),
        None => viewer::cached(&opts.model, &opts.name, opts.three_d, rt)?,
    };
    let viewer = viewer
        .canonicalize()
        .with_context(|| format!("the viewer {}", viewer.display()))?;
    if !viewer.join("index.html").is_file() {
        bail!(
            "{} has no index.html; pass a directory rendered with `modelweightvis <model> --out <dir>`",
            viewer.display()
        );
    }
    let host = if opts.public { "0.0.0.0" } else { "127.0.0.1" };
    let listener = TcpListener::bind((host, opts.port))
        .with_context(|| format!("binding {host}:{}", opts.port))?;
    let (tx, prompts) = mpsc::channel();
    let shared = Arc::new(Shared {
        viewer: viewer.clone(),
        hub: Hub::default(),
        meta: Mutex::new(None),
        prompts: Mutex::new(tx),
        pace: Pace::default(),
        public: opts
            .public
            .then(|| Public::new(PUBLIC_MAX_CHARS, PUBLIC_MAX_QUEUE)),
    });
    let server_state = shared.clone();
    std::thread::spawn(move || serve(listener, server_state));
    let url = format!("http://{host}:{}/", opts.port);
    eprintln!("[live] serving {} at {url}", viewer.display());
    if opts.open && !opts.public {
        open_browser(&url);
    }
    let hub = &shared.hub;
    let status = |state: &str, detail: String| {
        hub.publish("status", &json!({"state": state, "detail": detail}));
    };
    let Prepared {
        mut engine,
        text,
        sizes,
        meta,
    } = prepare(&opts, &viewer, &status)?;
    let stop = text.stop_ids(&engine.info().eos_ids);
    *shared.meta.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(Arc::new(meta.to_string().into_bytes()));
    hub.publish(
        "status",
        &json!({"state": "ready", "detail": "type a prompt"}),
    );
    eprintln!("[live] ready: open {url}");

    let mut rng = Rng::from_time();
    for prompt in prompts {
        if let Some(public) = &shared.public {
            public.started(prompt.id, hub);
        }
        if !shared.pace.is_current(prompt.epoch) {
            continue; // replaced while queued
        }
        hub.publish(
            "status",
            &json!({"state": "running", "detail": mode_name(prompt.mode)}),
        );
        let detail = match run_prompt(
            engine.as_mut(),
            &text,
            &stop,
            &prompt,
            &opts,
            &sizes,
            &mut rng,
            &shared,
        ) {
            Ok(true) => "done".to_string(),
            Ok(false) => "stopped".to_string(),
            Err(e) => {
                log::warn!("live: prompt failed: {e:#}");
                format!("error: {e}")
            }
        };
        hub.publish("status", &json!({"state": "ready", "detail": detail}));
    }
    Ok(())
}

/// A loaded, calibrated model and the session metadata the viewer reads.
pub(super) struct Prepared {
    pub engine: Box<dyn Engine>,
    pub text: TextCodec,
    /// Bins per tensor, in step order.
    pub sizes: Vec<usize>,
    pub meta: serde_json::Value,
}

/// Load `opts.model` with bins sized for the rendered `viewer`, then measure
/// the calibration baseline; `status(state, detail)` reports progress.
pub(super) fn prepare(
    opts: &LiveOpts,
    viewer: &Path,
    status: &dyn Fn(&str, String),
) -> anyhow::Result<Prepared> {
    let model_name = opts.name.clone();
    status("loading", format!("loading {model_name}"));

    let device = pick_device(opts.cpu);
    let t0 = Instant::now();
    let (bboxes, bin_px) = viewer_boxes(viewer, opts.bin_px);
    let mut shown = u64::MAX;
    let mut progress = |sent: u64, total: u64| {
        let pct = sent * 100 / total.max(1);
        if pct != shown {
            shown = pct;
            status(
                "loading",
                format!("loading {model_name}: {pct}% of {:.1} GB", total as f64 / 1e9),
            );
        }
    };
    let mut engine = engine::open(
        &opts.model,
        &device,
        |name, rows, cols, sparse| {
            choose_bins(rows, cols, labels::bbox_for(&bboxes, name), bin_px, sparse)
        },
        &mut progress,
    )?;
    let text = TextCodec::load(&opts.model)?;
    let sizes: Vec<usize> = engine.specs().iter().map(|s| s.len()).collect();
    let unplaced: Vec<&str> = engine
        .specs()
        .iter()
        .filter(|s| labels::bbox_for(&bboxes, &s.name).is_none())
        .map(|s| s.name.as_str())
        .collect();
    if !unplaced.is_empty() {
        log::warn!(
            "live: {} tensors have no rectangle in labels.json (first: {})",
            unplaced.len(),
            unplaced[0]
        );
    }
    eprintln!(
        "[live] {} on {device:?} ({}) in {:.1}s: {} tensors, {} display bins per frame",
        engine.info().architecture,
        engine.label(),
        t0.elapsed().as_secs_f64(),
        sizes.len(),
        sizes.iter().sum::<usize>()
    );

    let moe = engine
        .specs()
        .iter()
        .any(|s| matches!(s.kind, Kind::Expert { .. }));
    let (baseline, calibrated, hits) = match &opts.calibration {
        Calibration::Off => (None, 0, Vec::new()),
        source => {
            let body = match source {
                Calibration::File(p) => std::fs::read_to_string(p)
                    .with_context(|| format!("reading {}", p.display()))?,
                _ if moe => format!("{DEFAULT_CALIBRATION}{MOE_CALIBRATION}"),
                _ => DEFAULT_CALIBRATION.to_string(),
            };
            let limit = if moe {
                MOE_CALIBRATION_TOKENS
            } else {
                CALIBRATION_TOKENS
            };
            status("calibrating", "measuring each bin's baseline".into());
            let t0 = Instant::now();
            let (mean, n, hits) =
                calibrate(engine.as_mut(), &text.encode(&body)?, limit, status)?;
            if n == 0 {
                // An all-zero baseline would light every bin at full brightness.
                bail!(
                    "the calibration text has fewer than 2 tokens; pass a longer \
                     --live-calibration file, or --live-no-calibration"
                );
            }
            eprintln!(
                "[live] calibrated on {n} tokens in {:.1}s",
                t0.elapsed().as_secs_f64()
            );
            (Some(mean), n, hits)
        }
    };
    let tensors: Vec<_> = engine
        .specs()
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let mut t = json!({"name": s.name, "kind": format!("{:?}", s.kind), "rows": s.rows, "cols": s.cols, "rb": s.rb, "cb": s.cb});
            // How many calibration tokens were routed to an expert.
            if let (Kind::Expert { .. }, Some(&h)) = (s.kind, hits.get(i)) {
                t["hits"] = h.into();
            }
            t
        })
        .collect();
    let baseline_b64 = baseline
        .map(|b: Vec<f32>| base64(&b.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()));
    let meta = json!({
        "model": model_name,
        "target": "logit(chosen) - logit(runner-up)",
        "tensors": tensors,
        "baseline": baseline_b64,
        "calibration_tokens": calibrated,
        "thinking": text.has_thinking(),
        "public": opts.public,
    });
    Ok(Prepared {
        engine,
        text,
        sizes,
        meta,
    })
}

/// Each tensor's rectangle in `viewer` and the units per bin: canvas pixels
/// from a 2D viewer's `labels.json` (`bin_px` per bin), or glow texels from a
/// 3D viewer's `meta.json` (one per bin: the glow is already coarse).
fn viewer_boxes(viewer: &Path, bin_px: usize) -> (HashMap<String, (f64, f64)>, usize) {
    match std::fs::read(viewer.join("labels.json")) {
        Ok(json) => (labels::bboxes(&json), bin_px),
        Err(_) => (
            labels::volume_faces(&std::fs::read(viewer.join("meta.json")).unwrap_or_default()),
            1,
        ),
    }
}

/// Open `url` in the default browser; a failure only costs the convenience.
fn open_browser(url: &str) {
    let mut cmd = if cfg!(target_os = "macos") {
        std::process::Command::new("open")
    } else if cfg!(windows) {
        let mut c = std::process::Command::new("cmd");
        c.args(["/C", "start", ""]);
        c
    } else {
        std::process::Command::new("xdg-open")
    };
    let spawned = cmd
        .arg(url)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
    match spawned {
        // Reap it off the main thread; the opener exits once the browser has the URL.
        Ok(mut child) => drop(std::thread::spawn(move || child.wait())),
        Err(e) => log::warn!("live: could not open a browser ({e}); open {url}"),
    }
}

fn pick_device(cpu: bool) -> Device {
    #[cfg(target_os = "macos")]
    if !cpu {
        match Device::new_metal(0) {
            Ok(d) => return d,
            Err(e) => log::warn!("live: Metal unavailable ({e}); running on the CPU"),
        }
    }
    let _ = cpu;
    Device::Cpu
}

/// Each bin's mean |value| over teacher-forced reading of `ids` (at most
/// `limit` steps), over the steps that lit its tensor at all (see
/// [`conditional_baseline`]); also the step count and each tensor's count of
/// steps that lit it.
fn calibrate(
    engine: &mut dyn Engine,
    ids: &[u32],
    limit: usize,
    status: &dyn Fn(&str, String),
) -> anyhow::Result<(Vec<f32>, usize, Vec<usize>)> {
    let ids = &ids[..ids.len().min(limit + 1)];
    let sizes: Vec<usize> = engine.specs().iter().map(TensorBins::len).collect();
    let mut acc = vec![0f64; engine.total_bins()];
    let mut hits = vec![0usize; sizes.len()];
    engine.reset();
    let steps = ids.len().saturating_sub(1);
    for (t, w) in ids.windows(2).enumerate() {
        let out = engine.step(w[0], Choice::Forced(w[1]))?;
        let mut off = 0;
        for (h, &n) in hits.iter_mut().zip(&sizes) {
            let mut lit = false;
            for (a, v) in acc[off..off + n].iter_mut().zip(&out.bins[off..off + n]) {
                lit |= *v != 0.0;
                *a += v.abs() as f64;
            }
            *h += usize::from(lit);
            off += n;
        }
        if t % 50 == 49 {
            status("calibrating", format!("{}/{steps} tokens", t + 1));
        }
    }
    let mean = conditional_baseline(engine.specs(), &acc, &hits);
    Ok((mean, steps, hits))
}

/// Each bin's baseline from `acc`, its |value| summed over calibration, and
/// `hits`, each tensor's count of steps that lit it. A tensor's baseline is
/// its mean over the steps that lit it: a dense tensor's every step, an
/// expert's the tokens routed to it. An expert's is shrunk toward its
/// layer's pooled one (the same part of every expert of the layer), worth
/// [`EXPERT_PRIOR_TOKENS`] tokens, so a rarely routed expert still gets a
/// sensible baseline.
fn conditional_baseline(specs: &[TensorBins], acc: &[f64], hits: &[usize]) -> Vec<f32> {
    let offs: Vec<usize> = specs
        .iter()
        .scan(0, |o, s| {
            *o += s.len();
            Some(*o - s.len())
        })
        .collect();
    // Each expert group's summed acc and hits.
    let mut pooled: HashMap<(String, usize), (Vec<f64>, f64)> = HashMap::new();
    for (i, s) in specs.iter().enumerate() {
        if let Kind::Expert { expert, .. } = s.kind {
            let (sum, n) = pooled
                .entry((expert_group(&s.name, expert), s.len()))
                .or_insert_with(|| (vec![0.0; s.len()], 0.0));
            for (a, v) in sum.iter_mut().zip(&acc[offs[i]..offs[i] + s.len()]) {
                *a += v;
            }
            *n += hits[i] as f64;
        }
    }
    let mut out = vec![0f32; acc.len()];
    for (i, s) in specs.iter().enumerate() {
        let (a, o, h) = (&acc[offs[i]..offs[i] + s.len()], &mut out[offs[i]..offs[i] + s.len()], hits[i] as f64);
        match s.kind {
            Kind::Expert { expert, .. } => {
                let (sum, n) = &pooled[&(expert_group(&s.name, expert), s.len())];
                let k = EXPERT_PRIOR_TOKENS;
                for ((o, a), p) in o.iter_mut().zip(a).zip(sum) {
                    let prior = if *n > 0.0 { p / n } else { 0.0 };
                    *o = ((a + k * prior) / (h + k)) as f32;
                }
            }
            _ if h > 0.0 => {
                for (o, a) in o.iter_mut().zip(a) {
                    *o = (a / h) as f32;
                }
            }
            _ => {}
        }
    }
    out
}

/// `name` with its expert number replaced by `*`: the same part of every
/// expert of a layer (`….experts.gate_up_proj.31` → `….experts.gate_up_proj.*`,
/// `….experts.31.down_proj.weight` → `….experts.*.down_proj.weight`).
fn expert_group(name: &str, expert: usize) -> String {
    let e = expert.to_string();
    let mut parts: Vec<&str> = name.split('.').collect();
    let after = parts.iter().position(|p| p.contains("experts")).unwrap_or(0);
    if let Some(p) = parts.iter().skip(after + 1).position(|p| *p == e) {
        parts[after + 1 + p] = "*";
    }
    parts.join(".")
}

fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::Read => "read",
        Mode::Generate => "generate",
    }
}

/// What the token loop reports to the viewer, and asks it.
trait Feed {
    /// The tokens known before stepping: the text to read, or the prompt.
    fn start(&mut self, ids: &[u32]);
    /// Wait until the viewer's pace allows the next step; `false` once a
    /// newer prompt has replaced this one.
    fn next(&mut self) -> bool;
    /// One step: the token at `pos` was read and `out.next` chosen as the
    /// token at `pos + 1`; `generated` when that token is new to the text.
    fn frame(&mut self, pos: usize, out: StepOut, generated: bool);
}

/// One frame for the publisher thread.
struct Frame {
    /// Position of the token that was read; the frame scores the choice of
    /// the token after it.
    pos: usize,
    /// Text the chosen token adds, when it was generated.
    token: Option<String>,
    marker: bool,
    chose: String,
    runner_up: String,
    margin: f32,
    tps: f64,
    bins: Vec<f32>,
    routes: Vec<Vec<(u32, f32)>>,
}

/// The [`Feed`] for connected viewers. Frames are encoded and published on a
/// second thread so the next token's GPU work overlaps them.
struct Viewers<'a> {
    hub: &'a Hub,
    pace: &'a Pace,
    epoch: u64,
    mode: Mode,
    text: &'a TextCodec,
    detok: Detok,
    rate: Rate,
    last: Option<Instant>,
    frames: SyncSender<Frame>,
}

impl Feed for Viewers<'_> {
    fn start(&mut self, ids: &[u32]) {
        let tokens: Vec<String> = ids
            .iter()
            .map(|&id| self.detok.push(self.text, id))
            .collect();
        let markers: Vec<usize> = (0..ids.len())
            .filter(|&i| self.text.is_marker(ids[i]))
            .collect();
        self.hub.publish(
            "prompt",
            &json!({"mode": mode_name(self.mode), "tokens": tokens, "markers": markers}),
        );
    }

    fn next(&mut self) -> bool {
        self.pace.wait(self.epoch, &mut self.last)
    }

    fn frame(&mut self, pos: usize, out: StepOut, generated: bool) {
        let frame = Frame {
            pos,
            token: generated.then(|| self.detok.push(self.text, out.next)),
            marker: self.text.is_marker(out.next),
            chose: self.text.token_text(out.next),
            runner_up: self.text.token_text(out.runner_up),
            margin: out.margin,
            tps: self.rate.tick(),
            bins: out.bins,
            routes: out.routes,
        };
        // Send fails only if the publisher is gone; nothing left to show then.
        let _ = self.frames.send(frame);
    }
}

/// Keep, per bin, whichever of `acc` and `new` is larger in magnitude.
fn merge_max(acc: &mut [f32], new: &[f32]) {
    for (a, &n) in acc.iter_mut().zip(new) {
        if n.abs() > a.abs() {
            *a = n;
        }
    }
}

/// A step's bins as a frame event: the nonzero tensors only (see
/// [`SparseFrame`]), its arrays as base64 of little-endian values.
fn frame_json(pos: usize, bins: &[f32], sizes: &[usize]) -> serde_json::Value {
    let f = encode_sparse(bins, sizes);
    let codes = |c: &[i8]| base64(&c.iter().map(|&c| c as u8).collect::<Vec<u8>>());
    json!({
        "pos": pos,
        "t": base64(&le_bytes(&f.tensors, u32::to_le_bytes)),
        "s": base64(&le_bytes(&f.scales, f32::to_le_bytes)),
        "d": codes(&f.dense),
        "i": base64(&le_bytes(&f.index, u32::to_le_bytes)),
        "v": codes(&f.sparse),
    })
}

/// Run one prompt, publishing a frame per token. `Ok(false)` when a newer
/// prompt replaced it.
#[allow(clippy::too_many_arguments)]
fn run_prompt(
    engine: &mut dyn Engine,
    text: &TextCodec,
    stop: &[u32],
    prompt: &Prompt,
    opts: &LiveOpts,
    sizes: &[usize],
    rng: &mut Rng,
    shared: &Shared,
) -> anyhow::Result<bool> {
    let hub = &shared.hub;
    std::thread::scope(|scope| {
        // A short queue: if publishing falls behind, stepping waits for it.
        let (tx, frames) = mpsc::sync_channel::<Frame>(4);
        // A public server sends remote viewers at most one frame per
        // PUBLIC_FRAME_GAP, merging the steps between by their largest bins.
        let gap = if opts.public {
            PUBLIC_FRAME_GAP
        } else {
            Duration::ZERO
        };
        scope.spawn(move || {
            let mut pending: Option<(usize, Vec<f32>)> = None;
            let mut sent = Instant::now();
            loop {
                let got = match &pending {
                    Some(_) => frames.recv_timeout(gap.saturating_sub(sent.elapsed())),
                    None => frames.recv().map_err(|_| RecvTimeoutError::Disconnected),
                };
                let f = match got {
                    Ok(f) => f,
                    Err(RecvTimeoutError::Timeout) => {
                        if let Some((pos, bins)) = pending.take() {
                            hub.publish("frame", &frame_json(pos, &bins, sizes));
                            sent = Instant::now();
                        }
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => {
                        if let Some((pos, bins)) = pending.take() {
                            hub.publish("frame", &frame_json(pos, &bins, sizes));
                        }
                        break;
                    }
                };
                // The text first, as its own event: a slow viewer may miss a
                // step's bins but never its text.
                let margin = f
                    .margin
                    .is_finite()
                    .then(|| (f64::from(f.margin) * 100.0).round() / 100.0);
                let mut tok = json!({"pos": f.pos, "token": f.token, "marker": f.marker, "chose": f.chose,
                                     "runner_up": f.runner_up, "margin": margin, "tps": f.tps});
                if !f.routes.is_empty() {
                    // Per layer, [expert, router weight to 3 places] pairs.
                    tok["routes"] = f
                        .routes
                        .iter()
                        .map(|l| l.iter().map(|&(e, w)| json!([e, (w * 1000.0).round() / 1000.0])).collect())
                        .collect::<Vec<serde_json::Value>>()
                        .into();
                }
                hub.publish("token", &tok);
                match &mut pending {
                    Some((pos, bins)) => {
                        *pos = f.pos;
                        merge_max(bins, &f.bins);
                    }
                    None => pending = Some((f.pos, f.bins)),
                }
                if sent.elapsed() >= gap {
                    let (pos, bins) = pending.take().expect("pending");
                    hub.publish("frame", &frame_json(pos, &bins, sizes));
                    sent = Instant::now();
                }
            }
        });
        let mut viewers = Viewers {
            hub,
            pace: &shared.pace,
            epoch: prompt.epoch,
            mode: prompt.mode,
            text,
            detok: Detok::default(),
            rate: Rate::default(),
            last: None,
            frames: tx,
        };
        step_prompt(engine, text, stop, prompt, opts, rng, &mut viewers)
    })
}

/// The token loop of [`run_prompt`]. Every token of the text (or prompt) is
/// read with the next one forced, so prompts light up too; generation then
/// continues from the last prompt token.
fn step_prompt(
    engine: &mut dyn Engine,
    text: &TextCodec,
    stop: &[u32],
    prompt: &Prompt,
    opts: &LiveOpts,
    rng: &mut Rng,
    feed: &mut dyn Feed,
) -> anyhow::Result<bool> {
    engine.reset();
    engine.set_profile(log::log_enabled!(log::Level::Debug));
    let mut phases = PhaseLog::default();
    let limit = engine.info().max_positions;
    let ids = match prompt.mode {
        Mode::Read => {
            let mut ids = text.encode(&prompt.text)?;
            ids.truncate(limit);
            ids
        }
        Mode::Generate => {
            let ids = text.chat_prompt(&prompt.text, prompt.thinking)?;
            if ids.len().saturating_add(opts.max_tokens) > limit {
                bail!(
                    "a prompt of {} tokens plus --live-max-tokens exceeds the {limit}-position limit",
                    ids.len()
                );
            }
            ids
        }
    };
    feed.start(&ids);
    for (pos, w) in ids.windows(2).enumerate() {
        if !feed.next() {
            return Ok(false);
        }
        let out = engine.step(w[0], Choice::Forced(w[1]))?;
        phases.add(engine.phase_ms());
        feed.frame(pos, out, false);
    }
    let (Mode::Generate, Some(&last)) = (prompt.mode, ids.last()) else {
        return Ok(true);
    };
    let mut cur = last;
    for pos in ids.len() - 1..ids.len() - 1 + opts.max_tokens {
        if !feed.next() {
            return Ok(false);
        }
        let out = engine.step(
            cur,
            Choice::Generate {
                temp: opts.temp,
                rng,
            },
        )?;
        phases.add(engine.phase_ms());
        if stop.contains(&out.next) {
            break;
        }
        cur = out.next;
        feed.frame(pos, out, true);
    }
    Ok(true)
}

/// Mean per-phase step times over a prompt, logged at debug level (when
/// engines record them).
#[derive(Default)]
struct PhaseLog {
    sum: [f64; 3],
    steps: usize,
}

impl PhaseLog {
    fn add(&mut self, ms: [f64; 3]) {
        for (s, m) in self.sum.iter_mut().zip(ms) {
            *s += m;
        }
        self.steps += 1;
    }
}

impl Drop for PhaseLog {
    fn drop(&mut self) {
        if self.steps > 0 && log::log_enabled!(log::Level::Debug) {
            let n = self.steps as f64;
            log::debug!(
                "live: {} steps; mean forward {:.1} ms, backward {:.1} ms, bins {:.1} ms",
                self.steps,
                self.sum[0] / n,
                self.sum[1] / n,
                self.sum[2] / n
            );
        }
    }
}

/// Smoothed tokens per second.
#[derive(Default)]
struct Rate {
    last: Option<Instant>,
    tps: f64,
}

impl Rate {
    fn tick(&mut self) -> f64 {
        let now = Instant::now();
        if let Some(prev) = self.last.replace(now) {
            let inst = 1.0 / now.duration_since(prev).as_secs_f64().max(1e-6);
            self.tps = if self.tps == 0.0 {
                inst
            } else {
                0.9 * self.tps + 0.1 * inst
            };
        }
        (self.tps * 10.0).round() / 10.0
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_core::{DType, Tensor};
    use candle_nn::VarBuilder;

    use super::*;
    use crate::live::engine::CandleEngine;
    use crate::live::grad_check::{random_weights, tiny_cfg};
    use crate::live::model::{DenseModel, MAX_POSITIONS};
    use crate::live::step::Stepper;
    use crate::live::text::test_codec;

    #[test]
    fn expert_groups_name_the_same_part_of_every_expert() {
        assert_eq!(
            expert_group("model.layers.7.mlp.experts.gate_up_proj.31", 31),
            "model.layers.7.mlp.experts.gate_up_proj.*"
        );
        assert_eq!(
            expert_group("model.layers.31.mlp.experts.31.down_proj.weight", 31),
            "model.layers.31.mlp.experts.*.down_proj.weight"
        );
    }

    #[test]
    fn experts_are_calibrated_on_their_routed_tokens_shrunk_to_the_layer() {
        let spec = |name: &str, kind| TensorBins { name: name.into(), kind, rows: 2, cols: 2, rb: 1, cb: 2 };
        let ex = |e| Kind::Expert { layer: 0, expert: e };
        let specs = [
            spec("dense.weight", Kind::Dense(0)),
            spec("l.0.experts.down.0", ex(0)),
            spec("l.0.experts.down.1", ex(1)),
            spec("l.0.experts.down.2", ex(2)),
        ];
        // 100 steps: the dense tensor lit on every one; expert 0 on 80, with
        // a mean of 2; expert 1 on 20, with a mean of 6; expert 2 never.
        let acc = [100.0, 300.0, 160.0, 160.0, 120.0, 120.0, 0.0, 0.0];
        let hits = [100, 80, 20, 0];
        let b = conditional_baseline(&specs, &acc, &hits);
        // Pooled over the layer: 280 / 100 = 2.8 per token.
        let k = EXPERT_PRIOR_TOKENS;
        let want = [
            1.0,
            3.0,
            ((160.0 + k * 2.8) / (80.0 + k)) as f32,
            ((120.0 + k * 2.8) / (20.0 + k)) as f32,
            2.8,
        ];
        assert_eq!(b[0], want[0]);
        assert_eq!(b[1], want[1]);
        assert!((b[2] - want[2]).abs() < 1e-6 && (b[3] - want[2]).abs() < 1e-6);
        assert!((b[4] - want[3]).abs() < 1e-6);
        assert!((b[6] - want[4]).abs() < 1e-6 && (b[7] - want[4]).abs() < 1e-6);
    }

    /// Records frames as (pos, chosen, generated); allows `steps` steps.
    struct Record {
        known: Vec<u32>,
        frames: Vec<(usize, u32, bool)>,
        steps: usize,
    }

    impl Feed for Record {
        fn start(&mut self, ids: &[u32]) {
            self.known = ids.to_vec();
        }
        fn next(&mut self) -> bool {
            self.steps = self.steps.wrapping_sub(1);
            self.steps != usize::MAX
        }
        fn frame(&mut self, pos: usize, out: StepOut, generated: bool) {
            assert!(out.runner_up != out.next && out.margin.is_finite());
            assert!(out.bins.iter().all(|b| b.is_finite()));
            self.frames.push((pos, out.next, generated));
        }
    }

    fn run(mode: Mode, text: &str, steps: usize) -> (bool, Record) {
        run_with(mode, text, steps, 3).unwrap()
    }

    fn run_with(
        mode: Mode,
        text: &str,
        steps: usize,
        max_tokens: usize,
    ) -> anyhow::Result<(bool, Record)> {
        let cfg = tiny_cfg(true, true, false);
        let dev = Device::Cpu;
        let tensors: HashMap<String, Tensor> = random_weights(&cfg, &dev)
            .into_iter()
            .map(|(k, v)| (k, v.as_tensor().clone()))
            .collect();
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &dev);
        let model = DenseModel::from_varbuilder(cfg, &vb).unwrap();
        let mut engine = CandleEngine::new(Stepper::new(model, |_, _, _, _| (1, 1)));
        let dir = tempfile::tempdir().unwrap();
        let codec = test_codec(dir.path(), true);
        let opts = LiveOpts {
            model: dir.path().into(),
            name: "tiny".into(),
            viewer: Some(dir.path().into()),
            port: 0,
            bin_px: 1,
            max_tokens,
            temp: 0.0,
            calibration: Calibration::Off,
            cpu: true,
            open: false,
            out: None,
            space: None,
            three_d: false,
            public: false,
        };
        let prompt = Prompt {
            mode,
            text: text.into(),
            thinking: false,
            epoch: 1,
            id: 0,
        };
        let mut rec = Record {
            known: Vec::new(),
            frames: Vec::new(),
            steps,
        };
        let mut rng = Rng::seeded(1);
        let done = step_prompt(&mut engine, &codec, &[], &prompt, &opts, &mut rng, &mut rec)?;
        Ok((done, rec))
    }

    #[test]
    fn every_known_token_is_scored_then_generation_continues_the_positions() {
        let (done, rec) = run(Mode::Read, "hello world hello", usize::MAX);
        assert!(done);
        assert_eq!(rec.known, vec![1, 2, 1]);
        assert_eq!(rec.frames, vec![(0, 2, false), (1, 1, false)]);

        // The chat prompt's tokens are scored as read, then 3 tokens generated.
        let (done, rec) = run(Mode::Generate, "hello", usize::MAX);
        assert!(done);
        assert_eq!(rec.known, vec![5, 3, 1, 6, 5, 4]);
        let read: Vec<_> = (0..5).map(|p| (p, rec.known[p + 1], false)).collect();
        assert_eq!(rec.frames[..5], read[..]);
        let generated: Vec<_> = rec.frames[5..].iter().map(|f| (f.0, f.2)).collect();
        assert_eq!(generated, vec![(5, true), (6, true), (7, true)]);

        // More tokens than positions: refused up front, even near usize::MAX.
        for max_tokens in [MAX_POSITIONS, usize::MAX] {
            let Err(err) = run_with(Mode::Generate, "hello", usize::MAX, max_tokens) else {
                panic!("{max_tokens} new tokens must exceed the position limit");
            };
            assert!(err.to_string().contains("position limit"), "{err}");
        }

        // A newer prompt ends the loop between steps.
        let (done, rec) = run(Mode::Read, "hello world hello world", 2);
        assert!(!done);
        assert_eq!(rec.frames.len(), 2);
    }
}
