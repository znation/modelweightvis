//! The live session: start the server, load and calibrate the model, then run
//! each prompt token by token, publishing one frame per token at the pace the
//! viewer sets.

use std::collections::HashMap;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{bail, Context};
use candle_core::Device;
use serde_json::json;

use super::bins::choose_bins;
use super::codec::{base64, encode_bins};
use super::engine::{self, Engine};
use super::server::{serve, Hub, Mode, Pace, Prompt, Shared};
use super::step::{Choice, Rng, StepOut};
use super::text::{Detok, TextCodec};
use super::viewer;

/// Text the default calibration baseline is measured on (shared with `--probe`).
const DEFAULT_CALIBRATION: &str = include_str!("../probe/probe_default.txt");
const CALIBRATION_TOKENS: usize = 400;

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
}

/// `rt` runs the viewer render when `opts.viewer` is `None`.
pub fn run(opts: LiveOpts, rt: &tokio::runtime::Runtime) -> anyhow::Result<()> {
    let viewer = match &opts.viewer {
        Some(dir) => dir
            .canonicalize()
            .with_context(|| format!("--live-viewer {}", dir.display()))?,
        None => viewer::cached(&opts.model, &opts.name, rt)?,
    };
    if !viewer.join("index.html").is_file() {
        bail!(
            "{} has no index.html; pass a directory rendered with `modelweightvis <model> --out <dir>`",
            viewer.display()
        );
    }
    let listener = TcpListener::bind(("127.0.0.1", opts.port))
        .with_context(|| format!("binding 127.0.0.1:{}", opts.port))?;
    let (tx, prompts) = mpsc::channel();
    let shared = Arc::new(Shared {
        viewer: viewer.clone(),
        hub: Hub::default(),
        meta: Mutex::new(None),
        prompts: Mutex::new(tx),
        pace: Pace::default(),
    });
    let server_state = shared.clone();
    std::thread::spawn(move || serve(listener, server_state));
    let url = format!("http://127.0.0.1:{}/", opts.port);
    eprintln!("[live] serving {} at {url}", viewer.display());
    if opts.open {
        open_browser(&url);
    }
    let hub = &shared.hub;
    let model_name = opts.name.clone();
    hub.publish(
        "status",
        &json!({"state": "loading", "detail": format!("loading {model_name}")}),
    );

    let device = pick_device(opts.cpu);
    let t0 = Instant::now();
    let bboxes = load_bboxes(&viewer);
    let mut engine = engine::open(&opts.model, &device, |name, rows, cols, sparse| {
        choose_bins(rows, cols, bbox_for(&bboxes, name), opts.bin_px, sparse)
    })?;
    let text = TextCodec::load(&opts.model)?;
    let stop = text.stop_ids(&engine.cfg().eos_ids);
    let sizes: Vec<usize> = engine.specs().iter().map(|s| s.len()).collect();
    let unplaced: Vec<&str> = engine
        .specs()
        .iter()
        .filter(|s| bbox_for(&bboxes, &s.name).is_none())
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
        engine.cfg().architecture,
        engine.label(),
        t0.elapsed().as_secs_f64(),
        sizes.len(),
        sizes.iter().sum::<usize>()
    );

    let (baseline, calibrated) = match &opts.calibration {
        Calibration::Off => (None, 0),
        source => {
            let body = match source {
                Calibration::File(p) => std::fs::read_to_string(p)
                    .with_context(|| format!("reading {}", p.display()))?,
                _ => DEFAULT_CALIBRATION.to_string(),
            };
            hub.publish(
                "status",
                &json!({"state": "calibrating", "detail": "measuring each bin's baseline"}),
            );
            let t0 = Instant::now();
            let (mean, n) = calibrate(engine.as_mut(), &text.encode(&body)?, hub)?;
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
            (Some(mean), n)
        }
    };
    let tensors: Vec<_> = engine
        .specs()
        .iter()
        .map(|s| json!({"name": s.name, "kind": format!("{:?}", s.kind), "rows": s.rows, "cols": s.cols, "rb": s.rb, "cb": s.cb}))
        .collect();
    let baseline_b64 = baseline
        .map(|b: Vec<f32>| base64(&b.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()));
    let meta = json!({
        "model": model_name,
        "target": "logit(chosen) - logit(runner-up)",
        "tensors": tensors,
        "baseline": baseline_b64,
        "calibration_tokens": calibrated,
    });
    *shared.meta.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(Arc::new(meta.to_string().into_bytes()));
    hub.publish(
        "status",
        &json!({"state": "ready", "detail": "type a prompt"}),
    );
    eprintln!("[live] ready: open {url}");

    let mut rng = Rng::from_time();
    for prompt in prompts {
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

/// Mean |bin| over teacher-forced reading of `ids` (at most [`CALIBRATION_TOKENS`] steps).
fn calibrate(engine: &mut dyn Engine, ids: &[u32], hub: &Hub) -> anyhow::Result<(Vec<f32>, usize)> {
    let ids = &ids[..ids.len().min(CALIBRATION_TOKENS + 1)];
    let mut acc = vec![0f64; engine.total_bins()];
    engine.reset();
    let steps = ids.len().saturating_sub(1);
    for (t, w) in ids.windows(2).enumerate() {
        let out = engine.step(w[0], Choice::Forced(w[1]))?;
        for (a, v) in acc.iter_mut().zip(&out.bins) {
            *a += v.abs() as f64;
        }
        if t % 50 == 49 {
            hub.publish(
                "status",
                &json!({"state": "calibrating", "detail": format!("{}/{steps} tokens", t + 1)}),
            );
        }
    }
    let n = steps.max(1) as f64;
    Ok((acc.iter().map(|a| (a / n) as f32).collect(), steps))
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
}

/// The [`Feed`] for connected viewers. Frames are encoded and published on a
/// second thread so the next token's GPU work overlaps them.
struct Viewers<'a> {
    hub: &'a Hub,
    pace: &'a Pace,
    epoch: u64,
    mode: Mode,
    text: &'a TextCodec,
    detok: Detok<'a>,
    rate: Rate,
    last: Option<Instant>,
    frames: SyncSender<Frame>,
}

impl Feed for Viewers<'_> {
    fn start(&mut self, ids: &[u32]) {
        let tokens: Vec<String> = ids.iter().map(|&id| self.detok.push(id)).collect();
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
            token: generated.then(|| self.detok.push(out.next)),
            marker: self.text.is_marker(out.next),
            chose: self.text.token_text(out.next),
            runner_up: self.text.token_text(out.runner_up),
            margin: out.margin,
            tps: self.rate.tick(),
            bins: out.bins,
        };
        // Send fails only if the publisher is gone; nothing left to show then.
        let _ = self.frames.send(frame);
    }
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
        scope.spawn(move || {
            for f in frames {
                // The text first, as its own event: a slow viewer may miss a
                // step's bins but never its text.
                let margin = f
                    .margin
                    .is_finite()
                    .then(|| (f64::from(f.margin) * 100.0).round() / 100.0);
                hub.publish(
                    "token",
                    &json!({"pos": f.pos, "token": f.token, "marker": f.marker, "chose": f.chose,
                            "runner_up": f.runner_up, "margin": margin, "tps": f.tps}),
                );
                let (scales, codes) = encode_bins(&f.bins, sizes);
                let bytes: Vec<u8> = codes.iter().map(|&c| c as u8).collect();
                hub.publish(
                    "frame",
                    &json!({"pos": f.pos, "scales": scales, "data": base64(&bytes)}),
                );
            }
        });
        let mut viewers = Viewers {
            hub,
            pace: &shared.pace,
            epoch: prompt.epoch,
            mode: prompt.mode,
            text,
            detok: Detok::new(text),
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
    let limit = engine.cfg().max_positions;
    let ids = match prompt.mode {
        Mode::Read => {
            let mut ids = text.encode(&prompt.text)?;
            ids.truncate(limit);
            ids
        }
        Mode::Generate => {
            let ids = text.chat_prompt(&prompt.text)?;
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

/// Tensor name → (width, height) in canvas pixels, from the viewer's `labels.json`
/// (a list of files, `{files: [...]}`, or `{scenes: [{files: [...]}]}`).
fn load_bboxes(viewer: &Path) -> HashMap<String, (f64, f64)> {
    let Ok(bytes) = std::fs::read(viewer.join("labels.json")) else {
        return HashMap::new();
    };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return HashMap::new();
    };
    let mut files: Vec<&serde_json::Value> = Vec::new();
    match &v {
        serde_json::Value::Array(a) => files.extend(a),
        serde_json::Value::Object(o) => {
            if let Some(a) = o.get("files").and_then(|f| f.as_array()) {
                files.extend(a);
            }
            for scene in o
                .get("scenes")
                .and_then(|s| s.as_array())
                .into_iter()
                .flatten()
            {
                files.extend(
                    scene
                        .get("files")
                        .and_then(|f| f.as_array())
                        .into_iter()
                        .flatten(),
                );
            }
        }
        _ => {}
    }
    files
        .into_iter()
        .filter_map(|f| {
            let name = f.get("name")?.as_str()?;
            let b: Vec<f64> = f
                .get("bbox")?
                .as_array()?
                .iter()
                .filter_map(|x| x.as_f64())
                .collect();
            (b.len() == 4).then(|| {
                (
                    name.to_string(),
                    ((b[2] - b[0]).max(1.0), (b[3] - b[1]).max(1.0)),
                )
            })
        })
        .collect()
}

/// A tensor's rectangle; a tied `lm_head.weight` is drawn on the embedding's.
fn bbox_for(bboxes: &HashMap<String, (f64, f64)>, name: &str) -> Option<(f64, f64)> {
    bboxes.get(name).copied().or_else(|| {
        (name == "lm_head.weight")
            .then(|| {
                bboxes
                    .iter()
                    .find(|(k, _)| k.ends_with("embed_tokens.weight"))
                    .map(|(_, v)| *v)
            })
            .flatten()
    })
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
        };
        let prompt = Prompt {
            mode,
            text: text.into(),
            epoch: 1,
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

    #[test]
    fn bboxes_from_every_labels_shape_and_lm_head_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let write = |s: &str| std::fs::write(dir.path().join("labels.json"), s).unwrap();
        write(
            r#"[{"name":"a","bbox":[0,0,10,20]},{"name":"model.embed_tokens.weight","bbox":[5,5,105,55]}]"#,
        );
        let b = load_bboxes(dir.path());
        assert_eq!(b["a"], (10.0, 20.0));
        assert_eq!(bbox_for(&b, "lm_head.weight"), Some((100.0, 50.0)));
        write(
            r#"{"scenes":[{"files":[{"name":"x","bbox":[0,0,4,4]}]}],"files":[{"name":"y","bbox":[1,1,2,9]}]}"#,
        );
        let b = load_bboxes(dir.path());
        assert_eq!((b["x"], b["y"]), ((4.0, 4.0), (1.0, 8.0)));
        assert_eq!(bbox_for(&b, "missing"), None);
        write("not json");
        assert!(load_bboxes(dir.path()).is_empty());
    }
}
