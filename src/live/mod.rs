//! `--live`: run a local dense model token by token and light up a rendered
//! viewer by how much each block of weights mattered for each chosen token.
//!
//! Per token, one backward pass on `target = logit(chosen) − logit(runner-up)`
//! gives every weight's first-order importance `W_ij · x_j · δ_i` (see
//! [`model`] for how `x` and `δ` are captured). [`bins`] sums those into
//! display bins sized from the viewer's tensor rectangles, [`step`] runs one
//! instrumented decode step.

use std::path::{Path, PathBuf};

use anyhow::bail;

pub mod bins;
mod bundle;
pub mod engine;
mod fixed_matmul;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod model;
pub mod server;
pub mod session;
pub mod step;
mod viewer;

// Shared with the browser build (see `live-engine/`).
pub use live_engine::{codec, config};

pub mod text {
    pub use live_engine::text::*;

    /// A word-level codec (see [`live_engine::text::test_tokenizer_json`]).
    #[cfg(test)]
    pub(crate) fn test_codec(_dir: &std::path::Path, chatml: bool) -> TextCodec {
        TextCodec::from_bytes(test_tokenizer_json(chatml).as_bytes()).unwrap()
    }
}

pub use session::{Calibration, LiveOpts};

/// Serve the live view, or with `--live-out` / `--live-space` write (and
/// deploy) one that runs in the browser.
pub fn run(opts: LiveOpts, rt: &tokio::runtime::Runtime) -> anyhow::Result<()> {
    if opts.out.is_some() || opts.space.is_some() {
        bundle::run(&opts, rt)
    } else {
        session::run(opts, rt)
    }
}

/// `--live MODEL` → checkpoint directory: MODEL itself if it is a directory,
/// else `org/name` (or `hf://org/name`) looked up in the local Hugging Face
/// cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `~/.cache/huggingface/hub`).
/// Nothing is downloaded.
pub fn resolve_model_dir(spec: &str) -> anyhow::Result<PathBuf> {
    let p = Path::new(spec);
    if p.is_dir() {
        return Ok(p.to_path_buf());
    }
    let repo = spec.trim_start_matches("hf://").trim_matches('/');
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|h| PathBuf::from(h).join("hub")))
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
        });
    if let (Some(hub), Some((org, name))) = (hub, repo.split_once('/')) {
        let base = hub.join(format!("models--{org}--{name}"));
        let by_ref = std::fs::read_to_string(base.join("refs/main"))
            .ok()
            .map(|r| base.join("snapshots").join(r.trim()));
        let newest = || {
            let entries = std::fs::read_dir(base.join("snapshots")).ok()?;
            entries
                .flatten()
                .map(|e| e.path())
                .filter(|d| d.join("config.json").is_file())
                .max_by_key(|d| d.metadata().and_then(|m| m.modified()).ok())
        };
        if let Some(dir) = by_ref
            .filter(|d| d.join("config.json").is_file())
            .or_else(newest)
        {
            return Ok(dir);
        }
    }
    bail!(
        "--live {spec}: not a directory, and not in the local Hugging Face cache (download it first, e.g. `hf download {repo}`)"
    )
}

#[cfg(test)]
mod gpu_tests;
#[cfg(test)]
mod grad_check;

#[cfg(test)]
mod speed {
    use std::time::Instant;

    use candle_core::Device;

    use super::bins::choose_bins;
    use super::engine::{self, CandleEngine, Engine};
    use super::model::DenseModel;
    use super::step::{Choice, Stepper};

    /// Times instrumented decode steps on a real checkpoint. Not run by default:
    /// `LIVE_MODEL_DIR=/path/to/Qwen3-0.6B cargo test --release live::speed -- --ignored --nocapture`
    /// (`LIVE_PROFILE=1` for per-phase times, `LIVE_ENGINE=candle` or `wgpu` for
    /// those engines, `LIVE_CONTEXT=n` to time steps after `n` tokens of context).
    #[test]
    #[ignore]
    fn step_speed() {
        let dir =
            std::env::var("LIVE_MODEL_DIR").expect("set LIVE_MODEL_DIR to a dense HF checkpoint");
        let dir = std::path::Path::new(&dir);
        #[cfg(target_os = "macos")]
        let dev = Device::new_metal(0).unwrap();
        #[cfg(not(target_os = "macos"))]
        let dev = Device::Cpu;
        let bins_for = |_: &str, r, c, sparse| choose_bins(r, c, None, 32, sparse);
        let t0 = Instant::now();
        let mut engine: Box<dyn Engine> = match std::env::var("LIVE_ENGINE").as_deref() {
            Ok("candle") => {
                let model = DenseModel::load(dir, &dev).unwrap();
                Box::new(CandleEngine::new(Stepper::new(model, bins_for)))
            }
            Ok("wgpu") => Box::new(live_engine::gpu::WgpuEngine::load_dir(dir, bins_for).unwrap()),
            _ => engine::open(dir, &dev, bins_for, &mut |_, _| {}).unwrap(),
        };
        println!(
            "load: {:.1}s on {dev:?} ({}); {} tensors, {} bins",
            t0.elapsed().as_secs_f64(),
            engine.label(),
            engine.specs().len(),
            engine.total_bins()
        );
        let context: usize = std::env::var("LIVE_CONTEXT").map_or(0, |v| v.parse().unwrap());
        let filler: Vec<u32> = (0..context as u32)
            .map(|i| 2000 + (i * 53) % 7000)
            .collect();
        engine.prefill(&filler).unwrap();
        let ids: Vec<u32> = (0..80u32).map(|i| 1000 + (i * 37) % 5000).collect();
        let mut times = vec![];
        let mut phases = vec![];
        let profile = std::env::var("LIVE_PROFILE").is_ok();
        engine.set_profile(profile);
        for w in ids.windows(2) {
            let t = Instant::now();
            let out = engine.step(w[0], Choice::Forced(w[1])).unwrap();
            assert!(out.bins.iter().all(|v| v.is_finite()));
            times.push(t.elapsed().as_secs_f64() * 1e3);
            phases.push(engine.phase_ms());
        }
        if profile {
            let n = (phases.len() - 5) as f64;
            let avg = |k: usize| phases[5..].iter().map(|p| p[k]).sum::<f64>() / n;
            println!(
                "phases (synced): forward {:.1} ms, backward {:.1} ms, bins {:.1} ms",
                avg(0),
                avg(1),
                avg(2)
            );
        }
        let mut steady = times[5..].to_vec();
        steady.sort_by(f64::total_cmp);
        println!(
            "first {:.1} ms, median {:.1} ms, p90 {:.1} ms",
            times[0],
            steady[steady.len() / 2],
            steady[steady.len() * 9 / 10]
        );
    }
}
