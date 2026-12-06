//! The model the live session drives one token at a time: candle autograd on
//! any device, the fused Metal kernels on Apple GPUs, or the WebGPU kernels
//! (through wgpu) on any GPU.

use std::path::Path;

/// Whether `dir` holds a Qwen4 (`qwen4_moe`) checkpoint.
pub fn is_qwen4(dir: &Path) -> bool {
    std::fs::read(dir.join("config.json"))
        .is_ok_and(|b| live_engine::qwen4::config::Qwen4Config::detect(&b))
}

use candle_core::{Device, Result};

use super::bins::TensorBins;
use super::config::LiveConfig;
use super::model::{DenseModel, KvCache};
use super::step::{Choice, StepOut, Stepper};

/// What the session needs to know of the model behind an engine.
pub struct ModelInfo {
    pub architecture: String,
    /// Positions the engine computes exactly.
    pub max_positions: usize,
    pub eos_ids: Vec<u32>,
}

impl From<&LiveConfig> for ModelInfo {
    fn from(c: &LiveConfig) -> Self {
        Self {
            architecture: c.architecture.clone(),
            max_positions: c.max_positions,
            eos_ids: c.eos_ids.clone(),
        }
    }
}

pub trait Engine {
    fn info(&self) -> ModelInfo;
    /// Every binned tensor, in [`StepOut::bins`] order.
    fn specs(&self) -> &[TensorBins];
    fn total_bins(&self) -> usize {
        self.specs().iter().map(TensorBins::len).sum()
    }
    /// Forget the context.
    fn reset(&mut self);
    /// Append `ids` to the context without computing bins (the live loop
    /// scores every token; tests use this to build long contexts quickly).
    #[cfg(test)]
    fn prefill(&mut self, ids: &[u32]) -> Result<()>;
    /// Feed `token`, pick the next token, and return the step's bins.
    fn step(&mut self, token: u32, choice: Choice) -> Result<StepOut>;
    /// While on, each step records (forward, backward, bins) milliseconds.
    fn set_profile(&mut self, on: bool);
    fn phase_ms(&self) -> [f64; 3];
    /// Names the implementation in logs.
    fn label(&self) -> &'static str;
}

/// [`Stepper`] with its KV cache.
pub struct CandleEngine {
    stepper: Stepper,
    cache: KvCache,
}

impl CandleEngine {
    pub fn new(stepper: Stepper) -> Self {
        let cache = KvCache::new(stepper.model.cfg.n_layers);
        Self { stepper, cache }
    }
}

impl Engine for CandleEngine {
    fn info(&self) -> ModelInfo {
        (&self.stepper.model.cfg).into()
    }

    fn specs(&self) -> &[TensorBins] {
        &self.stepper.specs
    }

    fn reset(&mut self) {
        self.cache = KvCache::new(self.stepper.model.cfg.n_layers);
    }

    #[cfg(test)]
    fn prefill(&mut self, ids: &[u32]) -> Result<()> {
        if !ids.is_empty() {
            self.stepper.model.forward(ids, &mut self.cache)?;
        }
        Ok(())
    }

    fn step(&mut self, token: u32, choice: Choice) -> Result<StepOut> {
        self.stepper.step(token, &mut self.cache, choice)
    }

    fn set_profile(&mut self, on: bool) {
        self.stepper.profile = on;
    }

    fn phase_ms(&self) -> [f64; 3] {
        self.stepper.phase_ms
    }

    fn label(&self) -> &'static str {
        "candle autograd"
    }
}

#[cfg(target_os = "macos")]
impl Engine for super::metal::MetalEngine {
    fn info(&self) -> ModelInfo {
        self.cfg().into()
    }

    fn specs(&self) -> &[TensorBins] {
        self.specs()
    }

    fn reset(&mut self) {
        self.reset()
    }

    #[cfg(test)]
    fn prefill(&mut self, ids: &[u32]) -> Result<()> {
        self.prefill(ids)
    }

    fn step(&mut self, token: u32, choice: Choice) -> Result<StepOut> {
        self.step(token, choice)
    }

    fn set_profile(&mut self, on: bool) {
        self.profile = on;
    }

    fn phase_ms(&self) -> [f64; 3] {
        self.phase_ms
    }

    fn label(&self) -> &'static str {
        "Metal kernels"
    }
}

impl Engine for live_engine::gpu::WgpuEngine {
    fn info(&self) -> ModelInfo {
        self.cfg().into()
    }

    fn specs(&self) -> &[TensorBins] {
        self.specs()
    }

    fn reset(&mut self) {
        self.reset()
    }

    #[cfg(test)]
    fn prefill(&mut self, ids: &[u32]) -> Result<()> {
        self.prefill_sync(ids).map_err(wgpu_err)
    }

    fn step(&mut self, token: u32, choice: Choice) -> Result<StepOut> {
        self.step_sync(token, choice).map_err(wgpu_err)
    }

    fn set_profile(&mut self, on: bool) {
        self.profile = on;
    }

    fn phase_ms(&self) -> [f64; 3] {
        self.phase_ms
    }

    fn label(&self) -> &'static str {
        "WebGPU kernels"
    }
}

impl Engine for live_engine::qwen4::Qwen4Engine {
    fn info(&self) -> ModelInfo {
        let c = self.cfg();
        ModelInfo {
            architecture: "Qwen4 MoE".into(),
            max_positions: c.max_positions,
            eos_ids: vec![c.ple_eos],
        }
    }

    fn specs(&self) -> &[TensorBins] {
        self.specs()
    }

    fn reset(&mut self) {
        self.reset()
    }

    #[cfg(test)]
    fn prefill(&mut self, ids: &[u32]) -> Result<()> {
        self.prefill_sync(ids).map_err(wgpu_err)
    }

    fn step(&mut self, token: u32, choice: Choice) -> Result<StepOut> {
        self.step_sync(token, choice).map_err(wgpu_err)
    }

    fn set_profile(&mut self, on: bool) {
        self.profile = on;
    }

    fn phase_ms(&self) -> [f64; 3] {
        self.phase_ms
    }

    fn label(&self) -> &'static str {
        "WebGPU kernels (Qwen4)"
    }
}

/// On unified memory (Apple silicon), refuse a checkpoint that would leave
/// too little RAM: the upload would otherwise push the machine into swap.
fn check_fits(dir: &Path) -> anyhow::Result<()> {
    #[cfg(target_os = "macos")]
    {
        let weights = live_engine::qwen4::Qwen4Engine::gpu_bytes(dir)?;
        let ram = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<u64>().ok());
        if let Some(ram) = ram {
            let gb = |b: u64| b as f64 / 1e9;
            // The GPU may wire about three quarters of RAM by default.
            anyhow::ensure!(
                weights <= ram / 4 * 3,
                "{} needs {:.0} GB of GPU memory for its weights; this Mac's {:.0} GB cannot hold them (try the FP8 checkpoint)",
                dir.display(),
                gb(weights),
                gb(ram)
            );
        }
    }
    let _ = dir;
    Ok(())
}

fn wgpu_err(e: anyhow::Error) -> candle_core::Error {
    candle_core::Error::Msg(format!("live wgpu: {e:#}"))
}

/// The fastest engine for `device`: the Metal kernels on a Metal device
/// (falling back to candle for checkpoints they cannot run), else candle.
/// Qwen4 runs only on the WebGPU kernels, on the default GPU;
/// `progress(sent, total)` reports its upload in bytes.
pub fn open(
    dir: &Path,
    device: &Device,
    mut bins_for: impl FnMut(&str, usize, usize, bool) -> (usize, usize),
    progress: &mut dyn FnMut(u64, u64),
) -> anyhow::Result<Box<dyn Engine>> {
    if is_qwen4(dir) {
        if matches!(device, Device::Cpu) {
            anyhow::bail!("Qwen4 runs on the GPU only; drop --live-cpu");
        }
        check_fits(dir)?;
        let e = live_engine::qwen4::Qwen4Engine::load_dir(dir, bins_for, progress)?;
        return Ok(Box::new(e));
    }
    #[cfg(target_os = "macos")]
    if let Device::Metal(md) = device {
        match super::metal::MetalEngine::load(dir, md, &mut bins_for) {
            Ok(e) => return Ok(Box::new(e)),
            Err(e) => log::warn!("live: Metal kernels unavailable ({e:#}); using candle"),
        }
    }
    let model = DenseModel::load(dir, device)?;
    Ok(Box::new(CandleEngine::new(Stepper::new(model, bins_for))))
}
