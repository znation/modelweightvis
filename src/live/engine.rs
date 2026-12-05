//! The model the live session drives one token at a time: candle autograd on
//! any device, the fused Metal kernels on Apple GPUs, or the WebGPU kernels
//! (through wgpu) on any GPU.

use std::path::Path;

use candle_core::{Device, Result};

use super::bins::TensorBins;
use super::config::LiveConfig;
use super::model::{DenseModel, KvCache};
use super::step::{Choice, StepOut, Stepper};

pub trait Engine {
    fn cfg(&self) -> &LiveConfig;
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
    fn cfg(&self) -> &LiveConfig {
        &self.stepper.model.cfg
    }

    fn specs(&self) -> &[TensorBins] {
        &self.stepper.specs
    }

    fn reset(&mut self) {
        self.cache = KvCache::new(self.cfg().n_layers);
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
    fn cfg(&self) -> &LiveConfig {
        self.cfg()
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
    fn cfg(&self) -> &LiveConfig {
        self.cfg()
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

fn wgpu_err(e: anyhow::Error) -> candle_core::Error {
    candle_core::Error::Msg(format!("live wgpu: {e:#}"))
}

/// The fastest engine for `device`: the Metal kernels on a Metal device
/// (falling back to candle for checkpoints they cannot run), else candle.
pub fn open(
    dir: &Path,
    device: &Device,
    mut bins_for: impl FnMut(&str, usize, usize, bool) -> (usize, usize),
) -> anyhow::Result<Box<dyn Engine>> {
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
