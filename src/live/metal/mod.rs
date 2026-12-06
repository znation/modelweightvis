//! The live step on Apple GPUs, in hand-written Metal kernels.
//!
//! The candle path ([`super::step::Stepper`]) records one compute encoder per
//! tensor op and differentiates a graph of thousands of small ops, so per-op
//! overhead set the pace. Here each phase of a step is one encoder of fused
//! kernels:
//!
//! - **forward**: one token through the decoder, keeping each layer's inputs
//!   and attention probabilities, then the logits;
//! - **backward**: the gradient of `logit(next) − logit(runner-up)`, derived
//!   by hand. Each linear layer's weight is read once for both its input
//!   gradient `Wᵀδ` and its importance bins `Σ δ_i W_ij x_j`, so a step reads
//!   the weights twice in all (forward, backward), as bf16.
//!
//! The candle stepper stays as the CPU path and as the reference these kernels
//! are tested against (`tests.rs`).

mod backward;
mod forward;
mod gpu;
mod state;
#[cfg(test)]
mod tests;
mod weights;

use std::path::Path;

use anyhow::{ensure, Context};
use candle_core::{DType, Device, MetalDevice, Result};
use candle_nn::VarBuilder;

use gpu::{Buf, Gpu};
use state::State;
use weights::Weights;

use super::bins::{largest_divisor_at_most, Kind, TensorBins};
use super::config::LiveConfig;
use super::model::{weight_files, MAX_POSITIONS, TAPS_PER_LAYER};
use super::step::{argmax_excluding, assemble, build_specs, pick, sparse_cbs, Choice, StepOut};

/// Positions the KV cache holds at first; it doubles as needed.
const INITIAL_POSITIONS: usize = 512;
/// Most weight rows one backward partial sums (see `lin_bwd_partial`).
const CHUNK_ROWS: usize = 16;
/// Positions per threadgroup in attention's weighted sums (see `attn_mix`).
const MIX_CHUNK: usize = 128;

/// One backward pass over linear layers that read the same input (q/k/v, o,
/// gate/up, down: consecutive taps, so their bins are contiguous too).
struct LinGroup {
    taps: Vec<usize>,
    inn: usize,
    /// Rows per backward chunk; divides every member's rows per bin.
    chunk: usize,
    chunks: usize,
    /// Per member: first chunk, chunks per bin row, rb, cb.
    segs: Vec<[u32; 4]>,
    bins: usize,
    /// Offset of the first member's bins in the step output.
    bins_at: usize,
}

impl LinGroup {
    fn new(specs: &[TensorBins], taps: std::ops::Range<usize>, bins_at: usize) -> Self {
        let members = &specs[taps.clone()];
        let rows_per_bin = members.iter().fold(0, |g, s| gcd(g, s.rows / s.rb));
        let chunk = largest_divisor_at_most(rows_per_bin, CHUNK_ROWS);
        let mut segs = Vec::new();
        let mut first = 0;
        for s in members {
            segs.push([first, s.rows / s.rb / chunk, s.rb, s.cb].map(|v| v as u32));
            first += s.rows / chunk;
        }
        Self {
            taps: taps.collect(),
            inn: members[0].cols,
            chunk,
            chunks: first,
            segs,
            bins: members.iter().map(TensorBins::len).sum(),
            bins_at,
        }
    }

    /// Threadgroup tiles down the rows: eight chunks each.
    fn tiles(&self) -> usize {
        self.chunks.div_ceil(8)
    }

    /// First chunk of the second and third members (`chunks` if absent).
    fn ends(&self) -> [u32; 2] {
        let first = |i: usize| self.segs.get(i).map_or(self.chunks as u32, |s| s[0]);
        [first(1), first(2)]
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Each layer's backward groups, as tap offsets: q/k/v, o, gate/up, down.
const GROUPS: [std::ops::Range<usize>; 4] = [0..3, 3..4, 4..6, 6..7];

pub struct MetalEngine {
    gpu: Gpu,
    cfg: LiveConfig,
    specs: Vec<TensorBins>,
    w: Weights,
    s: State,
    /// Per layer, [`GROUPS`] in order.
    groups: Vec<LinGroup>,
    /// `[MAX_POSITIONS, head_dim]`: each row holds cos then sin of that position's angles.
    rope: Buf,
    /// One step's output: dense bins in spec order, then the pooled sparse rows.
    out: Buf,
    embed_at: usize,
    unembed_at: usize,
    /// Tokens in the KV cache.
    pos: usize,
    pub profile: bool,
    pub phase_ms: [f64; 3],
}

impl MetalEngine {
    /// Load an HF checkpoint directory onto `dev`.
    pub fn load(
        dir: &Path,
        dev: &MetalDevice,
        bins_for: impl FnMut(&str, usize, usize, bool) -> (usize, usize),
    ) -> anyhow::Result<Self> {
        let cfg = LiveConfig::from_dir(dir)?;
        let files = weight_files(dir)?;
        let device = Device::Metal(dev.clone());
        // SAFETY: the shards are memory-mapped read-only for the life of the
        // VarBuilder; tensors are copied onto the device as they are loaded.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files, DType::BF16, &device)? };
        Self::new(cfg, &vb, dev, bins_for, INITIAL_POSITIONS)
            .with_context(|| format!("loading {} for the Metal kernels", dir.display()))
    }

    fn new(
        cfg: LiveConfig,
        vb: &VarBuilder,
        dev: &MetalDevice,
        bins_for: impl FnMut(&str, usize, usize, bool) -> (usize, usize),
        positions: usize,
    ) -> anyhow::Result<Self> {
        let (h, d) = (cfg.hidden, cfg.head_dim);
        ensure!(
            [h, cfg.intermediate, d].iter().all(|n| n % 4 == 0)
                && cfg.n_kv_heads > 0
                && cfg.n_heads.is_multiple_of(cfg.n_kv_heads),
            "the Metal kernels need hidden, intermediate and head sizes divisible by 4 \
             and whole query heads per KV head; run with --live-cpu"
        );
        ensure!(
            !cfg.mlp_bias,
            "the Metal kernels have no MLP biases (mlp_bias); run with --live-cpu"
        );
        let gpu = Gpu::new(dev)?;
        let w = Weights::load(&cfg, vb)?;
        let mut bins_for = bins_for;
        let specs = build_specs(&cfg, |name, rows, cols, sparse| {
            let (rb, cb) = bins_for(name, rows, cols, sparse);
            // The backward pools whole groups of four columns into a bin.
            (
                rb,
                if sparse {
                    cb
                } else {
                    largest_divisor_at_most(cols / 4, cb)
                },
            )
        });
        let n_taps = specs
            .iter()
            .filter(|s| matches!(s.kind, Kind::Dense(_)))
            .count();
        let mut groups = Vec::new();
        let mut at = 0;
        for t in (0..n_taps).step_by(TAPS_PER_LAYER) {
            for g in GROUPS {
                let group = LinGroup::new(&specs, t + g.start..t + g.end, at);
                at += group.bins;
                groups.push(group);
            }
        }
        let (embed_cb, unembed_cb) = sparse_cbs(&specs);
        let gpart_len = groups.iter().map(|g| g.tiles() * g.inn).max().unwrap_or(0);
        let bq_len = groups
            .iter()
            .map(|g| g.chunks * g.inn / 4)
            .max()
            .unwrap_or(0);
        let s = State::new(&gpu, &cfg, (gpart_len, bq_len), positions)?;
        let rope = gpu.upload(&rope_table(&cfg.inv_freqs()))?;
        let out = gpu.zeros(at + embed_cb + 2 * unembed_cb)?;
        gpu.wait()?;
        Ok(Self {
            gpu,
            specs,
            w,
            s,
            groups,
            rope,
            out,
            embed_at: at,
            unembed_at: at + embed_cb,
            pos: 0,
            profile: false,
            phase_ms: [0.0; 3],
            cfg,
        })
    }

    pub fn cfg(&self) -> &LiveConfig {
        &self.cfg
    }

    pub fn specs(&self) -> &[TensorBins] {
        &self.specs
    }

    /// Forget the context.
    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Token ids index weight rows on the GPU, unchecked there.
    fn check_ids(&self, ids: &[u32]) -> Result<()> {
        match ids.iter().find(|&&t| t as usize >= self.cfg.vocab) {
            Some(t) => Err(gpu::err(format!(
                "token {t} is outside the {}-token vocabulary",
                self.cfg.vocab
            ))),
            None => Ok(()),
        }
    }

    fn reserve(&mut self, extra: usize) -> Result<()> {
        let (need, limit) = (self.pos.saturating_add(extra), self.cfg.max_positions);
        if need > limit {
            candle_core::bail!("live: {need} tokens exceed the {limit}-position limit");
        }
        self.s.reserve(&self.gpu, &self.cfg, need, self.pos)
    }

    /// Append `ids` to the context without computing bins.
    #[cfg(test)]
    pub fn prefill(&mut self, ids: &[u32]) -> Result<()> {
        self.check_ids(ids)?;
        self.reserve(ids.len())?;
        {
            let e = self.gpu.encoder()?;
            for (i, &id) in ids.iter().enumerate() {
                self.encode_forward(&e, id, self.pos + i, false);
            }
        }
        self.gpu.wait()?;
        self.pos += ids.len();
        Ok(())
    }

    /// Feed `token`, pick the next one, and return the step's bins.
    pub fn step(&mut self, token: u32, choice: Choice) -> Result<StepOut> {
        let clock = std::time::Instant::now();
        if let Choice::Forced(next) = choice {
            self.check_ids(&[next])?;
        }
        self.check_ids(&[token])?;
        self.reserve(1)?;
        let pos = self.pos;
        {
            let e = self.gpu.encoder()?;
            self.encode_forward(&e, token, pos, true);
        }
        self.gpu.wait()?;
        let logits = self.s.logits.read();
        let next = match choice {
            Choice::Forced(t) => t,
            Choice::Generate { temp, rng } => pick(logits, temp, rng),
        };
        let runner_up = argmax_excluding(logits, next);
        let margin = logits[next as usize] - logits[runner_up as usize];
        let t_fwd = clock.elapsed().as_secs_f64();
        {
            let e = self.gpu.encoder()?;
            self.encode_backward(&e, token, pos, next, runner_up);
        }
        self.gpu.wait()?;
        self.pos += 1;
        let t_bwd = clock.elapsed().as_secs_f64();
        let bins = assemble(&self.specs, self.out.read(), token, next, runner_up);
        if self.profile {
            let t_all = clock.elapsed().as_secs_f64();
            self.phase_ms = [t_fwd * 1e3, (t_bwd - t_fwd) * 1e3, (t_all - t_bwd) * 1e3];
        }
        Ok(StepOut {
            next,
            runner_up,
            margin,
            bins,
            routes: Vec::new(),
        })
    }
}

/// cos then sin of every position's rotate-half RoPE angles for
/// `inv_freq` ([`LiveConfig::inv_freqs`]), computed in f64 as
/// [`super::model`] does for its rotation matrix.
fn rope_table(inv_freq: &[f64]) -> Vec<f32> {
    let mut t = Vec::with_capacity(MAX_POSITIONS * 2 * inv_freq.len());
    for pos in 0..MAX_POSITIONS {
        t.extend(inv_freq.iter().map(|f| (pos as f64 * f).cos() as f32));
        t.extend(inv_freq.iter().map(|f| (pos as f64 * f).sin() as f32));
    }
    t
}
