//! The live step in WebGPU compute shaders (`kernels/*.wgsl`), through wgpu:
//! Metal, Vulkan or DirectX 12 natively, WebGPU in the browser.
//!
//! Each phase of a step is one compute pass:
//!
//! - **forward**: one token through the decoder, keeping each layer's inputs
//!   and attention probabilities, then the logits (read back to choose the
//!   next token);
//! - **backward**: the gradient of `logit(next) − logit(runner-up)`, derived
//!   by hand. Each group of linear layers that read the same input is one
//!   stacked weight, read once for both its input gradient `Wᵀδ` and its
//!   importance bins `Σ δ_i W_ij x_j`; the bins are read back.
//!
//! modelweightvis tests these kernels against its candle reference decoder.

mod backward;
pub mod ctx;
mod forward;
mod state;
pub mod weights;

use anyhow::{bail, ensure, Context};

use ctx::{Buf, Gpu};
use state::State;
use weights::{Loader, Weights};

use crate::bins::{largest_divisor_at_most, Kind, TensorBins};
use crate::config::LiveConfig;
use crate::shapes::TAPS_PER_LAYER;
use crate::step::{argmax_excluding, assemble, build_specs, pick, sparse_cbs, Choice, StepOut};

pub use weights::Dtype;

/// Positions the KV cache holds at first; it grows as needed.
/// Chooses a tensor's bin grid `(rb, cb)` from its name, rows, columns and
/// whether it is read sparsely (embedding and unembedding rows).
pub type BinsFor<'a> = dyn FnMut(&str, usize, usize, bool) -> (usize, usize) + 'a;

const INITIAL_POSITIONS: usize = 512;
/// Most weight rows one backward partial sums (see `lin_bwd_partial`).
const CHUNK_ROWS: usize = 16;
/// Positions per workgroup in attention's weighted sums (see `attn_mix`).
pub(crate) const MIX_CHUNK: usize = 128;

/// One backward pass over linear layers that read the same input (q|k|v, o,
/// gate|up, down: consecutive taps, so their bins are contiguous too).
pub(crate) struct LinGroup {
    pub(crate) inn: usize,
    /// Rows per backward chunk; divides every member's rows per bin.
    chunk: usize,
    pub(crate) chunks: usize,
    /// Per member: first chunk, chunks per bin row, rb, cb.
    segs: Vec<[u32; 4]>,
    pub(crate) bins: usize,
    /// Offset of the first member's bins in the step output.
    pub(crate) bins_at: usize,
}

/// Where a [`lin_bwd`] reads and writes, past the start of each array, and
/// whether it adds its input gradient to `g` rather than replacing it.
#[derive(Clone, Copy, Default)]
pub(crate) struct LinAt {
    /// The weight's first element (a multiple of four).
    pub w: usize,
    pub delta: usize,
    /// x, g and gu offsets in elements (multiples of four).
    pub x: usize,
    pub g: usize,
    pub gu: usize,
    pub acc: bool,
}

/// An e4m3 weight's block scales for [`lin_bwd`]: the scale array, the
/// first scale of this matrix, the block size and blocks per block row.
#[derive(Clone, Copy)]
pub(crate) struct F8At<'a> {
    pub scales: &'a Buf,
    pub first: usize,
    pub block: (usize, usize),
    pub per_row: usize,
}

impl LinGroup {
    fn new(specs: &[TensorBins], taps: std::ops::Range<usize>, bins_at: usize) -> Self {
        let members: Vec<(usize, usize, usize)> =
            specs[taps.clone()].iter().map(|s| (s.rows, s.rb, s.cb)).collect();
        Self::of(specs[taps.start].cols, &members, bins_at)
    }

    /// A group of `inn`-column members, each `(rows, rb, cb)`, stacked by rows.
    pub(crate) fn of(inn: usize, members: &[(usize, usize, usize)], bins_at: usize) -> Self {
        let rows_per_bin = members.iter().fold(0, |g, &(rows, rb, _)| gcd(g, rows / rb));
        let chunk = largest_divisor_at_most(rows_per_bin, CHUNK_ROWS);
        let mut segs = Vec::new();
        let mut first = 0;
        for &(rows, rb, cb) in members {
            segs.push([first, rows / rb / chunk, rb, cb].map(|v| v as u32));
            first += rows / chunk;
        }
        Self {
            inn,
            chunk,
            chunks: first,
            segs,
            bins: members.iter().map(|&(_, rb, cb)| rb * cb).sum(),
            bins_at,
        }
    }

    /// Workgroup tiles down the rows: eight chunks each.
    pub(crate) fn tiles(&self) -> usize {
        self.chunks.div_ceil(8)
    }

    /// Lengths of the `gpart` and `bq` scratch this group needs.
    pub(crate) fn scratch(&self) -> (usize, usize) {
        (self.tiles() * self.inn, self.chunks * self.inn / 4)
    }
}

/// A group's backward from its output gradient `delta` and forward input
/// `x`: `g = Wᵀ δ` (or, with `glu` = gate|up, the gradients with respect to
/// gate and up when `x` is `silu(gate) · up`), and its bins into `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lin_bwd(
    gpu: &Gpu,
    e: &mut ctx::Enc,
    grp: &LinGroup,
    w: &Buf,
    delta: &Buf,
    x: &Buf,
    g: &Buf,
    glu: Option<&Buf>,
    scratch: (&Buf, &Buf, &Buf),
    at: LinAt,
    f8: Option<F8At>,
) {
    let (gpart, bq, out) = scratch;
    let u = |n: usize| n as u32;
    let mut params = vec![
        u(grp.inn),
        u(grp.chunk),
        u(grp.chunks),
        u(at.w / 4),
        u(at.delta),
        u(at.x / 4),
    ];
    let grid = (u(grp.inn.div_ceil(128)), u(grp.tiles()));
    match f8 {
        None => gpu.dispatch(e, ctx::K::LinBwdPartial, &[w, delta, x, gpart, bq], &params, grid),
        Some(q) => {
            params.extend([u(q.first), u(q.block.0), u(q.block.1), u(q.per_row)]);
            gpu.dispatch(
                e,
                ctx::K::LinBwdPartialF8,
                &[w, q.scales, delta, x, gpart, bq],
                &params,
                grid,
            );
        }
    }
    let flags = u32::from(glu.is_some()) | u32::from(at.acc) << 1;
    let mut params = vec![
        u(grp.inn),
        u(grp.tiles()),
        flags,
        u(grp.segs.len()),
        u(grp.bins_at),
        u(at.g / 4),
        u(at.gu / 4),
    ];
    params.extend(grp.segs.iter().flatten());
    // Without glu the gate|up array is unread; bind x.
    gpu.dispatch(
        e,
        ctx::K::LinBwdReduce,
        &[gpart, bq, g, out, glu.unwrap_or(x)],
        &params,
        (u((grp.inn / 4 + grp.bins).div_ceil(256)), 1),
    );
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

/// Milliseconds on a monotonic-enough clock (the browser has no `Instant`).
fn now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        js_sys::Date::now()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::OnceLock;
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_secs_f64()
            * 1e3
    }
}

pub struct WgpuEngine {
    gpu: Gpu,
    cfg: LiveConfig,
    specs: Vec<TensorBins>,
    w: Weights,
    /// Until every tensor is in: see [`Self::feed`].
    loader: Option<Loader>,
    s: State,
    /// Per layer, [`GROUPS`] in order.
    groups: Vec<LinGroup>,
    /// `[positions, head_dim]`: each row holds cos then sin of that position's angles.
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

impl WgpuEngine {
    /// An engine for `cfg` on `gpu`, its weights still to load ([`Self::feed`]
    /// or [`Self::put`], then [`Self::finish_load`]). `bins_for(name, rows,
    /// cols, sparse_rows) -> (rb, cb)` sizes each tensor's bin grid; dense
    /// column bins are rounded to whole groups of four columns.
    pub fn new(
        gpu: Gpu,
        cfg: LiveConfig,
        mut bins_for: impl FnMut(&str, usize, usize, bool) -> (usize, usize),
    ) -> anyhow::Result<Self> {
        Self::with_positions(gpu, cfg, &mut bins_for, INITIAL_POSITIONS)
    }

    pub(crate) fn with_positions(
        gpu: Gpu,
        cfg: LiveConfig,
        bins_for: &mut BinsFor<'_>,
        positions: usize,
    ) -> anyhow::Result<Self> {
        let (h, d) = (cfg.hidden, cfg.head_dim);
        ensure!(
            [h, cfg.intermediate, d].iter().all(|n| n % 4 == 0)
                && cfg.n_kv_heads > 0
                && cfg.n_heads.is_multiple_of(cfg.n_kv_heads),
            "the GPU engine needs hidden, intermediate and head sizes divisible by 4 \
             and whole query heads per KV head"
        );
        ensure!(!cfg.mlp_bias, "the GPU engine has no MLP biases (mlp_bias)");
        let embed_bytes = (cfg.vocab * h * 2) as u64;
        let limit = gpu.limits.max_storage_buffer_binding_size;
        ensure!(
            embed_bytes <= limit,
            "the embedding is {} MB, over this GPU's {} MB storage-buffer limit",
            embed_bytes >> 20,
            limit >> 20
        );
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
        let (w, loader) = Weights::alloc(&gpu, &cfg)?;
        let s = State::new(
            &gpu,
            &cfg,
            (gpart_len, bq_len),
            positions.min(cfg.max_positions),
        )?;
        let rope = gpu.upload(&rope_table(&cfg.inv_freqs(), cfg.max_positions))?;
        let out = gpu.zeros(at + embed_cb + 2 * unembed_cb)?;
        Ok(Self {
            gpu,
            specs,
            w,
            loader: Some(loader),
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

    /// The adapter the engine runs on, for logs.
    pub fn adapter(&self) -> &str {
        &self.gpu.adapter
    }

    fn loader(&mut self) -> anyhow::Result<&mut Loader> {
        self.loader
            .as_mut()
            .context("the weights are already loaded")
    }

    /// The next bytes of safetensors file `file` (see [`Loader::feed`]).
    pub fn feed(&mut self, file: usize, bytes: &[u8]) -> anyhow::Result<()> {
        let loader = self
            .loader
            .as_mut()
            .context("the weights are already loaded")?;
        loader.feed(&self.gpu, file, bytes)
    }

    /// One whole tensor, as `dtype` bytes.
    pub fn put(&mut self, name: &str, dtype: Dtype, bytes: &[u8]) -> anyhow::Result<()> {
        let gpu = &self.gpu;
        let loader = self
            .loader
            .as_mut()
            .context("the weights are already loaded")?;
        loader.put(gpu, name, dtype, bytes)
    }

    /// Check every tensor arrived; the engine can step from here on.
    pub fn finish_load(&mut self) -> anyhow::Result<()> {
        self.loader()?.finish()?;
        self.loader = None;
        Ok(())
    }

    /// Forget the context.
    pub fn reset(&mut self) {
        self.pos = 0;
    }

    fn ready(&self) -> anyhow::Result<()> {
        if self.loader.is_some() {
            bail!("the weights are still loading");
        }
        Ok(())
    }

    /// Token ids index weight rows on the GPU, unchecked there.
    fn check_ids(&self, ids: &[u32]) -> anyhow::Result<()> {
        match ids.iter().find(|&&t| t as usize >= self.cfg.vocab) {
            Some(t) => bail!(
                "token {t} is outside the {}-token vocabulary",
                self.cfg.vocab
            ),
            None => Ok(()),
        }
    }

    fn reserve(&mut self, extra: usize) -> anyhow::Result<()> {
        let (need, limit) = (self.pos.saturating_add(extra), self.cfg.max_positions);
        if need > limit {
            bail!("live: {need} tokens exceed the {limit}-position limit");
        }
        self.s.reserve(&self.gpu, &self.cfg, need, self.pos)
    }

    /// Append `ids` to the context without computing bins.
    pub async fn prefill(&mut self, ids: &[u32]) -> anyhow::Result<()> {
        self.ready()?;
        self.check_ids(ids)?;
        self.reserve(ids.len())?;
        for (i, &id) in ids.iter().enumerate() {
            let mut e = ctx::Enc::default();
            self.encode_forward(&mut e, id, self.pos + i, false);
            self.gpu.run(e, None).await?;
        }
        self.pos += ids.len();
        Ok(())
    }

    /// Feed `token`, pick the next one, and return the step's bins.
    pub async fn step(&mut self, token: u32, choice: Choice<'_>) -> anyhow::Result<StepOut> {
        self.ready()?;
        let t0 = now_ms();
        if let Choice::Forced(next) = choice {
            self.check_ids(&[next])?;
        }
        self.check_ids(&[token])?;
        self.reserve(1)?;
        let pos = self.pos;
        let mut e = ctx::Enc::default();
        self.encode_forward(&mut e, token, pos, true);
        let logits = self
            .gpu
            .run(e, Some((&self.s.logits, self.cfg.vocab)))
            .await?;
        let next = match choice {
            Choice::Forced(t) => t,
            Choice::Generate { temp, rng } => pick(&logits, temp, rng),
        };
        let runner_up = argmax_excluding(&logits, next);
        let margin = logits[next as usize] - logits[runner_up as usize];
        let t1 = now_ms();
        let mut e = ctx::Enc::default();
        self.encode_backward(&mut e, token, pos, next, runner_up);
        let flat = self.gpu.run(e, Some((&self.out, self.out.len()))).await?;
        self.pos += 1;
        let t2 = now_ms();
        let bins = assemble(&self.specs, &flat, token, next, runner_up);
        if self.profile {
            self.phase_ms = [t1 - t0, t2 - t1, now_ms() - t2];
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

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::io::Read;
    use std::path::Path;

    use anyhow::Context;

    use super::*;

    impl WgpuEngine {
        /// Load an HF checkpoint directory onto the default GPU.
        pub fn load_dir(
            dir: &Path,
            mut bins_for: impl FnMut(&str, usize, usize, bool) -> (usize, usize),
        ) -> anyhow::Result<Self> {
            let cfg = LiveConfig::from_dir(dir)?;
            let gpu = pollster::block_on(Gpu::new())?;
            let mut engine = Self::with_positions(gpu, cfg, &mut bins_for, INITIAL_POSITIONS)?;
            let index = dir.join("model.safetensors.index.json");
            let files = if index.exists() {
                crate::shapes::shard_names(&std::fs::read(&index)?)?
            } else {
                vec!["model.safetensors".to_string()]
            };
            let mut chunk = vec![0u8; 8 << 20];
            for (i, name) in files.iter().enumerate() {
                let path = dir.join(name);
                let mut f = std::fs::File::open(&path)
                    .with_context(|| format!("opening {}", path.display()))?;
                loop {
                    let n = f.read(&mut chunk)?;
                    if n == 0 {
                        break;
                    }
                    engine.feed(i, &chunk[..n])?;
                }
            }
            engine
                .finish_load()
                .with_context(|| format!("loading {}", dir.display()))?;
            engine.gpu.wait()?;
            Ok(engine)
        }

        /// A GPU for tests and callers that build engines by hand.
        pub fn default_gpu() -> anyhow::Result<Gpu> {
            pollster::block_on(Gpu::new())
        }

        /// [`Self::new`] with the KV cache sized for `positions` at first.
        pub fn with_room(
            gpu: Gpu,
            cfg: LiveConfig,
            mut bins_for: impl FnMut(&str, usize, usize, bool) -> (usize, usize),
            positions: usize,
        ) -> anyhow::Result<Self> {
            Self::with_positions(gpu, cfg, &mut bins_for, positions)
        }

        /// [`Self::step`], blocking.
        pub fn step_sync(&mut self, token: u32, choice: Choice<'_>) -> anyhow::Result<StepOut> {
            pollster::block_on(self.step(token, choice))
        }

        /// [`Self::prefill`], blocking.
        pub fn prefill_sync(&mut self, ids: &[u32]) -> anyhow::Result<()> {
            pollster::block_on(self.prefill(ids))
        }
    }
}

/// cos then sin of every position's rotate-half RoPE angles for `inv_freq`
/// ([`LiveConfig::inv_freqs`]), computed in f64 as the candle model does.
fn rope_table(inv_freq: &[f64], positions: usize) -> Vec<f32> {
    let mut t = Vec::with_capacity(positions * 2 * inv_freq.len());
    for pos in 0..positions {
        t.extend(inv_freq.iter().map(|f| (pos as f64 * f).cos() as f32));
        t.extend(inv_freq.iter().map(|f| (pos as f64 * f).sin() as f32));
    }
    t
}
