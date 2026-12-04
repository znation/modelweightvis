//! One instrumented decode step: forward, choose the next token, one backward
//! pass on `target = logit(chosen) − logit(runner-up)`, then bin every
//! tensor's importance into a single flat vector.

use candle_core::{Result, Tensor};

use super::bins::{pool_rows, scatter_sparse, Binner, Kind, TensorBins};
use super::config::LiveConfig;
use super::model::{tap_shapes, DenseModel, Forward, KvCache, TAPS_PER_LAYER};

/// How the next token is picked.
pub enum Choice<'a> {
    /// Reading text: the next token is given.
    Forced(u32),
    /// Generating: greedy at `temp <= 0`, else sampled from `softmax(logits / temp)`.
    Generate { temp: f32, rng: &'a mut Rng },
}

pub struct StepOut {
    pub next: u32,
    /// The highest-scoring other token, and `logit(next) − logit(runner_up)`
    /// (negative when the model preferred the runner-up).
    pub runner_up: u32,
    pub margin: f32,
    /// Concatenated bins of every tensor, in [`Stepper::specs`] order.
    pub bins: Vec<f32>,
}

pub struct Stepper {
    pub model: DenseModel,
    /// Dense taps first (forward order), then the embedding, then the unembedding.
    pub specs: Vec<TensorBins>,
    binner: Binner,
    /// When set, each step syncs the device between phases and records
    /// milliseconds for (forward, backward, binning) in [`Self::phase_ms`].
    pub profile: bool,
    pub phase_ms: [f64; 3],
}

impl Stepper {
    /// `bins_for(name, rows, cols, sparse_rows) -> (rb, cb)` sizes each grid.
    pub fn new(
        model: DenseModel,
        bins_for: impl FnMut(&str, usize, usize, bool) -> (usize, usize),
    ) -> Self {
        let specs = build_specs(&model.cfg, bins_for);
        debug_assert!(model.taps.iter().zip(&specs).all(|(t, s)| t.name == s.name));
        Self {
            model,
            specs,
            binner: Binner::default(),
            profile: false,
            phase_ms: [0.0; 3],
        }
    }

    /// Feed `token` (at `cache.pos`), pick the next token, and return the bins.
    pub fn step(&mut self, token: u32, cache: &mut KvCache, choice: Choice) -> Result<StepOut> {
        let clock = std::time::Instant::now();
        let Forward {
            logits: logits_t,
            inputs,
            final_hidden,
        } = self.model.forward(&[token], cache)?;
        let logits = logits_t.to_vec1::<f32>()?;
        let t_fwd = clock.elapsed().as_secs_f64();
        let next = match choice {
            Choice::Forced(t) => t,
            Choice::Generate { temp, rng } => pick(&logits, temp, rng),
        };
        let runner_up = argmax_excluding(&logits, next);
        let target = target(&self.model, &final_hidden, next, runner_up)?;
        let grads = target.backward()?;
        let m = &self.model;
        let grad_of = |v: &candle_core::Var| match grads.get(v.as_tensor()) {
            Some(g) => Ok(g.clone()),
            None => v.as_tensor().zeros_like(),
        };
        let deltas = m
            .taps
            .iter()
            .map(|t| grad_of(&t.eps))
            .collect::<Result<Vec<_>>>()?;
        let d_embed = grad_of(&m.embed_eps)?;
        let xu = final_hidden.detach().squeeze(0)?;
        // Free the autograd graph before binning: candle's Metal allocator
        // scans its pool on every allocation, so fewer live buffers is faster.
        drop((grads, target, final_hidden));
        if self.profile {
            m.device().synchronize()?;
        }
        let t_bwd = clock.elapsed().as_secs_f64();

        self.binner.new_step();
        let mut parts = Vec::with_capacity(self.specs.len());
        for spec in &self.specs {
            if let Kind::Dense(i) = spec.kind {
                let w = &m.taps[i].weight;
                parts.push(
                    self.binner
                        .dense(w, &inputs[i], &deltas[i], spec.rb, spec.cb)?,
                );
            }
        }
        let (embed_cb, unembed_cb) = sparse_cbs(&self.specs);
        parts.push(pool_rows(&m.embed, &[token], &d_embed, embed_cb)?.flatten_all()?);
        parts.push(pool_rows(m.unembed(), &[next, runner_up], &xu, unembed_cb)?.flatten_all()?);
        // One device → host copy for the whole step.
        let flat = Tensor::cat(&parts, 0)?.to_vec1::<f32>()?;
        if self.profile {
            let t_all = clock.elapsed().as_secs_f64();
            self.phase_ms = [t_fwd * 1e3, (t_bwd - t_fwd) * 1e3, (t_all - t_bwd) * 1e3];
        }

        let bins = assemble(&self.specs, &flat, token, next, runner_up);
        Ok(StepOut {
            next,
            runner_up,
            margin: logits[next as usize] - logits[runner_up as usize],
            bins,
        })
    }
}

/// Every binned tensor: the dense taps in forward order, then the embedding,
/// then the unembedding. `bins_for(name, rows, cols, sparse_rows) -> (rb, cb)`.
pub fn build_specs(
    cfg: &LiveConfig,
    mut bins_for: impl FnMut(&str, usize, usize, bool) -> (usize, usize),
) -> Vec<TensorBins> {
    let mut specs = Vec::new();
    let mut push = |name: String, kind, rows, cols, sparse| {
        let (rb, cb) = bins_for(&name, rows, cols, sparse);
        specs.push(TensorBins {
            name,
            kind,
            rows,
            cols,
            rb,
            cb,
        });
    };
    for l in 0..cfg.n_layers {
        for (j, (name, out, inn, _)) in tap_shapes(cfg).into_iter().enumerate() {
            let i = l * TAPS_PER_LAYER + j;
            push(
                format!("model.layers.{l}.{name}.weight"),
                Kind::Dense(i),
                out,
                inn,
                false,
            );
        }
    }
    let (vocab, hidden) = (cfg.vocab, cfg.hidden);
    push(
        "model.embed_tokens.weight".into(),
        Kind::Embed,
        vocab,
        hidden,
        true,
    );
    push("lm_head.weight".into(), Kind::Unembed, vocab, hidden, true);
    specs
}

/// Column bins of the embedding and the unembedding.
pub fn sparse_cbs(specs: &[TensorBins]) -> (usize, usize) {
    let cb = |k| specs.iter().find(|s| s.kind == k).map_or(1, |s| s.cb);
    (cb(Kind::Embed), cb(Kind::Unembed))
}

/// Expand one step's device output into display bins. `flat` holds every
/// dense tensor's bins in spec order, then the embedding row `token` pooled
/// into column bins, then the unembedding rows `next` and `runner_up`; the
/// sparse rows are scattered into their row bins here.
pub fn assemble(
    specs: &[TensorBins],
    flat: &[f32],
    token: u32,
    next: u32,
    runner_up: u32,
) -> Vec<f32> {
    let (embed_cb, unembed_cb) = sparse_cbs(specs);
    let mut bins = Vec::with_capacity(specs.iter().map(TensorBins::len).sum());
    let mut src = 0;
    let sparse_src = flat.len() - embed_cb - 2 * unembed_cb;
    for spec in specs {
        match spec.kind {
            Kind::Dense(_) => {
                bins.extend_from_slice(&flat[src..src + spec.len()]);
                src += spec.len();
            }
            Kind::Embed | Kind::Unembed => {
                let (rows, coefs, off): (&[u32], &[f32], usize) = if spec.kind == Kind::Embed {
                    (&[token], &[1.0], sparse_src)
                } else {
                    (&[next, runner_up], &[1.0, -1.0], sparse_src + embed_cb)
                };
                let start = bins.len();
                bins.resize(start + spec.len(), 0.0);
                let pooled = &flat[off..off + rows.len() * spec.cb];
                scatter_sparse(
                    &mut bins[start..],
                    pooled,
                    rows,
                    coefs,
                    spec.rows,
                    spec.rb,
                    spec.cb,
                );
            }
        }
    }
    bins
}

/// `logit(next) − logit(runner_up)` as `xu · (U[next] − U[runner_up])`, so
/// the backward reads two unembedding rows instead of all of them.
pub fn target(model: &DenseModel, xu: &Tensor, next: u32, runner_up: u32) -> Result<Tensor> {
    let rows = Tensor::from_slice(&[next, runner_up], 2, xu.device())?;
    let u = model.unembed().index_select(&rows, 0)?; // [2, hidden]
    let diff = (u.narrow(0, 0, 1)? - u.narrow(0, 1, 1)?)?;
    (xu * diff)?.sum_all()
}

/// Index of the largest logit other than `skip`.
pub fn argmax_excluding(logits: &[f32], skip: u32) -> u32 {
    let mut best = (f32::NEG_INFINITY, if skip == 0 { 1 } else { 0 });
    for (i, &v) in logits.iter().enumerate() {
        if i as u32 != skip && v > best.0 {
            best = (v, i as u32);
        }
    }
    best.1
}

pub fn pick(logits: &[f32], temp: f32, rng: &mut Rng) -> u32 {
    if temp <= 0.0 {
        return argmax_excluding(logits, u32::MAX);
    }
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = logits
        .iter()
        .map(|&l| (((l - max) / temp) as f64).exp())
        .collect();
    let mut r = rng.next_f64() * weights.iter().sum::<f64>();
    for (i, w) in weights.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return i as u32;
        }
    }
    (weights.len() - 1) as u32
}

/// xorshift64* — sampling needs a few random draws per token, not a crate.
pub struct Rng(u64);

impl Rng {
    pub fn seeded(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn from_time() -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64);
        Self::seeded(nanos.unwrap_or(0x9E37_79B9_7F4A_7C15))
    }

    pub fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_skips_the_chosen_token() {
        let l = [0.5, 3.0, 2.0, -1.0];
        assert_eq!(argmax_excluding(&l, 1), 2);
        assert_eq!(argmax_excluding(&l, 2), 1);
        assert_eq!(argmax_excluding(&l, u32::MAX), 1);
        assert_eq!(argmax_excluding(&[f32::NEG_INFINITY; 2], 0), 1);
    }

    #[test]
    fn sampling_is_greedy_at_zero_temperature_and_follows_the_distribution() {
        let mut rng = Rng::seeded(7);
        assert_eq!(pick(&[0.0, 5.0, 1.0], 0.0, &mut rng), 1);
        let logits = [0.0f32, (3.0f32).ln()]; // p = [0.25, 0.75] at temp 1
        let ones = (0..4000)
            .filter(|_| pick(&logits, 1.0, &mut rng) == 1)
            .count();
        assert!((2800..3200).contains(&ones), "{ones}");
    }
}
