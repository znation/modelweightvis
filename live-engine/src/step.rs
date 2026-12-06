//! What one live step produces, and the pieces of a step every engine shares:
//! the bin layout of every tensor ([`build_specs`]), expanding the engine's
//! output into display bins ([`assemble`]), and choosing the next token.

use crate::bins::{scatter_sparse, Kind, TensorBins};
use crate::config::LiveConfig;
use crate::shapes::{tap_shapes, TAPS_PER_LAYER};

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
    /// Concatenated bins of every tensor, in [`build_specs`] order.
    pub bins: Vec<f32>,
    /// A mixture-of-experts model's routing: per layer, each routed expert
    /// and its router weight. Empty for dense models.
    pub routes: Vec<Vec<(u32, f32)>>,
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
            // Dense decoders have no experts or gathered tables.
            Kind::Dense(_) | Kind::Expert { .. } | Kind::Gathered(_) => {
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
        // The browser has no system clock through std; ask JavaScript.
        #[cfg(target_arch = "wasm32")]
        let nanos = Ok::<u64, ()>((js_sys::Date::now() * 1e6) as u64);
        #[cfg(not(target_arch = "wasm32"))]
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
