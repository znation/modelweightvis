//! One instrumented decode step on candle: forward, choose the next token, one
//! backward pass on `target = logit(chosen) − logit(runner-up)`, then bin every
//! tensor's importance into a single flat vector.

use candle_core::{Result, Tensor};

pub use live_engine::step::*;

use super::bins::{pool_rows, Binner, Kind, TensorBins};
use super::model::{DenseModel, Forward, KvCache};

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
            routes: Vec::new(),
        })
    }
}

/// `logit(next) − logit(runner_up)` as `xu · (U[next] − U[runner_up])`, so
/// the backward reads two unembedding rows instead of all of them.
pub fn target(model: &DenseModel, xu: &Tensor, next: u32, runner_up: u32) -> Result<Tensor> {
    let rows = Tensor::from_slice(&[next, runner_up], 2, xu.device())?;
    let u = model.unembed().index_select(&rows, 0)?; // [2, hidden]
    let diff = (u.narrow(0, 0, 1)? - u.narrow(0, 1, 1)?)?;
    (xu * diff)?.sum_all()
}
