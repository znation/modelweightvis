//! The live engine for Qwen4 (`qwen4_moe`): hyper-connections, Gated DeltaNet
//! and sparse-attention (QSA) layers, 256 routed experts plus a shared one per
//! layer, and an n-gram embedding read from a 20-billion-row table. The math
//! is in docs/qwen4-decode-spec.md; the importance is the dense engine's,
//! `W ⊙ ∂(logit(chosen) − logit(runner-up))/∂W` for one token, with every
//! earlier token's state (caches, recurrences, convolution histories, the
//! n-gram context) and the discrete choices (the router's and the indexer's
//! top-k) held constant. The indexer gets no gradient, so it is never binned.
//!
//! Native only: the weights are memory-mapped, the experts and dense layers
//! uploaded to the GPU, and the token embedding and n-gram table read row by
//! row on the host.

mod backward;
pub mod ckpt;
pub mod config;
mod forward;
pub mod ngram;
mod state;
pub mod weights;

#[cfg(test)]
mod tests;

use std::path::Path;

use anyhow::{bail, ensure};

use crate::bins::{largest_divisor_at_most, scatter_sparse, Kind, TensorBins};
use crate::gpu::ctx::{Buf, Enc, Gpu};
use crate::gpu::LinGroup;
use crate::step::{argmax_excluding, pick, Choice, StepOut};
use ckpt::{Checkpoint, TensorRef};
use config::Qwen4Config;
use ngram::Ngram;
use state::State;
use weights::{ExpertForm, Weights};

/// Positions the caches hold at first; they grow as needed.
const INITIAL_POSITIONS: usize = 512;

/// The backward groups of one layer, with their bins' place in the output.
struct LayerPlan {
    attn_up: LinGroup,
    attn_down: LinGroup,
    mix_in: LinGroup,
    mix_out: LinGroup,
    mlp_up: LinGroup,
    mlp_down: LinGroup,
    front: LinGroup,
    sh_down: LinGroup,
    ple: Option<LinGroup>,
    /// Per routed slot: the expert's gate|up and down groups.
    slots: Vec<(LinGroup, LinGroup)>,
}

/// Where everything of one step's output lives.
struct Plan {
    layers: Vec<LayerPlan>,
    final_up: LinGroup,
    final_down: LinGroup,
    /// Specs `[expert_specs, expert_specs + n_layers · E · parts)` are the
    /// experts, layer-major, expert-major, part-minor.
    expert_specs: usize,
    expert_parts: usize,
    /// First n-gram shard spec, the embedding's and the unembedding's.
    ngram_specs: usize,
    embed_spec: usize,
    unembed_spec: usize,
    /// In the output: the unembedding's pooled rows, the embedding's gradient
    /// and the n-gram rows' gradient.
    unembed_at: usize,
    ge_at: usize,
    geng_at: usize,
    out_len: usize,
}

pub struct Qwen4Engine {
    pub(crate) gpu: Gpu,
    cfg: Qwen4Config,
    ck: Checkpoint,
    form: ExpertForm,
    specs: Vec<TensorBins>,
    plan: Plan,
    w: Weights,
    s: State,
    ngram: Option<Ngram>,
    embed: TensorRef,
    /// `[positions, rot]`: cos then sin of each position's angles.
    rope: Buf,
    out: Buf,
    /// Tokens in the context; the last two ids (the n-gram context).
    pos: usize,
    ctx: (u32, u32),
    /// Which of each DeltaNet layer's two state arrays is current.
    parity: usize,
    /// The n-gram rows of the token being stepped.
    rows: Vec<usize>,
    /// The last step's logits.
    pub logits: Vec<f32>,
    pub profile: bool,
    pub phase_ms: [f64; 3],
}

/// Stage of the stream arrays: `xs[0]` is the embedding, and each layer
/// adds one stage per block (and one for the n-gram embedding).
#[derive(Clone, Copy)]
struct Stages {
    ple: Option<usize>,
    attn: usize,
    mlp: usize,
}

impl Qwen4Engine {
    /// Load a checkpoint directory onto the default GPU. `bins_for(name, rows,
    /// cols, sparse_rows) -> (rb, cb)` sizes each tensor's bins;
    /// `progress(sent, total)` reports the upload in bytes.
    /// About the GPU memory the weights in `dir` take (read from the
    /// checkpoint's headers; the host-side tables and unused parts excluded).
    pub fn gpu_bytes(dir: &Path) -> anyhow::Result<u64> {
        Ok(weights::total_bytes(&Checkpoint::open(dir)?))
    }

    pub fn load_dir(
        dir: &Path,
        bins_for: impl FnMut(&str, usize, usize, bool) -> (usize, usize),
        progress: &mut dyn FnMut(u64, u64),
    ) -> anyhow::Result<Self> {
        let cfg = Qwen4Config::from_dir(dir)?;
        let ck = Checkpoint::open(dir)?;
        let gpu = pollster::block_on(Gpu::new())?;
        Self::new(gpu, cfg, ck, bins_for, progress, INITIAL_POSITIONS)
    }

    pub(crate) fn new(
        gpu: Gpu,
        cfg: Qwen4Config,
        ck: Checkpoint,
        mut bins_for: impl FnMut(&str, usize, usize, bool) -> (usize, usize),
        progress: &mut dyn FnMut(u64, u64),
        positions: usize,
    ) -> anyhow::Result<Self> {
        let form = ExpertForm::detect(&ck)?;
        let p = Qwen4Config::prefix();
        let embed = ck.get(&format!("{p}embed_tokens.weight"))?.clone();
        ensure!(
            embed.shape == [cfg.vocab, cfg.hidden],
            "embed_tokens has shape {:?}",
            embed.shape
        );
        let ngram = match cfg.ple_layer {
            Some(l) => Some(Ngram::load(
                &ck,
                &format!("{p}layers.{l}.ple.ple_embedding"),
                cfg.ngram_heads,
                cfg.ple_eos,
            )?),
            None => None,
        };
        if let Some(n) = &ngram {
            ensure!(
                n.dim == cfg.ngram_dim,
                "n-gram rows of {} values, expected {}",
                n.dim,
                cfg.ngram_dim
            );
        }
        let (specs, plan) = plan(&cfg, form, ngram.as_ref(), &mut bins_for);
        let partials = plan
            .layers
            .iter()
            .flat_map(|l| {
                let mut g = vec![
                    &l.attn_up,
                    &l.attn_down,
                    &l.mix_in,
                    &l.mix_out,
                    &l.mlp_up,
                    &l.mlp_down,
                    &l.front,
                    &l.sh_down,
                ];
                g.extend(l.ple.iter());
                g.extend(l.slots.iter().flat_map(|(a, b)| [a, b]));
                g
            })
            .chain([&plan.final_up, &plan.final_down])
            .map(LinGroup::scratch)
            .fold((0, 0), |a, b| (a.0.max(b.0), a.1.max(b.1)));
        let limit = gpu.limits.max_storage_buffer_binding_size;
        let biggest = cfg.experts as u64 * 2 * cfg.moe_inter as u64 * cfg.hidden as u64 * 2;
        ensure!(
            biggest <= limit && (cfg.vocab * cfg.hidden * 2) as u64 <= limit,
            "a layer's experts are {} MB, over this GPU's {} MB storage-buffer limit",
            biggest >> 20,
            limit >> 20
        );
        let w = Weights::load(&gpu, &cfg, &ck, form, progress)?;
        gpu.wait()?;
        let stages = 2 + 2 * cfg.n_layers + usize::from(cfg.ple_layer.is_some());
        let s = State::new(
            &gpu,
            &cfg,
            stages,
            partials,
            positions.min(cfg.max_positions),
        )?;
        let rope = gpu.upload(&rope_table(&cfg.inv_freqs(), cfg.max_positions))?;
        let out = gpu.zeros(plan.out_len)?;
        Ok(Self {
            gpu,
            specs,
            plan,
            w,
            s,
            ngram,
            embed,
            rope,
            out,
            pos: 0,
            ctx: (cfg.ple_eos, cfg.ple_eos),
            parity: 0,
            rows: Vec::new(),
            logits: Vec::new(),
            profile: false,
            phase_ms: [0.0; 3],
            form,
            ck,
            cfg,
        })
    }

    pub fn cfg(&self) -> &Qwen4Config {
        &self.cfg
    }

    pub fn specs(&self) -> &[TensorBins] {
        &self.specs
    }

    pub fn adapter(&self) -> &str {
        &self.gpu.adapter
    }

    pub fn expert_form(&self) -> ExpertForm {
        self.form
    }

    /// Forget the context: positions, caches and every recurrent state.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.ctx = (self.cfg.ple_eos, self.cfg.ple_eos);
        for l in &self.s.layers {
            if let state::MixActs::Dn(a) = &l.mix {
                self.gpu.clear(&a.conv);
                self.gpu.clear(&a.s[0]);
                self.gpu.clear(&a.s[1]);
            }
            if let Some(p) = &l.ple {
                self.gpu.clear(&p.hist);
            }
        }
    }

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

    /// Stream stages of each layer, in forward order.
    fn stages(&self) -> Vec<Stages> {
        let mut x = 0;
        (0..self.cfg.n_layers)
            .map(|l| {
                let ple = (self.cfg.ple_layer == Some(l)).then(|| {
                    x += 1;
                    x - 1
                });
                let st = Stages {
                    ple,
                    attn: x,
                    mlp: x + 1,
                };
                x += 2;
                st
            })
            .collect()
    }

    /// Upload the token's embedding (into every stream) and n-gram rows.
    fn upload_inputs(&mut self, token: u32) {
        let (d, hc) = (self.cfg.hidden, self.cfg.hc);
        let mut e = vec![0f32; d];
        self.ck.row(&self.embed, token as usize, 1.0, &mut e);
        let streams: Vec<f32> = (0..hc).flat_map(|_| e.iter().copied()).collect();
        self.gpu
            .write(&self.s.xs[0], 0, bytemuck::cast_slice(&streams));
        if let Some(ng) = &self.ngram {
            self.rows = ng.rows_for(self.ctx.0, self.ctx.1, token);
            let mut eng = vec![0f32; d];
            for (j, &r) in self.rows.iter().enumerate() {
                ng.read(&self.ck, r, &mut eng[j * ng.dim..(j + 1) * ng.dim]);
            }
            let l = self.cfg.ple_layer.unwrap_or(0);
            if let Some(p) = &self.s.layers[l].ple {
                self.gpu.write(&p.eng, 0, bytemuck::cast_slice(&eng));
            }
        }
    }

    /// After a token's forward: the context moves on.
    fn advance(&mut self, token: u32) {
        self.pos += 1;
        self.ctx = (self.ctx.1, token);
        self.parity ^= 1;
    }

    /// Append `ids` to the context without computing bins.
    pub async fn prefill(&mut self, ids: &[u32]) -> anyhow::Result<()> {
        self.check_ids(ids)?;
        self.reserve(ids.len())?;
        for &id in ids {
            self.upload_inputs(id);
            let mut e = Enc::default();
            self.encode_forward(&mut e, self.pos, false);
            self.gpu.run(e, None).await?;
            self.advance(id);
        }
        Ok(())
    }

    /// Feed `token`, pick the next one, and return the step's bins.
    pub async fn step(&mut self, token: u32, choice: Choice<'_>) -> anyhow::Result<StepOut> {
        let t0 = now_ms();
        if let Choice::Forced(next) = choice {
            self.check_ids(&[next])?;
        }
        self.check_ids(&[token])?;
        self.reserve(1)?;
        self.upload_inputs(token);
        let pos = self.pos;
        let mut e = Enc::default();
        self.encode_forward(&mut e, pos, true);
        let lr = self.gpu.run(e, Some((&self.s.lr, self.s.lr.len()))).await?;
        let vocab = self.cfg.vocab;
        let logits = &lr[..vocab];
        let next = match choice {
            Choice::Forced(t) => t,
            Choice::Generate { temp, rng } => pick(logits, temp, rng),
        };
        let runner_up = argmax_excluding(logits, next);
        let margin = logits[next as usize] - logits[runner_up as usize];
        let routes = self.routes(&lr[vocab..]);
        let t1 = now_ms();
        let mut e = Enc::default();
        self.encode_backward(&mut e, pos, next, runner_up, &routes);
        let flat = self.gpu.run(e, Some((&self.out, self.out.len()))).await?;
        let t2 = now_ms();
        let bins = self.assemble(&flat, token, next, runner_up, &routes);
        self.logits = lr[..vocab].to_vec();
        self.advance(token);
        if self.profile {
            self.phase_ms = [t1 - t0, t2 - t1, now_ms() - t2];
        }
        let routes = (0..self.cfg.n_layers)
            .map(|l| {
                let w = &lr[vocab + 32 * l..];
                routes[l]
                    .iter()
                    .enumerate()
                    .map(|(k, &e)| (e, w[16 + k]))
                    .collect()
            })
            .collect();
        Ok(StepOut {
            next,
            runner_up,
            margin,
            bins,
            routes,
        })
    }

    /// Each layer's routed experts, from the forward's readback.
    fn routes(&self, words: &[f32]) -> Vec<Vec<u32>> {
        (0..self.cfg.n_layers)
            .map(|l| {
                (0..self.cfg.top_k)
                    .map(|k| words[32 * l + k].to_bits())
                    .collect()
            })
            .collect()
    }

    /// The display bins of every spec from the step's output.
    fn assemble(
        &self,
        flat: &[f32],
        token: u32,
        next: u32,
        runner_up: u32,
        routes: &[Vec<u32>],
    ) -> Vec<f32> {
        let p = &self.plan;
        let total: usize = self.specs.iter().map(TensorBins::len).sum();
        let mut bins = vec![0f32; total];
        let mut starts = Vec::with_capacity(self.specs.len());
        let mut at = 0;
        for s in &self.specs {
            starts.push(at);
            at += s.len();
        }
        // Dense specs come first, in the output's order.
        let dense = starts[p.expert_specs];
        bins[..dense].copy_from_slice(&flat[..dense]);
        for (l, route) in routes.iter().enumerate() {
            for (k, &e) in route.iter().enumerate() {
                let (gu, down) = &p.layers[l].slots[k];
                let first = p.expert_specs + (l * self.cfg.experts + e as usize) * p.expert_parts;
                let mut src = gu.bins_at;
                let mut copy = |spec: usize, src: &mut usize| {
                    let n = self.specs[spec].len();
                    bins[starts[spec]..starts[spec] + n].copy_from_slice(&flat[*src..*src + n]);
                    *src += n;
                };
                for part in 0..p.expert_parts - 1 {
                    copy(first + part, &mut src);
                }
                let mut src = down.bins_at;
                copy(first + p.expert_parts - 1, &mut src);
            }
        }
        // Sparse rows: the n-gram rows and the embedding row, from the host's
        // copy of their values and the gradient; the unembedding's pooled rows.
        let d = self.cfg.hidden;
        if let Some(ng) = &self.ngram {
            let geng = &flat[p.geng_at..p.geng_at + d];
            let mut row = vec![0f32; ng.dim];
            for (j, &r) in self.rows.iter().enumerate() {
                ng.read(&self.ck, r, &mut row);
                let spec = p.ngram_specs + r / ng.rows;
                let sp = &self.specs[spec];
                let pooled = pool(&row, &geng[j * ng.dim..(j + 1) * ng.dim], sp.cb);
                scatter_sparse(
                    &mut bins[starts[spec]..starts[spec] + sp.len()],
                    &pooled,
                    &[(r % ng.rows) as u32],
                    &[1.0],
                    sp.rows,
                    sp.rb,
                    sp.cb,
                );
            }
        }
        let mut row = vec![0f32; d];
        self.ck.row(&self.embed, token as usize, 1.0, &mut row);
        let sp = &self.specs[p.embed_spec];
        let pooled = pool(&row, &flat[p.ge_at..p.ge_at + d], sp.cb);
        let s0 = starts[p.embed_spec];
        scatter_sparse(
            &mut bins[s0..s0 + sp.len()],
            &pooled,
            &[token],
            &[1.0],
            sp.rows,
            sp.rb,
            sp.cb,
        );
        let sp = &self.specs[p.unembed_spec];
        let s0 = starts[p.unembed_spec];
        let pooled = &flat[p.unembed_at..p.unembed_at + 2 * sp.cb];
        scatter_sparse(
            &mut bins[s0..s0 + sp.len()],
            pooled,
            &[next, runner_up],
            &[1.0, -1.0],
            sp.rows,
            sp.rb,
            sp.cb,
        );
        bins
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Qwen4Engine {
    /// [`Self::step`], blocking.
    pub fn step_sync(&mut self, token: u32, choice: Choice<'_>) -> anyhow::Result<StepOut> {
        pollster::block_on(self.step(token, choice))
    }

    /// [`Self::prefill`], blocking.
    pub fn prefill_sync(&mut self, ids: &[u32]) -> anyhow::Result<()> {
        pollster::block_on(self.prefill(ids))
    }
}

/// `out[c] = Σ_{j in column bin c} a[j] b[j]`.
fn pool(a: &[f32], b: &[f32], cb: usize) -> Vec<f32> {
    let w = a.len() / cb.max(1);
    (0..cb)
        .map(|c| (c * w..(c + 1) * w).map(|j| a[j] * b[j]).sum())
        .collect()
}

fn now_ms() -> f64 {
    use std::sync::OnceLock;
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs_f64()
        * 1e3
}

/// cos then sin of every position's angles for `inv_freq`, in f64 like the
/// dense engine's table.
fn rope_table(inv_freq: &[f64], positions: usize) -> Vec<f32> {
    let mut t = Vec::with_capacity(positions * 2 * inv_freq.len());
    for pos in 0..positions {
        t.extend(inv_freq.iter().map(|f| (pos as f64 * f).cos() as f32));
        t.extend(inv_freq.iter().map(|f| (pos as f64 * f).sin() as f32));
    }
    t
}

/// The spec names of a layer's experts: per part, a function of the expert.
pub fn expert_names(form: ExpertForm, layer: usize) -> Vec<Box<dyn Fn(usize) -> String>> {
    let m = format!("{}layers.{layer}.mlp.experts", Qwen4Config::prefix());
    match form {
        ExpertForm::Fused => {
            let (a, b) = (m.clone(), m);
            vec![
                Box::new(move |e| format!("{a}.gate_up_proj.{e}")),
                Box::new(move |e| format!("{b}.down_proj.{e}")),
            ]
        }
        ExpertForm::Split => {
            let (a, b, c) = (m.clone(), m.clone(), m);
            vec![
                Box::new(move |e| format!("{a}.{e}.gate_proj.weight")),
                Box::new(move |e| format!("{b}.{e}.up_proj.weight")),
                Box::new(move |e| format!("{c}.{e}.down_proj.weight")),
            ]
        }
    }
}

/// `bins_for(name, rows, cols, sparse_rows) -> (rb, cb)`.
type BinsFor<'a> = dyn FnMut(&str, usize, usize, bool) -> (usize, usize) + 'a;
/// Makes a [`LinGroup`] of the named `(name, rows)` members, `inn` columns,
/// appending their specs and advancing the bin cursor.
type GroupOf<'a> = dyn FnMut(&mut Vec<TensorBins>, &mut usize, &[(String, usize)], usize) -> LinGroup + 'a;

/// Every binned tensor and the output layout: dense matrices in backward-group
/// order, then the experts, the n-gram shards, the embedding and the unembedding.
fn plan(
    cfg: &Qwen4Config,
    form: ExpertForm,
    ngram: Option<&Ngram>,
    bins_for: &mut BinsFor<'_>,
) -> (Vec<TensorBins>, Plan) {
    let p = Qwen4Config::prefix();
    let (d, s, rank, hc) = (cfg.hidden, cfg.streams(), cfg.hc_rank, cfg.hc);
    let mut specs: Vec<TensorBins> = Vec::new();
    let mut at = 0;
    let mut dense_bins = |name: &str, rows: usize, cols: usize| {
        let (rb, cb) = bins_for(name, rows, cols, false);
        // The backward pools whole groups of four columns into a bin.
        (
            largest_divisor_at_most(rows, rb.max(1)),
            largest_divisor_at_most(cols / 4, cb.max(1)),
        )
    };
    // A group of members (name, rows) reading `cols` inputs.
    let mut group =
        |specs: &mut Vec<TensorBins>, at: &mut usize, members: &[(String, usize)], cols: usize| {
            let mut m = Vec::new();
            for (name, rows) in members {
                let (rb, cb) = dense_bins(name, *rows, cols);
                let n = specs.len();
                specs.push(TensorBins {
                    name: name.clone(),
                    kind: Kind::Dense(n),
                    rows: *rows,
                    cols,
                    rb,
                    cb,
                });
                m.push((*rows, rb, cb));
            }
            let g = LinGroup::of(cols, &m, *at);
            *at += g.bins;
            g
        };
    let hc_groups = |specs: &mut Vec<TensorBins>,
                     at: &mut usize,
                     base: &str,
                     inject: bool,
                     group: &mut GroupOf<'_>| {
        let up = group(
            specs,
            at,
            &[(format!("{base}.input_mix_weight_up.weight"), s)],
            rank,
        );
        let mut down = vec![(format!("{base}.input_mix_weight_down.weight"), rank)];
        if inject {
            down.push((format!("{base}.block_inject_weight.weight"), hc));
        }
        (up, group(specs, at, &down, s))
    };
    let mut layers = Vec::new();
    for l in 0..cfg.n_layers {
        let lp = format!("{p}layers.{l}");
        let (attn_up, attn_down) = hc_groups(
            &mut specs,
            &mut at,
            &format!("{lp}.attn_hyper_connection"),
            true,
            &mut group,
        );
        let (mix_in, mix_out) = if cfg.qsa[l] {
            let a = format!("{lp}.self_attn");
            let kvd = cfg.n_kv_heads * cfg.head_dim;
            let qkv = [
                (format!("{a}.q_proj.weight"), 2 * cfg.n_heads * cfg.head_dim),
                (format!("{a}.k_proj.weight"), kvd),
                (format!("{a}.v_proj.weight"), kvd),
            ];
            let i = group(&mut specs, &mut at, &qkv, d);
            let o = group(
                &mut specs,
                &mut at,
                &[(format!("{a}.o_proj.weight"), d)],
                cfg.n_heads * cfg.head_dim,
            );
            (i, o)
        } else {
            let a = format!("{lp}.linear_attn");
            let inproj = [
                (format!("{a}.in_proj_qkv.weight"), cfg.lin_qkv()),
                (format!("{a}.in_proj_z.weight"), cfg.lin_v()),
                (format!("{a}.in_proj_b.weight"), cfg.lin_v_heads),
                (format!("{a}.in_proj_a.weight"), cfg.lin_v_heads),
            ];
            let i = group(&mut specs, &mut at, &inproj, d);
            let o = group(
                &mut specs,
                &mut at,
                &[(format!("{a}.out_proj.weight"), d)],
                cfg.lin_v(),
            );
            (i, o)
        };
        let (mlp_up, mlp_down) = hc_groups(
            &mut specs,
            &mut at,
            &format!("{lp}.mlp_hyper_connection"),
            true,
            &mut group,
        );
        let m = format!("{lp}.mlp");
        let front = [
            (format!("{m}.gate.weight"), cfg.experts),
            (
                format!("{m}.shared_expert.gate_proj.weight"),
                cfg.shared_inter,
            ),
            (
                format!("{m}.shared_expert.up_proj.weight"),
                cfg.shared_inter,
            ),
            (format!("{m}.shared_expert_gate.weight"), 1),
        ];
        let front = group(&mut specs, &mut at, &front, d);
        let sh_down = group(
            &mut specs,
            &mut at,
            &[(format!("{m}.shared_expert.down_proj.weight"), d)],
            cfg.shared_inter,
        );
        let ple = (cfg.ple_layer == Some(l)).then(|| {
            let b = format!("{lp}.ple");
            group(
                &mut specs,
                &mut at,
                &[
                    (format!("{b}.key_proj.weight"), s),
                    (format!("{b}.value_proj.weight"), d),
                ],
                d,
            )
        });
        layers.push(LayerPlan {
            attn_up,
            attn_down,
            mix_in,
            mix_out,
            mlp_up,
            mlp_down,
            front,
            sh_down,
            ple,
            slots: Vec::new(),
        });
    }
    let (final_up, final_down) = hc_groups(
        &mut specs,
        &mut at,
        &format!("{p}hyper_connection_mixer"),
        false,
        &mut group,
    );

    // Experts: every expert of a layer shares expert 0's grid, so a routed
    // slot's bins fit whichever expert it holds.
    let expert_specs = specs.len();
    let (i, e) = (cfg.moe_inter, cfg.experts);
    for (l, lp) in layers.iter_mut().enumerate() {
        let names = expert_names(form, l);
        let shapes: Vec<(usize, usize)> = match form {
            ExpertForm::Fused => vec![(2 * i, d), (d, i)],
            ExpertForm::Split => vec![(i, d), (i, d), (d, i)],
        };
        let grids: Vec<(usize, usize)> = names
            .iter()
            .zip(&shapes)
            .map(|(name, &(rows, cols))| dense_bins(&name(0), rows, cols))
            .collect();
        for x in 0..e {
            for ((name, &(rows, cols)), &(rb, cb)) in names.iter().zip(&shapes).zip(&grids) {
                specs.push(TensorBins {
                    name: name(x),
                    kind: Kind::Expert {
                        layer: l,
                        expert: x,
                    },
                    rows,
                    cols,
                    rb,
                    cb,
                });
            }
        }
        let gu_members: Vec<(usize, usize, usize)> = shapes[..shapes.len() - 1]
            .iter()
            .zip(&grids)
            .map(|(&(r, _), &(rb, cb))| (r, rb, cb))
            .collect();
        let (dr, dc) = shapes[shapes.len() - 1];
        let (drb, dcb) = grids[grids.len() - 1];
        for _ in 0..cfg.top_k {
            let gu = LinGroup::of(d, &gu_members, at);
            at += gu.bins;
            let down = LinGroup::of(dc, &[(dr, drb, dcb)], at);
            at += down.bins;
            lp.slots.push((gu, down));
        }
    }
    let expert_parts = match form {
        ExpertForm::Fused => 2,
        ExpertForm::Split => 3,
    };

    let ngram_specs = specs.len();
    if let Some(ng) = ngram {
        for (k, name) in ng.names.iter().enumerate() {
            let (rb, cb) = bins_for(name, ng.rows, ng.dim, true);
            specs.push(TensorBins {
                name: name.clone(),
                kind: Kind::Gathered(k),
                rows: ng.rows,
                cols: ng.dim,
                rb: rb.clamp(1, ng.rows),
                cb: largest_divisor_at_most(ng.dim, cb.max(1)),
            });
        }
    }
    let embed_spec = specs.len();
    let name = format!("{p}embed_tokens.weight");
    let (rb, cb) = bins_for(&name, cfg.vocab, d, true);
    specs.push(TensorBins {
        name,
        kind: Kind::Embed,
        rows: cfg.vocab,
        cols: d,
        rb: rb.clamp(1, cfg.vocab),
        cb: largest_divisor_at_most(d, cb.max(1)),
    });
    let unembed_spec = specs.len();
    let (rb, cb) = bins_for("lm_head.weight", cfg.vocab, d, true);
    let ucb = largest_divisor_at_most(d, cb.max(1));
    specs.push(TensorBins {
        name: "lm_head.weight".into(),
        kind: Kind::Unembed,
        rows: cfg.vocab,
        cols: d,
        rb: rb.clamp(1, cfg.vocab),
        cb: ucb,
    });
    // Gradients read back for the host's rows go at multiples of four.
    let unembed_at = at;
    let ge_at = (unembed_at + 2 * ucb).next_multiple_of(4);
    let geng_at = ge_at + d;
    let out_len = geng_at + d;
    (
        specs,
        Plan {
            layers,
            final_up,
            final_down,
            expert_specs,
            expert_parts,
            ngram_specs,
            embed_spec,
            unembed_spec,
            unembed_at,
            ge_at,
            geng_at,
            out_len,
        },
    )
}

/// The checkpoint's dense parameters the live view bins, for messages.
pub fn describe(cfg: &Qwen4Config) -> String {
    format!(
        "{} layers ({} sparse-attention), {} experts (top {}), hidden {}",
        cfg.n_layers,
        cfg.n_qsa(),
        cfg.experts,
        cfg.top_k,
        cfg.hidden
    )
}
