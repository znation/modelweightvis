//! Dense decoder (Llama / Qwen2 / Qwen3 family) instrumented for the live view.
//!
//! Every linear layer and the token embedding is a *tap*: it adds a
//! zero-valued candle [`Var`] to its output. candle's backward keeps gradients
//! only for variables, so the gradient of that zero `Var` is exactly
//! `∂target/∂output` for the layer — the `δ` in `W_ij · x_j · δ_i`. Each tap
//! also hands back the input row it saw on the current token. Weights are
//! plain tensors, so the backward never materialises a weight-sized gradient.
//!
//! Attention, RoPE, RMSNorm and softmax are composed from basic candle ops
//! (candle's fused softmax / RMSNorm kernels have no backward). Cached keys and
//! values are detached, so gradients cover only the current token's compute.

use std::path::{Path, PathBuf};

use anyhow::Context;
use candle_core::{DType, Device, Result, Tensor, Var, D};
use candle_nn::VarBuilder;

use super::config::LiveConfig;
use super::fixed_matmul::fixed_matmul;
use crate::probe::common::rms_norm;

/// Positions the RoPE tables cover. Generation and reading stop before this.
pub const MAX_POSITIONS: usize = 16_384;

/// One linear layer with its zero `Var` gradient probe.
pub struct Tap {
    /// HF safetensors name of the weight, e.g. `model.layers.0.mlp.up_proj.weight`.
    pub name: String,
    /// `[out, in]`, as stored on disk.
    pub weight: Tensor,
    bias: Option<Tensor>,
    /// Zeros of shape `[out]`; its gradient is `∂target/∂output`.
    pub eps: Var,
}

impl Tap {
    fn load(vb: &VarBuilder, prefix: &str, out: usize, inn: usize, bias: bool) -> Result<Self> {
        let vb = vb.pp(prefix);
        let weight = vb.get((out, inn), "weight")?;
        let bias = if bias {
            Some(vb.get(out, "bias")?)
        } else {
            None
        };
        let eps = Var::zeros(out, weight.dtype(), weight.device())?;
        Ok(Self {
            name: format!("{prefix}.weight"),
            weight,
            bias,
            eps,
        })
    }

    /// `x`: `[seq, in]` → `[seq, out]`.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut y = fixed_matmul(x, &self.weight)?;
        if let Some(b) = &self.bias {
            y = y.broadcast_add(b)?;
        }
        y.broadcast_add(self.eps.as_tensor())
    }
}

struct Layer {
    in_norm: Tensor,
    post_norm: Tensor,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    /// Index of this layer's first tap; q, k, v, o, gate, up, down follow.
    first_tap: usize,
}

/// Per-layer keys and values from earlier tokens, detached from the graph.
pub struct KvCache {
    layers: Vec<Option<(Tensor, Tensor)>>,
    /// Number of tokens already in the cache.
    pub pos: usize,
}

impl KvCache {
    pub fn new(n_layers: usize) -> Self {
        Self {
            layers: (0..n_layers).map(|_| None).collect(),
            pos: 0,
        }
    }
}

/// What one forward call returns for its last position.
pub struct Forward {
    /// `[vocab]` logits at the last position, computed off the graph.
    pub logits: Tensor,
    /// Per tap (same order as [`DenseModel::taps`]): its input row, `[in]`, detached.
    pub inputs: Vec<Tensor>,
    /// Input to the unembedding (final-normed hidden state), `[1, hidden]`, on
    /// the graph: build the target from it so the backward never touches the
    /// vocab-sized unembedding.
    pub final_hidden: Tensor,
}

pub struct DenseModel {
    pub cfg: LiveConfig,
    /// Every linear layer in forward order: per layer q, k, v, o, gate, up, down.
    pub taps: Vec<Tap>,
    /// `[vocab, hidden]` token embedding (`model.embed_tokens.weight`).
    pub embed: Tensor,
    /// Zeros `[hidden]` added to the embedding output; gradient = `∂target/∂embedding`.
    pub embed_eps: Var,
    /// `[vocab, hidden]` unembedding; `None` when tied to [`Self::embed`].
    pub lm_head: Option<Tensor>,
    final_norm: Tensor,
    layers: Vec<Layer>,
    /// RoPE inverse frequencies ([`LiveConfig::inv_freqs`]).
    inv_freq: Vec<f64>,
    cos: Tensor,
    sin: Tensor,
}

/// Taps per transformer layer: q, k, v, o, gate, up, down.
pub const TAPS_PER_LAYER: usize = 7;

/// One layer's linear layers in tap order: (module path, out, in, has bias).
pub fn tap_shapes(cfg: &LiveConfig) -> [(&'static str, usize, usize, bool); TAPS_PER_LAYER] {
    let (h, b, m) = (cfg.hidden, cfg.attention_bias, cfg.mlp_bias);
    let (q_dim, kv_dim) = (cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim);
    [
        ("self_attn.q_proj", q_dim, h, b),
        ("self_attn.k_proj", kv_dim, h, b),
        ("self_attn.v_proj", kv_dim, h, b),
        ("self_attn.o_proj", h, q_dim, cfg.o_bias),
        ("mlp.gate_proj", cfg.intermediate, h, m),
        ("mlp.up_proj", cfg.intermediate, h, m),
        ("mlp.down_proj", h, cfg.intermediate, m),
    ]
}

impl DenseModel {
    /// Load an unquantized HF checkpoint directory onto `device` as f32.
    pub fn load(dir: &Path, device: &Device) -> anyhow::Result<Self> {
        let cfg = LiveConfig::from_dir(dir)?;
        let files = weight_files(dir)?;
        // SAFETY: the shards are memory-mapped read-only for the life of the
        // VarBuilder; tensors are copied onto `device` as they are loaded.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files, DType::F32, device)? };
        Self::from_varbuilder(cfg, &vb)
            .with_context(|| format!("loading weights from {}", dir.display()))
    }

    pub fn from_varbuilder(cfg: LiveConfig, vb: &VarBuilder) -> Result<Self> {
        let (h, d) = (cfg.hidden, cfg.head_dim);
        let mut taps = Vec::with_capacity(cfg.n_layers * TAPS_PER_LAYER);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("model.layers.{i}");
            let lv = vb.pp(&p);
            let first_tap = taps.len();
            for (name, out, inn, bias) in tap_shapes(&cfg) {
                taps.push(Tap::load(vb, &format!("{p}.{name}"), out, inn, bias)?);
            }
            let (q_norm, k_norm) = if cfg.qk_norm {
                (
                    Some(lv.get(d, "self_attn.q_norm.weight")?),
                    Some(lv.get(d, "self_attn.k_norm.weight")?),
                )
            } else {
                (None, None)
            };
            layers.push(Layer {
                in_norm: lv.get(h, "input_layernorm.weight")?,
                post_norm: lv.get(h, "post_attention_layernorm.weight")?,
                q_norm,
                k_norm,
                first_tap,
            });
        }
        let embed = vb.get((cfg.vocab, h), "model.embed_tokens.weight")?;
        let lm_head = if cfg.tied {
            None
        } else {
            Some(vb.get((cfg.vocab, h), "lm_head.weight")?)
        };
        let embed_eps = Var::zeros(h, embed.dtype(), embed.device())?;
        let inv_freq = cfg.inv_freqs();
        let (cos, sin) = rope_tables(&inv_freq, embed.device())?;
        Ok(Self {
            final_norm: vb.get(h, "model.norm.weight")?,
            cfg,
            taps,
            embed,
            embed_eps,
            lm_head,
            layers,
            inv_freq,
            cos,
            sin,
        })
    }

    pub fn device(&self) -> &Device {
        self.embed.device()
    }

    /// The unembedding matrix, `[vocab, hidden]`.
    pub fn unembed(&self) -> &Tensor {
        self.lm_head.as_ref().unwrap_or(&self.embed)
    }

    /// Run `ids` (appended after `cache.pos` earlier tokens) and return the
    /// last position's logits plus every tap's input. Appends to `cache`.
    pub fn forward(&self, ids: &[u32], cache: &mut KvCache) -> Result<Forward> {
        let s = ids.len();
        let (pos, limit) = (cache.pos, self.cfg.max_positions);
        if s == 0 || pos + s > limit {
            candle_core::bail!(
                "live: {s} tokens at position {pos} exceed the {limit}-position limit"
            );
        }
        let dev = self.device();
        let ids_t = Tensor::from_slice(ids, s, dev)?;
        let mut x = self
            .embed
            .index_select(&ids_t, 0)?
            .broadcast_add(self.embed_eps.as_tensor())?;
        let mut inputs = Vec::with_capacity(self.taps.len());
        let last = |t: &Tensor| -> Result<Tensor> {
            t.narrow(0, s - 1, 1)?.squeeze(0).map(|r| r.detach())
        };
        let mask = if s > 1 {
            Some(causal_mask(s, pos, dev)?)
        } else {
            None
        };
        // One decode token: RoPE is a single matmul by this position's rotation.
        let rot = if s == 1 {
            Some(rope_rotation(&self.inv_freq, pos, dev)?)
        } else {
            None
        };
        for (li, layer) in self.layers.iter().enumerate() {
            let t = &self.taps[layer.first_tap..layer.first_tap + TAPS_PER_LAYER];
            let hn = rms_norm(&x, &layer.in_norm, self.cfg.rms_eps)?;
            // Taps that read the same input share one tensor, so binning can
            // reuse work keyed by its id.
            let hn_last = last(&hn)?;
            inputs.extend([hn_last.clone(), hn_last.clone(), hn_last]);
            let attn =
                self.attention(layer, &t[..3], &hn, li, cache, mask.as_ref(), rot.as_ref())?;
            inputs.push(last(&attn)?);
            x = (x + t[3].forward(&attn)?)?;
            let hn = rms_norm(&x, &layer.post_norm, self.cfg.rms_eps)?;
            let hn_last = last(&hn)?;
            inputs.extend([hn_last.clone(), hn_last]);
            let act = (t[4].forward(&hn)?.silu()? * t[5].forward(&hn)?)?;
            inputs.push(last(&act)?);
            x = (x + t[6].forward(&act)?)?;
        }
        cache.pos += s;
        let xu = rms_norm(&x.narrow(0, s - 1, 1)?, &self.final_norm, self.cfg.rms_eps)?;
        let logits = xu.detach().matmul(&self.unembed().t()?)?.squeeze(0)?;
        Ok(Forward {
            logits,
            inputs,
            final_hidden: xu,
        })
    }

    fn attention(
        &self,
        layer: &Layer,
        qkv: &[Tap],
        hn: &Tensor,
        li: usize,
        cache: &mut KvCache,
        mask: Option<&Tensor>,
        rot: Option<&Tensor>,
    ) -> Result<Tensor> {
        let c = &self.cfg;
        let (s, d, nh, nkv) = (hn.dims()[0], c.head_dim, c.n_heads, c.n_kv_heads);
        let heads = |t: Tensor, n: usize, norm: Option<&Tensor>| -> Result<Tensor> {
            let t = t.reshape((s, n, d))?;
            let t = match norm {
                Some(w) => rms_norm(&t, w, c.rms_eps)?,
                None => t,
            };
            t.transpose(0, 1)?.contiguous() // [n, s, d]
        };
        let q = heads(qkv[0].forward(hn)?, nh, layer.q_norm.as_ref())?;
        let k = heads(qkv[1].forward(hn)?, nkv, layer.k_norm.as_ref())?;
        let v = heads(qkv[2].forward(hn)?, nkv, None)?;
        let (q, k) = match rot {
            // [n, 1, d] → [n, d] · rotᵀ → [n, 1, d]
            Some(r) => (
                fixed_matmul(&q.squeeze(1)?, r)?.unsqueeze(1)?,
                fixed_matmul(&k.squeeze(1)?, r)?.unsqueeze(1)?,
            ),
            None => (self.rope(&q, cache.pos)?, self.rope(&k, cache.pos)?),
        };
        let (k_all, v_all) = match cache.layers[li].take() {
            Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 1)?, Tensor::cat(&[&pv, &v], 1)?),
            None => (k, v),
        };
        cache.layers[li] = Some((k_all.detach(), v_all.detach()));
        let t_all = k_all.dims()[1];
        let rep = nh / nkv;
        // Group the query heads that share a kv head so K/V are never copied:
        // [nh, s, d] → [nkv, rep·s, d]. Head h uses kv head h / rep.
        let qg = q.reshape((nkv, rep * s, d))?;
        let mut scores = (qg.matmul(&k_all.t()?)? * (d as f64).powf(-0.5))?;
        if let Some(m) = mask {
            scores = scores
                .reshape((nkv, rep, s, t_all))?
                .broadcast_add(m)?
                .reshape((nkv, rep * s, t_all))?;
        }
        let out = softmax_last(&scores)?.matmul(&v_all)?; // [nkv, rep·s, d]
        out.reshape((nh, s, d))?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((s, nh * d))
    }

    /// HF-style rotate-half RoPE for `x` of shape `[heads, s, d]` at positions `pos..pos+s`.
    fn rope(&self, x: &Tensor, pos: usize) -> Result<Tensor> {
        let (_, s, d) = x.dims3()?;
        let half = d / 2;
        let cos = self.cos.narrow(0, pos, s)?.unsqueeze(0)?;
        let sin = self.sin.narrow(0, pos, s)?.unsqueeze(0)?;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
        Tensor::cat(&[&r1, &r2], D::Minus1)
    }
}

/// Softmax over the last dim from basic ops, so it has a backward. The max is
/// detached: softmax is shift-invariant, so the gradient is unchanged.
fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?.detach();
    let e = x.broadcast_sub(&m)?.exp()?;
    e.broadcast_div(&e.sum_keepdim(D::Minus1)?)
}

/// `[s, past + s]`: 0 where query `i` (absolute position `past + i`) may attend, −∞ after.
fn causal_mask(s: usize, past: usize, dev: &Device) -> Result<Tensor> {
    let t = past + s;
    let data: Vec<f32> = (0..s)
        .flat_map(|i| (0..t).map(move |j| if j > past + i { f32::NEG_INFINITY } else { 0.0 }))
        .collect();
    Tensor::from_vec(data, (s, t), dev)
}

/// `[d, d]` matrix `w` with `rope(x) = x · wᵀ` at position `pos` (rotate-half
/// convention, `d = 2 · inv_freq.len()`): `out[i] = x[i]·cos − x[i+h]·sin`,
/// `out[i+h] = x[i]·sin + x[i+h]·cos`.
fn rope_rotation(inv_freq: &[f64], pos: usize, dev: &Device) -> Result<Tensor> {
    let half = inv_freq.len();
    let head_dim = 2 * half;
    let mut w = vec![0f32; head_dim * head_dim];
    for (i, f) in inv_freq.iter().enumerate() {
        let ang = pos as f64 * f;
        let (sin, cos) = (ang.sin() as f32, ang.cos() as f32);
        w[i * head_dim + i] = cos;
        w[i * head_dim + i + half] = -sin;
        w[(i + half) * head_dim + i] = sin;
        w[(i + half) * head_dim + i + half] = cos;
    }
    Tensor::from_vec(w, (head_dim, head_dim), dev)
}

fn rope_tables(inv_freq: &[f64], dev: &Device) -> Result<(Tensor, Tensor)> {
    let half = inv_freq.len();
    let inv: Vec<f32> = inv_freq.iter().map(|&f| f as f32).collect();
    let inv = Tensor::from_vec(inv, (1, half), dev)?;
    let pos: Vec<f32> = (0..MAX_POSITIONS).map(|p| p as f32).collect();
    let ang = Tensor::from_vec(pos, (MAX_POSITIONS, 1), dev)?.broadcast_mul(&inv)?;
    Ok((ang.cos()?, ang.sin()?))
}

/// The checkpoint's safetensors shards: the files named by
/// `model.safetensors.index.json`, else the single `model.safetensors`.
pub fn weight_files(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let index = dir.join("model.safetensors.index.json");
    if index.exists() {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&index)?)?;
        let map = v["weight_map"]
            .as_object()
            .context("index has no weight_map")?;
        let mut files: Vec<PathBuf> = map
            .values()
            .filter_map(|f| f.as_str())
            .map(|f| dir.join(f))
            .collect();
        files.sort();
        files.dedup();
        return Ok(files);
    }
    let single = dir.join("model.safetensors");
    anyhow::ensure!(
        single.exists(),
        "no model.safetensors or index in {}",
        dir.display()
    );
    Ok(vec![single])
}
