//! The checkpoint on the GPU as the fused kernels read it: linear, embedding
//! and unembedding matrices in bf16 (the dtype most checkpoints ship, half the
//! bytes per pass of f32), norm weights and biases in f32.

use candle_core::{DType, Result, Tensor};
use candle_nn::VarBuilder;

use super::gpu::Buf;
use crate::live::config::LiveConfig;
use crate::live::model::tap_shapes;

pub struct LayerNorms {
    pub input: Buf,
    pub post: Buf,
    /// Per-head Q/K RMSNorm weights (Qwen3).
    pub qk: Option<(Buf, Buf)>,
}

pub struct Weights {
    /// Per tap, in [`crate::live::model::DenseModel::taps`] order: bf16 `[out, in]`.
    pub mats: Vec<Buf>,
    pub bias: Vec<Option<Buf>>,
    pub norms: Vec<LayerNorms>,
    pub embed: Buf,
    /// The embedding again when tied.
    pub unembed: Buf,
    pub final_norm: Buf,
    /// The candle tensors whose storage the `Buf`s point into.
    _tensors: Vec<Tensor>,
}

impl Weights {
    /// `vb` must place tensors on the Metal device; its dtype is ignored.
    pub fn load(cfg: &LiveConfig, vb: &VarBuilder) -> Result<Self> {
        let mats_vb = vb.clone().set_dtype(DType::BF16);
        let vecs_vb = vb.clone().set_dtype(DType::F32);
        let mut keep = Vec::new();
        let mut mat = |shape: (usize, usize), name: &str| -> Result<Buf> {
            let t = mats_vb.get(shape, name)?;
            let b = Buf::of_tensor(&t)?;
            keep.push(t);
            Ok(b)
        };
        let (h, d) = (cfg.hidden, cfg.head_dim);
        let mut mats = Vec::new();
        for l in 0..cfg.n_layers {
            for (name, out, inn, _) in tap_shapes(cfg) {
                mats.push(mat((out, inn), &format!("model.layers.{l}.{name}.weight"))?);
            }
        }
        let embed = mat((cfg.vocab, h), "model.embed_tokens.weight")?;
        let unembed = if cfg.tied {
            embed.clone()
        } else {
            mat((cfg.vocab, h), "lm_head.weight")?
        };

        let mut vec = |n: usize, name: &str| -> Result<Buf> {
            let t = vecs_vb.get(n, name)?;
            let b = Buf::of_tensor(&t)?;
            keep.push(t);
            Ok(b)
        };
        let mut bias = Vec::new();
        let mut norms = Vec::new();
        for l in 0..cfg.n_layers {
            let p = format!("model.layers.{l}");
            for (name, out, _, has_bias) in tap_shapes(cfg) {
                bias.push(if has_bias {
                    Some(vec(out, &format!("{p}.{name}.bias"))?)
                } else {
                    None
                });
            }
            let qk = if cfg.qk_norm {
                Some((
                    vec(d, &format!("{p}.self_attn.q_norm.weight"))?,
                    vec(d, &format!("{p}.self_attn.k_norm.weight"))?,
                ))
            } else {
                None
            };
            norms.push(LayerNorms {
                input: vec(h, &format!("{p}.input_layernorm.weight"))?,
                post: vec(h, &format!("{p}.post_attention_layernorm.weight"))?,
                qk,
            });
        }
        let final_norm = vec(h, "model.norm.weight")?;
        Ok(Self {
            mats,
            bias,
            norms,
            embed,
            unembed,
            final_norm,
            _tensors: keep,
        })
    }
}
