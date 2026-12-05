//! GPU arrays for one decode step: what the forward saves per layer for the
//! backward, scratch shared across layers, and the KV cache.

use super::ctx::{Buf, Gpu};
use super::MIX_CHUNK;
use crate::config::LiveConfig;

/// One layer's forward values that its backward reads.
pub struct LayerActs {
    /// Input-normed hidden state: the input of q, k and v.
    pub hn1: Buf,
    /// The q|k|v projections, before Q/K norm and RoPE.
    pub qkv: Buf,
    /// Rotated query.
    pub q_rot: Buf,
    /// Attention output (`[heads · head_dim]`): the input of o.
    pub attn: Buf,
    /// Residual stream after attention.
    pub mid: Buf,
    /// Post-attention-normed hidden state: the input of gate and up.
    pub hn2: Buf,
    /// gate | up projections, and `silu(gate) · up` (the input of down).
    pub gu: Buf,
    pub act: Buf,
    /// Cached keys (rotated) and values, `[cap, kv_heads · head_dim]`.
    pub k: Buf,
    pub v: Buf,
    /// This token's attention probabilities, `[heads, cap]`.
    pub probs: Buf,
}

pub struct State {
    /// Residual stream entering each layer, then the final one (`n_layers + 1`).
    pub xs: Vec<Buf>,
    pub layers: Vec<LayerActs>,
    /// Positions the KV arrays hold.
    pub cap: usize,
    /// Final-normed hidden state (the unembedding's input) and the logits.
    pub xu: Buf,
    pub logits: Buf,
    // Backward scratch.
    pub g_xu: Buf,
    /// Gradient with respect to the residual stream.
    pub gx: Buf,
    /// Gradient with respect to a normed input shared by several taps.
    pub g_hn: Buf,
    /// Output gradients of gate | up, and of q | k | v: each group's `delta`,
    /// laid out as its stacked weight.
    pub g_gu: Buf,
    pub g_qkv: Buf,
    pub g_attn: Buf,
    /// Gradients with respect to the rotated query and key.
    pub g_q: Buf,
    pub g_k: Buf,
    /// Score gradients, `[heads, cap]`.
    pub gs: Buf,
    /// Per-chunk partial sums of `attn_mix`, `[chunks, heads · head_dim]`.
    pub mix: Buf,
    /// Linear-layer backward partials (see `lin_bwd_partial`).
    pub gpart: Buf,
    pub bq: Buf,
}

impl State {
    /// `partials`: lengths of the largest group's `gpart` and `bq`.
    pub fn new(
        gpu: &Gpu,
        cfg: &LiveConfig,
        partials: (usize, usize),
        cap: usize,
    ) -> anyhow::Result<Self> {
        let (h, inter) = (cfg.hidden, cfg.intermediate);
        let (qd, kvd) = (cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim);
        let z = |n| gpu.zeros(n);
        let xs = (0..=cfg.n_layers)
            .map(|_| z(h))
            .collect::<anyhow::Result<_>>()?;
        let layers = (0..cfg.n_layers)
            .map(|_| {
                Ok(LayerActs {
                    hn1: z(h)?,
                    qkv: z(qd + 2 * kvd)?,
                    q_rot: z(qd)?,
                    attn: z(qd)?,
                    mid: z(h)?,
                    hn2: z(h)?,
                    gu: z(2 * inter)?,
                    act: z(inter)?,
                    k: z(cap * kvd)?,
                    v: z(cap * kvd)?,
                    probs: z(cfg.n_heads * cap)?,
                })
            })
            .collect::<anyhow::Result<_>>()?;
        Ok(Self {
            xs,
            layers,
            cap,
            xu: z(h)?,
            logits: z(cfg.vocab)?,
            g_xu: z(h)?,
            gx: z(h)?,
            g_hn: z(h)?,
            g_gu: z(2 * inter)?,
            g_qkv: z(qd + 2 * kvd)?,
            g_attn: z(qd)?,
            g_q: z(qd)?,
            g_k: z(kvd)?,
            gs: z(cfg.n_heads * cap)?,
            mix: z(mix_len(cfg, cap))?,
            gpart: z(partials.0)?,
            bq: z(partials.1)?,
        })
    }

    /// Make room for `need` positions, keeping the first `filled` cached ones:
    /// at least half again the current room (so stepping reallocates rarely)
    /// in whole attention chunks, but never past `cfg.max_positions`.
    pub fn reserve(
        &mut self,
        gpu: &Gpu,
        cfg: &LiveConfig,
        need: usize,
        filled: usize,
    ) -> anyhow::Result<()> {
        if need <= self.cap {
            return Ok(());
        }
        let cap = need
            .max(self.cap + self.cap / 2)
            .next_multiple_of(MIX_CHUNK)
            .min(cfg.max_positions.max(need));
        let kvd = cfg.n_kv_heads * cfg.head_dim;
        for a in &mut self.layers {
            for kv in [&mut a.k, &mut a.v] {
                let grown = gpu.zeros(cap * kvd)?;
                if filled > 0 {
                    gpu.copy(kv, &grown, filled * kvd);
                }
                *kv = grown;
            }
            a.probs = gpu.zeros(cfg.n_heads * cap)?;
        }
        self.gs = gpu.zeros(cfg.n_heads * cap)?;
        self.mix = gpu.zeros(mix_len(cfg, cap))?;
        self.cap = cap;
        // Bind groups that named the old arrays are stale.
        gpu.forget_groups();
        Ok(())
    }
}

fn mix_len(cfg: &LiveConfig, cap: usize) -> usize {
    cap.div_ceil(MIX_CHUNK) * cfg.n_heads * cfg.head_dim
}
