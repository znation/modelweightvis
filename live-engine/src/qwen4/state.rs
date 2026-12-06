//! GPU arrays for one Qwen4 decode step: the streams after every stage, what
//! each block's forward saves for its backward, the per-sequence state
//! (DeltaNet and n-gram convolutions, DeltaNet recurrences, KV and index
//! caches), and the backward's scratch.

use super::config::Qwen4Config;
use crate::gpu::ctx::{Buf, Gpu};
use crate::gpu::MIX_CHUNK;

/// A hyper-connection's forward values.
pub struct HcActs {
    /// The normed streams, `[W_down x̂; W_inj x̂]`, `[silu(a / hc); λ]`, the
    /// W_up output z, u = sigmoid(z), and the block input m.
    pub xh: Buf,
    pub ac: Buf,
    pub sl: Buf,
    pub z: Buf,
    pub u: Buf,
    pub m: Buf,
}

pub struct DnActs {
    /// `[qkv; z; b; a]` projections, the convolved qkv then its pre-activation (2 C).
    pub proj: Buf,
    pub c: Buf,
    /// See `q4_dn_step`.
    pub act: Buf,
    /// The gated norm's output (out_proj's input).
    pub r: Buf,
    /// The last three convolution inputs, and the recurrent state (ping-pong).
    pub conv: Buf,
    pub s: [Buf; 2],
}

pub struct QsaActs {
    /// `[q_proj; k; v]` and index_qk_proj outputs.
    pub proj: Buf,
    pub iproj: Buf,
    pub qrot: Buf,
    /// Attention output (before the gate) and the gated output (o_proj's input).
    pub attn: Buf,
    pub o: Buf,
    /// This token's attention probabilities, `[heads, cap]`.
    pub probs: Buf,
    /// Caches: keys and values `[cap, kvd]`, raw index keys `[cap, idim]`,
    /// compressed keys `[cap / ratio, idim]`.
    pub k: Buf,
    pub v: Buf,
    pub kraw: Buf,
    pub kc: Buf,
    /// The indexer's queries, group scores and selection.
    pub iq: Buf,
    pub sc: Buf,
    pub sel: Buf,
}

// One per layer, built once at load: the size difference costs nothing.
#[allow(clippy::large_enum_variant)]
pub enum MixActs {
    Dn(DnActs),
    Qsa(QsaActs),
}

pub struct MoeActs {
    /// `[router logits; shared gate; shared up; shared gate logit]`.
    pub front: Buf,
    /// Routed experts' gate|up (`[k, 2I]`), activations (`[k, I]`) and outputs (`[k, D]`).
    pub gu: Buf,
    pub h: Buf,
    pub yk: Buf,
    /// The shared expert's activation and output.
    pub shh: Buf,
    pub sh: Buf,
}

pub struct PleActs {
    /// The gathered n-gram rows (uploaded per token).
    pub eng: Buf,
    /// `[key_proj; value_proj]` outputs, normed keys and queries, the gated
    /// value G, its norm Ĝ, the gate scores, the conv pre-activation.
    pub kv: Buf,
    pub kn: Buf,
    pub qn: Buf,
    pub g: Buf,
    pub gh: Buf,
    pub ps: Buf,
    pub pre: Buf,
    /// Ĝ of the last 9 tokens (a ring).
    pub hist: Buf,
}

pub struct LayerActs {
    pub attn_hc: HcActs,
    pub mix: MixActs,
    /// The attention / DeltaNet block's output and the MoE block's output.
    pub y_attn: Buf,
    pub mlp_hc: HcActs,
    pub moe: MoeActs,
    pub y_moe: Buf,
    pub ple: Option<PleActs>,
}

/// Backward scratch shared by the layers.
pub struct Grads {
    /// Gradient with respect to the current stage's streams.
    pub gx: Buf,
    pub gy: Buf,
    pub gl: Buf,
    pub gm: Buf,
    pub gz: Buf,
    pub gxh: Buf,
    pub grank: Buf,
    pub dst_hc: Buf,
    // DeltaNet.
    pub gr: Buf,
    pub go: Buf,
    pub gc: Buf,
    pub gdn: Buf,
    pub dst_dn: Buf,
    // QSA.
    pub g_o: Buf,
    pub g_a: Buf,
    pub gs: Buf,
    pub g_q: Buf,
    pub g_k: Buf,
    pub dst_qsa: Buf,
    pub mix: Buf,
    // MoE.
    pub gyk: Buf,
    pub gsh: Buf,
    pub dfront: Buf,
    pub ggu: Buf,
    // PLE.
    pub g_g: Buf,
    pub g_gh: Buf,
    pub gkn: Buf,
    pub gqn: Buf,
    pub dkv: Buf,
    pub geng: Buf,
    // Linear-layer partials.
    pub gpart: Buf,
    pub bq: Buf,
}

pub struct State {
    /// Streams entering each stage (see `Qwen4Engine::stages`).
    pub xs: Vec<Buf>,
    pub layers: Vec<LayerActs>,
    pub final_hc: HcActs,
    /// Logits, then 32 words of routing per layer (see `q4_route`).
    pub lr: Buf,
    pub g: Grads,
    /// Positions the caches hold.
    pub cap: usize,
}

fn hc_acts(gpu: &Gpu, c: &Qwen4Config) -> anyhow::Result<HcActs> {
    let s = c.streams();
    Ok(HcActs {
        xh: gpu.zeros(s)?,
        ac: gpu.zeros(c.hc_rank + c.hc)?,
        sl: gpu.zeros(c.hc_rank + c.hc)?,
        z: gpu.zeros(s)?,
        u: gpu.zeros(s)?,
        m: gpu.zeros(c.hidden)?,
    })
}

/// Index groups the caches of `cap` positions hold.
fn groups(c: &Qwen4Config, cap: usize) -> usize {
    cap.div_ceil(c.idx_ratio) + 1
}

impl State {
    /// `stages`: how many stream arrays; `partials`: the largest `gpart` and `bq`.
    pub fn new(
        gpu: &Gpu,
        c: &Qwen4Config,
        stages: usize,
        partials: (usize, usize),
        cap: usize,
    ) -> anyhow::Result<Self> {
        let z = |n: usize| gpu.zeros(n);
        let (d, s) = (c.hidden, c.streams());
        let (nh, hd, kvd) = (c.n_heads, c.head_dim, c.n_kv_heads * c.head_dim);
        let (cq, v, hv) = (c.lin_qkv(), c.lin_v(), c.lin_v_heads);
        let (k, i, e, is) = (c.top_k, c.moe_inter, c.experts, c.shared_inter);
        let dn_act = 2 * c.lin_k_heads * c.lin_k_dim + 2 * hv + 3 * v;
        let mut layers = Vec::new();
        for l in 0..c.n_layers {
            let mix = if c.qsa[l] {
                MixActs::Qsa(QsaActs {
                    proj: z(2 * nh * hd + 2 * kvd)?,
                    iproj: z((c.idx_heads + 1) * c.idx_dim)?,
                    qrot: z(nh * hd)?,
                    attn: z(nh * hd)?,
                    o: z(nh * hd)?,
                    probs: z(nh * cap)?,
                    k: z(cap * kvd)?,
                    v: z(cap * kvd)?,
                    kraw: z(cap * c.idx_dim)?,
                    kc: z(groups(c, cap) * c.idx_dim)?,
                    iq: z(c.idx_heads * c.idx_dim)?,
                    sc: z(groups(c, cap))?,
                    sel: z(groups(c, cap))?,
                })
            } else {
                let st = c.lin_v_heads * c.lin_k_dim * c.lin_v_dim;
                MixActs::Dn(DnActs {
                    proj: z(cq + v + 2 * hv)?,
                    c: z(2 * cq)?,
                    act: z(dn_act)?,
                    r: z(v)?,
                    conv: z(3 * cq)?,
                    s: [z(st)?, z(st)?],
                })
            };
            let ple = if c.ple_layer == Some(l) {
                Some(PleActs {
                    eng: z(d)?,
                    kv: z(s + d)?,
                    kn: z(s)?,
                    qn: z(s)?,
                    g: z(s)?,
                    gh: z(s)?,
                    ps: z(c.hc)?,
                    pre: z(s)?,
                    hist: z(9 * s)?,
                })
            } else {
                None
            };
            layers.push(LayerActs {
                attn_hc: hc_acts(gpu, c)?,
                mix,
                y_attn: z(d)?,
                mlp_hc: hc_acts(gpu, c)?,
                moe: MoeActs {
                    front: z(e + 2 * is + 1)?,
                    gu: z(k * 2 * i)?,
                    h: z(k * i)?,
                    yk: z(k * d)?,
                    shh: z(is)?,
                    sh: z(d)?,
                },
                y_moe: z(d)?,
                ple,
            });
        }
        let g = Grads {
            gx: z(s)?,
            gy: z(d)?,
            gl: z(c.hc)?,
            gm: z(d)?,
            gz: z(s)?,
            gxh: z(s)?,
            grank: z(c.hc_rank)?,
            dst_hc: z(c.hc_rank + c.hc)?,
            gr: z(v)?,
            go: z(v)?,
            gc: z(cq)?,
            gdn: z(2 * hv * c.lin_k_dim + 2 * hv)?,
            dst_dn: z(cq + v + 2 * hv)?,
            g_o: z(nh * hd)?,
            g_a: z(nh * hd)?,
            gs: z(nh * cap)?,
            g_q: z(nh * hd)?,
            g_k: z(kvd)?,
            dst_qsa: z(2 * nh * hd + 2 * kvd)?,
            mix: z(mix_len(c, cap))?,
            gyk: z(k * d)?,
            gsh: z(d)?,
            dfront: z(e + 2 * is + 1)?,
            ggu: z(k * 2 * i)?,
            g_g: z(s)?,
            g_gh: z(s)?,
            gkn: z(s)?,
            gqn: z(s)?,
            dkv: z(s + d)?,
            geng: z(d)?,
            gpart: z(partials.0)?,
            bq: z(partials.1)?,
        };
        Ok(Self {
            xs: (0..stages).map(|_| z(s)).collect::<anyhow::Result<_>>()?,
            layers,
            final_hc: hc_acts(gpu, c)?,
            lr: z(c.vocab + 32 * c.n_layers)?,
            g,
            cap,
        })
    }

    /// Make room for `need` positions, keeping the first `filled`: at least
    /// half again the current room, in whole attention chunks, up to the limit.
    pub fn reserve(
        &mut self,
        gpu: &Gpu,
        c: &Qwen4Config,
        need: usize,
        filled: usize,
    ) -> anyhow::Result<()> {
        if need <= self.cap {
            return Ok(());
        }
        let cap = need
            .max(self.cap + self.cap / 2)
            .next_multiple_of(MIX_CHUNK)
            .min(c.max_positions.max(need));
        let kvd = c.n_kv_heads * c.head_dim;
        let grow = |b: &mut Buf, per: usize, keep: usize| -> anyhow::Result<()> {
            let grown = gpu.zeros(cap * per)?;
            if keep > 0 {
                gpu.copy(b, &grown, keep * per);
            }
            *b = grown;
            Ok(())
        };
        for l in &mut self.layers {
            if let MixActs::Qsa(a) = &mut l.mix {
                grow(&mut a.k, kvd, filled)?;
                grow(&mut a.v, kvd, filled)?;
                grow(&mut a.kraw, c.idx_dim, filled)?;
                let kc = gpu.zeros(groups(c, cap) * c.idx_dim)?;
                gpu.copy(&a.kc, &kc, groups(c, self.cap) * c.idx_dim);
                a.kc = kc;
                a.sc = gpu.zeros(groups(c, cap))?;
                a.sel = gpu.zeros(groups(c, cap))?;
                a.probs = gpu.zeros(c.n_heads * cap)?;
            }
        }
        self.g.gs = gpu.zeros(c.n_heads * cap)?;
        self.g.mix = gpu.zeros(mix_len(c, cap))?;
        self.cap = cap;
        gpu.forget_groups();
        Ok(())
    }
}

pub fn mix_len(c: &Qwen4Config, cap: usize) -> usize {
    cap.div_ceil(MIX_CHUNK) * c.n_heads * c.head_dim
}
