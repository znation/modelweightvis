//! Qwen4's weights on the GPU, uploaded from the memory-mapped checkpoint.
//!
//! Matrices are bf16 (two to a word) and the linear layers that read the same
//! input are stacked by rows into one array, so one gemv and one backward
//! pass cover each group. Norm weights are f32, and the zero-centred ones
//! (`RMS1p`, applied as `1 + w`) are stored as `1 + w`. Experts are one array
//! per layer and matrix, expert-major, as bf16 or (FP8 checkpoints) e4m3
//! bytes with an array of block scales. The token embedding and the n-gram
//! table are not here: they are read from the checkpoint on the host.

use anyhow::{bail, ensure};

use super::ckpt::{Checkpoint, Dt, TensorRef};
use super::config::{Quant, Qwen4Config};
use crate::gpu::ctx::{Buf, Gpu};

/// A hyper-connection: the per-stream norm, `[W_down; W_inj]` stacked (the
/// mixer has no W_inj), and W_up.
pub struct Hc {
    pub norm: Buf,
    pub down: Buf,
    pub up: Buf,
}

pub enum Mixer {
    DeltaNet {
        /// `[in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]`.
        inproj: Buf,
        /// The causal convolution, `[channels, 4]` (f32).
        conv: Buf,
        /// `[A_log | dt_bias]` (f32).
        par: Buf,
        /// The gated norm's weight (plain).
        norm: Buf,
        out: Buf,
    },
    Qsa {
        /// `[q_proj; k_proj; v_proj]`.
        qkv: Buf,
        /// The indexer's `index_qk_proj`.
        idx: Buf,
        /// `[q_norm | k_norm | indexer q_layernorm | indexer k_layernorm]`, as 1 + w.
        norms: Buf,
        o: Buf,
    },
}

pub struct Experts {
    /// `[E, 2 I, D]` gate|up and `[E, D, I]` down: bf16, or e4m3 bytes.
    pub gu: Buf,
    pub down: Buf,
    /// FP8 block scales: `[E · 2I / br, ceil(D / bc)]` and `[E · D / br, ceil(I / bc)]`.
    pub scales: Option<(Buf, Buf)>,
}

pub struct Moe {
    /// `[gate (router, E); shared gate_proj; shared up_proj; shared_expert_gate (1)]`.
    pub front: Buf,
    pub sh_down: Buf,
    pub experts: Experts,
}

pub struct Ple {
    /// `[key_proj; value_proj]`.
    pub kv: Buf,
    /// norm_key, norm_query, norm_conv (each hc · D, as 1 + w).
    pub norm_key: Buf,
    pub norm_query: Buf,
    pub norm_conv: Buf,
    /// `[hc · D, 4]` (f32).
    pub conv: Buf,
}

pub struct Layer {
    pub attn_hc: Hc,
    pub mixer: Mixer,
    pub mlp_hc: Hc,
    pub moe: Moe,
    pub ple: Option<Ple>,
}

pub struct Weights {
    pub layers: Vec<Layer>,
    pub final_hc: Hc,
    pub lm_head: Buf,
}

/// How a checkpoint stores its experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertForm {
    /// `mlp.experts.gate_up_proj [E, 2I, D]` and `mlp.experts.down_proj [E, D, I]`.
    Fused,
    /// `mlp.experts.{e}.{gate,up,down}_proj.weight`.
    Split,
}

impl ExpertForm {
    pub fn detect(ck: &Checkpoint) -> anyhow::Result<Self> {
        let p = Qwen4Config::prefix();
        if ck.has(&format!("{p}layers.0.mlp.experts.gate_up_proj")) {
            Ok(Self::Fused)
        } else if ck.has(&format!("{p}layers.0.mlp.experts.0.gate_proj.weight")) {
            Ok(Self::Split)
        } else {
            bail!("no experts found under {p}layers.0.mlp.experts")
        }
    }
}

/// Bytes queued for upload, reported as they go.
pub struct Upload<'a> {
    gpu: &'a Gpu,
    ck: &'a Checkpoint,
    pub sent: u64,
    pub total: u64,
    progress: &'a mut dyn FnMut(u64, u64),
}

impl Upload<'_> {
    fn send(&mut self, buf: &Buf, byte_at: u64, bytes: &[u8]) {
        // Large tensors go in pieces, so progress moves and staging stays bounded.
        for (i, piece) in bytes.chunks(64 << 20).enumerate() {
            self.gpu
                .write(buf, byte_at + (i as u64) * (64 << 20), piece);
            self.sent += piece.len() as u64;
            (self.progress)(self.sent, self.total);
        }
    }

    fn tensor(&self, name: &str) -> anyhow::Result<&TensorRef> {
        self.ck.get(name)
    }

    /// Matrix `name` as bf16 into `buf` from element `at`; `elems` checks its size.
    fn bf16(&mut self, buf: &Buf, at: usize, name: &str, elems: usize) -> anyhow::Result<()> {
        let t = self.tensor(name)?.clone();
        ensure!(
            t.elems() == elems,
            "{name} has shape {:?}, expected {elems} elements",
            t.shape
        );
        match t.dt {
            Dt::Bf16 => {
                let b = self.ck.bytes(&t);
                self.send(buf, at as u64 * 2, b);
            }
            Dt::F16 | Dt::F32 => {
                let v = self.ck.f32s(name)?;
                let b: Vec<u8> = v
                    .iter()
                    .flat_map(|x| crate::gpu::weights::f32_to_bf16(*x).to_le_bytes())
                    .collect();
                self.send(buf, at as u64 * 2, &b);
            }
            other => bail!("{name} is {other:?}; the Qwen4 engine reads it as bf16"),
        }
        Ok(())
    }

    /// Raw e4m3 bytes of `name` into `buf` from byte `at`.
    fn f8(&mut self, buf: &Buf, at: usize, name: &str, elems: usize) -> anyhow::Result<()> {
        let t = self.tensor(name)?.clone();
        ensure!(
            t.elems() == elems,
            "{name} has shape {:?}, expected {elems} elements",
            t.shape
        );
        ensure!(t.dt == Dt::F8E4M3, "{name} is {:?}, expected F8_E4M3", t.dt);
        let b = self.ck.bytes(&t);
        self.send(buf, at as u64, b);
        Ok(())
    }

    /// f32 values (optionally transformed) of `name` into `buf` from element `at`.
    fn f32s(
        &mut self,
        buf: &Buf,
        at: usize,
        name: &str,
        elems: usize,
        f: impl Fn(f32) -> f32,
    ) -> anyhow::Result<()> {
        let v = self.ck.f32s(name)?;
        ensure!(
            v.len() == elems,
            "{name} has {} elements, expected {elems}",
            v.len()
        );
        let b: Vec<u8> = v.iter().flat_map(|x| f(*x).to_le_bytes()).collect();
        self.send(buf, at as u64 * 4, &b);
        Ok(())
    }
}

fn one_plus(x: f32) -> f32 {
    1.0 + x
}

impl Weights {
    /// Allocate and upload every GPU weight. `progress(sent, total)` in bytes.
    pub fn load(
        gpu: &Gpu,
        cfg: &Qwen4Config,
        ck: &Checkpoint,
        form: ExpertForm,
        progress: &mut dyn FnMut(u64, u64),
    ) -> anyhow::Result<Self> {
        let total = total_bytes(ck);
        let mut up = Upload {
            gpu,
            ck,
            sent: 0,
            total,
            progress,
        };
        let p = Qwen4Config::prefix();
        let (d, s, hc, rank) = (cfg.hidden, cfg.streams(), cfg.hc, cfg.hc_rank);
        let mat = |rows: usize, cols: usize| gpu.zeros((rows * cols).div_ceil(2));
        let vecz = |n: usize| gpu.zeros(n);

        let hc_of = |up: &mut Upload, base: &str, inject: bool| -> anyhow::Result<Hc> {
            let norm = vecz(s)?;
            up.f32s(&norm, 0, &format!("{base}.hc_norm.weight"), s, one_plus)?;
            let down = mat(rank + if inject { hc } else { 0 }, s)?;
            up.bf16(
                &down,
                0,
                &format!("{base}.input_mix_weight_down.weight"),
                rank * s,
            )?;
            if inject {
                up.bf16(
                    &down,
                    rank * s,
                    &format!("{base}.block_inject_weight.weight"),
                    hc * s,
                )?;
            }
            let upm = mat(s, rank)?;
            up.bf16(
                &upm,
                0,
                &format!("{base}.input_mix_weight_up.weight"),
                s * rank,
            )?;
            Ok(Hc {
                norm,
                down,
                up: upm,
            })
        };

        let mut layers = Vec::new();
        for l in 0..cfg.n_layers {
            let lp = format!("{p}layers.{l}");
            let attn_hc = hc_of(&mut up, &format!("{lp}.attn_hyper_connection"), true)?;
            let mlp_hc = hc_of(&mut up, &format!("{lp}.mlp_hyper_connection"), true)?;
            let mixer = if cfg.qsa[l] {
                let a = format!("{lp}.self_attn");
                let (nh, hd, kvd) = (cfg.n_heads, cfg.head_dim, cfg.n_kv_heads * cfg.head_dim);
                let qrows = 2 * nh * hd;
                let qkv = mat(qrows + 2 * kvd, d)?;
                up.bf16(&qkv, 0, &format!("{a}.q_proj.weight"), qrows * d)?;
                up.bf16(&qkv, qrows * d, &format!("{a}.k_proj.weight"), kvd * d)?;
                up.bf16(
                    &qkv,
                    (qrows + kvd) * d,
                    &format!("{a}.v_proj.weight"),
                    kvd * d,
                )?;
                let irows = (cfg.idx_heads + 1) * cfg.idx_dim;
                let idx = mat(irows, d)?;
                up.bf16(
                    &idx,
                    0,
                    &format!("{a}.indexer.index_qk_proj.weight"),
                    irows * d,
                )?;
                let id = cfg.idx_dim;
                let norms = vecz(2 * hd + 2 * id)?;
                up.f32s(&norms, 0, &format!("{a}.q_norm.weight"), hd, one_plus)?;
                up.f32s(&norms, hd, &format!("{a}.k_norm.weight"), hd, one_plus)?;
                up.f32s(
                    &norms,
                    2 * hd,
                    &format!("{a}.indexer.q_layernorm.weight"),
                    id,
                    one_plus,
                )?;
                up.f32s(
                    &norms,
                    2 * hd + id,
                    &format!("{a}.indexer.k_layernorm.weight"),
                    id,
                    one_plus,
                )?;
                let o = mat(d, nh * hd)?;
                up.bf16(&o, 0, &format!("{a}.o_proj.weight"), d * nh * hd)?;
                Mixer::Qsa { qkv, idx, norms, o }
            } else {
                let a = format!("{lp}.linear_attn");
                let (c, v, hv) = (cfg.lin_qkv(), cfg.lin_v(), cfg.lin_v_heads);
                let inproj = mat(c + v + 2 * hv, d)?;
                up.bf16(&inproj, 0, &format!("{a}.in_proj_qkv.weight"), c * d)?;
                up.bf16(&inproj, c * d, &format!("{a}.in_proj_z.weight"), v * d)?;
                up.bf16(
                    &inproj,
                    (c + v) * d,
                    &format!("{a}.in_proj_b.weight"),
                    hv * d,
                )?;
                up.bf16(
                    &inproj,
                    (c + v + hv) * d,
                    &format!("{a}.in_proj_a.weight"),
                    hv * d,
                )?;
                let conv = vecz(4 * c)?;
                up.f32s(&conv, 0, &format!("{a}.conv1d.weight"), 4 * c, |x| x)?;
                let par = vecz(2 * hv)?;
                up.f32s(&par, 0, &format!("{a}.A_log"), hv, |x| x)?;
                up.f32s(&par, hv, &format!("{a}.dt_bias"), hv, |x| x)?;
                let norm = vecz(cfg.lin_v_dim)?;
                up.f32s(&norm, 0, &format!("{a}.norm.weight"), cfg.lin_v_dim, |x| x)?;
                let out = mat(d, v)?;
                up.bf16(&out, 0, &format!("{a}.out_proj.weight"), d * v)?;
                Mixer::DeltaNet {
                    inproj,
                    conv,
                    par,
                    norm,
                    out,
                }
            };
            let m = format!("{lp}.mlp");
            let (e, is) = (cfg.experts, cfg.shared_inter);
            let front = mat(e + 2 * is + 1, d)?;
            up.bf16(&front, 0, &format!("{m}.gate.weight"), e * d)?;
            up.bf16(
                &front,
                e * d,
                &format!("{m}.shared_expert.gate_proj.weight"),
                is * d,
            )?;
            up.bf16(
                &front,
                (e + is) * d,
                &format!("{m}.shared_expert.up_proj.weight"),
                is * d,
            )?;
            up.bf16(
                &front,
                (e + 2 * is) * d,
                &format!("{m}.shared_expert_gate.weight"),
                d,
            )?;
            let sh_down = mat(d, is)?;
            up.bf16(
                &sh_down,
                0,
                &format!("{m}.shared_expert.down_proj.weight"),
                d * is,
            )?;
            let experts = experts(&mut up, cfg, form, &m)?;
            let ple = if cfg.ple_layer == Some(l) {
                let b = format!("{lp}.ple");
                let kv = mat(s + d, d)?;
                up.bf16(&kv, 0, &format!("{b}.key_proj.weight"), s * d)?;
                up.bf16(&kv, s * d, &format!("{b}.value_proj.weight"), d * d)?;
                let nk = vecz(s)?;
                up.f32s(&nk, 0, &format!("{b}.norm_key.weight"), s, one_plus)?;
                let nq = vecz(s)?;
                up.f32s(&nq, 0, &format!("{b}.norm_query.weight"), s, one_plus)?;
                let nc = vecz(s)?;
                up.f32s(&nc, 0, &format!("{b}.norm_conv.weight"), s, one_plus)?;
                let conv = vecz(4 * s)?;
                up.f32s(&conv, 0, &format!("{b}.conv1d.weight"), 4 * s, |x| x)?;
                Some(Ple {
                    kv,
                    norm_key: nk,
                    norm_query: nq,
                    norm_conv: nc,
                    conv,
                })
            } else {
                None
            };
            layers.push(Layer {
                attn_hc,
                mixer,
                mlp_hc,
                moe: Moe {
                    front,
                    sh_down,
                    experts,
                },
                ple,
            });
        }
        let final_hc = hc_of(&mut up, &format!("{p}hyper_connection_mixer"), false)?;
        let lm_head = mat(cfg.vocab, d)?;
        up.bf16(&lm_head, 0, "lm_head.weight", cfg.vocab * d)?;
        Ok(Self {
            layers,
            final_hc,
            lm_head,
        })
    }
}

fn experts(
    up: &mut Upload,
    cfg: &Qwen4Config,
    form: ExpertForm,
    m: &str,
) -> anyhow::Result<Experts> {
    let gpu = up.gpu;
    let (e, i, d) = (cfg.experts, cfg.moe_inter, cfg.hidden);
    let (gu_elems, down_elems) = (2 * i * d, d * i);
    match cfg.quant {
        Quant::None => {
            let gu = gpu.zeros((e * gu_elems).div_ceil(2))?;
            let down = gpu.zeros((e * down_elems).div_ceil(2))?;
            match form {
                ExpertForm::Fused => {
                    up.bf16(&gu, 0, &format!("{m}.experts.gate_up_proj"), e * gu_elems)?;
                    up.bf16(&down, 0, &format!("{m}.experts.down_proj"), e * down_elems)?;
                }
                ExpertForm::Split => {
                    for x in 0..e {
                        let b = format!("{m}.experts.{x}");
                        up.bf16(&gu, x * gu_elems, &format!("{b}.gate_proj.weight"), i * d)?;
                        up.bf16(
                            &gu,
                            x * gu_elems + i * d,
                            &format!("{b}.up_proj.weight"),
                            i * d,
                        )?;
                        up.bf16(
                            &down,
                            x * down_elems,
                            &format!("{b}.down_proj.weight"),
                            down_elems,
                        )?;
                    }
                }
            }
            Ok(Experts {
                gu,
                down,
                scales: None,
            })
        }
        Quant::Fp8 { block: (br, bc) } => {
            ensure!(
                form == ExpertForm::Split,
                "FP8 experts must be stored per expert"
            );
            ensure!(
                i.is_multiple_of(br) && d.is_multiple_of(br) && bc.is_multiple_of(4),
                "FP8 blocks of {br}×{bc} do not tile the expert matrices"
            );
            let gu = gpu.zeros((e * gu_elems).div_ceil(4))?;
            let down = gpu.zeros((e * down_elems).div_ceil(4))?;
            let (gu_nb, down_nb) = (d.div_ceil(bc), i.div_ceil(bc));
            let gu_sc = gpu.zeros(e * (2 * i / br) * gu_nb)?;
            let down_sc = gpu.zeros(e * (d / br) * down_nb)?;
            for x in 0..e {
                let b = format!("{m}.experts.{x}");
                up.f8(&gu, x * gu_elems, &format!("{b}.gate_proj.weight"), i * d)?;
                up.f8(
                    &gu,
                    x * gu_elems + i * d,
                    &format!("{b}.up_proj.weight"),
                    i * d,
                )?;
                up.f8(
                    &down,
                    x * down_elems,
                    &format!("{b}.down_proj.weight"),
                    down_elems,
                )?;
                let per = (i / br) * gu_nb;
                up.f32s(
                    &gu_sc,
                    x * 2 * per,
                    &format!("{b}.gate_proj.weight_scale_inv"),
                    per,
                    |v| v,
                )?;
                up.f32s(
                    &gu_sc,
                    x * 2 * per + per,
                    &format!("{b}.up_proj.weight_scale_inv"),
                    per,
                    |v| v,
                )?;
                let dper = (d / br) * down_nb;
                up.f32s(
                    &down_sc,
                    x * dper,
                    &format!("{b}.down_proj.weight_scale_inv"),
                    dper,
                    |v| v,
                )?;
            }
            Ok(Experts {
                gu,
                down,
                scales: Some((gu_sc, down_sc)),
            })
        }
    }
}

/// About the bytes [`Weights::load`] uploads (for progress): every tensor
/// except the tables kept on the host and the parts never run. (Norms grow
/// from bf16 to f32 on the way, a rounding error here.)
pub(crate) fn total_bytes(ck: &Checkpoint) -> u64 {
    let p = Qwen4Config::prefix();
    let sum: u64 = ck
        .tensors
        .iter()
        .filter(|(n, _)| {
            (n.starts_with(p) || n.as_str() == "lm_head.weight")
                && !n.contains(".ple_embedding.")
                && !n.ends_with("embed_tokens.weight")
                && !n.contains(".visual.")
        })
        .map(|(_, t)| (t.end - t.start) as u64)
        .sum();
    sum.max(1)
}
