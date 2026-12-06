//! Recording one token's forward pass (docs/qwen4-decode-spec.md §3-9).
//!
//! The streams of every stage stay in `xs` for the backward: the embedding
//! (`xs[0]`, written by the host), the n-gram embedding's output, and each
//! block's output after its injection. Blocks read their hyper-connection's
//! mix `m` and write their output `y`; the injection adds `λ_i y` to stream i.

use super::state::{HcActs, MixActs};
use super::weights::{Hc, Mixer};
use super::Qwen4Engine;
use crate::gpu::ctx::{Buf, Enc, Gpu, K};
use crate::gpu::MIX_CHUNK;

/// Rows per `gemv` workgroup.
const GEMV_ROWS: usize = 8;

pub(super) fn u(n: usize) -> u32 {
    n as u32
}

pub(super) fn f(x: f64) -> u32 {
    (x as f32).to_bits()
}

/// Workgroups of `size` threads covering `n`.
pub(super) fn cover(n: usize, size: usize) -> u32 {
    n.div_ceil(size) as u32
}

impl Qwen4Engine {
    /// `y[yoff..yoff + rows] = W x[xoff..]` (xoff a multiple of four).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemv(
        &self,
        e: &mut Enc,
        w: &Buf,
        rows: usize,
        cols: usize,
        x: &Buf,
        xoff: usize,
        y: &Buf,
        yoff: usize,
    ) {
        self.gpu.dispatch(
            e,
            K::Gemv,
            &[w, x, x, x, y],
            &[u(rows), u(cols), 0, u(yoff), u(xoff / 4)],
            Gpu::grid(rows.div_ceil(GEMV_ROWS)),
        );
    }

    /// Grouped RMS1p over the `hc` streams: `y_i = norm(x_i) ⊙ w_i`.
    pub(super) fn norm_streams(&self, e: &mut Enc, x: &Buf, w: &Buf, y: &Buf) {
        let c = &self.cfg;
        self.gpu.dispatch(
            e,
            K::RmsNorm,
            &[x, w, y],
            &[u(c.hidden), f(c.eps), u(c.hidden)],
            (u(c.hc), 1),
        );
    }

    /// `out[h] = scale · Σ_t A[h, t] M[t, kv head of h]` over the first `T`
    /// positions (`attn` = T, head_dim, rep, KV row length, A row stride, scale).
    pub(super) fn attn_mix(&self, e: &mut Enc, a: &Buf, m: &Buf, out: &Buf, attn: &[u32; 6]) {
        let (c, len) = (&self.cfg, attn[0] as usize);
        let (n, chunks) = (c.n_heads * c.head_dim, len.div_ceil(MIX_CHUNK));
        let mix = &self.s.g.mix;
        let dst = if chunks == 1 { out } else { mix };
        let mut params = attn.to_vec();
        params.extend([u(MIX_CHUNK), u(c.n_heads)]);
        self.gpu.dispatch(
            e,
            K::AttnMix,
            &[a, m, dst],
            &params,
            (u(chunks), u(c.n_heads)),
        );
        if chunks > 1 {
            self.gpu.dispatch(
                e,
                K::AttnMixReduce,
                &[mix, out],
                &[u(n), u(chunks)],
                (cover(n, 256), 1),
            );
        }
    }

    /// A hyper-connection from the streams `x`: the block input `a.m` and,
    /// with `inject`, the stream weights `λ = a.sl[rank..]`.
    fn hc_forward(&self, e: &mut Enc, hw: &Hc, a: &HcActs, x: &Buf, inject: bool) {
        let c = &self.cfg;
        let (d, s, rank, hc) = (c.hidden, c.streams(), c.hc_rank, c.hc);
        let gpu = &self.gpu;
        self.norm_streams(e, x, &hw.norm, &a.xh);
        let down = rank + if inject { hc } else { 0 };
        self.gemv(e, &hw.down, down, s, &a.xh, 0, &a.ac, 0);
        gpu.dispatch(
            e,
            K::Q4HcAct,
            &[&a.ac, &a.sl],
            &[u(rank), u(hc), u32::from(inject)],
            (cover(down, 256), 1),
        );
        self.gemv(e, &hw.up, s, rank, &a.sl, 0, &a.z, 0);
        gpu.dispatch(
            e,
            K::Q4HcMix,
            &[&a.z, &a.xh, &a.u, &a.m],
            &[u(d), u(hc)],
            (cover(d, 256), 1),
        );
    }

    /// `xout_i = xin_i + λ_i y`.
    fn inject(&self, e: &mut Enc, a: &HcActs, y: &Buf, xin: &Buf, xout: &Buf) {
        let c = &self.cfg;
        self.gpu.dispatch(
            e,
            K::Q4HcInject,
            &[&a.sl, y, xin, xout],
            &[u(c.hidden), u(c.hc), u(c.hc_rank)],
            (cover(c.streams(), 256), 1),
        );
    }

    /// Record the token whose inputs the host just wrote, at position `pos`:
    /// every layer, its caches and recurrences advanced; with `logits`, the
    /// final mixer and the unembedding too. The routes always land in `lr`.
    pub(super) fn encode_forward(&self, e: &mut Enc, pos: usize, logits: bool) {
        let (c, s, gpu) = (&self.cfg, &self.s, &self.gpu);
        let (d, st) = (c.hidden, c.streams());
        let (nh, nkv, hd) = (c.n_heads, c.n_kv_heads, c.head_dim);
        let (kvd, len) = (nkv * hd, pos + 1);
        let eps = f(c.eps);
        let stages = self.stages();
        for (l, a) in s.layers.iter().enumerate() {
            let lw = &self.w.layers[l];
            let sg = stages[l];
            // The n-gram embedding, added to the streams before the layer.
            if let (Some(x), Some(pw), Some(pa)) = (sg.ple, &lw.ple, &a.ple) {
                let (xin, xout) = (&s.xs[x], &s.xs[sg.attn]);
                self.gemv(e, &pw.kv, st + d, d, &pa.eng, 0, &pa.kv, 0);
                self.norm_streams(e, &pa.kv, &pw.norm_key, &pa.kn);
                self.norm_streams(e, xin, &pw.norm_query, &pa.qn);
                gpu.dispatch(
                    e,
                    K::Q4PleGate,
                    &[&pa.kn, &pa.qn, &pa.kv, &pa.g, &pa.ps],
                    &[u(d)],
                    (u(c.hc), 1),
                );
                self.norm_streams(e, &pa.g, &pw.norm_conv, &pa.gh);
                let slot = |back: usize| u((pos + 9 - back) % 9);
                gpu.dispatch(
                    e,
                    K::Q4PleConv,
                    &[&pa.gh, &pa.g, &pw.conv, &pa.hist, xin, xout, &pa.pre],
                    &[u(st), slot(9), slot(6), slot(3)],
                    (cover(st, 256), 1),
                );
            }

            // Attention or DeltaNet.
            let (xa, xm, xo) = (&s.xs[sg.attn], &s.xs[sg.mlp], &s.xs[sg.mlp + 1]);
            self.hc_forward(e, &lw.attn_hc, &a.attn_hc, xa, true);
            let m = &a.attn_hc.m;
            match (&lw.mixer, &a.mix) {
                (
                    Mixer::DeltaNet {
                        inproj,
                        conv,
                        par,
                        norm,
                        out,
                    },
                    MixActs::Dn(da),
                ) => {
                    let (cq, v, hv) = (c.lin_qkv(), c.lin_v(), c.lin_v_heads);
                    self.gemv(e, inproj, cq + v + 2 * hv, d, m, 0, &da.proj, 0);
                    gpu.dispatch(
                        e,
                        K::Q4DnConv,
                        &[&da.proj, conv, &da.conv, &da.c],
                        &[u(cq)],
                        (cover(cq, 256), 1),
                    );
                    let (old, new) = (&da.s[self.parity], &da.s[1 - self.parity]);
                    gpu.dispatch(
                        e,
                        K::Q4DnStep,
                        &[&da.c, &da.proj, par, old, new, &da.act],
                        &[
                            u(c.lin_k_heads),
                            u(hv),
                            u(c.lin_k_dim),
                            u(c.lin_v_dim),
                            u(cq + v),
                            u(cq + v + hv),
                        ],
                        (u(hv), 1),
                    );
                    let oo = 2 * c.lin_k_heads * c.lin_k_dim + 2 * hv;
                    gpu.dispatch(
                        e,
                        K::Q4DnNorm,
                        &[&da.act, &da.proj, norm, &da.r],
                        &[u(c.lin_v_dim), eps, u(oo), u(cq)],
                        (u(hv), 1),
                    );
                    self.gemv(e, out, d, v, &da.r, 0, &a.y_attn, 0);
                }
                (Mixer::Qsa { qkv, idx, norms, o }, MixActs::Qsa(qa)) => {
                    let (id, ih, ratio) = (c.idx_dim, c.idx_heads, c.idx_ratio);
                    self.gemv(e, qkv, 2 * nh * hd + 2 * kvd, d, m, 0, &qa.proj, 0);
                    self.gemv(e, idx, (ih + 1) * id, d, m, 0, &qa.iproj, 0);
                    gpu.dispatch(
                        e,
                        K::Q4QsaQk,
                        &[&qa.proj, norms, &self.rope, &qa.qrot, &qa.k, &qa.v],
                        &[u(nh), u(nkv), u(hd), u(c.rot_dim), u(pos), eps],
                        (u(nh + nkv), 1),
                    );
                    gpu.dispatch(
                        e,
                        K::Q4IdxQk,
                        &[&qa.iproj, norms, &self.rope, &qa.iq, &qa.kraw],
                        &[u(ih), u(id), u(c.rot_dim), u(pos), eps, u(2 * hd)],
                        (u(ih + 1), 1),
                    );
                    if len.is_multiple_of(ratio) {
                        gpu.dispatch(
                            e,
                            K::Q4IdxCompress,
                            &[&qa.kraw, norms, &self.rope, &qa.kc],
                            &[
                                u(id),
                                u(ratio),
                                u(pos / ratio),
                                eps,
                                u(2 * hd + id),
                                u(c.rot_dim),
                            ],
                            (1, 1),
                        );
                    }
                    let attn = [
                        u(len),
                        u(hd),
                        u(nh / nkv),
                        u(kvd),
                        u(s.cap),
                        f((hd as f64).powf(-0.5)),
                    ];
                    gpu.dispatch(
                        e,
                        K::AttnScores,
                        &[&qa.qrot, &qa.k, &qa.probs],
                        &attn,
                        (cover(len, 64), u(nh)),
                    );
                    // Past the indexer's budget, only its chosen groups (and
                    // the incomplete tail) are attended.
                    let groups = len / ratio;
                    if groups > c.idx_groups {
                        gpu.dispatch(
                            e,
                            K::Q4IdxScores,
                            &[&qa.iq, &qa.kc, &qa.sc],
                            &[u(groups), u(ih), u(id), f((id as f64).powf(-0.5))],
                            (cover(groups, 64), 1),
                        );
                        gpu.dispatch(
                            e,
                            K::Q4IdxSelect,
                            &[&qa.sc, &qa.sel],
                            &[u(groups), u(c.idx_groups)],
                            (1, 1),
                        );
                        gpu.dispatch(
                            e,
                            K::Q4AttnMask,
                            &[&qa.sel, &qa.probs],
                            &[u(len), u(s.cap), u(groups), u(ratio)],
                            (cover(len, 64), u(nh)),
                        );
                    }
                    gpu.dispatch(
                        e,
                        K::AttnSoftmax,
                        &[&qa.probs],
                        &[u(len), u(s.cap)],
                        (u(nh), 1),
                    );
                    let unscaled = [attn[0], attn[1], attn[2], attn[3], attn[4], f(1.0)];
                    self.attn_mix(e, &qa.probs, &qa.v, &qa.attn, &unscaled);
                    gpu.dispatch(
                        e,
                        K::Q4QsaGate,
                        &[&qa.attn, &qa.proj, &qa.o],
                        &[u(nh), u(hd)],
                        (cover(nh * hd, 256), 1),
                    );
                    self.gemv(e, o, d, nh * hd, &qa.o, 0, &a.y_attn, 0);
                }
                _ => unreachable!("layer {l}: weights and state disagree on its mixer"),
            }
            self.inject(e, &a.attn_hc, &a.y_attn, xa, xm);

            // MoE.
            self.hc_forward(e, &lw.mlp_hc, &a.mlp_hc, xm, true);
            self.encode_moe(e, l, &a.mlp_hc.m);
            self.inject(e, &a.mlp_hc, &a.y_moe, xm, xo);
        }
        if logits {
            let last = &s.xs[stages[c.n_layers - 1].mlp + 1];
            self.hc_forward(e, &self.w.final_hc, &s.final_hc, last, false);
            self.gemv(e, &self.w.lm_head, c.vocab, d, &s.final_hc.m, 0, &s.lr, 0);
        }
    }

    /// Words of `lr` where layer `l`'s route starts.
    pub(super) fn route_at(&self, l: usize) -> usize {
        self.cfg.vocab + 32 * l
    }

    /// The MoE block of layer `l` on input `m`, into `y_moe`.
    fn encode_moe(&self, e: &mut Enc, l: usize, m: &Buf) {
        let (c, s, gpu) = (&self.cfg, &self.s, &self.gpu);
        let (a, mw) = (&s.layers[l].moe, &self.w.layers[l].moe);
        let (d, ne, k, i, is) = (c.hidden, c.experts, c.top_k, c.moe_inter, c.shared_inter);
        let ro = self.route_at(l);
        self.gemv(e, &mw.front, ne + 2 * is + 1, d, m, 0, &a.front, 0);
        gpu.dispatch(
            e,
            K::Q4Route,
            &[&a.front, &s.lr],
            &[u(ne), u(k), 0, u(ro)],
            (1, 1),
        );
        let x = &mw.experts;
        // Routed experts: gate|up for each, the gated activations, then down.
        let moe = |e: &mut Enc,
                   w: &Buf,
                   sc: Option<&Buf>,
                   rows: usize,
                   cols: usize,
                   xin: &Buf,
                   xs: usize,
                   y: &Buf| {
            let groups = (cover(rows, GEMV_ROWS), u(k));
            let p = [u(rows), u(cols), u(k), u(ro), u(xs)];
            match (sc, c.quant) {
                (Some(sc), super::config::Quant::Fp8 { block: (br, bc) }) => {
                    let mut p = p.to_vec();
                    p.extend([u(br), u(bc), u(cols.div_ceil(bc))]);
                    gpu.dispatch(e, K::Q4MoeGemvF8, &[w, sc, xin, &s.lr, y], &p, groups);
                }
                _ => gpu.dispatch(e, K::Q4MoeGemv, &[w, xin, &s.lr, y], &p, groups),
            }
        };
        let (gu_sc, down_sc) = match &x.scales {
            Some((a, b)) => (Some(a), Some(b)),
            None => (None, None),
        };
        moe(e, &x.gu, gu_sc, 2 * i, d, m, 0, &a.gu);
        gpu.dispatch(
            e,
            K::Q4Glu,
            &[&a.gu, &a.h],
            &[u(i), u(k), 0, 0],
            (cover(i * k, 256), 1),
        );
        moe(e, &x.down, down_sc, d, i, &a.h, i / 4, &a.yk);
        // The shared expert: its gate|up rows follow the router's in `front`.
        gpu.dispatch(
            e,
            K::Q4Glu,
            &[&a.front, &a.shh],
            &[u(is), 1, u(ne), 0],
            (cover(is, 256), 1),
        );
        self.gemv(e, &mw.sh_down, d, is, &a.shh, 0, &a.sh, 0);
        gpu.dispatch(
            e,
            K::Q4MoeCombine,
            &[&a.yk, &s.lr, &a.front, &a.sh, &s.layers[l].y_moe],
            &[u(d), u(k), u(ro), u(ne + 2 * is)],
            (cover(d, 256), 1),
        );
    }
}
