//! Recording the backward pass and the bins (docs/qwen4-decode-spec.md §12).
//!
//! The target is `m_final · (lm_head[next] − lm_head[runner_up])`. Walking
//! the stages in reverse, `gx` holds the gradient with respect to the current
//! stage's streams: an injection passes it through unchanged and adds the
//! block's path, which runs back through the block and its hyper-connection
//! into `gx` again. Every group of linear layers that reads one input gives
//! its input gradient and its bins in one [`lin_bwd`] pass.

use super::forward::{cover, f, u};
use super::state::{HcActs, MixActs};
use super::weights::{Hc, Mixer};
use super::{LayerPlan, Qwen4Engine};
use crate::gpu::ctx::{Buf, Enc, K};
use crate::gpu::{lin_bwd, F8At, LinAt, LinGroup};

impl Qwen4Engine {
    /// [`lin_bwd`] with this engine's scratch and output.
    #[allow(clippy::too_many_arguments)]
    fn lin(
        &self,
        e: &mut Enc,
        grp: &LinGroup,
        w: &Buf,
        delta: &Buf,
        x: &Buf,
        g: &Buf,
        glu: Option<&Buf>,
        at: LinAt,
        f8: Option<F8At>,
    ) {
        let s = &self.s.g;
        lin_bwd(
            &self.gpu,
            e,
            grp,
            w,
            delta,
            x,
            g,
            glu,
            (&s.gpart, &s.bq, &self.out),
            at,
            f8,
        );
    }

    /// Grouped RMS1p backward over the streams: `gx (+)= ∂/∂x`.
    fn norm_streams_bwd(&self, e: &mut Enc, x: &Buf, w: &Buf, gy: &Buf, gx: &Buf, acc: bool) {
        let c = &self.cfg;
        self.gpu.dispatch(
            e,
            K::RmsNormBwd,
            &[x, w, gy, gx],
            &[u(c.hidden), f(c.eps), u32::from(acc), u(c.hidden)],
            (u(c.hc), 1),
        );
    }

    /// A hyper-connection's backward from `gm` (its block input's gradient)
    /// and, with `inject`, `gl` (its stream weights'): bins of W_up and
    /// `[W_down; W_inj]`, and the streams' gradient into `gx` (added unless
    /// `first`).
    #[allow(clippy::too_many_arguments)]
    fn hc_backward(
        &self,
        e: &mut Enc,
        hw: &Hc,
        a: &HcActs,
        x: &Buf,
        groups: (&LinGroup, &LinGroup),
        inject: bool,
        first: bool,
    ) {
        let (c, g, gpu) = (&self.cfg, &self.s.g, &self.gpu);
        let (d, hc, rank) = (c.hidden, c.hc, c.hc_rank);
        gpu.dispatch(
            e,
            K::Q4HcBwd1,
            &[&g.gm, &g.gl, &a.xh, &a.u, &a.ac, &g.gz, &g.gxh, &g.dst_hc],
            &[u(d), u(hc), u(rank), u32::from(inject)],
            (cover(hc * d + hc, 256), 1),
        );
        let (up, down) = groups;
        self.lin(
            e,
            up,
            &hw.up,
            &g.gz,
            &a.sl,
            &g.grank,
            None,
            LinAt::default(),
            None,
        );
        gpu.dispatch(
            e,
            K::Q4HcBwd2,
            &[&g.grank, &a.ac, &g.dst_hc],
            &[u(rank), u(hc)],
            (cover(rank, 256), 1),
        );
        let acc = LinAt {
            acc: true,
            ..LinAt::default()
        };
        self.lin(e, down, &hw.down, &g.dst_hc, &a.xh, &g.gxh, None, acc, None);
        self.norm_streams_bwd(e, x, &hw.norm, &g.gxh, &g.gx, !first);
    }

    /// The gradient of an injection `X' = X + λ y`: `gy` and `gl` from `gx`.
    fn inject_bwd(&self, e: &mut Enc, a: &HcActs, y: &Buf) {
        let (c, g) = (&self.cfg, &self.s.g);
        self.gpu.dispatch(
            e,
            K::Q4HcInjectBwd,
            &[&g.gx, y, &a.sl, &g.gy, &g.gl],
            &[u(c.hidden), u(c.hc), u(c.hc_rank)],
            (1, 1),
        );
    }

    /// Record the backward of the token just run forward at `pos`, whose
    /// routed experts are `routes[layer]`.
    pub(super) fn encode_backward(
        &self,
        e: &mut Enc,
        pos: usize,
        next: u32,
        runner_up: u32,
        routes: &[Vec<u32>],
    ) {
        let (c, s, gpu, p) = (&self.cfg, &self.s, &self.gpu, &self.plan);
        let g = &s.g;
        let d = c.hidden;
        let stages = self.stages();

        gpu.dispatch(
            e,
            K::UnembedDiff,
            &[&self.w.lm_head, &g.gm],
            &[u(d), next, runner_up],
            (cover(d, 256), 1),
        );
        let last = &s.xs[stages[c.n_layers - 1].mlp + 1];
        self.hc_backward(
            e,
            &self.w.final_hc,
            &s.final_hc,
            last,
            (&p.final_up, &p.final_down),
            false,
            true,
        );

        for l in (0..c.n_layers).rev() {
            let (a, lw, lp, sg) = (&s.layers[l], &self.w.layers[l], &p.layers[l], stages[l]);
            // MoE, then its hyper-connection.
            self.inject_bwd(e, &a.mlp_hc, &a.y_moe);
            self.moe_backward(e, l, lp, &routes[l]);
            self.hc_backward(
                e,
                &lw.mlp_hc,
                &a.mlp_hc,
                &s.xs[sg.mlp],
                (&lp.mlp_up, &lp.mlp_down),
                true,
                false,
            );

            // The mixer, then its hyper-connection.
            self.inject_bwd(e, &a.attn_hc, &a.y_attn);
            self.mixer_backward(e, l, lp, pos);
            self.hc_backward(
                e,
                &lw.attn_hc,
                &a.attn_hc,
                &s.xs[sg.attn],
                (&lp.attn_up, &lp.attn_down),
                true,
                false,
            );

            if let (Some(x), Some(pw), Some(pa), Some(grp)) = (sg.ple, &lw.ple, &a.ple, &lp.ple) {
                let st = c.streams();
                gpu.dispatch(
                    e,
                    K::Q4PleConvBwd,
                    &[&g.gx, &pa.pre, &pw.conv, &g.g_g, &g.g_gh],
                    &[u(st)],
                    (cover(st, 256), 1),
                );
                self.norm_streams_bwd(e, &pa.g, &pw.norm_conv, &g.g_gh, &g.g_g, true);
                gpu.dispatch(
                    e,
                    K::Q4PleGateBwd,
                    &[
                        &g.g_g, &pa.ps, &pa.kn, &pa.qn, &pa.kv, &g.gkn, &g.gqn, &g.dkv,
                    ],
                    &[u(d), u(c.hc)],
                    (1, 1),
                );
                self.norm_streams_bwd(e, &pa.kv, &pw.norm_key, &g.gkn, &g.dkv, false);
                self.norm_streams_bwd(e, &s.xs[x], &pw.norm_query, &g.gqn, &g.gx, true);
                self.lin(
                    e,
                    grp,
                    &pw.kv,
                    &g.dkv,
                    &pa.eng,
                    &g.geng,
                    None,
                    LinAt::default(),
                    None,
                );
                gpu.dispatch(
                    e,
                    K::Q4Copy,
                    &[&g.geng, &self.out],
                    &[u(d), 0, u(p.geng_at)],
                    (cover(d, 256), 1),
                );
            }
        }

        // gx is now the gradient of the embedding's four copies.
        gpu.dispatch(
            e,
            K::Q4StreamSum,
            &[&g.gx, &self.out],
            &[u(d), u(c.hc), u(p.ge_at)],
            (cover(d, 256), 1),
        );
        let ucb = self.specs[p.unembed_spec].cb;
        gpu.dispatch(
            e,
            K::PoolRows,
            &[&self.w.lm_head, &s.final_hc.m, &self.out],
            &[u(d), u(ucb), u(p.unembed_at), next, runner_up],
            (cover(ucb, 64), 2),
        );
    }

    /// The MoE block of layer `l` from `gy`: its gradient into `gm`.
    fn moe_backward(&self, e: &mut Enc, l: usize, lp: &LayerPlan, route: &[u32]) {
        let (c, s, gpu) = (&self.cfg, &self.s, &self.gpu);
        let g = &s.g;
        let (a, mw) = (&s.layers[l].moe, &self.w.layers[l].moe);
        let (d, ne, k, i, is) = (c.hidden, c.experts, c.top_k, c.moe_inter, c.shared_inter);
        let m = &s.layers[l].mlp_hc.m;
        gpu.dispatch(
            e,
            K::Q4MoeBwdCombine,
            &[
                &g.gy, &a.yk, &s.lr, &a.front, &a.sh, &g.gyk, &g.gsh, &g.dfront,
            ],
            &[u(d), u(k), u(ne), u(self.route_at(l)), u(ne + 2 * is)],
            (1, 1),
        );
        // The shared expert's down, through its gated activation into the
        // gate and up rows of the front's delta.
        let front_rows = LinAt {
            g: ne,
            gu: ne,
            ..LinAt::default()
        };
        self.lin(
            e,
            &lp.sh_down,
            &mw.sh_down,
            &g.gsh,
            &a.shh,
            &g.dfront,
            Some(&a.front),
            front_rows,
            None,
        );
        self.lin(
            e,
            &lp.front,
            &mw.front,
            &g.dfront,
            m,
            &g.gm,
            None,
            LinAt::default(),
            None,
        );
        let x = &mw.experts;
        let block = match c.quant {
            super::config::Quant::Fp8 { block } => Some(block),
            super::config::Quant::None => None,
        };
        for (slot, &ex) in route.iter().enumerate() {
            let ex = ex as usize;
            let (gu, down) = &lp.slots[slot];
            let f8 = |part: usize, rows: usize, cols: usize| {
                let (sc, (br, bc)) = (x.scales.as_ref()?, block?);
                let scales = if part == 0 { &sc.0 } else { &sc.1 };
                let per_row = cols.div_ceil(bc);
                Some(F8At {
                    scales,
                    first: ex * rows / br * per_row,
                    block: (br, bc),
                    per_row,
                })
            };
            let at = LinAt {
                w: ex * d * i,
                delta: slot * d,
                x: slot * i,
                g: slot * 2 * i,
                gu: slot * 2 * i,
                acc: false,
            };
            self.lin(
                e,
                down,
                &x.down,
                &g.gyk,
                &a.h,
                &g.ggu,
                Some(&a.gu),
                at,
                f8(1, d, i),
            );
            let at = LinAt {
                w: ex * 2 * i * d,
                delta: slot * 2 * i,
                acc: true,
                ..LinAt::default()
            };
            self.lin(e, gu, &x.gu, &g.ggu, m, &g.gm, None, at, f8(0, 2 * i, d));
        }
    }

    /// The attention or DeltaNet block of layer `l` from `gy`: its gradient
    /// into `gm`.
    fn mixer_backward(&self, e: &mut Enc, l: usize, lp: &LayerPlan, pos: usize) {
        let (c, s, gpu) = (&self.cfg, &self.s, &self.gpu);
        let g = &s.g;
        let a = &s.layers[l];
        let m = &a.attn_hc.m;
        let eps = f(c.eps);
        let none = LinAt::default();
        match (&self.w.layers[l].mixer, &a.mix) {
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
                let (cq, v, hv, hk) = (c.lin_qkv(), c.lin_v(), c.lin_v_heads, c.lin_k_heads);
                let (kd, vd) = (c.lin_k_dim, c.lin_v_dim);
                self.lin(e, &lp.mix_out, out, &g.gy, &da.r, &g.gr, None, none, None);
                let oo = 2 * hk * kd + 2 * hv;
                gpu.dispatch(
                    e,
                    K::Q4DnNormBwd,
                    &[&g.gr, &da.act, &da.proj, norm, &g.go, &g.dst_dn],
                    &[u(vd), eps, u(oo), u(cq), u(cq)],
                    (u(hv), 1),
                );
                gpu.dispatch(
                    e,
                    K::Q4DnBwdCore,
                    &[&g.go, &da.act, &da.c, &da.s[self.parity], &g.gc, &g.gdn],
                    &[u(hk), u(hv), u(kd), u(vd)],
                    (u(hv), 1),
                );
                gpu.dispatch(
                    e,
                    K::Q4DnBwdQk,
                    &[&g.gdn, &da.c, &da.act, &da.proj, par, &g.gc, &g.dst_dn],
                    &[
                        u(hk),
                        u(hv),
                        u(kd),
                        u(cq + v),
                        u(cq + v + hv),
                        0,
                        u(cq + v + hv),
                    ],
                    (u(hk), 1),
                );
                gpu.dispatch(
                    e,
                    K::Q4DnConvBwd,
                    &[&g.gc, &da.c, conv, &g.dst_dn],
                    &[u(cq)],
                    (cover(cq, 256), 1),
                );
                self.lin(e, &lp.mix_in, inproj, &g.dst_dn, m, &g.gm, None, none, None);
            }
            (Mixer::Qsa { qkv, norms, o, .. }, MixActs::Qsa(qa)) => {
                let (nh, nkv, hd) = (c.n_heads, c.n_kv_heads, c.head_dim);
                let (kvd, len) = (nkv * hd, pos + 1);
                let scale = f((hd as f64).powf(-0.5));
                self.lin(e, &lp.mix_out, o, &g.gy, &qa.o, &g.g_o, None, none, None);
                gpu.dispatch(
                    e,
                    K::Q4QsaGateBwd,
                    &[&g.g_o, &qa.attn, &qa.proj, &g.g_a, &g.dst_qsa],
                    &[u(nh), u(hd)],
                    (cover(nh * hd, 256), 1),
                );
                let attn = [u(len), u(hd), u(nh / nkv), u(kvd), u(s.cap), scale];
                gpu.dispatch(
                    e,
                    K::AttnBwdScores,
                    &[&g.g_a, &qa.v, &qa.probs, &qa.attn, &g.gs],
                    &attn[..5],
                    (cover(len, 64), u(nh)),
                );
                self.attn_mix(e, &g.gs, &qa.k, &g.g_q, &attn);
                gpu.dispatch(
                    e,
                    K::AttnBwdKv,
                    &[&g.gs, &qa.probs, &qa.qrot, &g.g_a, &g.g_k, &g.dst_qsa],
                    &[
                        u(len),
                        u(hd),
                        u(nh / nkv),
                        u(s.cap),
                        scale,
                        u(2 * nh * hd + kvd),
                    ],
                    (cover(hd, 64), u(nkv)),
                );
                gpu.dispatch(
                    e,
                    K::Q4QsaQkBwd,
                    &[&g.g_q, &g.g_k, &qa.proj, norms, &self.rope, &g.dst_qsa],
                    &[u(nh), u(nkv), u(hd), u(c.rot_dim), u(pos), eps],
                    (u(nh + nkv), 1),
                );
                self.lin(e, &lp.mix_in, qkv, &g.dst_qsa, m, &g.gm, None, none, None);
            }
            _ => unreachable!("layer {l}: weights and state disagree on its mixer"),
        }
    }
}
