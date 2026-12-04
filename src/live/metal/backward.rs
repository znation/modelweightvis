//! Recording the backward pass and the bins (see `kernels.metal`).
//!
//! The target is `xu · (U[next] − U[runner_up])`. Walking the layers in
//! reverse, `gx` holds the gradient with respect to the residual stream; each
//! group of linear layers turns its output gradient `δ` into its input
//! gradient and its bins in [`MetalEngine::lin_bwd`]. Cached keys and values
//! of earlier tokens are constants, as in the candle model.

use super::forward::{f, u, HEAD_GROUP, ROW_GROUP};
use super::gpu::{Buf, Enc, K};
use super::{LinGroup, MetalEngine};
use crate::live::step::sparse_cbs;

impl MetalEngine {
    /// A group's backward from its output gradient `delta` and forward input
    /// `x`: `g = Wᵀ δ` (or, with `glu = (gate, up)`, the gradients with
    /// respect to gate and up when `x` is `silu(gate) · up`), and its bins.
    fn lin_bwd(
        &self,
        e: &Enc,
        grp: &LinGroup,
        delta: &Buf,
        x: &Buf,
        g: &Buf,
        glu: Option<(&Buf, &Buf)>,
    ) {
        let w = |i: usize| self.w.mats[grp.taps.get(i).copied().unwrap_or(grp.taps[0])].arg();
        let (gpart, bq) = (self.s.gpart.arg(), self.s.bq.arg());
        let [e1, e2] = grp.ends();
        let args = [w(0), w(1), w(2), delta.arg(), x.arg(), gpart, bq];
        let params = [u(grp.inn), u(grp.chunk), u(grp.chunks), e1, e2];
        e.groups2(
            K::LinBwdPartial,
            &args,
            &params,
            (grp.inn.div_ceil(128), grp.tiles()),
            256,
        );
        let (gate, up) = glu.map_or((x.arg(), x.arg()), |(a, b)| (a.arg(), b.arg()));
        let args = [gpart, bq, g.arg(), self.out.at(grp.bins_at), gate, up];
        let mut params = vec![
            u(grp.inn),
            u(grp.tiles()),
            u32::from(glu.is_some()),
            u(grp.segs.len()),
        ];
        params.extend(grp.segs.iter().flatten());
        e.threads(
            K::LinBwdReduce,
            &args,
            &params,
            (grp.inn / 4 + grp.bins, 1),
            ROW_GROUP,
        );
    }

    /// Record the backward of the token just run forward at `pos`.
    pub(super) fn encode_backward(
        &self,
        e: &Enc,
        token: u32,
        pos: usize,
        next: u32,
        runner_up: u32,
    ) {
        let (c, s, w) = (&self.cfg, &self.s, &self.w);
        let (h, d, nh, nkv) = (c.hidden, c.head_dim, c.n_heads, c.n_kv_heads);
        let (qd, kvd, len) = (nh * d, nkv * d, pos + 1);
        let eps = f(c.rms_eps);
        let scale = f((d as f64).powf(-0.5));
        // out (+)= rms_norm backward; `out` is also the accumulator.
        let norm_bwd = |x: &Buf, wt: &Buf, gy: &Buf, out: &Buf, acc: bool| {
            let args = [x.arg(), wt.arg(), gy.arg(), out.arg(), out.arg()];
            e.groups(
                K::RmsNormBwd,
                &args,
                &[u(h), eps, u32::from(acc)],
                1,
                ROW_GROUP,
            )
        };

        let args = [w.unembed.arg(), s.g_xu.arg()];
        e.threads(
            K::UnembedDiff,
            &args,
            &[u(h), next, runner_up],
            (h, 1),
            ROW_GROUP,
        );
        norm_bwd(&s.xs[c.n_layers], &w.final_norm, &s.g_xu, &s.gx, false);
        for l in (0..c.n_layers).rev() {
            let (a, norms) = (&s.layers[l], &w.norms[l]);
            let [qkv, o, gate_up, down] = &self.groups[4 * l..4 * l + 4] else {
                unreachable!()
            };
            // MLP: down (through silu · up), then gate and up together.
            self.lin_bwd(e, down, &s.gx, &a.act, &s.g_gu, Some((&a.gate, &a.up)));
            self.lin_bwd(e, gate_up, &s.g_gu, &a.hn2, &s.g_hn, None);
            norm_bwd(&a.mid, &norms.post, &s.g_hn, &s.gx, true);

            // Attention: o, scores, the query and this token's key and value,
            // then RoPE and Q/K norm, then q, k and v together.
            self.lin_bwd(e, o, &s.gx, &a.attn, &s.g_attn, None);
            let attn = [u(len), u(d), u(nh / nkv), u(kvd), u(s.cap), scale];
            let args = [
                s.g_attn.arg(),
                a.v.arg(),
                a.probs.arg(),
                a.attn.arg(),
                s.gs.arg(),
            ];
            e.threads(K::AttnBwdScores, &args, &attn[..5], (len, nh), 32);
            self.attn_mix(e, &s.gs, &a.k, &s.g_q, &attn);
            let args = [
                s.gs.arg(),
                a.probs.arg(),
                a.q_rot.arg(),
                s.g_attn.arg(),
                s.g_k.arg(),
                s.g_qkv.at(qd + kvd),
            ];
            let params = [u(len), u(d), u(nh / nkv), u(s.cap), scale];
            e.threads(K::AttnBwdKv, &args, &params, (d, nkv), 64);
            let (qw, kw) = norms
                .qk
                .as_ref()
                .map_or((&a.q_raw, &a.q_raw), |(q, k)| (q, k));
            let args = [
                s.g_q.arg(),
                s.g_k.arg(),
                a.q_raw.arg(),
                a.k_raw.arg(),
                qw.arg(),
                kw.arg(),
                self.rope.arg(),
                s.g_qkv.at(0),
                s.g_qkv.at(qd),
            ];
            let params = [
                u(nh),
                u(nkv),
                u(d),
                u(pos),
                eps,
                u32::from(norms.qk.is_some()),
            ];
            e.groups(K::QkRopeBwd, &args, &params, nh + nkv, HEAD_GROUP);
            self.lin_bwd(e, qkv, &s.g_qkv, &a.hn1, &s.g_hn, None);
            norm_bwd(&s.xs[l], &norms.input, &s.g_hn, &s.gx, true);
        }

        // gx is now the embedding output's gradient. Pool the touched sparse rows.
        let (embed_cb, unembed_cb) = sparse_cbs(&self.specs);
        let args = [w.embed.arg(), s.gx.arg(), self.out.at(self.embed_at)];
        e.threads(
            K::PoolRows,
            &args,
            &[u(h), u(embed_cb), token],
            (embed_cb, 1),
            64,
        );
        let args = [w.unembed.arg(), s.xu.arg(), self.out.at(self.unembed_at)];
        e.threads(
            K::PoolRows,
            &args,
            &[u(h), u(unembed_cb), next, runner_up],
            (unembed_cb, 2),
            64,
        );
    }
}
